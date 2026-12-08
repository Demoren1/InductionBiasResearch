"""Dense source fits, bases and meta-updates for first-layer adaptation."""

from functools import partial

import numpy as np
from scipy.linalg import eigh
import torch
from torch.nn import functional as F

from experiments.asrr_transfer_refinement_v1.contrasts import (
    discriminant_basis,
    means_and_noise,
)
from experiments.asrr_universal_v1.structure import signed_groups
from experiments.msr_reproduction_v1.build_asrr_conv4 import basis_rotation
from experiments.real_group_transfer_v1.optimization import (
    initialization,
    losses,
    predict,
)
from experiments.real_group_transfer_v1.study import source_profiles

START_PARAMETERS = ("weight", "bias", "head", "head_bias")


class GraphAdam:
    """Replay the same compiled training step on copied GPU batches."""

    def __init__(
        self, parameters, objective, batch, lr, *, optimizer_state=None,
        project=None,
    ):
        self.optimizer = torch.optim.Adam(
            parameters, lr=lr, fused=True, capturable=True,
        )
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
        self.static = tuple(x.clone().contiguous() for x in batch)
        stream = torch.cuda.Stream()
        current = torch.cuda.current_stream()
        stream.wait_stream(current)

        def backward():
            self.optimizer.zero_grad(set_to_none=True)
            loss = objective(*self.static)
            loss.backward()
            return loss.detach()

        with torch.cuda.stream(stream):
            for _ in range(3):
                backward()
            for group in self.optimizer.param_groups:
                for p in group["params"]:
                    state = self.optimizer.state[p]
                    if not state:
                        state.update(
                            step=p.new_zeros((), dtype=torch.float32),
                            exp_avg=torch.zeros_like(p),
                            exp_avg_sq=torch.zeros_like(p),
                        )
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.loss = backward()
            self.optimizer.step()
            if project is not None:
                with torch.no_grad():
                    project()

    def __call__(self, batch):
        for target, value in zip(self.static, batch, strict=True):
            target.copy_(value)
        self.graph.replay()
        return self.loss

    def check_steps(self, expected):
        actual = {int(s["step"]) for s in self.optimizer.state.values()}
        if actual != {expected}:
            raise RuntimeError(f"Expected {expected} Adam steps, got {actual}")


def dense_objective(p, x, y, layout):
    n = layout.connections
    logits = predict(x, p[..., :n], p[..., n:], layout)
    return losses(logits, y).mean(dim=-1).sum()


def dense_source(data, layout, steps, seed):
    sx, sy, qx, qy = data
    device = sx.device
    n = layout.connections
    p = initialization(layout, n, 4, len(sx), device, seed)
    objective = torch.compile(dense_objective, fullgraph=True, dynamic=False)
    batch_size = min(256, sx.shape[1])
    update = GraphAdam(
        [p], partial(objective, p, layout=layout),
        (sx[:, :batch_size], sy[:, :batch_size]), 0.003,
    )
    generator = torch.Generator(device=device).manual_seed(seed + 2)
    draws = torch.randint(
        sx.shape[1], (steps, batch_size), generator=generator, device=device,
    )
    best = p.new_full(p.shape[:2], torch.inf)
    saved = p.detach().clone()
    for step in range(steps + 1):
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                logits = predict(qx, p[..., :n], p[..., n:], layout)
                score = losses(logits, qy).mean(-1)
                improve = score < best
                saved.copy_(torch.where(improve[..., None], p, saved))
                best.copy_(torch.minimum(score, best))
        if step < steps:
            take = draws[step]
            update((sx.index_select(1, take), sy.index_select(1, take)))
    update.check_steps(steps)
    if not best.isfinite().all() or not update.loss.isfinite():
        raise FloatingPointError("Nonfinite Dense source fit")
    order = best.argsort(-1)
    models = saved[torch.arange(len(sx), device=device)[:, None], order]
    return models.cpu().numpy(), best.gather(1, order).cpu().numpy()


def rotate(groups, guide, residual, rule):
    aligned, direction, theta, restore = basis_rotation(groups, guide)
    if rule == "analytic":
        radius = np.sqrt(groups.shape[1]) * residual
        captured = np.sqrt(max(1 - residual**2, 1e-12))
        fraction = min(1.0, radius / captured) * np.sin(theta)**2
    else:
        fraction = min(1.0, float(rule) * residual)
    angle = theta * fraction
    return (aligned * np.cos(angle) + direction * np.sin(angle)) @ restore


def bases_from_source(models, data, layout, rank, seed):
    sx, sy, qx, qy = (value.cpu().numpy() for value in data)
    train, noise_train = means_and_noise(sx, sy, layout.outputs)
    valid, noise_valid = means_and_noise(qx, qy, layout.outputs)
    signal = np.einsum("tcsi,tcsj->sij", train, valid, optimize=True)
    signal /= len(sx) * layout.outputs
    signal = (signal + signal.mT) / 2
    noise = (noise_train + noise_valid) / 2
    profiles = source_profiles(models, layout)
    d, sites = layout.fan_in, layout.sites
    blocks = 4
    profiles = profiles.reshape(
        len(models), d, sites, blocks, layout.channels // blocks,
    ).transpose(2, 3, 1, 0, 4).reshape(sites, blocks, d, -1)

    shape = (sites, blocks, d, rank)
    names = ("signed", "svd", "stat", "rot_scaled", "rot_analytic")
    result = {
        name: np.empty(shape, dtype=np.float32)
        for name in (*names, "shuffled_0", "shuffled_1", "shuffled_2")
    }
    rng = np.random.default_rng(seed)
    residuals = np.empty((sites, blocks))
    for site in range(sites):
        guide = discriminant_basis(
            signal[site], noise[site], rank, 0.03, np.empty((d, 0)),
        )
        for block, z in enumerate(profiles[site]):
            gram = z @ z.T
            groups = signed_groups(gram, rank)
            residue = z - groups @ (groups.T @ z)
            residual = np.linalg.norm(residue) / np.linalg.norm(z)
            residuals[site, block] = residual
            choices = {
                "signed": groups,
                "svd": eigh(gram, subset_by_index=(d - rank, d - 1))[1],
                "stat": guide,
                "rot_scaled": rotate(groups, guide, residual, 1.0),
                "rot_analytic": rotate(groups, guide, residual, "analytic"),
            }
            choices.update({
                f"shuffled_{i}": groups[rng.permutation(d)] for i in range(3)
            })
            for name, value in choices.items():
                result[name][site, block] = value
    for name, basis in result.items():
        error = np.max(np.abs(basis.mT @ basis - np.eye(rank)))
        if not np.isfinite(error) or error > 1e-5:
            raise ValueError(f"{name} lost orthonormality: {error}")
    return result, residuals


def initial(layout, basis, state, learn_metric, *, fixed_start=False,
            diagonal_metric=False):
    d, h, sites = layout.fan_in, layout.channels, layout.sites
    weight_end = layout.connections
    bias_end = weight_end + layout.hidden
    out = layout.outputs
    p = {
        "weight": state[:weight_end].reshape(sites, d, h),
        "bias": state[weight_end:bias_end].reshape(sites, h),
        "head": state[bias_end:-out].reshape(layout.hidden, out),
        "head_bias": state[-out:],
    }
    p = {
        name: v.detach().clone().requires_grad_(not fixed_start)
        for name, v in p.items()
    }
    if basis is not None:
        for name, width in (("input_map", d), ("output_map", h)):
            if diagonal_metric:
                factor = state.new_ones((sites, width))
            else:
                factor = torch.eye(width, device=state.device).repeat(sites, 1, 1)
            p[name] = factor.requires_grad_(learn_metric)
        p["basis"] = basis.to(state)
    rates = state.new_full((4,), float(np.log(0.4))).requires_grad_()
    return p, rates


def adapt(local, log_rates, sy, steps, scale, predict_support):
    def support_loss(state):
        logits = predict_support(state)
        return F.cross_entropy(
            logits.flatten(0, 1), sy.flatten(), reduction="sum",
        ) / sy.shape[1]

    rates = log_rates.exp() * scale
    for _ in range(steps):
        g = torch.func.grad(support_loss)(local)
        local = tuple(
            v - lr * grad for lr, v, grad in zip(rates, local, g, strict=True)
        )
    return local


def dense_meta_logits(p, log_rates, sx, sy, qx, steps, scale):
    local = tuple(
        p[name][None].expand(len(sx), *p[name].shape)
        for name in START_PARAMETERS
    )

    def forward(state, x):
        weight, bias, head, head_bias = state
        hidden = torch.einsum("ensi,esih->ensh", x, weight)
        hidden = (hidden + bias[:, None]).relu().flatten(2)
        return hidden @ head / p["head"].size(0)**0.5 + head_bias[:, None]

    local = adapt(local, log_rates, sy, steps, scale, lambda v: forward(v, sx))
    return forward(local, qx)


def correction_features(x, weight, basis):
    base = torch.einsum("ensi,sih->ensh", x, weight)
    delta = torch.einsum("ensi,sbir->ensbr", x, basis)
    return base, delta


def transformed_first_layer(p, *, fixed_start=False):
    left, right = p.get("input_map"), p["output_map"]
    weight, basis = p["weight"], p["basis"]
    if left is None:
        return weight @ right, basis
    if left.ndim == 2:
        if not fixed_start:
            weight = left[..., None] * weight * right[:, None, :]
        basis = left[:, None, :, None] * basis
    else:
        if not fixed_start:
            weight = left @ weight @ right
        basis = left[:, None] @ basis
    return weight, basis


def correction_logits(state, base, delta, output_map):
    codes, bias, head, head_bias = state
    update = torch.einsum("ensbr,esbrh->ensbh", delta, codes).flatten(-2)
    if output_map.ndim == 2:
        update = update * output_map
    else:
        update = torch.einsum("ensh,shk->ensk", update, output_map)
    hidden = (base + update + bias[:, None]).relu().flatten(2)
    return hidden @ head / head.size(-2)**0.5 + head_bias[:, None]


def meta_logits(p, log_rates, sx, sy, qx, steps, scale, *, fixed_start=False):
    if "basis" not in p:
        return dense_meta_logits(p, log_rates, sx, sy, qx, steps, scale)
    output_map = p["output_map"]
    weight, basis = transformed_first_layer(p, fixed_start=fixed_start)
    support = correction_features(sx, weight, basis)
    query = correction_features(qx, weight, basis)
    sites, blocks, _, rank = basis.shape
    code_shape = (len(sx), sites, blocks, rank, weight.size(-1) // blocks)
    local = (
        weight.new_zeros(code_shape),
        *(p[name][None].expand(len(sx), *p[name].shape)
          for name in START_PARAMETERS[1:]),
    )

    local = adapt(
        local, log_rates, sy, steps, scale,
        lambda v: correction_logits(v, *support, output_map),
    )
    return correction_logits(local, *query, output_map)


def objective(p, rates, sx, sy, qx, qy, *, fixed_start=False):
    logits = meta_logits(p, rates, sx, sy, qx, 1, 1.0, fixed_start=fixed_start)
    return F.cross_entropy(logits.flatten(0, 1), qy.flatten())


def evaluate_batch(p, rates, scale, sx, sy, qx, qy, *, fixed_start=False):
    logits = meta_logits(p, rates, sx, sy, qx, 3, scale, fixed_start=fixed_start)
    accuracy = logits.argmax(-1).eq(qy).float().mean(-1)
    ce = F.cross_entropy(logits.transpose(1, 2), qy, reduction="none")
    return torch.stack((accuracy, ce.mean(-1)), dim=-1)
