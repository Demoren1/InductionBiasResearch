"""Extract a Conv4 update metric from query gradients after adaptation."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.msr_reproduction_v1 import asrr_budget_sweep as budget
from experiments.msr_reproduction_v1 import delta_basis_omniglot as delta
from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.msr_reproduction_v1.images import (
    adapt_episode,
    decode_basis,
    features,
    forward,
)


OUT = run.REPORT / "query_metric_2026-12-05"
ASRR = run.ROOT / "asrr/55776/best.pt"
MSR = run.ROOT / "msr/best.pt"
BASIS = budget.basis_path(55776)
SOURCE_SEED, GATE_SEED, VALID_SEED = 494719, 494737, 494743
SOURCE_EPISODES, GATE_EPISODES, VALID_EPISODES = 640, 400, 1000
BASE_SCALE = 0.5
METRIC_STEPS = (0.05, 0.15, 0.4, 0.85)
SCALAR_SCALES = (0.25, 0.375, 0.625, 0.75, 1.0)
RIDGES = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
TEMPERATURES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def load_reference(method, device):
    path = ASRR if method == "asrr" else MSR
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    bases = None
    if method == "asrr":
        bases, digest = run.load_asrr_basis(BASIS)
        if digest != checkpoint["binding"]["input_basis"]:
            raise ValueError("The archived parameters need their own basis.")
    parameters, rates = run.model(method, device, bases=bases)
    run.restore(parameters, rates, checkpoint)
    return parameters, rates, checkpoint


def scaled_rates(rates, scale):
    return {name: scale * value for name, value in rates.items()}


def correction_start(parameters, lift, output=None):
    result = dict(parameters)
    for layer, basis in lift.items():
        codes = parameters[layer + ".codes"]
        result[layer + ".weight_offset"] = decode_basis(parameters, layer)
        result[layer + ".codes"] = codes.new_zeros(
            (len(codes), basis.shape[-1])
        )
        result[layer + ".basis"] = basis
        if output is not None:
            result[layer + ".output_basis"] = output[layer]
    return result


def dense_parameters(parameters):
    result = {
        k: v for k, v in parameters.items()
        if not k.endswith((".codes", ".basis", ".weight_offset"))
    }
    for layer in run.LAYERS:
        weight = decode_basis(parameters, layer)
        if layer in delta.CONVOLUTIONS:
            weight = weight.reshape(len(weight), -1, 3, 3)
        result[layer + ".weight"] = weight
    return result


def ce_dense(parameters, images, labels):
    logits = forward(parameters, images, 4, "omniglot", "maml",
                     same_padding=True)
    return F.cross_entropy(logits, labels)


def grouped(gradients, blocks):
    episodes, filters = gradients.shape[:2]
    grouped = gradients.reshape(episodes, blocks, filters // blocks, -1)
    return grouped.transpose(0, 1).flatten(1, 2)


def cross_gradients(parameters, rates, sx, sy, qx, qy):
    grad = torch.func.grad(ce_dense)
    initial = dense_parameters(parameters)

    def episode(sx, sy, qx, qy):
        support = grad(initial, sx, sy)
        before = grad(initial, qx, qy)
        adapted = adapt_episode(
            parameters, rates, sx, sy, 4, "omniglot", "asrr", 1,
            same_padding=True,
        )
        after = grad(dense_parameters(adapted), qx, qy)
        return support, before, after

    support, before, after = torch.vmap(episode)(sx, sy, qx, qy)
    products = {"pre": {}, "post": {}}
    for layer in run.LAYERS:
        weight = layer + ".weight"
        blocks = parameters[layer + ".basis"].shape[0]
        s = grouped(support[weight], blocks)
        s = rates[layer + ".codes"] * s
        for name, q in (("pre", before), ("post", after)):
            product = s.mT @ grouped(q[weight], blocks)
            products[name][layer] = (product + product.mT) / 2
    return products


@torch.no_grad()
def kernels(parameters, rates, source):
    score = torch.compile(cross_gradients, fullgraph=True, dynamic=False)
    total = {"pre": {}, "post": {}}
    episodes = 0
    for batch in source:
        stats = score(parameters, rates, *batch)
        episodes += len(batch[0])
        for stage, layers in stats.items():
            for layer, tensor in layers.items():
                if layer in total[stage]:
                    total[stage][layer].add_(tensor)
                else:
                    total[stage][layer] = tensor.clone()
    return {
        key: {layer: v / episodes for layer, v in layers.items()}
        for key, layers in total.items()
    }


def metric_candidate(base, kernel, step, mode):
    modified = {}
    for layer, basis in base.items():
        score = basis.mT @ kernel[layer] @ basis
        score = (score + score.mT) / 2
        if mode == "diagonal":
            direction = score.diagonal(dim1=-2, dim2=-1).contiguous()
        else:
            direction, vectors = torch.linalg.eigh(score)
        rms = direction.square().mean().sqrt().clamp_min(1e-15)
        gains = (1 + step * direction / rms).clamp(0.25, 4).sqrt()
        if mode == "diagonal":
            modified[layer] = basis * gains[:, None]
        else:
            modified[layer] = (basis @ (vectors * gains[:, None])) @ vectors.mT
    return modified


def logits_scores(logits, labels):
    labels = labels.expand(logits.shape[:-1])
    ce = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels).mean(-1)
    accuracy = logits.argmax(-1).eq(labels).float().mean(-1)
    return torch.stack((accuracy, ce), dim=-1)


def episode_scores(parameters, rates, sx, sy, qx, qy, method):
    scores = []
    for step in (1, 3):
        logits = run.logits(parameters, rates, sx, sy, qx, method, step)
        scores.append(logits_scores(logits, qy))
    return torch.stack(scores, dim=1)


@torch.no_grad()
def evaluate(evaluator, p, rates, episodes, method="asrr"):
    return np.concatenate([
        evaluator(p, rates, *batch, method).cpu().numpy() for batch in episodes
    ]).astype(np.float64)


def summarize(scores):
    return {"1": delta.statistics(scores[:, 0]),
            "3": delta.statistics(scores[:, 1])}


def ridge_grid(parameters, rates, sx, sy, qx, qy, steps):
    def projections(sx, sy, qx):
        adapted = adapt_episode(
            parameters, rates, sx, sy, 4, "omniglot", "asrr", steps,
            same_padding=True,
        )
        basis = adapted["head.basis"][0]
        clean, transformed = [
            features(adapted, x, 4, "omniglot", "asrr", same_padding=True)
            @ basis
            for x in (sx, qx)
        ]
        return clean, transformed, adapted["head.codes"].mT

    support, query, start = torch.vmap(projections)(sx, sy, qx)
    spatial_mean = support.mean(1, keepdim=True)
    support, query = support - spatial_mean, query - spatial_mean
    gram = support @ support.mT
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-8)
    labels = F.one_hot(sy, run.WAYS).to(support) - 1 / run.WAYS
    target = torch.stack((labels, labels - support @ start))[:, None]
    penalty = gram.new_tensor(RIDGES)[:, None] * scale
    identity = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    system = gram + penalty[..., None, None] * identity
    residual = torch.linalg.solve_ex(system[None], target).result
    logits = (query @ support.mT)[None, None] @ residual
    residual_prior = torch.stack((torch.zeros_like(start), start))
    logits = logits + (query @ residual_prior)[:, None]
    temperatures = logits.new_tensor(TEMPERATURES)
    logits = logits[:, :, None] * temperatures[None, None, :, None, None, None]
    return logits_scores(logits, qy).permute(3, 0, 1, 2, 4)


@torch.no_grad()
def evaluate_ridge(p, rates, panel):
    evaluate_grid = torch.compile(ridge_grid, fullgraph=True, dynamic=False)
    raw, picked = {}, {}
    for steps in (0, 3):
        grid = np.concatenate([
            evaluate_grid(p, rates, *batch, steps).cpu().numpy()
            for batch in panel
        ]).astype(np.float64)
        mean = grid.mean(0)
        accuracy, ce = mean[..., 0], mean[..., 1]
        candidate = np.lexsort((ce.ravel(), -accuracy.ravel()))[0]
        prior, ridge, temperature = np.unravel_index(candidate, accuracy.shape)
        scores = grid[:, prior, ridge, temperature]
        raw[f"ridge_{steps}"] = scores
        picked[str(steps)] = {
            "keep_prior": bool(prior), "ridge": RIDGES[ridge],
            "logit_scale": TEMPERATURES[temperature],
            "valid": delta.statistics(scores), "grid": mean.tolist(),
        }
    return raw, picked


def data(split, count, seed, device, workers):
    return delta.panel(split, count, run.CUDA_EVAL_BATCH, seed, device,
                       workers=min(workers, 8))


def directional_check(parameters, rates, basis, kernel, evaluator, source):
    h = 0.005
    plus = metric_candidate(basis, kernel, h, "diagonal")
    minus = metric_candidate(basis, kernel, -h, "diagonal")
    prediction = 0.0
    for layer, higher in plus.items():
        lower = minus[layer]
        diff = higher @ higher.mT - lower @ lower.mT
        prediction -= float((diff * kernel[layer]).sum()) / (2 * h)
    left = correction_start(parameters, minus)
    right = correction_start(parameters, plus)
    left = evaluate(evaluator, left, rates, source)
    right = evaluate(evaluator, right, rates, source)
    numerical = float((right[:, 0, 1] - left[:, 0, 1]).mean() / (2 * h))
    if not np.isclose(prediction, numerical, rtol=0.08, atol=0.001):
        raise ValueError(f"CE derivative: {prediction} vs {numerical}")
    return {"analytic": prediction, "finite_difference": numerical}


@torch.no_grad()
def screen(out, workers):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "screen.json").exists():
        return
    started = time.monotonic()
    device = torch.device("cuda")
    p, rate, _ = load_reference("asrr", device)
    rates = scaled_rates(rate, BASE_SCALE)
    basis = {layer: p[layer + ".basis"] for layer in run.LAYERS}
    start = correction_start(p, basis)
    evaluator = torch.compile(episode_scores, fullgraph=True, dynamic=False)
    valid = data("val", VALID_EPISODES, VALID_SEED, device, workers)
    scores = {"archived_asrr": evaluate(evaluator, p, rates, valid)}
    reference = evaluate(evaluator, start, rates, valid)
    sx, sy, qx, _ = valid[0]
    initial = run.logits(p, rates, sx, sy, qx, "asrr", 0)
    reconstructed = run.logits(start, rates, sx, sy, qx, "asrr", 0)
    torch.testing.assert_close(initial, reconstructed, rtol=0, atol=1e-6)
    roundoff = np.abs(reference - scores["archived_asrr"])
    initial_gap = float((initial - reconstructed).abs().max())
    equivalence = {
        "pre_adaptation_logits_max_abs": initial_gap,
        "mean_episode_abs_difference": roundoff.mean(0).tolist(),
        "max_episode_abs_difference": roundoff.max(0).tolist(),
    }
    print("same start", equivalence, flush=True)
    if np.max(roundoff.mean(0)) > 2e-4:
        raise ValueError("Separating the correction altered the fit.")
    m, mlr, _ = load_reference("msr", device)
    scores["msr"] = evaluate(evaluator, m, mlr, valid, "msr")
    for scale in SCALAR_SCALES:
        scores[f"scalar_{scale}"] = evaluate(
            evaluator, p, scaled_rates(rate, scale), valid,
        )
    for scale in (0.0, 0.25):
        limited = {**rates, "head.bias": scale * rates["head.bias"]}
        scores[f"head_bias_{scale}"] = evaluate(evaluator, p, limited, valid)
    report = {k: summarize(v)["3"] for k, v in scores.items()}
    print("reference validation", report, flush=True)
    source = data("train", SOURCE_EPISODES, SOURCE_SEED, device, workers)
    gate = data("train", GATE_EPISODES, GATE_SEED, device, workers)
    matrices = kernels(start, rates, source)
    checked = directional_check(p, rates, basis, matrices["post"], evaluator,
                                source)
    print("One-step CE derivative", checked, flush=True)
    baseline = evaluate(evaluator, start, rates, gate)
    line_search, selected = {}, {}
    for when, kernel in matrices.items():
        for mode in ("diagonal", "dense"):
            name = f"{when}_{mode}"
            line_search[name] = {}
            best_step, best_ce, best_lift = 0.0, np.inf, None
            for step in METRIC_STEPS:
                lift = metric_candidate(basis, kernel, step, mode)
                candidate = correction_start(p, lift)
                values = evaluate(evaluator, candidate, rates, gate)
                line_search[name][str(step)] = summarize(values - baseline)
                ce = values[:, 1, 1].mean()
                if ce < best_ce:
                    best_step, best_ce, best_lift = step, ce, lift
            selected[name] = best_step
            scores[name] = evaluate(
                evaluator, correction_start(p, best_lift), rates, valid,
            )
            if when == "post":
                run.save_state(out / f"{name}.pt", **{
                    layer: value.cpu() for layer, value in best_lift.items()
                })
            print(name, best_step, summarize(scores[name])["3"], flush=True)
    ridge_scores, ridge_report = evaluate_ridge(p, rates, valid)
    for name, values in ridge_scores.items():
        print(name, delta.statistics(values), flush=True)
    np.savez_compressed(out / "valid_scores.npz", **scores, **ridge_scores)
    run.write_json(out / "screen.json", {
        "asrr_checkpoint": str(ASRR), "asrr_basis": str(BASIS),
        "msr_checkpoint": str(MSR), "reference_sgd_scale": BASE_SCALE,
        "source_seed": SOURCE_SEED, "source_episodes": SOURCE_EPISODES,
        "gate_seed": GATE_SEED, "gate_episodes": GATE_EPISODES,
        "valid_seed": VALID_SEED, "valid_episodes": VALID_EPISODES,
        "same_start_control": equivalence,
        "directional_derivative": checked,
        "line_search": line_search, "selected_steps": selected,
        "valid": {k: summarize(v) for k, v in scores.items()},
        "ridge": ridge_report, "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    screen(args.out, args.workers)
