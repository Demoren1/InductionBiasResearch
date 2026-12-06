"""Compiled full-batch target fitting in a frozen transformed basis."""

import numpy as np
import torch
from torch.nn import functional as F

from . import metric_benchmark_model as model


RATES = (0.001, 0.003, 0.01, 0.03)
MAX_EPOCHS = 6000


def features(p, sx, qx, *, fixed_start=False):
    weight, basis = model.transformed_first_layer(p, fixed_start=fixed_start)
    return (
        model.correction_features(sx, weight, basis),
        model.correction_features(qx, weight, basis),
    )


def initial_state(p, episodes):
    sites, blocks, _, rank = p["basis"].shape
    codes = p["weight"].new_zeros(
        (episodes, sites, blocks, rank, p["weight"].size(-1) // blocks)
    )
    return (
        codes,
        *(p[k].detach()[None].expand(episodes, *p[k].shape).contiguous()
          for k in model.START_PARAMETERS[1:]),
    )


def adam_step(state, first, second, step, rate, base, delta, right, y):
    def objective(values):
        logits = model.correction_logits(values, base, delta, right)
        ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        return ce.mean(1).sum()

    gradients = torch.func.grad(objective)(state)
    first = tuple(.9 * m + .1 * g for m, g in zip(first, gradients, strict=True))
    second = tuple(.999 * v + .001 * g.square()
                   for v, g in zip(second, gradients, strict=True))
    step = step + 1
    correction = (1 - .999**step).sqrt()
    rate = rate / (1 - .9**step)
    state = tuple(
        x - rate.reshape(-1, *([1] * (x.ndim - 1))) * m
        / (v.sqrt() / correction + 1e-8)
        for x, m, v in zip(state, first, second, strict=True)
    )
    return state, first, second, step


def score(state, base, delta, right, y, views):
    logits = model.correction_logits(state, base, delta, right)
    accuracy = logits.argmax(-1).eq(y).float().reshape(len(y), views, -1)
    ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    return torch.stack((accuracy.mean(-1), ce.reshape(len(y), views, -1).mean(-1)),
                       dim=-1)


class TargetFit:
    def __init__(self, state, features, labels, output_map, rate, step_function):
        self.state = tuple(x.clone() for x in state)
        first = tuple(torch.zeros_like(x) for x in state)
        second = tuple(torch.zeros_like(x) for x in state)
        step = state[0].new_zeros(())
        self.rate = state[0].new_full((len(labels),), rate)
        # Replay reads these original addresses for the life of the graph.
        self.args = (self.state, first, second, step, self.rate,
                     *features, output_map, labels)
        stream = torch.cuda.Stream()
        active = torch.cuda.current_stream()
        stream.wait_stream(active)
        with torch.cuda.stream(stream):
            step_function(*self.args)
        active.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            updated = step_function(*self.args)
            for target, values in zip(self.args[:3], updated[:3], strict=True):
                for x, y in zip(target, values, strict=True):
                    x.copy_(y)
            step.copy_(updated[3])

    def update(self):
        self.graph.replay()


def score_epoch(epoch):
    return epoch <= 150 or (epoch <= 600 and epoch % 5 == 0) or epoch % 25 == 0


@torch.no_grad()
def fit(state, sx, sy, qx, qy, output_map, views, rate, functions,
        *, selected_epoch=None, screen=False):
    step_function, evaluate = functions
    optimizer = TargetFit(state, sx, sy, output_map, rate, step_function)
    ceiling = 150 if screen else MAX_EPOCHS
    active = np.ones(len(sy), dtype=bool)
    reduced = np.zeros(len(sy), dtype=bool)
    losses = np.full(len(sy), np.inf)
    last_check = np.zeros(len(sy), dtype=np.int64)
    best_key, best, chosen = None, None, None
    for epoch in range(ceiling + 1):
        if epoch % 25 == 0:
            ce = evaluate(optimizer.state, *sx, output_map, sy, 1)[:, 0, 1]
            ce = ce.cpu().numpy()
            if not np.isfinite(ce).all():
                raise FloatingPointError(f"Nonfinite target loss at {epoch}")
            active &= ce > .01
            ready = active & ((epoch - last_check) >= 100)
            plateau = ready & (losses - ce < .002)
            active &= ~(plateau & reduced)
            reduced |= plateau
            reset = ready | (epoch == 0)
            losses[reset], last_check[reset] = ce[reset], epoch
            multiplier = np.where(reduced, .3, 1.) * active
            optimizer.rate.copy_(optimizer.rate.new_tensor(multiplier * rate))
        if selected_epoch is None and (score_epoch(epoch) or not active.any()):
            values = evaluate(optimizer.state, *qx, output_map, qy, views)
            acc, ce = values.mean((0, 1)).cpu().tolist()
            key = (acc, -ce, -epoch, -rate)
            if best_key is None or key > best_key:
                best_key = key
                best = {"accuracy": acc, "ce": ce, "epoch": epoch, "rate": rate}
        elif selected_epoch is not None and chosen is None and (
            epoch == selected_epoch or not active.any()
        ):
            chosen = evaluate(optimizer.state, *qx, output_map, qy, views)
            chosen = chosen.cpu().numpy()
        if epoch == ceiling or not active.any():
            break
        optimizer.update()
    if selected_epoch is None:
        return best
    return chosen, {"last_epoch": epoch, "remaining_at_cap": int(active.sum())}
