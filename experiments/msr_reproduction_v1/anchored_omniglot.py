"""Compare fixed bases for Conv4 updates at a common MAML initialization."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t
import torch
from torch.nn import functional as F

from experiments.asrr_universal_v1.structure import signed_groups, unit_frobenius

from .images import forward
from .matched_omniglot import (
    CUDA_EVAL_BATCH,
    TEST_EPISODES,
    VALID_EPISODES,
    save_state,
    write_json,
)
from .matched_omniglot_data import HELD, ROOT, SEEDS, WAYS, inputs, loader


KERNELS = tuple(f"conv{layer}.weight" for layer in range(4))
BLOCKS = 16
RANKS = {"half": (5, 288, 288, 288), "quarter": (3, 144, 144, 144)}
STEPS = 3
SOURCE_EPISODES = 320
SOURCE_SEED = 4417971
PERMUTATION_SEEDS = (29073, 35011, 63017, 89361)


def episode_runner(anchor, rates, basis, *, source=False):
    local_start = dict(anchor)
    for name, matrix in basis.items():
        blocks, _, rank = matrix.shape
        local_start[name] = anchor[name].new_zeros(
            (blocks, len(anchor[name]) // blocks, rank)
        )

    def logits(local, images):
        parameters = dict(local)
        for name, matrix in basis.items():
            correction = (local[name] @ matrix.mT).reshape_as(anchor[name])
            parameters[name] = anchor[name] + correction
        return forward(
            parameters, images, len(KERNELS), "omniglot", "maml", same_padding=True
        )

    def support_loss(local, sx, sy):
        return F.cross_entropy(logits(local, sx), sy)

    gradient = torch.func.grad(support_loss)

    def episode(sx, sy, qx, qy):
        local = local_start
        start = logits(local, qx)
        metrics = []
        if source:
            best_ce = start.new_tensor(float("inf"))
            best_step = start.new_zeros(())
            best_updates = {name: torch.zeros_like(anchor[name]) for name in KERNELS}
        for step in range(1, STEPS + 1):
            grads = gradient(local, sx, sy)
            local = {
                name: value - rates[name] * grads[name]
                for name, value in local.items()
            }
            scores = logits(local, qx)
            ce = F.cross_entropy(scores, qy)
            if source:
                improve = ce < best_ce
                best_ce = torch.minimum(best_ce, ce)
                best_step = torch.where(improve, step, best_step)
                best_updates = {
                    name: torch.where(improve, local[name] - anchor[name], update)
                    for name, update in best_updates.items()
                }
            else:
                hits = (scores.argmax(-1) == qy).sum()
                metrics.append(torch.stack((hits, ce)))
        if source:
            return best_updates, best_step
        return start, torch.stack(metrics)

    return torch.vmap(episode)


def source_updates(anchor, rates, device, workers):
    runner = episode_runner(anchor, rates, {}, source=True)
    parts = {name: [] for name in KERNELS}
    steps = []
    batch = CUDA_EVAL_BATCH
    for clean, transformed, _ in loader(
        "train", batch, 0, SOURCE_EPISODES // batch, workers,
        seed=SOURCE_SEED, pin_memory=device.type == "cuda",
    ):
        updates, selected = runner(*inputs(clean, transformed, device))
        for name in parts:
            parts[name].append(updates[name].cpu())
        steps.append(selected.cpu())
    return {name: torch.cat(values) for name, values in parts.items()}, torch.cat(steps)


def basis_bank(updates, *, blocks=BLOCKS):
    banks = {
        budget: {"asrr": [{}], "svd": [{}], "shuffled": [{} for _ in PERMUTATION_SEEDS]}
        for budget in RANKS
    }
    rngs = [np.random.default_rng(seed) for seed in PERMUTATION_SEEDS]
    for layer, name in enumerate(KERNELS):
        if name not in updates:
            continue
        weights = updates[name].flatten(2).numpy().astype(np.float64)
        width = weights.shape[-1]
        weights /= np.linalg.norm(weights, axis=-1, keepdims=True).clip(1e-12)
        by_method = {
            budget: {"asrr": [[]], "svd": [[]], "shuffled": [[] for _ in rngs]}
            for budget in RANKS
        }
        for block in np.split(weights, blocks, axis=1):
            profiles = block.reshape(-1, width).T
            gram = profiles @ profiles.T
            _, vectors = np.linalg.eigh(gram)
            orders = [rng.permutation(width) for rng in rngs]
            for budget, ranks in RANKS.items():
                rank = ranks[layer]
                groups = signed_groups(unit_frobenius(gram), rank)
                factors = by_method[budget]
                factors["asrr"][0].append(groups)
                factors["svd"][0].append(vectors[:, -rank:])
                for order, permuted in zip(orders, factors["shuffled"], strict=True):
                    permuted.append(groups[order])
        for budget, factors in by_method.items():
            for method, variants in factors.items():
                for store, matrices in zip(banks[budget][method], variants, strict=True):
                    matrix = np.stack(matrices).astype(np.float32)
                    rank = matrix.shape[-1]
                    error = np.max(np.abs(matrix.transpose(0, 2, 1) @ matrix - np.eye(rank)))
                    if not np.isfinite(error) or error > 1e-5:
                        raise ValueError(f"{budget}/{method}/{name} exceeds basis tolerance")
                    store[name] = torch.from_numpy(matrix)
    return banks


def evaluate(anchor, rates, basis, panel, device, start_reference=None):
    basis = {name: value.to(device) for name, value in basis.items()}
    runner = episode_runner(anchor, rates, basis)
    starts, metrics = [], []
    for batch in panel:
        start, scores = runner(*batch)
        starts.append(start.cpu())
        metrics.append(scores.cpu().numpy())
    start = torch.cat(starts)
    if start_reference is not None and not torch.equal(start, start_reference):
        raise ValueError("Methods have different logits before adaptation")
    result = np.concatenate(metrics).astype(np.float64)
    result[..., 0] /= WAYS * HELD
    return start, result


def interval(delta):
    mean = float(delta.mean())
    radius = float(t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / len(delta)**0.5)
    return {"mean": mean, "low": mean - radius, "high": mean + radius}


def summary(scores, parameters):
    return {
        "adaptable_parameters": parameters,
        "by_step": scores.mean(axis=0).tolist(),
        "by_episode_and_step": scores.tolist(),
    }


@torch.no_grad()
def run(args):
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    anchor = {name: value.to(device) for name, value in checkpoint["parameters"].items()}
    rates = {name: value.to(device) for name, value in checkpoint["rates"].items()}
    protocol = {
        "checkpoint_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_step": checkpoint["step"],
        "source_episodes": SOURCE_EPISODES,
        "source_seed": SOURCE_SEED,
        "source_selection": "Lowest transformed train-query CE over Dense steps 1–3.",
        "split": "val",
        "valid_seed": SEEDS["val"],
        "valid_episodes": VALID_EPISODES,
        "optimizer": "Checkpoint SGD rates, also used in basis coordinates.",
        "steps": STEPS,
        "rank_per_layer": {name: list(ranks) for name, ranks in RANKS.items()},
        "blocks_per_layer": BLOCKS,
        "rotation": 0.0,
        "permutation_seeds": list(PERMUTATION_SEEDS),
        "metric_order": ["accuracy", "ce"],
    }
    basis_directory = args.out
    count = VALID_EPISODES
    if args.split == "test":
        basis_directory = args.valid_run
        valid_protocol = json.loads((basis_directory / "protocol.json").read_text())
        if valid_protocol != protocol:
            raise ValueError("The test run must use the completed valid protocol.")
        valid_path = basis_directory / "valid_results.json"
        count = TEST_EPISODES
        protocol.update({
            "split": "test",
            "test_seed": SEEDS["test"],
            "test_episodes": count,
            "valid_results_sha256": sha256(valid_path.read_bytes()).hexdigest(),
        })
    source_path = basis_directory / "source_updates.pt"
    basis_path = basis_directory / "asrr_bases.pt"
    if args.split == "test":
        protocol.update({
            "source_updates_sha256": sha256(source_path.read_bytes()).hexdigest(),
            "asrr_bases_sha256": sha256(basis_path.read_bytes()).hexdigest(),
        })
    lock = args.out / "protocol.json"
    if lock.is_file() and json.loads(lock.read_text()) != protocol:
        raise ValueError(f"Different experiment protocol already saved in {lock}")
    write_json(lock, protocol)
    if source_path.is_file():
        source = torch.load(source_path, map_location="cpu", weights_only=True)
        updates, selected = source["updates"], source["selected_steps"]
    else:
        updates, selected = source_updates(anchor, rates, device, args.workers)
        save_state(source_path, updates=updates, selected_steps=selected)
    print(f"Source bank ready in {time.monotonic() - started:.1f} s", flush=True)
    banks = basis_bank(updates)
    if args.split == "test":
        saved_bases = torch.load(basis_path, map_location="cpu", weights_only=True)
        for budget, methods in banks.items():
            saved = saved_bases[budget]
            for name in KERNELS:
                if not torch.equal(saved[name], methods["asrr"][0][name]):
                    raise ValueError(f"{budget}/{name} differs from its valid basis")
            methods["asrr"] = [saved]
    else:
        save_state(basis_path, **{
            budget: methods["asrr"][0] for budget, methods in banks.items()
        })
    print(f"Bases ready in {time.monotonic() - started:.1f} s", flush=True)
    batch = CUDA_EVAL_BATCH
    panel = [inputs(clean, held, device) for clean, held, _ in loader(
        args.split, batch, 0, count // batch, args.workers
    )]
    start, dense = evaluate(anchor, rates, {}, panel, device)
    total = sum(value.numel() for value in anchor.values())
    free = total - sum(anchor[name].numel() for name in KERNELS)
    results = {}
    for budget, methods in banks.items():
        measurements = {"dense": dense}
        for method, variants in methods.items():
            replicates = [
                evaluate(anchor, rates, basis, panel, device, start)[1]
                for basis in variants
            ]
            measurements[method] = np.mean(replicates, axis=0)
        parameters = free + sum(
            len(anchor[name]) * rank
            for name, rank in zip(KERNELS, RANKS[budget], strict=True)
        )
        comparisons = {}
        for baseline in ("dense", "svd", "shuffled"):
            delta = measurements["asrr"][:, -1] - measurements[baseline][:, -1]
            comparisons[f"asrr_minus_{baseline}"] = {
                "accuracy": interval(delta[:, 0]), "ce": interval(delta[:, 1])
            }
        results[budget] = {
            "methods": {
                method: summary(scores, total if method == "dense" else parameters)
                for method, scores in measurements.items()
            },
            "paired_final_step": comparisons,
        }
        print(budget, {name: scores[:, -1].mean(axis=0).tolist()
                       for name, scores in measurements.items()}, flush=True)
    result_name = "test_results.json" if args.split == "test" else "valid_results.json"
    write_json(args.out / result_name, {
        **protocol,
        "identical_pre_adaptation_logits": True,
        "source_selected_steps": torch.bincount(selected.to(torch.int64)).tolist(),
        "budgets": results,
        "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "maml" / "best.pt")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--valid-run", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.split == "test" and arguments.valid_run is None:
        parser.error("--split test requires --valid-run")
    run(arguments)
