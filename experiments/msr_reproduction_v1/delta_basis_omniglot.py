"""Compare fixed and refreshed Conv4 correction bases on Aug-Omniglot."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from . import matched_omniglot as run
from .anchored_omniglot import interval
from .build_asrr_conv4 import assemble, input_moments
from .images import decode_basis, forward
from .matched_omniglot_data import DEFAULT_TASK, SEEDS, WAYS, inputs, loader


CONVOLUTIONS = run.LAYERS[:-1]
METHODS = ("original", "fixed_delta", "refresh_delta")
INNER_STEPS = 3
SOURCE_SEED, GATE_SEED, VALID_SEED = 821716, 283966, 3610062
SOURCE_EPISODES, GATE_EPISODES, VALID_EPISODES = 128, 240, 1000
FORK = run.ROOT / "asrr/per_filter_55776_compile_exact_2026-12-04/latest.pt"
BASIS = run.ROOT / "per_filter_budget_sweep_2026-12-04/55776.pt"
REPORT = run.REPORT / "delta_basis_pilot_2026-12-04"


def local_parameters(parameters):
    """Keep the learned start separate from the corrections."""
    local = {
        name: value for name, value in parameters.items()
        if not name.endswith(".delta_basis")
    }
    for layer in CONVOLUTIONS:
        local[layer + ".weight_offset"] = decode_basis(parameters, layer)
        codes = parameters[layer + ".codes"]
        basis = parameters[layer + ".delta_basis"]
        rank = basis.shape[-1] if basis.ndim == 3 else (
            basis.shape[1] * basis.shape[-1]
        )
        local[layer + ".codes"] = codes.new_zeros((len(codes), rank))
        local[layer + ".basis"] = basis
    return local


def query_objective(parameters, rates, sx, sy, qx, qy, method, *, task):
    return run.query_objective(
        local_parameters(parameters), rates, sx, sy, qx, qy, method, task=task
    )


def dense_parameters(parameters):
    dense = {
        name: value for name, value in parameters.items()
        if not name.endswith((".codes", ".basis", ".delta_basis"))
    }
    for layer in CONVOLUTIONS:
        weight = decode_basis(parameters, layer)
        dense[layer + ".weight"] = weight.reshape(len(weight), -1, 3, 3)
    dense["head.weight"] = decode_basis(parameters, "head")
    return dense


def dense_deltas(parameters, rates, sx, sy):
    weights = {
        layer + ".weight": parameters[layer + ".weight"]
        for layer in CONVOLUTIONS
    }

    def support_loss(adaptable, images, labels):
        state = {**parameters, **adaptable}
        logits = forward(
            state, images, 4, "omniglot", "maml", same_padding=True
        )
        return F.cross_entropy(logits, labels)

    gradient = torch.vmap(torch.func.grad(support_loss), in_dims=(None, 0, 0))
    updates = gradient(weights, sx, sy)
    return {
        layer: (
            -rates[layer + ".codes"] * updates[layer + ".weight"]
        ).flatten(2)
        for layer in CONVOLUTIONS
    }


def panel(split, episodes, batch, seed, device, *, offset=0, workers=0):
    batches = episodes // batch
    return [
        inputs(clean, query, device)
        for clean, query, _ in loader(
            split, batch, offset, offset + batches, workers, seed=seed,
            pin_memory=bool(workers),
        )
    ]


@torch.no_grad()
def guide_moments(parameters, source):
    """Use one set of statistical directions for all correction bases."""
    dense = dense_parameters(parameters)
    batched_moments = torch.vmap(input_moments, in_dims=(None, 0))
    signals, covariances = {}, {}
    for sx, _, qx, _ in source:
        clean, query = batched_moments(dense, sx), batched_moments(dense, qx)
        for layer in CONVOLUTIONS:
            a, within_a = clean[layer]
            b, within_b = query[layer]
            signal = (a.mT @ b).sum(0).cpu().double().numpy() / WAYS
            covariance = (within_a + within_b).sum(0).cpu().double().numpy()
            covariance /= 2
            if layer in signals:
                signals[layer] += signal
                covariances[layer] += covariance
            else:
                signals[layer] = signal
                covariances[layer] = covariance
    return signals, covariances


@torch.no_grad()
def extract(parameters, rates, source, moments, gradient):
    dense = dense_parameters(parameters)
    parts = {layer: [] for layer in CONVOLUTIONS}
    for sx, sy, _, _ in source:
        updates = gradient(dense, rates, sx, sy)
        for layer, update in updates.items():
            lengths = torch.linalg.vector_norm(update, dim=-1, keepdim=True)
            parts[layer].append((update / lengths.clamp_min(1e-12)).cpu())
    profiles = {
        layer: torch.cat(values).double().numpy()
        for layer, values in parts.items()
    }
    original = [parameters[layer + ".basis"] for layer in CONVOLUTIONS]
    bases, _ = assemble(
        profiles, *moments, ranks=tuple(b.shape[-1] for b in original),
        block_counts=tuple(b.shape[0] for b in original), layers=CONVOLUTIONS,
    )
    device = original[0].device
    return {layer: basis.to(device) for layer, basis in bases.items()}


def with_delta_basis(parameters, bases):
    return {
        **parameters,
        **{layer + ".delta_basis": matrix for layer, matrix in bases.items()},
    }


def episode_scores(parameters, rates, sx, sy, qx, qy, *, steps=INNER_STEPS):
    logits = run.logits(
        local_parameters(parameters), rates, sx, sy, qx, "asrr", steps
    )
    accuracy = (logits.argmax(-1) == qy).float().mean(-1)
    ce = F.cross_entropy(logits.transpose(1, 2), qy, reduction="none").mean(-1)
    return torch.stack((accuracy, ce), dim=-1)


@torch.no_grad()
def evaluate(evaluator, parameters, rates, episodes):
    return np.concatenate([
        evaluator(parameters, rates, *batch).cpu().numpy()
        for batch in episodes
    ]).astype(np.float64)


@torch.no_grad()
def check_common_start(left, right, rates, batch):
    sx, sy, qx, _ = batch
    before = run.logits(local_parameters(left), rates, sx, sy, qx, "asrr", 0)
    after = run.logits(local_parameters(right), rates, sx, sy, qx, "asrr", 0)
    if not torch.equal(before, after):
        raise ValueError("Correction basis changed logits before adaptation.")


def statistics(scores):
    return {
        "accuracy_pct": interval(100 * scores[:, 0]),
        "ce": interval(scores[:, 1]),
    }


def paired_results(scores):
    return {
        f"{left}_minus_{right}": statistics(scores[left] - scores[right])
        for left, right in (
            ("fixed_delta", "original"),
            ("refresh_delta", "original"),
            ("refresh_delta", "fixed_delta"),
        )
    }


def fork(initial, initial_rates, bases, optimizer_state, device, chunk):
    parameters = {
        name: (
            value.detach().clone().requires_grad_()
            if value.requires_grad else value
        )
        for name, value in initial.items()
    }
    rates = {
        name: value.detach().clone().requires_grad_()
        for name, value in initial_rates.items()
    }
    parameters = with_delta_basis(parameters, bases)
    trainable = [v for v in parameters.values() if v.requires_grad]
    optimizer = torch.optim.Adam(
        trainable + list(rates.values()),
        lr=optimizer_state["param_groups"][0]["lr"],
        fused=True, capturable=True,
    )
    optimizer.load_state_dict(deepcopy(optimizer_state))
    update = run.CudaOuterStep(
        parameters, rates, "asrr", optimizer, device, chunk,
        compile_outer=True, query_loss=query_objective,
    )
    return parameters, rates, update


def experiment(args):
    started = time.monotonic()
    device = torch.device("cuda")
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / "results.json").exists():
        raise FileExistsError(f"Experiment already complete in {args.out}")
    base, digest = run.load_asrr_basis(args.basis)
    checkpoint = torch.load(
        args.checkpoint, weights_only=True, map_location="cpu"
    )
    design = checkpoint["binding"]
    if (
        design["input_basis"] != digest
        or (design["ways"], design["shots"]) != (5, 5)
        or design["adaptable_filter_coefficients"] != 55776
    ):
        raise ValueError("Expected the matching 5-way 5-shot basis and fork.")
    initial, initial_rates = run.model("asrr", device, bases=base)
    run.restore(initial, initial_rates, checkpoint)
    original = {layer: initial[layer + ".basis"] for layer in CONVOLUTIONS}
    start_step = checkpoint["step"]
    protocol = {
        "dataset": "Aug-Omniglot",
        "fork_step": start_step,
        "fork_checkpoint": str(args.checkpoint),
        "fork_sha256": sha256(args.checkpoint.read_bytes()).hexdigest(),
        "start_basis": str(args.basis),
        "start_basis_sha256": digest,
        "continued_adam_state": True,
        "outer_updates": args.steps,
        "outer_adam_lr": design["outer_adam_lr"],
        "ways": DEFAULT_TASK.ways,
        "shots": DEFAULT_TASK.shots,
        "train_seed": SEEDS["train"],
        "train_inner_steps": 1,
        "evaluation_inner_steps": INNER_STEPS,
        "adaptable_filter_coordinates": design[
            "adaptable_filter_coefficients"
        ],
        "total_adaptable_scalars": design["all_adaptable_scalars"],
        "head_uses_original_basis": True,
        "source_seed": SOURCE_SEED,
        "source_episodes": SOURCE_EPISODES,
        "source_directions": "Normalized per-filter dense support SGD deltas",
        "rotation": "Original rule with guide moments at the shared fork",
        "gate_seed": GATE_SEED,
        "gate_episodes_per_refresh": GATE_EPISODES,
        "acceptance": "Lower paired mean transformed-query CE on train gate",
        "shared_training_until_first_accepted_refresh": True,
        "refresh_every": args.refresh_every,
        "valid_seed": VALID_SEED,
        "valid_episodes": VALID_EPISODES,
        "gpu": torch.cuda.get_device_name(device),
        "compiled_cuda_graph_training": True,
    }
    run.write_json(args.out / "protocol.json", protocol)
    run.write_json(args.out / "status.json", {"phase": "source", "step": 0})
    run.write_json(args.out / "refresh.json", [])
    print(json.dumps({"phase": "source", **protocol}), flush=True)
    del base
    gradient = torch.compile(dense_deltas, fullgraph=True, dynamic=False)
    evaluator = torch.compile(episode_scores, fullgraph=True, dynamic=False)
    source = panel("train", SOURCE_EPISODES, run.BATCH, SOURCE_SEED, device)
    moments = guide_moments(initial, source)
    delta = extract(initial, initial_rates, source, moments, gradient)
    print(json.dumps({
        "phase": "first_basis", "seconds": time.monotonic() - started,
    }), flush=True)
    valid = panel(
        "val", VALID_EPISODES, run.CUDA_EVAL_BATCH, VALID_SEED, device,
        workers=min(args.workers, 8),
    )
    optimizer_state = checkpoint["optimizer"]
    branches = {
        "original": fork(
            initial, initial_rates, original, optimizer_state, device,
            args.chunk,
        ),
        "fixed_delta": fork(
            initial, initial_rates, delta, optimizer_state, device, args.chunk,
        ),
    }
    p_original, rates_original, _ = branches["original"]
    p_delta, rates_delta, _ = branches["fixed_delta"]
    check_common_start(p_original, p_delta, rates_original, valid[0])
    initial_scores = {
        "original": evaluate(evaluator, p_original, rates_original, valid),
        "fixed_delta": evaluate(evaluator, p_delta, rates_delta, valid),
    }
    initial_scores["refresh_delta"] = initial_scores["fixed_delta"]
    print(json.dumps({
        "phase": "initial_valid",
        "paired": paired_results(initial_scores),
    }), flush=True)

    refreshes = []
    train_stream = loader(
        "train", run.BATCH, start_step, start_step + args.steps, args.workers,
        pin_memory=True,
    )
    train_start = time.monotonic()
    for step, (clean, query, _) in enumerate(train_stream, 1):
        losses = {
            name: branch[2](clean, query) for name, branch in branches.items()
        }
        losses.setdefault("refresh_delta", losses["fixed_delta"])
        refresh_due = step < args.steps and step % args.refresh_every == 0
        if refresh_due:
            refresh_start = time.monotonic()
            parameters, rates, current_update = branches.get(
                "refresh_delta", branches["fixed_delta"]
            )
            candidate = extract(parameters, rates, source, moments, gradient)
            proposal = with_delta_basis(parameters, candidate)
            offset = len(refreshes) * (GATE_EPISODES // run.CUDA_EVAL_BATCH)
            gate = panel(
                "train", GATE_EPISODES, run.CUDA_EVAL_BATCH, GATE_SEED,
                device, offset=offset,
            )
            check_common_start(parameters, proposal, rates, gate[0])
            before = evaluate(evaluator, parameters, rates, gate)
            after = evaluate(evaluator, proposal, rates, gate)
            change = statistics(after - before)
            accepted = change["ce"]["mean"] < 0
            if accepted and "refresh_delta" not in branches:
                branches["refresh_delta"] = fork(
                    parameters, rates, candidate,
                    current_update.optimizer.state_dict(),
                    device, args.chunk,
                )
            elif accepted:
                for layer, matrix in candidate.items():
                    # Preserve the tensor addresses used by the captured graph.
                    parameters[layer + ".delta_basis"].copy_(matrix)
            refreshes.append({
                "step": start_step + step, "accepted": accepted,
                "paired_candidate_minus_current": change,
                "seconds": time.monotonic() - refresh_start,
            })
            run.write_json(args.out / "refresh.json", refreshes)
            event = {"phase": "refresh", **refreshes[-1]}
            print(json.dumps(event), flush=True)
        if step == 1 or step % 250 == 0 or step == args.steps:
            status = {
                "phase": "training", "step": step, "steps": args.steps,
                "seconds": time.monotonic() - train_start,
                "train_ce": {
                    name: loss.item() for name, loss in losses.items()
                },
                "accepted_refreshes": sum(r["accepted"] for r in refreshes),
            }
            run.write_json(args.out / "status.json", status)
            print(json.dumps(status), flush=True)

    final_scores = {
        name: evaluate(evaluator, p, rates, valid)
        for name, (p, rates, _) in branches.items()
    }
    final_scores.setdefault("refresh_delta", final_scores["fixed_delta"])
    checkpoints = {
        name: {
            "parameters": run.detached({
                k: v for k, v in p.items() if not k.endswith(".delta_basis")
            }),
            "rates": run.detached(rates),
            "step": start_step + args.steps,
        }
        for name, (p, rates, _) in branches.items()
    }
    checkpoints.setdefault("refresh_delta", checkpoints["fixed_delta"])
    saved_delta = {layer: value.cpu() for layer, value in delta.items()}
    saved_refresh = saved_delta
    if any(row["accepted"] for row in refreshes):
        saved_refresh = {
            layer: branches["refresh_delta"][0][layer + ".delta_basis"].cpu()
            for layer in CONVOLUTIONS
        }
    run.save_state(args.out / "checkpoints.pt", **checkpoints)
    run.save_state(
        args.out / "delta_bases.pt", fixed_delta=saved_delta,
        refresh_delta=saved_refresh,
    )
    np.savez_compressed(
        args.out / "valid_scores.npz",
        **{f"initial_{k}": v for k, v in initial_scores.items()},
        **{f"final_{k}": v for k, v in final_scores.items()},
    )
    results = {
        **protocol,
        "identical_pre_adaptation_logits_at_fork_and_refresh": True,
        "initial_valid": {k: statistics(v) for k, v in initial_scores.items()},
        "initial_paired": paired_results(initial_scores),
        "final_valid": {k: statistics(v) for k, v in final_scores.items()},
        "final_paired": paired_results(final_scores),
        "refreshes": refreshes,
        "seconds": time.monotonic() - started,
    }
    run.write_json(args.out / "results.json", results)
    run.write_json(
        args.out / "status.json", {"phase": "complete", "step": args.steps}
    )
    print(json.dumps({
        "phase": "complete",
        "final_valid": results["final_valid"],
        "final_paired": results["final_paired"],
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPORT)
    parser.add_argument("--checkpoint", type=Path, default=FORK)
    parser.add_argument("--basis", type=Path, default=BASIS)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--refresh-every", type=int, default=500)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--chunk", type=int, default=32)
    args = parser.parse_args()
    if not 0 < args.refresh_every < args.steps:
        parser.error("The refresh interval must be positive and below steps.")
    if args.chunk < 1 or run.BATCH % args.chunk:
        parser.error("The chunk must evenly divide the meta-batch.")
    experiment(args)
