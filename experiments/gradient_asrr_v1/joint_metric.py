"""Train aSRR with frozen groups and a factorized adaptation metric."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.msr_reproduction_v1.images import warp_columns
from experiments.msr_reproduction_v1.matched_omniglot_data import (
    DEFAULT_TASK,
    loader,
)

from . import query_metric as query


OUT = query.OUT / "joint_metric"
METRIC_RANK = 8
VALID_PERIOD = 2000
VALID_SCALES = (0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
TEST_SEED, TEST_EPISODES = 495055, 2000
NONINFERIORITY_MARGIN_PP = 0.20
BUDGET_PILOT = 6000


def model(
    device, basis_path=query.BASIS, *, axis_warp=False, task=DEFAULT_TASK,
    initial_inner_lr=0.4,
):
    basis, digest = run.load_asrr_basis(basis_path)
    parameters, rates = run.model(
        "maml", device, task=task, initial_inner_lr=initial_inner_lr,
    )
    generator = torch.Generator(device=device).manual_seed(495027)
    for layer, matrix in basis.items():
        weight_key = layer + ".weight"
        weight = parameters[weight_key]
        rank = matrix.shape[-1]
        width = min(rank, METRIC_RANK)
        parameters[layer + ".basis"] = matrix.to(weight)
        if axis_warp:
            parameters[layer + ".metric_input"] = torch.eye(
                weight.shape[1], device=device, requires_grad=True,
            )
            if weight.ndim == 4:
                spatial_width = weight.shape[2] * weight.shape[3]
                parameters[layer + ".metric_space"] = torch.eye(
                    spatial_width, device=device, requires_grad=True,
                )
        else:
            parameters[layer + ".metric_left"] = weight.new_zeros(
                (rank, width), requires_grad=True,
            )
            right = torch.randn(rank, width, device=device,
                                generator=generator)
            right = (right / rank**0.5).requires_grad_()
            parameters[layer + ".metric_right"] = right
        parameters[layer + ".metric_output"] = torch.eye(
            len(weight), device=device, requires_grad=True,
        )
        rates[layer + ".codes"] = rates.pop(weight_key)
    return parameters, rates, digest


def local_parameters(parameters):
    local = {
        name: value for name, value in parameters.items()
        if name.endswith((".bias", ".gamma", ".beta"))
    }
    layers = [k[:-len(".basis")] for k in parameters if k.endswith(".basis")]
    for layer in layers:
        base = parameters[layer + ".basis"]
        output = parameters[layer + ".metric_output"]
        weight = parameters[layer + ".weight"].flatten(1)
        channel = parameters.get(layer + ".metric_input")
        if channel is None:
            left = parameters[layer + ".metric_left"]
            right = parameters[layer + ".metric_right"]
            base = base + (base @ right) @ left.mT
        else:
            spatial = parameters.get(layer + ".metric_space")
            if base.ndim == 4 or (spatial is None and len(channel) > 256):
                # Apply the full map after decoding the input blocks.
                local[layer + ".input_basis"] = channel
                if spatial is not None:
                    local[layer + ".spatial_basis"] = spatial
            else:
                base = warp_columns(base, channel, spatial)
            weight = warp_columns(weight.mT, channel, spatial).mT
        local[layer + ".basis"] = base
        local[layer + ".output_basis"] = output
        local[layer + ".weight_offset"] = output @ weight
        input_blocks = 1 if base.ndim == 3 else base.shape[1]
        codes = input_blocks * base.shape[-1]
        local[layer + ".codes"] = parameters[layer + ".weight"].new_zeros(
            (len(weight), codes)
        )
    return local


def query_loss(parameters, rates, sx, sy, qx, qy, method, *, task):
    logits = run.logits(
        local_parameters(parameters), rates, sx, sy, qx, method, 1, task=task,
    )
    return F.cross_entropy(logits.flatten(0, 1), qy.flatten(), reduction="sum")


@torch.no_grad()
def select_step_size(parameters, rates, evaluator, valid):
    local = local_parameters(parameters)
    grid = {}
    for scale in VALID_SCALES:
        metrics = query.evaluate(
            evaluator, local, query.scaled_rates(rates, scale), valid,
        )
        grid[scale] = query.summarize(metrics)
    scale = max(grid, key=lambda x: (
        grid[x]["3"]["accuracy_pct"]["mean"],
        -grid[x]["3"]["ce"]["mean"],
    ))
    return scale, grid


def best_valid(history):
    return max(history, key=lambda x: (
        x["valid"]["3"]["accuracy_pct"]["mean"],
        -x["valid"]["3"]["ce"]["mean"],
    ))


def optimizer_fork(optimizer, parent, parameters, rates):
    prior = parent["protocol"]
    prior_parameters, prior_rates, _ = model(
        torch.device("cpu"), Path(prior["basis"]),
        axis_warp=prior.get("axis_warp", False),
    )
    ordered = [(name, parameters) for name, value in prior_parameters.items()
               if value.requires_grad]
    ordered.extend((name, rates) for name in prior_rates)
    state = parent["optimizer"]
    ids = state["param_groups"][0]["params"]
    for (name, target), index in zip(ordered, ids, strict=True):
        if name.endswith((".metric_left", ".metric_right")):
            continue
        tensor = target.get(name)
        if tensor is not None:
            prior_state = state["state"][index]
            optimizer.state[tensor] = {
                k: v.to(tensor.device) for k, v in prior_state.items()
            }


def train(out, workers, basis_path, fork, axis_warp, until=run.STEPS):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        return
    started = time.monotonic()
    device = torch.device("cuda")
    parameters, rates, digest = model(device, basis_path, axis_warp=axis_warp)
    coordinates = sum(
        len(parameters[k + ".weight"]) * parameters[k + ".basis"].shape[-1]
        for k in run.LAYERS
    )
    trainable = [v for v in parameters.values() if v.requires_grad]
    optimizer = torch.optim.Adam(trainable + list(rates.values()), lr=0.001,
                                 fused=True, capturable=True)
    protocol = {
        "initialization": "random Conv4 with identity metric",
        "basis": str(basis_path), "basis_sha256": digest,
        "trainable_meta_scalars": sum(
            v.numel() for v in trainable + list(rates.values())
        ),
        "adapted_conv_and_head_coordinates": coordinates,
        "coordinate_metric_rank": 0 if axis_warp else METRIC_RANK,
        "outer_updates": run.STEPS, "meta_batch": run.BATCH,
        "outer_lr": 0.001, "initial_sgd_rate": 0.4,
        "inner_train_steps": 1, "inner_eval_steps": 3,
        "valid_seed": query.VALID_SEED, "valid_episodes": query.VALID_EPISODES,
    }
    if axis_warp:
        protocol["axis_warp"] = True
    if fork is not None:
        parent = torch.load(fork, map_location="cpu", weights_only=True)
        if parent["protocol"]["basis_sha256"] == digest:
            raise ValueError("A re-extraction fork needs a replacement basis.")
        protocol.update({
            "initialization": "re-extracted metric with the same Conv4 start",
            "fork": str(fork), "fork_step": parent["step"],
            "fork_sha256": sha256(fork.read_bytes()).hexdigest(),
        })
    run.write_json(out / "protocol.json", protocol)
    progress = out / "latest.pt"
    if progress.exists():
        saved = torch.load(progress, map_location="cpu", weights_only=True)
        if saved["protocol"] != protocol:
            raise ValueError("Training protocol changed since saving.")
        run.restore(parameters, rates, saved)
        optimizer.load_state_dict(saved["optimizer"])
        completed, history = saved["step"], saved["history"]
    elif fork is not None:
        unaffected = {
            name: value for name, value in parent["parameters"].items()
            if name in parameters
            and not name.endswith((".metric_left", ".metric_right"))
        }
        run.restore(parameters, rates, {**parent, "parameters": unaffected})
        optimizer_fork(optimizer, parent, parameters, rates)
        completed, history = parent["step"], []
    else:
        completed, history = 0, []
    if completed >= until and until < run.STEPS:
        return
    update = run.CudaOuterStep(
        parameters, rates, "asrr", optimizer, device, run.BATCH,
        compile_outer=True, query_loss=query_loss,
    )
    evaluator = torch.compile(
        query.episode_scores, fullgraph=True, dynamic=False
    )
    valid = query.data("val", query.VALID_EPISODES, query.VALID_SEED, device,
                       workers)
    stream = loader("train", run.BATCH, completed, until, workers,
                    pin_memory=True)
    for step, (clean, transformed, _) in enumerate(stream, completed + 1):
        train = update(clean, transformed)
        if step % 200 == 0:
            run.write_json(out / "status.json", {
                "step": step, "train_ce": float(train),
                "seconds": time.monotonic() - started,
            })
        if step % VALID_PERIOD and step != until:
            continue
        with torch.no_grad():
            local = local_parameters(parameters)
            values = query.evaluate(evaluator, local, rates, valid)
        record = {"step": step, "valid": query.summarize(values)}
        history.append(record)
        checkpoint = {
            "parameters": run.detached(parameters),
            "rates": run.detached(rates),
            "optimizer": optimizer.state_dict(), "step": step,
            "history": history, "protocol": protocol,
        }
        run.save_state(progress, **checkpoint)
        if record == best_valid(history):
            run.save_state(out / "best.pt", **checkpoint)
        print("joint metric", step, record["valid"]["3"], flush=True)
    if until < run.STEPS:
        return
    state = torch.load(out / "best.pt", weights_only=True, map_location="cpu")
    run.restore(parameters, rates, state)
    scale, grid = select_step_size(parameters, rates, evaluator, valid)
    run.write_json(out / "results.json", {
        **protocol, "best": best_valid(history), "valid_history": history,
        "selected_scale": scale, "validation_scale_grid": grid,
        "best_sha256": sha256((out / "best.pt").read_bytes()).hexdigest(),
        "seconds": time.monotonic() - started,
    })
    print("joint metric final", state["step"], scale, grid[scale]["3"],
          flush=True)


@torch.no_grad()
def confirm(out, workers):
    if (out / "test_results.json").exists():
        return
    result = json.loads((out / "results.json").read_text())
    best = out / "best.pt"
    digest = sha256(best.read_bytes()).hexdigest()
    if digest != result["best_sha256"]:
        raise ValueError("The selected checkpoint changed after validation.")
    device = torch.device("cuda")
    p, rate, basis_hash = model(
        device, Path(result["basis"]),
        axis_warp=result.get("axis_warp", False),
    )
    if basis_hash != result["basis_sha256"]:
        raise ValueError("The frozen basis changed after training.")
    state = torch.load(best, weights_only=True, map_location="cpu")
    run.restore(p, rate, state)
    policy = {
        "best_step": state["step"], "best_sha256": digest,
        "sgd_scale": result["selected_scale"],
        "msr_checkpoint_sha256": sha256(query.MSR.read_bytes()).hexdigest(),
        "asrr_checkpoint_sha256": sha256(query.ASRR.read_bytes()).hexdigest(),
        "adapted_conv_and_head_coordinates": result[
            "adapted_conv_and_head_coordinates"
        ],
        "adaptation_steps": 3,
        "test_seed": TEST_SEED + (
            437 if "fork" in result else 877 if result.get("axis_warp") else 0
        ),
        "test_episodes": TEST_EPISODES,
        "noninferiority_margin_pp": NONINFERIORITY_MARGIN_PP,
    }
    run.write_json(out / "test_protocol.json", policy)
    test = query.data("test", TEST_EPISODES, policy["test_seed"], device,
                      workers)
    evaluator = torch.compile(
        query.episode_scores, fullgraph=True, dynamic=False
    )
    active = local_parameters(p)
    active_rates = query.scaled_rates(rate, policy["sgd_scale"])
    primary = query.evaluate(evaluator, active, active_rates, test)
    scores = {"joint_metric": primary}
    for method, scale in (("msr", 1.0), ("asrr", query.BASE_SCALE)):
        weights, lr, _ = query.load_reference(method, device)
        lr = query.scaled_rates(lr, scale)
        scores[method] = query.evaluate(evaluator, weights, lr, test, method)
    paired = {k: query.summarize(primary - scores[k]) for k in ("msr", "asrr")}
    lower = paired["msr"]["3"]["accuracy_pct"]["low"]
    report = {k: query.summarize(v) for k, v in scores.items()}
    np.savez_compressed(out / "test_scores.npz", **scores)
    run.write_json(out / "test_results.json", {
        **policy, "test": report, "paired": paired,
        "above_noninferiority_bound": lower > -NONINFERIORITY_MARGIN_PP,
        "superior": lower > 0,
    })
    print("joint metric test", paired["msr"]["3"], flush=True)


def budget_run(folder, basis, workers, until=run.STEPS):
    # Each run captures its graph in a fresh CUDA process.
    command = [
        sys.executable, "-u", "-m",
        "experiments.gradient_asrr_v1.joint_metric",
        "--out", str(folder), "--basis", str(basis), "--axis-warp",
        "--workers", str(workers), "--until-step", str(until),
    ]
    if until == run.STEPS:
        command.append("--confirm")
    subprocess.run(command, check=True)


def select_budget(out, workers):
    """Select the budget after matched training from scratch."""
    out.mkdir(parents=True, exist_ok=True)
    choices = {
        "55776": query.BASIS,
        "83632": query.BASIS.with_name("83632.pt"),
    }
    policy = out / "selection.json"
    if policy.exists():
        selected = json.loads(policy.read_text())["selected"]
    else:
        observed = {}
        for name, basis in choices.items():
            branch = out / name
            budget_run(branch, basis, workers, until=BUDGET_PILOT)
            state = torch.load(branch / "latest.pt", weights_only=True,
                               map_location="cpu")
            observed[name] = best_valid(state["history"])
        selected = max(observed, key=lambda k: (
            observed[k]["valid"]["3"]["accuracy_pct"]["mean"],
            -observed[k]["valid"]["3"]["ce"]["mean"], -int(k),
        ))
        run.write_json(policy, {
            "pilot_updates": BUDGET_PILOT, "valid_seed": query.VALID_SEED,
            "valid": observed, "selected": selected,
        })
        print("cold-start budget selected", selected, observed, flush=True)
    budget_run(out / selected, choices[selected], workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--basis", type=Path, default=query.BASIS)
    parser.add_argument("--fork-from", type=Path)
    parser.add_argument("--axis-warp", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--select-budget", action="store_true")
    parser.add_argument("--until-step", type=int, default=run.STEPS)
    args = parser.parse_args()
    if not 1 <= args.until_step <= run.STEPS:
        parser.error(f"--until-step must be between 1 and {run.STEPS}")
    if args.confirm and args.until_step < run.STEPS:
        parser.error("--confirm requires the full outer-step budget")
    if args.select_budget:
        select_budget(args.out, args.workers)
    else:
        train(args.out, args.workers, args.basis, args.fork_from,
              args.axis_warp, until=args.until_step)
        if args.confirm:
            confirm(args.out, args.workers)
