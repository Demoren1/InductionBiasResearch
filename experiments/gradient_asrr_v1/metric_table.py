"""Fill the CNN table with independently trained aSRR metric models."""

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

from experiments.msr_reproduction_v1 import asrr_table_test as archive
from experiments.msr_reproduction_v1 import fill_asrr_table as table
from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.msr_reproduction_v1.matched_omniglot_data import (
    SEEDS,
    ImageTask,
    inputs,
    loader,
)

from . import joint_metric as joint
from . import query_metric as query


OUT = run.REPORT / "metric_cnn_table_2026-12-05"
METHOD = "aSRR + metric"
WINNER = query.OUT / "cold_axis_budget/55776"
WINNER_CASE = "omniglot_5w5s"
VALID_PERIOD = 2000


def case_name(dataset, ways, shots):
    return f"{dataset}_{ways}w{shots}s"


def task_for(cell):
    for spec in table.CASES:
        if case_name(*spec) == cell:
            return ImageTask(*spec)
    raise ValueError(f"Unknown table cell: {cell}")


def basis_for(task):
    if task.dataset == "omniglot":
        return query.BASIS
    folder = run.ROOT / "cnn_table_2026-12-04"
    return folder / f"miniimagenet_{task.shots}shot" / "basis.pt"


def rates_for(task):
    if task.dataset == "omniglot":
        return 0.001, 0.4
    return (0.0005 if task.shots == 5 else 0.001), 0.05


def episode_scores(parameters, rates, sx, sy, qx, qy, task):
    logits = run.logits(parameters, rates, sx, sy, qx, "asrr", 3, task=task)
    hits = logits.argmax(-1).eq(qy).sum(-1)
    ce = F.cross_entropy(logits.transpose(1, 2), qy, reduction="none").mean(-1)
    return hits, ce


def batch_size(task):
    return 20 if task.dataset == "omniglot" else 10


def panel(task, split, count, workers, *, seed=None):
    batch = batch_size(task)
    return loader(
        split, batch, 0, count // batch, workers, seed=seed, task=task,
    )


@torch.no_grad()
def score(
    evaluator, parameters, rates, episodes, task, device, *, hashes=False,
    apply_metric=True,
):
    local = joint.local_parameters(parameters) if apply_metric else parameters
    hits, losses, classes, pixels = [], [], [], []
    chunk = task.meta_batch
    for clean, transformed, ids in episodes:
        data = inputs(clean, transformed, device, task=task)
        for start in range(0, len(clean), chunk):
            block = slice(start, start + chunk)
            a, b = evaluator(local, rates, *(x[block] for x in data), task)
            hits.append(a.cpu().numpy())
            losses.append(b.cpu().numpy())
        if hashes:
            classes.append(ids.numpy())
            for a, b in zip(clean.numpy(), transformed.numpy(), strict=True):
                digest = sha256(a)
                digest.update(b)
                pixels.append(digest.hexdigest())
    result = {"hits": np.concatenate(hits), "ce": np.concatenate(losses)}
    if hashes:
        result.update(
            classes=np.concatenate(classes), pixels_sha256=np.asarray(pixels),
        )
    return result


def statistics(predictions, task):
    hits, ce = predictions["hits"], predictions["ce"]
    return run.test_statistics(hits, ce, task=task)


def train(out, cell, task, workers, *, basis=None):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.json").exists():
        return
    device = torch.device("cuda")
    outer, inner = rates_for(task)
    if basis is None:
        basis = basis_for(task)
    p, rate, digest = joint.model(
        device, basis, axis_warp=True, task=task, initial_inner_lr=inner,
    )
    trainable = [v for v in p.values() if v.requires_grad]
    trainable.extend(rate.values())
    optimizer = torch.optim.Adam(
        trainable, lr=outer, fused=True, capturable=True,
    )
    with torch.no_grad():
        local = joint.local_parameters(p)
    coordinates = sum(
        v.numel() for k, v in local.items() if k.endswith(".codes")
    )
    protocol = {
        "cell": cell, "dataset": task.dataset, "ways": task.ways,
        "shots": task.shots, "query_per_class": task.held,
        "outer_steps": run.STEPS, "meta_batch": task.meta_batch,
        "outer_adam_lr": outer, "initial_sgd_lr": inner,
        "train_inner_steps": 1, "adaptation_steps": 3,
        "basis": str(basis), "basis_sha256": digest,
        "weight_coordinates": coordinates,
        "meta_parameters": sum(v.numel() for v in trainable),
        "valid_seed": SEEDS["val"], "valid_episodes": run.VALID_EPISODES,
        "test_seed": archive.TEST_SEED, "test_episodes": run.TEST_EPISODES,
        "compile_outer": True, "cuda_graph": True,
    }
    progress = out / "latest.pt"
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["protocol"] != protocol:
            raise ValueError("Training checkpoint uses a different protocol.")
        run.restore(p, rate, state)
        optimizer.load_state_dict(state["optimizer"])
        completed, history = state["step"], state["history"]
        prior_seconds = state["seconds"]
    else:
        completed, history, prior_seconds = 0, [], 0.0
    run.write_json(out / "protocol.json", protocol)
    evaluator = torch.compile(episode_scores, fullgraph=True, dynamic=False)
    valid = list(panel(task, "val", run.VALID_EPISODES, 0))
    chunk = task.meta_batch
    if task.dataset == "miniimagenet" and task.shots == 5:
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes < 80 * 2**30:
            chunk = min(chunk, 5)
    update = run.CudaOuterStep(
        p, rate, "asrr", optimizer, device, chunk,
        compile_outer=True, task=task, query_loss=joint.query_loss,
    )
    stream = loader("train", task.meta_batch, completed, run.STEPS, workers,
                    pin_memory=True, task=task)
    start = time.monotonic()
    for step, (clean, transformed, _) in enumerate(stream, completed + 1):
        objective = update(clean, transformed)
        checkpoint = step % VALID_PERIOD == 0 or step == run.STEPS
        if step == completed + 1 or step % 100 == 0 or checkpoint:
            elapsed = time.monotonic() - start
            run.write_json(out / "status.json", {
                "cell": cell, "step": step, "outer_steps": run.STEPS,
                "train_ce": float(objective),
                "seconds": prior_seconds + elapsed,
                "steps_per_second": (step - completed) / elapsed,
            })
        if not checkpoint:
            continue
        values = score(evaluator, p, rate, valid, task, device)
        validation = statistics(values, task)
        record = {"step": step, **validation}
        history.append(record)
        best = max(history, key=lambda row: (row["accuracy"], -row["ce"]))
        state = {
            "parameters": run.detached(p), "rates": run.detached(rate),
            "optimizer": optimizer.state_dict(), "step": step,
            "history": history, "protocol": protocol,
            "seconds": prior_seconds + time.monotonic() - start,
        }
        run.save_state(progress, **state)
        if record == best:
            run.save_state(out / "best.pt", **state)
        print(cell, step, record, flush=True)
    run.write_json(out / "train.json", {**protocol, "best": max(
        history, key=lambda row: (row["accuracy"], -row["ce"]),
    ), "seconds": prior_seconds + time.monotonic() - start})


def select_scale(evaluate):
    grid = {scale: evaluate(scale) for scale in archive.SCALES}
    for _ in range(4):
        scale = max(grid, key=lambda x: (grid[x]["accuracy"], -grid[x]["ce"]))
        if scale == min(grid):
            extension = scale / 2
        elif scale == max(grid):
            extension = scale * 1.5
        else:
            break
        grid[extension] = evaluate(extension)
    selected = max(grid, key=lambda x: (grid[x]["accuracy"], -grid[x]["ce"]))
    return selected, grid


def archive_panel(cell):
    if cell == WINNER_CASE:
        folder = run.ROOT / "fixed_basis_repeat_2026-12-04"
        return folder / "episodic_test_scores.npz"
    return run.REPORT / "asrr" / f"table_{cell}_2026-12-04/table_test.npz"


def test(out, cell, task, workers):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "table_test.json").exists():
        return
    device = torch.device("cuda")
    source = WINNER if cell == WINNER_CASE else out
    latest = torch.load(
        source / "latest.pt", weights_only=True, map_location="cpu",
    )
    completed = {int(v["step"]) for v in latest["optimizer"]["state"].values()}
    if latest["step"] != run.STEPS or completed != {run.STEPS}:
        raise ValueError("Finish all outer updates before the table test.")
    best = source / "best.pt"
    state = torch.load(best, weights_only=True, map_location="cpu")
    p, rate, digest = joint.model(
        device, basis_for(task), axis_warp=True, task=task,
    )
    if state["protocol"]["basis_sha256"] != digest:
        raise ValueError("Frozen basis does not match the saved parameters.")
    run.restore(p, rate, state)
    evaluator = torch.compile(episode_scores, fullgraph=True, dynamic=False)
    if cell == WINNER_CASE:
        selected = json.loads((source / "results.json").read_text())
        if sha256(best.read_bytes()).hexdigest() != selected["best_sha256"]:
            raise ValueError("The confirmed Omniglot checkpoint changed.")
        scale = selected["selected_scale"]
        grid = selected["validation_scale_grid"]
    else:
        if state["protocol"]["cell"] != cell:
            raise ValueError("The selected checkpoint has a different layout.")
        valid = list(panel(task, "val", run.VALID_EPISODES, 0))

        def recheck(scale):
            scaled = query.scaled_rates(rate, scale)
            values = score(evaluator, p, scaled, valid, task, device)
            return statistics(values, task)

        scale, grid = select_scale(recheck)
    protocol = {
        "cell": cell, "dataset": task.dataset, "ways": task.ways,
        "shots": task.shots, "query_per_class": task.held,
        "outer_steps": run.STEPS, "adaptation_steps": 3,
        "basis_sha256": digest, "checkpoint": str(best),
        "checkpoint_sha256": sha256(best.read_bytes()).hexdigest(),
        "selected_step": state["step"], "scale": scale, "validation": grid,
        "test_seed": archive.TEST_SEED, "test_episodes": run.TEST_EPISODES,
        "training_precision": "fp32",
        "test_precision": "fp32",
    }
    run.write_json(out / "table_test_protocol.json", protocol)
    sample = panel(task, "test", run.TEST_EPISODES, workers,
                   seed=archive.TEST_SEED)
    scaled = query.scaled_rates(rate, scale)
    values = score(evaluator, p, scaled, sample, task, device, hashes=True)
    with np.load(archive_panel(cell), allow_pickle=False) as prior:
        for key in ("classes", "pixels_sha256"):
            if not np.array_equal(prior[key], values[key]):
                raise ValueError(f"Archive and test panels differ in {key}.")
        delta = (values["hits"] - prior["hits"]) / (task.ways * task.held)
        half_width = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
        paired = {"accuracy": float(delta.mean()),
                  "ci95_half_width": float(half_width)}
    if len(values["hits"]) != run.TEST_EPISODES:
        raise ValueError("Wrong test episode count.")
    np.savez_compressed(out / "table_test.npz", **values)
    result = {**protocol, "test": statistics(values, task),
              "paired_minus_asrr": paired, "same_archived_test_images": True}
    run.write_json(out / "table_test.json", result)
    print(cell, result["test"], "paired against aSRR", paired, flush=True)


def update_table(root):
    rows = []
    for dataset, ways, shots in table.CASES:
        path = root / case_name(dataset, ways, shots) / "table_test.json"
        row = {"dataset": dataset, "ways": ways, "shots": shots}
        if path.exists():
            result = json.loads(path.read_text())
            if (not result["same_archived_test_images"]
                    or result["outer_steps"] != run.STEPS
                    or result["test_episodes"] != run.TEST_EPISODES):
                raise ValueError(f"Unmatched result at {path}")
            row.update(result["test"], source=str(path))
        rows.append(row)
    rendered = table.update_table(rows, method=METHOD)
    result = {"cells": rows, "latex_row": rendered}
    run.write_json(root / "results.json", result)


def run_table(root, workers):
    cases = [case_name(*spec) for spec in table.CASES]
    cases.remove(WINNER_CASE)
    for cell in (WINNER_CASE, *cases):
        command = [
            sys.executable, "-u", "-m", __spec__.name,
            "--out", str(root), "--cell", cell, "--workers", str(workers),
        ]
        stages = ("test",) if cell == WINNER_CASE else ("train", "test")
        for stage in stages:
            subprocess.run([*command, "--stage", stage], check=True)
        update_table(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--cell")
    parser.add_argument("--stage", choices=("train", "test"))
    args = parser.parse_args()
    if args.stage:
        if torch.cuda.device_count() != 1:
            raise ValueError("Expose exactly one GPU for the benchmark table.")
        task = task_for(args.cell)
        folder = args.out / args.cell
        if args.stage == "train":
            train(folder, args.cell, task, args.workers)
        else:
            test(folder, args.cell, task, args.workers)
    else:
        run_table(args.out, args.workers)
