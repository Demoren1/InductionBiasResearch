"""Train and score matched Aug-miniImageNet rotation candidates."""

import argparse
import gc
import json
import mmap
import os
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run

from . import metric_table
from .mini_rotation_bank import CELLS, NAME, OUT, REFERENCE, scale_name
from .omniglot_rotation_pilots import PILOT_STEPS, SELECTION_EPISODES, ordinary_rates
from .omniglot_rotation_test import finish


def name_for(cell, scale):
    return f"{NAME}_{cell}_{scale_name(scale)}"


def pilot_output(cell, scale):
    return OUT / cell / f"{scale_name(scale)}_valid.npz"


def fit(cell, candidate, task, device, workers, until_step, *, batches=None):
    outer, inner = ordinary_rates(cell)
    run.train(
        "asrr", device, task.meta_batch, workers, until_step=until_step,
        cuda_graph=True, compile_outer=True, basis_path=Path(candidate["path"]),
        run_name=name_for(cell, candidate["lambda"]), outer_lr=outer,
        initial_inner_lr=inner, task=task, train_batches=batches,
    )


def cache_layout(task):
    images = np.load(task.mini_images / "train.npy", mmap_mode="r")
    prefix = PILOT_STEPS, task.meta_batch
    support = (*prefix, task.ways * task.shots, *images.shape[-3:])
    query = (*prefix, task.ways * task.held, *images.shape[-3:])
    return support, query


def cached_tensors(fd, task, access):
    support, query = cache_layout(task)
    support_bytes = int(np.prod(support))
    query_bytes = int(np.prod(query))
    size = support_bytes + query_bytes
    if access == mmap.ACCESS_WRITE:
        available = next(
            int(line.split()[1]) * 1024
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        if available < 3 * size:
            raise MemoryError(f"Not enough host RAM for a {size / 2**30:.1f} GiB cache")
        os.ftruncate(fd, size)
    if os.fstat(fd).st_size != size:
        raise ValueError("Episode cache uses an incompatible layout")
    memory = mmap.mmap(fd, size, access=access)
    clean = torch.frombuffer(memory, dtype=torch.uint8, count=support_bytes)
    held = torch.frombuffer(memory, dtype=torch.uint8, count=query_bytes, offset=support_bytes)
    return clean.reshape(support), held.reshape(query)


def fill_cache(task, fd, workers):
    buffers = cached_tensors(fd, task, mmap.ACCESS_WRITE)
    batches = run.loader("train", task.meta_batch, 0, PILOT_STEPS, workers, task=task)
    for i, (clean, held, _) in enumerate(batches):
        buffers[0][i].copy_(clean)
        buffers[1][i].copy_(held)
        if (i + 1) % 1000 == 0:
            print(f"Cached {i + 1} of {PILOT_STEPS} train batches", flush=True)
    if i + 1 != PILOT_STEPS:
        raise ValueError("The train cache did not receive all pilot batches")


def train_batches(fd, task):
    clean, held = cached_tensors(fd, task, mmap.ACCESS_COPY)

    def get_batches(start, stop):
        for i in range(start, stop):
            yield clean[i], held[i], None

    return get_batches


def pilot(cell, scale, workers, cache_fd):
    path = pilot_output(cell, scale)
    if path.is_file():
        return
    task = metric_table.task_for(cell)
    manifest = json.loads((OUT / cell / "bases.json").read_text())
    candidate = next(row for row in manifest["candidates"] if row["lambda"] == scale)
    device = torch.device("cuda")
    batches = None if cache_fd is None else train_batches(cache_fd, task)
    fit(cell, candidate, task, device, workers, PILOT_STEPS, batches=batches)
    gc.collect()

    _, work = run.run_directories("asrr", name_for(cell, scale))
    state = torch.load(work / "latest.pt", weights_only=True, map_location="cpu")
    bases, digest = run.load_asrr_basis(Path(candidate["path"]))
    if state["step"] != PILOT_STEPS or state["binding"]["input_basis"] != digest:
        raise ValueError(f"Incorrect pilot checkpoint for {cell} at lambda={scale:g}")
    parameters, rates = run.model("asrr", device, bases=bases, task=task)
    run.restore(parameters, rates, state)
    evaluator = torch.compile(metric_table.episode_scores, fullgraph=True, dynamic=False)
    episodes = metric_table.panel(task, "val", SELECTION_EPISODES, workers)
    scores = metric_table.score(
        evaluator, parameters, rates, episodes, task, device, apply_metric=False,
    )
    if len(scores["hits"]) != SELECTION_EPISODES:
        raise ValueError("The pilot did not score all validation episodes")
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **scores)
    temporary.replace(path)
    print(cell, scale, metric_table.statistics(scores, task), flush=True)


def select(cell):
    folder = OUT / cell
    manifest = json.loads((folder / "bases.json").read_text())
    task = metric_table.task_for(cell)
    rows = []
    with np.load(pilot_output(cell, REFERENCE), allow_pickle=False) as control:
        for candidate in manifest["candidates"]:
            with np.load(pilot_output(cell, candidate["lambda"]), allow_pickle=False) as scores:
                difference = {name: scores[name] - control[name] for name in ("hits", "ce")}
                rows.append({
                    **candidate, **metric_table.statistics(scores, task),
                    "delta_vs_reference": metric_table.statistics(difference, task),
                })
    outer, inner = ordinary_rates(cell)
    selected = min(rows, key=lambda row: (-row["accuracy"], row["ce"], row["lambda"]))
    result = {
        "cell": cell, "pilot_updates": PILOT_STEPS, "valid_episodes": SELECTION_EPISODES,
        "adaptation_steps": 3, "inner_rate_multiplier": 1.,
        "outer_adam_lr": outer, "initial_inner_lr": inner,
        "selected": selected, "rows": rows,
    }
    run.write_json(folder / "selection.json", result)
    print(cell, "selected", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("action", choices=("cache", "pilot", "select", "plain", "metric", "reference"))
    parser.add_argument("--scale", type=float)
    parser.add_argument("--cache-fd", type=int)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "cache":
        fill_cache(metric_table.task_for(args.cell), args.cache_fd, args.workers)
    elif args.action == "pilot":
        pilot(args.cell, args.scale, args.workers, args.cache_fd)
    elif args.action == "select":
        select(args.cell)
    else:
        finish(
            args.cell, args.action, args.workers, root=OUT, fit_model=fit,
            name_for=name_for, allow_archive_reuse=False,
        )


if __name__ == "__main__":
    main()
