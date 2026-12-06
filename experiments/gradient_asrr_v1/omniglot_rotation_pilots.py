"""Select a Conv4 rotation scale from matched short Aug-Omniglot runs."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run

from . import metric_table
from .omniglot_rotation_bank import NAME, OUT, REFERENCE, scale_name


PILOT_STEPS = 4000
SELECTION_EPISODES = 1000
CELLS = tuple(f"omniglot_{ways}w{shots}s" for ways in (5, 20) for shots in (1, 5))


class PilotBatches:
    """Keep one copy of the exact pilot training stream in host RAM."""

    def __init__(self, task, workers):
        self.task = task
        self.workers = workers
        self.buffers = None
        self.filled = 0

    def __call__(self, start, stop):
        for index in range(start, min(self.filled, stop)):
            yield tuple(buffer[index] for buffer in self.buffers)
        if self.filled >= stop:
            return
        stream = run.loader(
            "train", self.task.meta_batch, self.filled, stop, self.workers,
            pin_memory=True, task=self.task,
        )
        for index, batch in enumerate(stream, self.filled):
            if self.buffers is None:
                self.buffers = tuple(
                    torch.empty((stop, *value.shape), dtype=value.dtype)
                    for value in batch
                )
            for buffer, value in zip(self.buffers, batch, strict=True):
                buffer[index].copy_(value)
            self.filled += 1
            if index >= start:
                yield batch


def pilot_name(cell, scale):
    return f"{NAME}_{cell}_{scale_name(scale)}"


def ordinary_rates(cell):
    previous = (
        "fixed_repeat_55776_2026-12-04" if cell == metric_table.WINNER_CASE
        else f"table_{cell}_2026-12-04"
    )
    report, _ = run.run_directories("asrr", previous)
    archived = json.loads((report / "design.json").read_text())
    return archived["outer_adam_lr"], archived["initial_layer_sgd_lr"]


def fit(cell, candidate, task, device, workers, until_step, *, batches=None):
    outer, inner = ordinary_rates(cell)
    run.train(
        "asrr", device, task.meta_batch, workers, until_step=until_step,
        cuda_graph=True, compile_outer=True, basis_path=Path(candidate["path"]),
        run_name=pilot_name(cell, candidate["lambda"]), outer_lr=outer,
        initial_inner_lr=inner, task=task, train_batches=batches,
    )


def pilot_cell(cell, workers):
    out = OUT / cell
    out.mkdir(parents=True, exist_ok=True)
    selection = out / "selection.json"
    if selection.is_file():
        return

    task = metric_table.task_for(cell)
    device = torch.device("cuda")
    candidates = json.loads((OUT / "bases.json").read_text())["candidates"]
    batches = PilotBatches(task, workers)
    valid, evaluator = None, None
    scores = {}
    for candidate in candidates:
        scale = candidate["lambda"]
        key = scale_name(scale)
        scores_path = out / f"{key}_valid.npz"
        if scores_path.exists():
            with np.load(scores_path, allow_pickle=False) as data:
                scores[scale] = {name: data[name] for name in ("hits", "ce")}
            continue
        print(f"Starting {cell} {key} up to update {PILOT_STEPS}", flush=True)
        fit(cell, candidate, task, device, workers, PILOT_STEPS, batches=batches)
        gc.collect()
        _, work = run.run_directories("asrr", pilot_name(cell, scale))
        state = torch.load(work / "latest.pt", weights_only=True, map_location="cpu")
        basis, digest = run.load_asrr_basis(Path(candidate["path"]))
        if state["step"] != PILOT_STEPS or state["binding"]["input_basis"] != digest:
            raise ValueError(f"Checkpoint does not match the pilot {cell}, {key}")
        parameters, rates = run.model("asrr", device, bases=basis, task=task)
        run.restore(parameters, rates, state)
        if valid is None:
            valid = list(metric_table.panel(
                task, "val", SELECTION_EPISODES, min(workers, 8),
            ))
            evaluator = torch.compile(
                metric_table.episode_scores, fullgraph=True, dynamic=False,
            )
        predictions = metric_table.score(
            evaluator, parameters, rates, valid, task, device, apply_metric=False,
        )
        if len(predictions["hits"]) != SELECTION_EPISODES:
            raise ValueError("An incomplete validation stream was used for the pilot.")
        temporary = scores_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **predictions)
        temporary.replace(scores_path)
        scores[scale] = predictions
        print(cell, key, metric_table.statistics(predictions, task), flush=True)

    rows = []
    for candidate in candidates:
        scale = candidate["lambda"]
        values = scores[scale]
        difference = {name: values[name] - scores[REFERENCE][name] for name in values}
        rows.append({**candidate, **metric_table.statistics(values, task),
                     "delta_vs_reference": metric_table.statistics(difference, task)})
    winner = min(rows, key=lambda row: (-row["accuracy"], row["ce"], row["lambda"]))
    outer, inner = ordinary_rates(cell)
    result = {
        "cell": cell, "pilot_updates": PILOT_STEPS,
        "valid_episodes": SELECTION_EPISODES,
        "adaptation_steps": 3, "inner_rate_multiplier": 1.,
        "outer_adam_lr": outer, "initial_inner_lr": inner,
        "selected": winner, "rows": rows,
    }
    run.write_json(selection, result)
    print(cell, "selected", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pilot_cell(args.cell, args.workers)
