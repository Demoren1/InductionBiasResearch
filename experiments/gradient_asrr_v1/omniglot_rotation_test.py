"""Finish the selected Omniglot CNN runs and evaluate on paired test episodes."""

import argparse
import fcntl
import json
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import asrr_table_test as archive
from experiments.msr_reproduction_v1 import asrr_budget_sweep as budget
from experiments.msr_reproduction_v1 import matched_omniglot as run

from . import metric_table
from .omniglot_rotation_bank import BUDGET, OUT, REFERENCE
from .omniglot_rotation_pilots import CELLS, fit, pilot_name


def archive_files(cell, metric):
    if metric:
        folder = metric_table.OUT / cell
        return folder / "table_test.npz", folder / "table_test.json"
    scores = metric_table.archive_panel(cell)
    if cell == metric_table.WINNER_CASE:
        return scores, scores.with_name("episodic_test_results.json")
    return scores, scores.with_name("table_test.json")


def trained_model(
    cell, chosen, task, device, out, workers, metric, *, fit_model, name_for,
):
    basis_path = Path(chosen["path"])
    if metric:
        metric_table.train(out, cell, task, workers, basis=basis_path)
        work = out
    else:
        fit_model(cell, chosen, task, device, workers, run.STEPS)
        _, work = run.run_directories("asrr", name_for(cell, chosen["lambda"]))
    latest = torch.load(work / "latest.pt", weights_only=True, map_location="cpu")
    checkpoint = torch.load(work / "best.pt", weights_only=True, map_location="cpu")
    steps = {int(state["step"]) for state in latest["optimizer"]["state"].values()}
    if latest["step"] != run.STEPS or steps != {run.STEPS}:
        raise ValueError(f"Incomplete outer training in {work}")
    if metric:
        params, rates, digest = metric_table.joint.model(
            device, basis_path, axis_warp=True, task=task,
        )
        binding = checkpoint["protocol"]
        expected_digest = binding["basis_sha256"]
        coordinates = binding["weight_coordinates"]
    else:
        bases, digest = run.load_asrr_basis(basis_path)
        params, rates = run.model("asrr", device, bases=bases, task=task)
        binding = checkpoint["binding"]
        expected_digest = binding["input_basis"]
        coordinates = binding["adaptable_filter_coefficients"]
    if digest != expected_digest or (task.ways, task.shots) != (
        binding["ways"], binding["shots"],
    ):
        raise ValueError(f"Wrong checkpoint for {cell} at {work}")
    run.restore(params, rates, checkpoint)
    return params, rates, checkpoint["step"], coordinates


def summarize_pair(values, reference, task):
    for key in ("classes", "pixels_sha256"):
        if not np.array_equal(values[key], reference[key]):
            raise ValueError(f"Test episodes differ from reference in {key}")
    if len(values["hits"]) != run.TEST_EPISODES:
        raise ValueError("Wrong test episode count")
    difference = {name: values[name] - reference[name] for name in ("hits", "ce")}
    paired = metric_table.statistics(difference, task)
    paired["ce_ci95_half_width"] = float(
        1.96 * difference["ce"].std(ddof=1, dtype=float) / np.sqrt(run.TEST_EPISODES)
    )
    return paired


def finish(
    cell, method, workers, *, root=OUT, fit_model=fit, name_for=pilot_name,
    allow_archive_reuse=True,
):
    task = metric_table.task_for(cell)
    selection = json.loads((root / cell / "selection.json").read_text())
    control = next(row for row in selection["rows"] if row["lambda"] == REFERENCE)
    is_control = method == "reference"
    chosen = control if is_control else selection["selected"]
    metric = method == "metric"
    out = root / cell / method
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "result.json"
    if destination.exists():
        return
    print(f"Finishing {cell} {method} at lambda={chosen['lambda']:g}", flush=True)

    prior_scores, prior_report = archive_files(cell, metric)
    archive_record = json.loads(prior_report.read_text())
    archive_basis_matches = archive_record["basis_sha256"] == control["sha256"]
    if allow_archive_reuse and not archive_basis_matches:
        raise ValueError("The archived test used a different lambda=0.5 basis")
    reused_archive = allow_archive_reuse and chosen["lambda"] == REFERENCE and not is_control
    if reused_archive:
        values_path = prior_scores
        selected_step = archive_record.get(
            "selected_step", archive_record.get("selected_checkpoint"),
        )
        step_size = archive_record.get("scale", archive_record.get("sgd_scale"))
        coordinates = BUDGET + (task.ways - 5) * budget.RANKS[BUDGET][-1]
    else:
        device = torch.device("cuda")
        parameters, rates, selected_step, coordinates = trained_model(
            cell, chosen, task, device, out, workers, metric,
            fit_model=fit_model, name_for=name_for,
        )
        evaluator = torch.compile(
            metric_table.episode_scores, fullgraph=True, dynamic=False,
        )
        valid = list(metric_table.panel(
            task, "val", run.VALID_EPISODES, min(workers, 8),
        ))

        def score(episodes, scale, *, hashes=False):
            scaled = {name: value.detach() * scale for name, value in rates.items()}
            return metric_table.score(
                evaluator, parameters, scaled, episodes, task, device,
                hashes=hashes, apply_metric=metric,
            )

        def validation(scale):
            return metric_table.statistics(score(valid, scale), task)

        step_size, grid = metric_table.select_scale(validation)
        run.write_json(
            out / "valid_adaptation.json", {"scale": step_size, "grid": grid},
        )
        sample = metric_table.panel(
            task, "test", run.TEST_EPISODES, workers, seed=archive.TEST_SEED,
        )
        predictions = score(sample, step_size, hashes=True)
        values_path = out / "test_scores.npz"
        temporary = values_path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **predictions)
        temporary.replace(values_path)

    with np.load(values_path, allow_pickle=False) as values, np.load(
        prior_scores, allow_pickle=False,
    ) as reference:
        paired = summarize_pair(values, reference, task)
        stats = metric_table.statistics(values, task)
        reference_stats = metric_table.statistics(reference, task)
    result = {
        "cell": cell, "method": method, "lambda": chosen["lambda"],
        "basis_sha256": chosen["sha256"], "weight_coordinates": coordinates,
        "outer_steps": run.STEPS, "checkpoint_step": selected_step,
        "adaptation_steps": 3, "adaptation_lr_multiplier": step_size,
        "test_episodes": run.TEST_EPISODES, "test_seed": archive.TEST_SEED,
        "test_scores": str(values_path), "archive_reused": reused_archive,
        "test": stats, "reference": reference_stats, "delta_vs_lambda_0.5": paired,
    }
    run.write_json(destination, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=CELLS)
    parser.add_argument("method", choices=("plain", "metric", "reference"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--metric-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.method != "metric":
        finish(args.cell, args.method, args.workers)
    else:
        cell_folder = OUT / args.cell
        selection = json.loads((cell_folder / "selection.json").read_text())
        if not args.metric_only and selection["selected"]["lambda"] != REFERENCE:
            finish(args.cell, "reference", args.workers)
        with (cell_folder / "metric.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            finish(args.cell, "metric", args.workers)
