"""Evaluate intermediate MLP support sizes using the matched table fits."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze

from . import metric_benchmark_data as conversion
from . import mlp_absolute_metric as absolute
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target
from . import mlp_three_methods as previous


OUT = Path("artifacts/mlp_support_curves_2026-12-06")
MIDDLE_SHOTS = {
    "mnist_torus": (5, 50),
    "aug_omniglot": (5, 10),
    "fc100": (50, 200),
    "aug_miniimagenet": (50, 200),
    "har": (3, 8),
    "wisdm": (5, 10),
}
METHODS = ("asrr", "asrr_metric", "msr")


def load_model(path, basis, device):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["steps"] != benchmark.META_STEPS or not saved["coefficient_start"]:
        raise ValueError(f"Unexpected training protocol in {path}")
    p = {name: value.to(device) for name, value in saved["parameters"].items()}
    if basis is not None:
        if saved["basis_sha256"] != benchmark.signature(basis):
            raise ValueError(f"The stored basis differs at {path}")
        p["basis"] = torch.as_tensor(basis, device=device)
    return absolute.expand_start(p)


def setup(dataset, out, spec, valid, reference, device, numeric):
    case = previous.OUT / dataset
    base = benchmark.OUT / dataset
    with np.load(base / "bases.npz", allow_pickle=False) as archive:
        basis = archive["asrr"]
    if benchmark.signature(basis) != reference["asrr_basis_sha256"]:
        raise ValueError("The aSRR basis differs from the endpoint results")
    asrr = previous.fresh_asrr(basis, spec.layout, device)
    models = {"asrr": {None: asrr}}
    settings = {
        "asrr": benchmark.select_steps(out, "asrr", asrr, valid, spec, numeric),
    }
    torus = dataset == "mnist_torus"
    paths = {
        "asrr_metric": (
            (case / "absolute", "signed.pt") if torus else
            (case / "asrr_metric", "asrr_metric.pt")
        ),
        "msr": (case / "msr" if torus else base / absolute.MSR_OUT, "msr.pt"),
    }
    for name, (root, file) in paths.items():
        models[name], valid_scores = {}, {}
        for lr in reference["outer_adam_grid"]:
            directory = out / name / f"outer_{lr:g}"
            directory.mkdir(parents=True, exist_ok=True)
            models[name][lr] = load_model(
                root / f"outer_{lr:g}" / file,
                basis if name == "asrr_metric" else None, device,
            )
            valid_scores[lr] = benchmark.select_steps(
                directory, name, models[name][lr], valid, spec, numeric,
            )
        settings[name] = {}
        for shot in map(str, spec.endpoints):
            lr = max(valid_scores, key=lambda rate: (
                valid_scores[rate][shot]["accuracy"],
                -valid_scores[rate][shot]["ce"],
            ))
            settings[name][shot] = {**valid_scores[lr][shot], "outer_lr": lr}
    return models, settings


def score_dataset(dataset):
    out = OUT / dataset
    if (out / "results.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    spec = replace(data.DATASETS[dataset], endpoints=MIDDLE_SHOTS[dataset])
    case = previous.OUT / dataset
    reference = json.loads((case / "results.json").read_text())
    baseline = "tuned_outer" if dataset == "mnist_torus" else absolute.OUT
    base = benchmark.OUT / dataset
    prior = json.loads((base / baseline / "results.json").read_text())
    raw_valid = data.panel(dataset, "valid", device)
    if benchmark.panel_signature(raw_valid) != prior["valid_panel"]:
        raise ValueError("Valid episodes differ from the endpoint results")
    if (list(target.RATES) != reference["target_full_batch_adam"] or
            target.MAX_EPOCHS != reference["target_max_epochs"]):
        raise ValueError("The target training budget differs")
    valid = conversion.tensors(raw_valid, device)
    numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
               torch.compile(target.score, fullgraph=True, dynamic=False))
    models, selected = setup(dataset, out, spec, valid, reference, device, numeric)
    freeze(out / "test_plan.json", selected)
    held = data.panel(dataset, "test", device,
                      seed_offset=reference["test_seed_offset"])
    if benchmark.panel_signature(held) != reference["test_panel"]:
        raise ValueError("Test episodes differ from the endpoint results")
    test = conversion.tensors(held, device)
    units = held.units if spec.clustered else np.arange(len(held.units))
    _, ordinal = np.unique(units, return_inverse=True)
    count = int(ordinal.max()) + 1
    draw = np.random.default_rng(data.SEED + 5).integers(count, size=(10000, count))
    results, raw = {}, {}
    views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
        scores = {}
        for name in METHODS:
            choice = selected[name][str(shot)]
            values, _ = previous.fit_test(
                models[name][choice.get("outer_lr")], choice,
                sx, sy, qx, qy, spec, numeric,
            )
            scores[name] = values.astype(np.float64)
            raw[f"s{shot}_{name}"] = values
        results[shot] = {}
        for i, view in enumerate(views):
            results[shot][view] = {}
            for name, values in scores.items():
                values = values.mean(1) if i == 0 else values[:, i - 1]
                grouped = np.stack([values[ordinal == j].mean(0) for j in range(count)])
                results[shot][view][name] = benchmark.estimate(grouped * [100, 1], draw)
        print(dataset, shot * spec.layout.outputs, {
            name: values["accuracy_pct"]["mean"]
            for name, values in results[shot]["mean"].items()
        }, flush=True)
    np.savez_compressed(out / "test_scores.npz", records=held.records,
                        units=held.units, **raw)
    run.write_json(out / "results.json", {
        "dataset": dataset, "test": results, "test_panel": reference["test_panel"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(MIDDLE_SHOTS))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU per process")
    with torch._dynamo.config.patch(recompile_limit=32):
        score_dataset(args.dataset)
