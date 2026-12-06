"""Report the paper's aSRR row and compare its methods on matched MLP panels."""

import argparse
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze
from experiments.real_group_transfer_v1.optimization import initialization

from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_absolute_metric as absolute
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target


DATASETS = ("mnist_torus", *absolute.ROTATION_DATASETS)
OUT = Path("artifacts/mlp_three_methods_2026-12-06")
PAPER = Path("paper/sections/transfer_classification_results.tex")


def paper_row():
    line = next(line for line in PAPER.read_text().splitlines()
                if line.startswith("aSRR~"))
    values = [float(value) for value in re.findall(r"\d+\.\d{2}", line)]
    return dict(zip(DATASETS, zip(values[::2], values[1::2]), strict=True))


def fresh_asrr(basis, layout, device):
    sites, blocks, inputs, rank = basis.shape
    size = layout.hidden * rank
    state = initialization(layout, size, 1, 1, device, benchmark.START_SEED)
    state = state.detach().flatten()
    tail = torch.cat((state.new_zeros(layout.connections), state[size:]))
    p, _ = model.initial(layout, torch.as_tensor(basis, device=device), tail,
                         False, fixed_start=True, diagonal_metric=True)
    codes = state[:size].reshape(sites, blocks, rank, -1)
    p["code_start"] = codes * math.sqrt(inputs / rank)
    return absolute.expand_start(p)


def meta_batches(dataset, spec, ref, device, *, permute):
    source = data.panel(dataset, "train", device)
    meta = (data.meta_panel(dataset, benchmark.META_IMAGE_EPISODES, device)
            if permute else source)
    for key, panel in (("source", source), ("meta", meta)):
        if benchmark.panel_signature(panel) != ref[f"{key}_panel"]:
            raise ValueError(f"The {key} panel differs from the matched table")
    return benchmark.meta_draws(conversion.tensors(meta, device), spec, device,
                                permute_classes=permute)


def fit_missing(out, dataset, basis, spec, valid, ref, device, numeric):
    batch = meta_batches(dataset, spec, ref, device,
                         permute=ref["meta_class_permutation"])
    seed = benchmark.RANDOM_SEEDS[0]
    draws = np.random.default_rng(seed).standard_normal(basis.shape)
    qr = np.linalg.qr(draws, mode="reduced")[0].astype(np.float32)
    fitted = {}
    for name, array in (("absolute", basis), ("msr", qr)):
        location = out / name
        location.mkdir(exist_ok=True)
        fitted[name] = absolute.fit(
            location, array, spec, batch, valid, device, ref["outer_adam_grid"],
            numeric, msr=(name == "msr"),
        )
    return fitted


def fit_test(parameters, settings, sx, sy, qx, qy, spec, numeric):
    start = target.initial_state(parameters, len(sx))
    support, query = target.features(parameters, sx, qx)
    return target.fit(
        start, support, sy, query, qy, parameters["output_map"],
        2 if spec.augmented else 1, settings["rate"], numeric,
        selected_epoch=settings["epoch"],
    )


def archive_scores(base, directory, name, held, hashes, spec):
    path = base / directory
    results = json.loads((path / "results.json").read_text())
    if results["test_panel"] != hashes or results["rank"] != spec.rank:
        raise ValueError(f"The archived {name} scores use another panel or rank")
    with np.load(path / "test_scores.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["records"], held.records)
        np.testing.assert_array_equal(archive["units"], held.units)
        return {shot: archive[f"s{shot}_{name}"] for shot in spec.endpoints}


def estimates(scores, units, spec):
    _, ordinal = np.unique(units, return_inverse=True)
    n = int(ordinal.max()) + 1
    draw = np.random.default_rng(data.SEED + 5).integers(n, size=(10000, n))
    pairs = (("absolute", "asrr"), ("msr", "asrr"), ("absolute", "msr"))
    if "asrr_metric" in scores:
        pairs += tuple(("asrr_metric", other) for other in ("asrr", "absolute", "msr"))
    values = {name: score.astype(np.float64) for name, score in scores.items()}
    contrasts = {f"{a}_minus_{b}": values[a] - values[b] for a, b in pairs}
    views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
    result = {}
    for i, view in enumerate(views):
        result[view] = {}
        for name, metric in {**values, **contrasts}.items():
            per_episode = metric.mean(1) if i == 0 else metric[:, i - 1]
            by_unit = np.stack([per_episode[ordinal == u].mean(0) for u in range(n)])
            result[view][name] = benchmark.estimate(by_unit * [100, 1], draw)
    return result


def experiment(dataset):
    started = time.monotonic()
    out = OUT / dataset
    if (out / "results.json").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    base = benchmark.OUT / dataset
    missing = dataset == "mnist_torus"
    reference = "tuned_outer" if missing else absolute.OUT
    ref = json.loads((base / reference / "results.json").read_text())
    spec = data.DATASETS[dataset]
    device = torch.device("cuda")
    with np.load(base / "bases.npz", allow_pickle=False) as archive:
        basis = archive["asrr"]
    rule = json.loads((base / "basis_selection.json").read_text())["chosen"]
    if missing and rule != "signed":
        raise ValueError("The missing metric row needs the unrotated basis")
    if (basis.shape[-1] != ref["rank"] or
            spec.layout.hidden * basis.shape[-1] != ref["codes"]):
        raise ValueError("The coefficient budget differs from the reference")
    if (benchmark.META_STEPS != ref["outer_steps"] or
            list(target.RATES) != ref["target_full_batch_adam"] or
            target.MAX_EPOCHS != ref["target_max_epochs"]):
        raise ValueError("The training budget differs from the reference")
    protocol = {key: ref[key] for key in (
        "dataset", "layout", "rank", "codes", "support_per_class", "test_episodes",
        "valid_episodes", "outer_adam_grid", "outer_steps", "target_full_batch_adam",
        "target_max_epochs", "test_seed_offset",
    )}
    protocol.update({
        "asrr_basis_rule": rule, "asrr_basis_sha256": benchmark.signature(basis),
        "asrr_start": "fresh numerical coefficients, head and biases",
        "meta_rows_reused": not missing, "gpu": torch.cuda.get_device_name(device),
    })
    freeze(out / "protocol.json", protocol)
    raw_valid = data.panel(dataset, "valid", device)
    if benchmark.panel_signature(raw_valid) != ref["valid_panel"]:
        raise ValueError("Valid episodes differ from the matched table")
    valid = conversion.tensors(raw_valid, device)
    numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
               torch.compile(target.score, fullgraph=True, dynamic=False))
    model_asrr = fresh_asrr(basis, spec.layout, device)
    settings = benchmark.select_steps(out, "asrr", model_asrr, valid, spec, numeric)
    fitted = fit_missing(out, dataset, basis, spec, valid, ref, device, numeric) if missing else {}
    freeze(out / "test_plan.json", {"asrr": settings, **{
        name: selection for name, (_, selection) in fitted.items()
    }})
    del valid, raw_valid
    held = data.panel(dataset, "test", device, seed_offset=ref["test_seed_offset"])
    hashes = benchmark.panel_signature(held)
    if hashes != ref["test_panel"]:
        raise ValueError("Test episodes differ from the matched table")
    test = conversion.tensors(held, device)
    archived = {} if missing else {
        name: archive_scores(base, directory, name, held, hashes, spec)
        for name, directory in (("absolute", absolute.OUT), ("msr", absolute.MSR_OUT))
    }
    units = held.units if spec.clustered else np.arange(len(held.units))
    result, raw, convergence = {}, {}, {}
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
        scores = {name: values[shot] for name, values in archived.items()}
        convergence[shot] = {}
        scores["asrr"], convergence[shot]["asrr"] = fit_test(
            model_asrr, settings[str(shot)], sx, sy, qx, qy, spec, numeric,
        )
        for name, (models, selection) in fitted.items():
            chosen = selection[str(shot)]
            scores[name], convergence[shot][name] = fit_test(
                models[chosen["outer_lr"]], chosen, sx, sy, qx, qy, spec, numeric,
            )
        result[shot] = estimates(scores, units, spec)
        raw.update({f"s{shot}_{name}": value for name, value in scores.items()})
        print(dataset, "test", shot, {name: row["accuracy_pct"]["mean"]
              for name, row in result[shot]["mean"].items()}, flush=True)
    np.savez_compressed(out / "test_scores.npz", units=held.units,
                        records=held.records, **raw)
    run.write_json(out / "results.json", {
        **protocol, "test_panel": hashes, "test": result, "convergence": convergence,
        "seconds": time.monotonic() - started,
    })


def table():
    source = paper_row()
    rows = []
    for dataset in DATASETS:
        result = json.loads((OUT / dataset / "results.json").read_text())
        for shot, accuracy in zip(result["support_per_class"], source[dataset], strict=True):
            rows.append({
                "dataset": dataset, "support_total": shot * result["layout"][-1],
                "support_per_class": shot, "coefficients": result["codes"],
                "test_episodes": result["test_episodes"], "asrr_paper_accuracy": accuracy,
                "matched_panel": result["test"][str(shot)],
            })
    run.write_json(OUT / "table.json", {"asrr_paper_source": str(PAPER), "rows": rows})


def fit_asrr_metric(out, dataset, spec, reference, device, numeric):
    base = benchmark.OUT / dataset
    meta = json.loads((base / absolute.OUT / "results.json").read_text())
    for key in ("rank", "codes", "test_panel", "outer_steps", "outer_adam_grid",
                "target_full_batch_adam", "target_max_epochs"):
        if meta[key] != reference[key]:
            raise ValueError(f"The metric protocol differs in {key}")
    with np.load(base / "bases.npz", allow_pickle=False) as archive:
        basis = archive["asrr"]
    if benchmark.signature(basis) != reference["asrr_basis_sha256"]:
        raise ValueError("The basis differs from the existing aSRR row")
    raw_valid = data.panel(dataset, "valid", device)
    if benchmark.panel_signature(raw_valid) != meta["valid_panel"]:
        raise ValueError("The valid episodes differ from the reference")
    valid = conversion.tensors(raw_valid, device)
    diagonal = json.loads((base / "diagonal_metric/results.json").read_text())
    batch = meta_batches(dataset, spec, meta, device,
                         permute=diagonal["meta_class_permutation"])
    models, selected = absolute.fit(
        out, basis, spec, batch, valid, device, meta["outer_adam_grid"], numeric,
        name="asrr_metric",
    )
    freeze(out / "test_plan.json", selected)
    return models, selected


def metric_experiment(dataset):
    started = time.monotonic()
    case = OUT / dataset
    out = case / "asrr_metric"
    if (out / "results.json").exists():
        return
    out.mkdir(exist_ok=True)
    reference = json.loads((case / "results.json").read_text())
    spec = data.DATASETS[dataset]
    reuse = reference["asrr_basis_rule"] == "signed"
    if not reuse:
        device = torch.device("cuda")
        numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
                   torch.compile(target.score, fullgraph=True, dynamic=False))
        models, selected = fit_asrr_metric(out, dataset, spec, reference, device, numeric)
        held = data.panel(dataset, "test", device,
                          seed_offset=reference["test_seed_offset"])
        if benchmark.panel_signature(held) != reference["test_panel"]:
            raise ValueError("The test episodes differ from the reference")
        test = conversion.tensors(held, device)
    result, raw, convergence = {}, {}, {}
    with np.load(case / "test_scores.npz", allow_pickle=False) as archive:
        if not reuse:
            np.testing.assert_array_equal(archive["records"], held.records)
            np.testing.assert_array_equal(archive["units"], held.units)
        units, records = archive["units"], archive["records"]
        paired_units = units if spec.clustered else np.arange(len(units))
        for shot in spec.endpoints:
            scores = {name: archive[f"s{shot}_{name}"]
                      for name in ("asrr", "absolute", "msr")}
            if reuse:
                scores["asrr_metric"] = scores["absolute"]
            else:
                sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
                choice = selected[str(shot)]
                scores["asrr_metric"], convergence[shot] = fit_test(
                    models[choice["outer_lr"]], choice, sx, sy, qx, qy, spec, numeric,
                )
            result[shot] = estimates(scores, paired_units, spec)
            raw[f"s{shot}_asrr_metric"] = scores["asrr_metric"]
            print(dataset, "aSRR + metric", shot,
                  result[shot]["mean"]["asrr_metric"], flush=True)
    np.savez_compressed(out / "test_scores.npz", units=units, records=records, **raw)
    run.write_json(out / "results.json", {
        "dataset": dataset, "basis_sha256": reference["asrr_basis_sha256"],
        "rotation_rule": reference["asrr_basis_rule"], "reuses_unrotated": reuse,
        "rank": reference["rank"], "codes": reference["codes"],
        "test_panel": reference["test_panel"], "test": result,
        "convergence": convergence, "seconds": time.monotonic() - started,
    })


def table_with_metric():
    source = json.loads((OUT / "table.json").read_text())["rows"]
    results = {dataset: json.loads(
        (OUT / dataset / "asrr_metric/results.json").read_text(),
    ) for dataset in DATASETS}
    rows = []
    for previous in source:
        row = {key: previous[key] for key in (
            "dataset", "support_total", "support_per_class", "coefficients", "test_episodes",
        )}
        case = results[row["dataset"]]
        row["rotation_rule"] = case["rotation_rule"]
        row["test"] = case["test"][str(row["support_per_class"])]
        rows.append(row)
    run.write_json(OUT / "table_with_metric.json", {"rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=DATASETS)
    parser.add_argument("--asrr-metric", action="store_true",
                        help="add the learned-metric variant of aSRR")
    args = parser.parse_args()
    if args.dataset is None:
        if args.asrr_metric:
            table_with_metric()
        else:
            table()
    else:
        if torch.cuda.device_count() != 1:
            parser.error("Expose one GPU per process")
        # Fixed identity and learned output maps use separate compiled graphs.
        with torch._dynamo.config.patch(recompile_limit=32):
            if args.asrr_metric:
                metric_experiment(args.dataset)
            else:
                experiment(args.dataset)
