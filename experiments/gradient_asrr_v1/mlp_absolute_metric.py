"""Meta-learn complete first-layer weights with SignedMerge or MSR factors."""

import argparse
import json
import time

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze

from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target
from .mlp_fixed_start_ablation import ROTATION_DATASETS, ROTATION_DIR


OUT = "absolute_signed_metric"
MSR_OUT = "msr_meta_start"


def coordinate_factor(parameters):
    log_diag = parameters["metric_log_diag"]
    rank = log_diag.size(-1)
    row, col = torch.tril_indices(
        rank, rank, offset=-1, device=log_diag.device,
    )
    factor = torch.diag_embed(log_diag.exp())
    factor[:, row, col] = parameters["metric_lower"]
    return factor


def expand_start(parameters):
    # Adaptation adds a coefficient increment to this reconstructed start.
    basis = parameters["basis"]
    weight = torch.einsum(
        "sbir,sbrh->sibh", basis, parameters["code_start"],
    ).flatten(2)
    if "metric_log_diag" in parameters:
        # W = B c0 + B L delta. Only the increment uses H = L L^T.
        basis = basis @ coordinate_factor(parameters)[:, None]
    return {**parameters, "basis": basis, "weight": weight}


def objective(parameters, rates, sx, sy, qx, qy):
    return model.objective(expand_start(parameters), rates, sx, sy, qx, qy)


def fit(out, basis, spec, batch, valid, device, rates, numeric, *, msr=False,
        name=None, learn_metric=True, within_basis=False):
    compiled = torch.compile(objective, fullgraph=True, dynamic=False)
    models, settings = {}, {}
    if name is None:
        name = "msr" if msr else "signed"
    for lr in rates:
        location = out / f"outer_{lr:g}"
        location.mkdir(exist_ok=True)
        parameters = benchmark.train(
            location / f"{name}.pt", basis, spec, batch, device, compiled,
            outer_lr=lr, coefficient_start=True, train_basis=msr,
            learn_metric=learn_metric, within_basis=within_basis,
        )
        models[lr] = expand_start(parameters)
        settings[lr] = benchmark.select_steps(
            location, name, models[lr], valid, spec, numeric,
        )
    selected = {}
    for shot in map(str, spec.endpoints):
        lr = max(settings, key=lambda a: (
            settings[a][shot]["accuracy"], -settings[a][shot]["ce"],
        ))
        selected[shot] = {**settings[lr][shot], "outer_lr": lr}
    return models, selected


def estimates(candidate, reference, units, spec, *, names):
    _, ordinal = np.unique(units, return_inverse=True)
    n = len(np.unique(ordinal))
    draw = np.random.default_rng(data.SEED + 5).integers(n, size=(10000, n))
    candidate, reference = candidate.astype(np.float64), reference.astype(np.float64)
    candidate_name, reference_name = names
    cases = {
        candidate_name: candidate, reference_name: reference,
        f"{candidate_name}_minus_{reference_name}": candidate - reference,
    }
    views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
    result = {}
    for i, view in enumerate(views):
        result[view] = {}
        for name, value in cases.items():
            value = value.mean(1) if i == 0 else value[:, i - 1]
            grouped = np.stack([value[ordinal == u].mean(0) for u in range(n)])
            result[view][name] = benchmark.estimate(grouped * [100, 1], draw)
    return result


def experiment(dataset, *, msr=False):
    started = time.monotonic()
    base = benchmark.OUT / dataset
    out = base / (MSR_OUT if msr else OUT)
    if (out / "results.json").exists():
        return
    out.mkdir(exist_ok=True)
    reference = base / (OUT if msr else ROTATION_DIR)
    ref = json.loads((reference / "results.json").read_text())
    budgets = (benchmark.META_STEPS, list(target.RATES), target.MAX_EPOCHS)
    if budgets != (ref["outer_steps"], ref["target_full_batch_adam"], ref["target_max_epochs"]):
        raise ValueError("Training budgets differ from the reference")
    diagonal = json.loads((base / "diagonal_metric/results.json").read_text())
    permute_classes = diagonal["meta_class_permutation"]
    device = torch.device("cuda")
    spec = data.DATASETS[dataset]
    raw_source = data.panel(dataset, "train", device)
    raw_valid = data.panel(dataset, "valid", device)
    raw_meta = (data.meta_panel(dataset, benchmark.META_IMAGE_EPISODES, device)
                if permute_classes else raw_source)
    for name, panel in (("source", raw_source), ("meta", raw_meta), ("valid", raw_valid)):
        if benchmark.panel_signature(panel) != ref[f"{name}_panel"]:
            raise ValueError(f"{name} panel differs from the reference")
    if msr:
        with np.load(base / "bases.npz", allow_pickle=False) as archive:
            shape = archive["asrr"].shape
        random = np.random.default_rng(benchmark.RANDOM_SEEDS[0]).standard_normal(shape)
        basis = np.linalg.qr(random, mode="reduced")[0].astype(np.float32)
    else:
        source = conversion.tensors(raw_source, device)
        weights = benchmark.dense_bank(dataset, base, raw_source, source, spec)
        banks, _ = model.bases_from_source(weights, source, spec.layout, spec.rank, data.SEED)
        basis = banks["signed"]
        if benchmark.signature(basis) != ref["basis_sha256"]["signed"]:
            raise ValueError("The signed basis differs from the fixed-start comparison")
        del source, weights, banks
    if basis.shape[-1] != ref["rank"] or spec.layout.hidden * basis.shape[-1] != ref["codes"]:
        raise ValueError("The basis rank or coefficient count differs from the reference")
    protocol = {k: ref[k] for k in (
        "dataset", "layout", "support_per_class", "rank", "codes", "query_per_class",
        "test_episodes", "valid_episodes", "source_panel", "meta_panel", "valid_panel",
        "test_seed_offset", "outer_steps", "outer_adam_grid", "target_full_batch_adam",
        "target_max_epochs", "metric_parameters",
    )}
    protocol.update({
        "basis_sha256": benchmark.signature(basis), "initial_metric": "identity",
        "initial_coefficients": "orthogonal projection of random first-layer weights",
        "learned_start": "coefficients, biases, and head",
        "start_seed": benchmark.START_SEED, "uses_dense_meta_checkpoint": False,
        "gpu": torch.cuda.get_device_name(device),
    })
    if msr:
        protocol.update({
            "input_factors": "learned rectangular factors per site and block",
            "output_factors": "learned square factors per site, initialized to identity",
            "basis_seed": benchmark.RANDOM_SEEDS[0],
            "input_blocks_per_site": basis.shape[1],
            "metric_parameters": int(basis.size + spec.layout.sites * spec.layout.channels**2),
            "reference_metric_parameters": ref["metric_parameters"],
        })
    freeze(out / "protocol.json", protocol)
    valid = conversion.tensors(raw_valid, device)
    batch = benchmark.meta_draws(conversion.tensors(raw_meta, device), spec, device,
                                 permute_classes=permute_classes)
    numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
               torch.compile(target.score, fullgraph=True, dynamic=False))
    models, selected = fit(out, basis, spec, batch, valid, device,
                           ref["outer_adam_grid"], numeric, msr=msr)
    freeze(out / "test_plan.json", selected)
    del batch, valid
    held = data.panel(dataset, "test", device, seed_offset=ref["test_seed_offset"])
    panel_hashes = benchmark.panel_signature(held)
    if panel_hashes != ref["test_panel"]:
        raise ValueError("Test episodes differ from the reference")
    test = conversion.tensors(held, device)
    units = held.units if spec.clustered else np.arange(len(held.units))
    results, raw, convergence = {}, {}, {}
    names = ("msr", "absolute") if msr else ("absolute", "fixed_start")
    archive_name = "absolute" if msr else "signed_metric"
    with np.load(reference / "test_scores.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["records"], held.records)
        np.testing.assert_array_equal(archive["units"], held.units)
        for shot in spec.endpoints:
            sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
            settings = selected[str(shot)]
            p = models[settings["outer_lr"]]
            start = target.initial_state(p, len(sx))
            support, query = target.features(p, sx, qx)
            scores, note = target.fit(
                start, support, sy, query, qy, p["output_map"],
                2 if spec.augmented else 1, settings["rate"], numeric,
                selected_epoch=settings["epoch"],
            )
            results[shot] = estimates(scores, archive[f"s{shot}_{archive_name}"], units, spec,
                                      names=names)
            raw[f"s{shot}_{names[0]}"] = scores
            convergence[shot] = note
            print(dataset, "test", shot, results[shot]["mean"], flush=True)
    np.savez_compressed(out / "test_scores.npz", units=held.units, records=held.records, **raw)
    run.write_json(out / "results.json", {
        **protocol, "test_panel": panel_hashes, "selection": selected,
        "convergence": convergence, "test": results, "seconds": time.monotonic() - started,
    })


def table(*, msr=False):
    directory = MSR_OUT if msr else OUT
    paths = [benchmark.OUT / name / directory / "results.json" for name in ROTATION_DATASETS]
    if not all(path.exists() for path in paths):
        return
    results = [json.loads(path.read_text()) for path in paths]
    rows = [
        {"dataset": r["dataset"], "support_per_class": int(shot),
         "support_total": int(shot) * r["layout"][-1], "basis_rank": r["rank"],
         "coefficients": r["codes"], "test_episodes": r["test_episodes"], "test": estimates}
        for r in results for shot, estimates in r["test"].items()
    ]
    path = "table_msr_vs_absolute_signed_metric.json" if msr else "table_absolute_signed_metric.json"
    baseline = ("unrotated SignedMerge with a learned metric and a coefficient start" if msr else
                "unrotated SignedMerge with a learned metric and a frozen Dense start")
    run.write_json(benchmark.OUT / path, {
        "gpu": results[0]["gpu"], "gpu_count_per_dataset": 1,
        "outer_steps": benchmark.META_STEPS, "outer_adam_grid": results[0]["outer_adam_grid"],
        "baseline": baseline,
        "paired_bootstrap_repeats": 10000,
        "wall_seconds_dataset_processes": sum(r["seconds"] for r in results),
        "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=ROTATION_DATASETS)
    parser.add_argument("--msr", action="store_true", help="learn the input factors directly")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        parser.error("Expose one GPU for the comparison")
    experiment(args.dataset, msr=args.msr)
    table(msr=args.msr)
