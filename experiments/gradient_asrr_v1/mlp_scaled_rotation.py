"""Compare scaled and analytic rotations on the matched WISDM episodes."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze

from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_absolute_metric as metric
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target
from . import mlp_support_curves as curves
from . import mlp_three_methods as matched


DATASET = "wisdm"
OUT = Path("artifacts/mlp_scaled_rotation_2026-12-06") / DATASET
METHODS = ("asrr", "asrr_metric")


def scaled_basis(base, raw_source, source, spec, old_hash):
    grid = json.loads((base / "basis_selection.json").read_text())["grid"]
    candidates = ["signed", *(f"scale_{v:g}" for v in benchmark.SCALES[1:])]
    winner = max(
        candidates, key=lambda a: (grid[a]["accuracy"], -grid[a]["ce"]),
    )
    scale = 0.0 if winner == "signed" else float(winner.removeprefix("scale_"))
    with np.load(base / "dense_sources.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["records"], raw_source.records)
        weights = archive["parameters"]
    bases, residuals = model.bases_from_source(
        weights, source, spec.layout, spec.rank, data.SEED,
    )
    if benchmark.signature(bases["rot_analytic"]) != old_hash:
        raise ValueError("The source fits do not reproduce the archived basis")
    groups, guide = bases["signed"], bases["stat"]
    basis = np.empty_like(groups)
    for site, block in np.ndindex(residuals.shape):
        basis[site, block] = model.rotate(
            groups[site, block], guide[site, block], residuals[site, block],
            scale,
        )
    orthogonality = np.max(np.abs(basis.mT @ basis - np.eye(spec.rank)))
    movement = np.linalg.norm(
        basis @ basis.mT - groups @ groups.mT, ord=2, axis=(-2, -1),
    )
    bound = np.pi / 2 * scale * residuals
    if orthogonality > 1e-5 or np.any(movement > bound + 1e-5):
        raise ValueError("The scaled rotation violates its projector bound")
    return basis, {
        "lambda": scale, "validation": grid[winner],
        "analytic_validation": grid["analytic"],
        "max_orthogonality_error": float(orthogonality),
        "max_projector_distance": float(movement.max()),
    }


def archived_scores(held):
    case = matched.OUT / DATASET
    scores = {}
    for folder in (case, case / "asrr_metric", curves.OUT / DATASET):
        path = folder / "test_scores.npz"
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["records"], held.records)
            np.testing.assert_array_equal(archive["units"], held.units)
            scores.update({
                key: archive[key] for key in archive if key.startswith("s")
            })
    return scores


def experiment():
    if (OUT / "results.json").exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    base = benchmark.OUT / DATASET
    case = matched.OUT / DATASET
    old = json.loads((case / "results.json").read_text())
    reference = json.loads((base / metric.OUT / "results.json").read_text())
    original = data.DATASETS[DATASET]
    first, last = original.endpoints
    shots = (first, *curves.MIDDLE_SHOTS[DATASET], last)
    spec = replace(original, endpoints=shots)
    budget = (benchmark.META_STEPS, list(target.RATES), target.MAX_EPOCHS)
    prior_budget = (old["outer_steps"], old["target_full_batch_adam"],
                    old["target_max_epochs"])
    if budget != prior_budget:
        raise ValueError("The training budget differs from the archived fits")
    raw_source = data.panel(DATASET, "train", device)
    signature = benchmark.panel_signature(raw_source)
    if not signature == reference["source_panel"] == reference["meta_panel"]:
        raise ValueError("The train episodes differ from the archive")
    source = conversion.tensors(raw_source, device)
    old_hash = old["asrr_basis_sha256"]
    basis, rotation = scaled_basis(base, raw_source, source, spec, old_hash)
    freeze(OUT / "protocol.json", {
        "dataset": DATASET, "shots_per_class": list(shots),
        "rotation": rotation,
        "rank": spec.rank, "codes": spec.layout.hidden * spec.rank,
        "basis_sha256": benchmark.signature(basis), "analytic_sha256": old_hash,
        "source_panel": signature, "valid_panel": reference["valid_panel"],
        "test_panel": old["test_panel"], "outer_steps": benchmark.META_STEPS,
        "outer_adam_grid": old["outer_adam_grid"],
        "target_adam_grid": list(target.RATES),
        "target_max_epochs": target.MAX_EPOCHS,
    })
    np.savez_compressed(OUT / "basis.npz", asrr=basis)
    print("WISDM rotation", rotation, flush=True)
    raw_valid = data.panel(DATASET, "valid", device)
    if benchmark.panel_signature(raw_valid) != reference["valid_panel"]:
        raise ValueError("The valid episodes differ from the archive")
    valid = conversion.tensors(raw_valid, device)
    numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
               torch.compile(target.score, fullgraph=True, dynamic=False))
    plain = matched.fresh_asrr(basis, spec.layout, device)
    settings = {
        "asrr": benchmark.select_steps(OUT, "asrr", plain, valid, spec, numeric),
    }
    batch = benchmark.meta_draws(source, spec, device, permute_classes=False)
    models, settings["asrr_metric"] = metric.fit(
        OUT, basis, spec, batch, valid, device, old["outer_adam_grid"],
        numeric, name="asrr_metric",
    )
    freeze(OUT / "test_plan.json", settings)

    held = data.panel(
        DATASET, "test", device, seed_offset=old["test_seed_offset"],
    )
    if benchmark.panel_signature(held) != old["test_panel"]:
        raise ValueError("The test episodes differ from the archive")
    prior = archived_scores(held)
    test = conversion.tensors(held, device)
    results, raw = {}, {}
    for shot in shots:
        sx, sy, qx, qy = conversion.support_prefix(
            test, spec.layout.outputs, shot,
        )
        results[shot] = {}
        for name in METHODS:
            setting = settings[name][str(shot)]
            parameters = (
                plain if name == "asrr" else models[setting["outer_lr"]]
            )
            values, _ = matched.fit_test(
                parameters, setting, sx, sy, qx, qy, spec, numeric,
            )
            key = f"s{shot}_{name}"
            raw[key] = values
            scores = metric.estimates(values, prior[key], held.units, spec,
                                      names=("scaled", "analytic"))["mean"]
            results[shot][name] = scores
            print(
                shot, name, scores["scaled"]["accuracy_pct"],
                "scaled minus analytic",
                scores["scaled_minus_analytic"]["accuracy_pct"], flush=True,
            )
    np.savez_compressed(OUT / "test_scores.npz", records=held.records,
                        units=held.units, **raw)
    run.write_json(OUT / "results.json", {
        "rotation": rotation, "test": results,
    })


if __name__ == "__main__":
    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU")
    with torch._dynamo.config.patch(recompile_limit=32):
        experiment()
