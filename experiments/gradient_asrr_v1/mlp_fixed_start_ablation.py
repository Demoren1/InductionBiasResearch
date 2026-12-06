"""Compare basis, metric, and rotation on the same frozen dense MLP start."""

import argparse
from functools import partial
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze

from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target


ROTATION_DATASETS = ("aug_omniglot", "fc100", "aug_miniimagenet", "har", "wisdm")
ROTATION_DIR = "fixed_start_rotation_ablation"


def learn_start(out, spec, batch, validation, device, rates):
    path = out / "dense_common_start.pt"
    if path.exists():
        return torch.load(path, weights_only=True, map_location="cpu")
    objective = torch.compile(model.objective, fullgraph=True, dynamic=False)
    predict = torch.compile(partial(model.meta_logits, steps=1, scale=1.0),
                            fullgraph=True, dynamic=False)
    sx, sy, qx, qy = conversion.support_prefix(
        validation, spec.layout.outputs, spec.endpoints[0],
    )
    candidates = {}
    for lr in rates:
        trial = out / f"dense_outer_{lr:g}.pt"
        p = benchmark.train(trial, None, spec, batch, device, objective, outer_lr=lr)
        rates_cpu = torch.load(trial, weights_only=True, map_location="cpu")["rates"]
        with torch.no_grad():
            logits = predict(p, rates_cpu.to(device), sx, sy, qx)
            values = {
                "accuracy": float(logits.argmax(-1).eq(qy).float().mean()),
                "ce": float(F.cross_entropy(logits.flatten(0, 1), qy.flatten())),
            }
        flat = torch.cat([p[key].flatten() for key in model.START_PARAMETERS]).cpu()
        candidates[lr] = (flat, rates_cpu, values)
        print("dense valid", lr, values, flush=True)
    lr = max(candidates, key=lambda a: (
        candidates[a][2]["accuracy"], -candidates[a][2]["ce"],
    ))
    flat, rates_cpu, _ = candidates[lr]
    anchor = {
        "state": flat, "rates": rates_cpu, "outer_lr": lr,
        "valid": {rate: trial[2] for rate, trial in candidates.items()},
        "sha256": benchmark.signature(torch.cat((flat, rates_cpu)).numpy()),
    }
    run.save_state(path, **anchor)
    return anchor


def fit_variants(out, banks, anchor, spec, batch, valid, device, rates, *,
                 rotation=False):
    numeric = (
        torch.compile(target.adam_step, fullgraph=True, dynamic=False),
        torch.compile(target.score, fullgraph=True, dynamic=False),
    )
    fixed_objective = torch.compile(partial(model.objective, fixed_start=True),
                                    fullgraph=True, dynamic=False)
    mode = "metric" if rotation else "diagonal"
    locations = {lr: out / f"{mode}_outer_{lr:g}" for lr in rates}
    for location in locations.values():
        location.mkdir(exist_ok=True)
    if not rotation:
        identity = out / "identity"
        identity.mkdir(exist_ok=True)
        start = anchor["state"].to(device)
    fitted, chosen = {}, {}
    for name, array in banks.items():
        if not rotation:
            p, _ = model.initial(spec.layout, torch.as_tensor(array, device=device),
                                 start, False, fixed_start=True, diagonal_metric=True)
            tag = f"{name}_identity"
            fitted[tag] = {None: p}
            chosen[tag] = benchmark.select_steps(
                identity, name, p, valid, spec, numeric, fixed_start=True,
            )
        tag = f"{name}_{mode}"
        fitted[tag], candidates = {}, {}
        for lr, location in locations.items():
            p = benchmark.train(location / f"{name}.pt", array, spec, batch, device,
                                fixed_objective, outer_lr=lr, diagonal_metric=not rotation,
                                anchor=anchor)
            fitted[tag][lr] = p
            candidates[lr] = benchmark.select_steps(
                location, name, p, valid, spec, numeric, fixed_start=True,
            )
        chosen[tag] = {}
        for shot in map(str, spec.endpoints):
            rows = {lr: settings[shot] for lr, settings in candidates.items()}
            lr = max(rows, key=lambda a: (rows[a]["accuracy"], -rows[a]["ce"]))
            chosen[tag][shot] = {**rows[lr], "outer_lr": lr}
    return fitted, chosen, numeric


@torch.no_grad()
def evaluate(fitted, chosen, spec, test, numeric, anchor, device):
    scores, convergence = {}, {}
    dense, _ = model.initial(spec.layout, None, anchor["state"].to(device), False,
                             fixed_start=True)
    for candidates in fitted.values():
        for p in candidates.values():
            if any(not torch.equal(p[key], dense[key])
                   for key in model.START_PARAMETERS):
                raise ValueError("A candidate changed the frozen dense start")
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
        reference = None
        scores[shot], convergence[shot] = {}, {}
        for tag, candidates in fitted.items():
            settings = chosen[tag][str(shot)]
            p = candidates[settings.get("outer_lr")]
            state = target.initial_state(p, len(sx))
            support, query = target.features(p, sx, qx, fixed_start=True)
            zero = model.correction_logits(state, *query, p["output_map"])
            if reference is None:
                reference = zero
            elif not torch.equal(zero, reference):
                raise ValueError(f"Zero-step logits changed for {tag} at {shot} shots")
            values, notes = target.fit(
                state, support, sy, query, qy, p["output_map"],
                2 if spec.augmented else 1, settings["rate"], numeric,
                selected_epoch=settings["epoch"],
            )
            scores[shot][tag], convergence[shot][tag] = values, notes
            print(tag, "test", shot, notes, flush=True)
    return scores, convergence


def summarize(scores, units, spec, *, rotation=False):
    _, ordinal = np.unique(units, return_inverse=True)
    n = len(np.unique(ordinal))
    draw = np.random.default_rng(data.SEED + 5).integers(n, size=(10000, n))
    results = {}
    for shot, rows in scores.items():
        if rotation:
            cells = {name: values.astype(np.float64) for name, values in rows.items()}
            contrasts = {
                "rotated_minus_signed": cells["rotated_metric"] - cells["signed_metric"],
            }
        else:
            ai, ad = (rows[f"asrr_{mode}"].astype(np.float64)
                      for mode in ("identity", "diagonal"))
            ri, rd = (np.mean([rows[f"random_{i}_{mode}"]
                               for i in range(len(benchmark.RANDOM_SEEDS))],
                              axis=0, dtype=np.float64)
                      for mode in ("identity", "diagonal"))
            cells = {"asrr_identity": ai, "asrr_diagonal": ad,
                     "random_identity": ri, "random_diagonal": rd}
            contrasts = {
                "basis_identity": ai - ri, "basis_diagonal": ad - rd,
                "metric_asrr": ad - ai, "metric_random": rd - ri,
                "interaction": (ad - ai) - (rd - ri),
            }
        views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
        results[shot] = {}
        for j, view in enumerate(views):
            result = {}
            for name, value in {**cells, **contrasts}.items():
                value = value.mean(1) if j == 0 else value[:, j - 1]
                blocked = np.stack([value[ordinal == u].mean(0) for u in range(n)])
                result[name] = benchmark.estimate(blocked * [100, 1], draw)
            results[shot][view] = result
    return results


def rotation_banks(base, spec, raw_source, archived, device):
    rule = json.loads((base / "basis_selection.json").read_text())["chosen"]
    if rule == "signed":
        raise ValueError("The previous table selected an unrotated basis")
    source = conversion.tensors(raw_source, device)
    weights = benchmark.dense_bank(base.name, base, raw_source, source, spec)
    candidates = benchmark.rotated_candidates(weights, source, spec)
    np.testing.assert_allclose(candidates[rule], archived, atol=2e-6, rtol=2e-6)
    return {"signed": candidates["signed"], "rotated": archived}, rule


def experiment(dataset, *, rotation=False):
    started = time.monotonic()
    base = benchmark.OUT / dataset
    fixed = base / "fixed_start_ablation"
    out = base / ROTATION_DIR if rotation else fixed
    if (out / "results.json").exists():
        return
    out.mkdir(exist_ok=True)
    ref = json.loads((base / "diagonal_metric/results.json").read_text())
    rates = ref["outer_adam_grid"]
    device = torch.device("cuda")
    spec = data.DATASETS[dataset]
    raw_source = data.panel(dataset, "train", device)
    raw_valid = data.panel(dataset, "valid", device)
    raw_meta = (data.meta_panel(dataset, benchmark.META_IMAGE_EPISODES, device)
                if ref["meta_class_permutation"] else raw_source)
    for name, panel in (("source", raw_source), ("meta", raw_meta), ("valid", raw_valid)):
        if benchmark.panel_signature(panel) != ref[f"{name}_panel"]:
            raise ValueError(f"{name} panel differs from the reference")
    with np.load(base / "bases.npz", allow_pickle=False) as archive:
        banks = dict(archive)
    if {key: benchmark.signature(b) for key, b in banks.items()} != ref["basis_sha256"]:
        raise ValueError("The basis bank differs from the reference")
    if rotation:
        banks, rotation_rule = rotation_banks(base, spec, raw_source, banks["asrr"], device)
    valid = conversion.tensors(raw_valid, device)
    batch = benchmark.meta_draws(
        conversion.tensors(raw_meta, device), spec, device,
        permute_classes=ref["meta_class_permutation"],
    )
    anchor = learn_start(fixed, spec, batch, valid, device, rates)
    protocol = {
        key: ref[key] for key in (
            "dataset", "layout", "support_per_class", "query_per_class", "codes",
            "rank", "valid_episodes", "test_episodes", "random_basis_seeds",
            "basis_sha256", "outer_steps", "outer_adam_grid", "meta_batch",
            "meta_support", "target_full_batch_adam", "target_max_epochs",
            "source_panel", "meta_panel", "valid_panel", "test_seed_offset",
            "metric_parameters",
        )
    }
    protocol.update({
        "start_sha256": anchor["sha256"], "dense_outer_lr": anchor["outer_lr"],
        "dense_valid": anchor["valid"], "fixed_inner_rates": anchor["rates"].exp().tolist(),
    })
    if rotation:
        frozen = json.loads((fixed / "protocol.json").read_text())
        if anchor["sha256"] != frozen["start_sha256"]:
            raise ValueError("The dense start differs from the previous fixed-start ablation")
        protocol.pop("random_basis_seeds")
        protocol.update({
            "basis_sha256": {key: benchmark.signature(b) for key, b in banks.items()},
            "metric_parameters": spec.layout.sites * (spec.layout.fan_in**2 + spec.layout.channels**2),
            "metric_structure": "full_factors",
            "metric_applies_to": "first-layer update",
            "rotation_selected_in_reference": rotation_rule,
            "gpu": torch.cuda.get_device_name(device),
        })
    # JSON object keys must match when a frozen protocol is compared on resume.
    protocol["dense_valid"] = {str(k): v for k, v in protocol["dense_valid"].items()}
    freeze(out / "protocol.json", protocol)
    fitted, chosen, numeric = fit_variants(out, banks, anchor, spec, batch,
                                           valid, device, rates, rotation=rotation)
    freeze(out / "test_plan.json", chosen)
    del batch, valid
    held = data.panel(dataset, "test", device, seed_offset=ref["test_seed_offset"])
    test_panel = benchmark.panel_signature(held)
    if test_panel != ref["test_panel"]:
        raise ValueError("Test episodes differ from the reference")
    scores, convergence = evaluate(fitted, chosen, spec,
                                    conversion.tensors(held, device), numeric,
                                    anchor, device)
    raw = {f"s{shot}_{name}": x for shot, rows in scores.items()
           for name, x in rows.items()}
    np.savez_compressed(out / "test_scores.npz", units=held.units,
                        records=held.records, **raw)
    units = held.units if spec.clustered else np.arange(len(held.units))
    run.write_json(out / "results.json", {
        **protocol, "test_panel": test_panel, "zero_step_logits_identical": True,
        "selection": chosen, "convergence": convergence,
        "test": summarize(scores, units, spec, rotation=rotation),
        "seconds": time.monotonic() - started,
    })
    print(dataset, "finished", time.monotonic() - started, flush=True)


def rotation_table():
    paths = [benchmark.OUT / key / ROTATION_DIR / "results.json" for key in ROTATION_DATASETS]
    if not all(path.exists() for path in paths):
        return
    results = [json.loads(path.read_text()) for path in paths]
    rows = []
    for result in results:
        for shot, estimates in result["test"].items():
            rows.append({
                "dataset": result["dataset"], "support_per_class": int(shot),
                "support_total": int(shot) * result["layout"][-1],
                "basis_rank": result["rank"], "coefficients": result["codes"],
                "test_episodes": result["test_episodes"],
                "rotation": result["rotation_selected_in_reference"],
                "test": estimates,
            })
    run.write_json(benchmark.OUT / "table_fixed_start_rotation.json", {
        "gpu": results[0]["gpu"], "gpu_count": 1,
        "outer_steps": benchmark.META_STEPS, "outer_adam_grid": results[0]["outer_adam_grid"],
        "metric": "full factors on the first-layer update in both conditions",
        "paired_bootstrap_repeats": 10000, "fixed_start_per_dataset": True,
        "identical_zero_step_logits": True,
        "wall_seconds_dataset_processes": sum(result["seconds"] for result in results),
        "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(data.DATASETS))
    parser.add_argument("--rotation", action="store_true")
    args = parser.parse_args()
    if args.rotation:
        if args.dataset not in ROTATION_DATASETS:
            parser.error("--rotation uses the five datasets of the fixed-start table")
        if torch.cuda.device_count() != 1:
            parser.error("Expose one GPU for the rotation comparison")
    experiment(args.dataset, rotation=args.rotation)
    if args.rotation:
        rotation_table()
