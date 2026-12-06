"""Measure whether a learned MLP metric needs the statistical guide."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy.stats import t
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import CONFIG, SEED, freeze
from experiments.real_group_transfer_v1.optimization import Layout, initialization

from . import metric_benchmark_data as data
from . import metric_benchmark_model as model


OUT = Path("artifacts/gradient_asrr_2026-12-05/metric_basis_benchmarks")
FIXED_START_OUT = OUT.with_name(OUT.name + "_fixed_start")
DATASETS = ("mnist_torus", "fc100")
SEEDS = (SEED + 913, SEED + 924)
SHOTS = (5, 50)
TRAIN_COUNT, BATCH, UPDATES = 2048, 16, 4000
CHECKPOINTS = (1000, 2000, UPDATES)
SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)
OUTER_LR = 0.001
EVAL_BATCH = 32
ROTATIONS = ("rot_scaled", "rot_analytic")
SHUFFLES = ("shuffled_0", "shuffled_1", "shuffled_2")


def compact(score):
    return {"accuracy_pct": float(score[:, 0].mean() * 100),
            "ce": float(score[:, 1].mean())}


def key(score):
    return score["accuracy_pct"], -score["ce"]


def source_bank(out, dataset, cfg, layout, device):
    bank_path = out / "bases.npz"
    if bank_path.exists():
        with np.load(bank_path) as f:
            return dict(f)
    source = data.source_panel(dataset)
    x = data.tensors(source, device)
    source_steps = 500 if dataset == "mnist_torus" else 800
    started = time.monotonic()
    dense_path = out / "dense_sources.npz"
    if dense_path.exists():
        with np.load(dense_path) as f:
            if not np.array_equal(f["records"], source.records):
                raise ValueError("Source image identifiers changed")
            models, ce = f["parameters"], f["ce"]
    else:
        models, ce = model.dense_source(x, layout, source_steps, SEED + 339)
        np.savez_compressed(
            dense_path, parameters=models, ce=ce, records=source.records,
        )
    bases, residual = model.bases_from_source(
        models, x, layout, cfg["codes"] // layout.hidden, SEED + 927,
    )
    np.savez_compressed(bank_path, **bases)
    run.write_json(out / "source.json", {
        "dense_steps": source_steps, "dense_restarts": 4,
        "dense_mean_selection_ce": float(ce[:, 0].mean()),
        "group_projection_residual": residual.tolist(),
        "basis_sha256": sha256(bank_path.read_bytes()).hexdigest(),
        "seconds": time.monotonic() - started,
    })
    print(dataset, "source ready", out, flush=True)
    return bases


@torch.no_grad()
def evaluate(p, rates, x, evaluate_compiled, scale):
    n = len(x[0])
    pad = (-n) % EVAL_BATCH
    padded = [torch.cat((v, v[:pad])) if pad else v for v in x]
    p = {name: v.detach() for name, v in p.items()}
    rates = rates.detach()
    scale = rates.new_tensor(scale)
    outputs = [
        evaluate_compiled(p, rates, scale, *(v.contiguous() for v in batch))
        for batch in zip(*(v.split(EVAL_BATCH) for v in padded), strict=True)
    ]
    return torch.cat(outputs)[:n].cpu().numpy().astype(np.float64)


def choose_scale(p, rates, x, evaluator):
    evaluated = {}
    scales = list(SCALES)
    while True:
        for scale in scales:
            if scale not in evaluated:
                score = evaluate(p, rates, x, evaluator, scale)
                if np.isfinite(score).all():
                    evaluated[scale] = compact(score)
                else:
                    evaluated[scale] = {"accuracy_pct": -1.0, "ce": 1e9}
        best = max(evaluated, key=lambda a: key(evaluated[a]))
        if best == min(scales) and best > 0.03125:
            scales.insert(0, best / 2)
        elif best == max(scales) and best < 16:
            scales.append(best * 2)
        else:
            return best, evaluated


def clone_state(p, rates, step, scale, score):
    return {
        "parameters": {k: v.detach().cpu() for k, v in p.items() if k != "basis"},
        "rates": rates.detach().cpu(), "step": step, "scale": scale,
        "valid": score,
    }


def fit_trial(
    path, layout, basis, state, learn, train, valid, draws, functions,
    *, fixed_start=False,
):
    if path.exists():
        trial = torch.load(path, weights_only=True, map_location="cpu")
        return trial["initial_hash"], trial["selected"]
    objective, evaluator = functions
    p, rates = model.initial(
        layout, basis, state, learn, fixed_start=fixed_start,
    )
    with torch.no_grad():
        sx, sy, qx = (v[:2] for v in valid[SHOTS[0]][:3])
        start = model.meta_logits(
            p, rates, sx, sy, qx, 0, 1.0, fixed_start=fixed_start,
        )
    initial_hash = sha256(start.cpu().numpy().tobytes()).hexdigest()
    parameters = [v for v in p.values() if v.requires_grad] + [rates]

    def batch(rows):
        return tuple(v.index_select(0, rows) for v in train)

    update = model.GraphAdam(
        parameters, partial(objective, p, rates), batch(draws[0]), OUTER_LR,
    )
    selected, trajectory = {}, {}
    for step, rows in enumerate(draws, 1):
        loss = update(batch(rows))
        if step not in CHECKPOINTS:
            continue
        if not loss.isfinite():
            raise FloatingPointError(f"Nonfinite meta-training loss at {step}")
        if fixed_start:
            with torch.no_grad():
                current = model.meta_logits(
                    p, rates, sx, sy, qx, 0, 1.0, fixed_start=True,
                )
            if not torch.equal(current, start):
                raise ValueError(f"Zero-step logits changed at {path}, {step}")
        record = {"train_ce": float(loss)}
        for shot, x in valid.items():
            scale, grid = choose_scale(p, rates, x, evaluator)
            score = grid[scale]
            if shot not in selected or key(score) > key(selected[shot]["valid"]):
                selected[shot] = clone_state(p, rates, step, scale, score)
            record[shot] = {"scale": scale, **score, "grid": grid}
        trajectory[step] = record
    update.check_steps(UPDATES)
    run.save_state(
        path, initial_hash=initial_hash, history=trajectory, selected=selected,
        outer_parameters=sum(p.numel() for p in parameters),
    )
    print(path.stem, {
        shot: {"step": x["step"], "scale": x["scale"], **x["valid"]}
        for shot, x in selected.items()
    }, flush=True)
    return initial_hash, selected


def episode_draws(seed, device):
    draws = np.random.default_rng(seed + 1).integers(
        TRAIN_COUNT, size=(UPDATES, BATCH),
    )
    return torch.as_tensor(draws, device=device)


def learn_common_start(out, layout, train, validation, device, functions):
    seed = SEEDS[0]
    raw = initialization(
        layout, layout.connections, 1, 1, device, seed,
    ).detach().flatten()
    shot = SHOTS[0]
    path = out / "dense_common_start.pt"
    _, checkpoints = fit_trial(
        path, layout, None, raw, False, train, {shot: validation[shot]},
        episode_draws(seed, device), functions,
    )
    selected = checkpoints[shot]
    flat = torch.cat([
        selected["parameters"][k].flatten() for k in model.START_PARAMETERS
    ])
    return flat.to(device), {
        "sha256": sha256(flat.numpy().tobytes()).hexdigest(),
        "dense_step": selected["step"], "valid_shot": shot,
        "valid": selected["valid"], "dense_eval_scale": selected["scale"],
    }


def make_panels(dataset, layout, device):
    valid_n = 200 if dataset == "mnist_torus" else 384
    test_n = 800 if dataset == "mnist_torus" else 1024
    target_query = 20 if dataset == "mnist_torus" else 50
    training = data.panel(dataset, "train", TRAIN_COUNT, SHOTS[0], 15, SEED + 931)
    valid = data.panel(dataset, "valid", valid_n, max(SHOTS), target_query,
                       SEED + 932)
    train = data.tensors(training, device)
    valid_x = data.tensors(valid, device)
    validation = {
        shot: data.support_prefix(valid_x, layout.outputs, shot)
        for shot in SHOTS
    }
    return train, validation, valid.records, test_n, target_query


def summarize(score, units):
    _, group = np.unique(units, return_inverse=True)
    grouped = np.stack([score[group == j].mean(0) for j in np.unique(group)])
    x = grouped * np.array([100, 1])
    mean = x.mean(axis=0)
    half = t.ppf(0.975, len(x) - 1) * x.std(0, ddof=1) / np.sqrt(len(x))
    return {
        name: {"mean": float(m), "low": float(m - h), "high": float(m + h)}
        for name, m, h in zip(("accuracy_pct", "ce"), mean, half, strict=True)
    }


def test_scores(out, basis, test, evaluator):
    by_shot = {shot: {} for shot in SHOTS}
    for name in basis:
        for mode in ("fixed", "metric"):
            tag = f"{name}_{mode}"
            scores = {shot: [] for shot in SHOTS}
            for start in range(len(SEEDS)):
                state = torch.load(
                    out / f"{tag}_seed{start}.pt",
                    map_location="cuda", weights_only=True,
                )
                for shot in SHOTS:
                    selection = state["selected"][shot]
                    p = dict(selection["parameters"], basis=basis[name])
                    value = evaluate(
                        p, selection["rates"], test[shot], evaluator,
                        selection["scale"],
                    )
                    if not np.isfinite(value).all():
                        raise FloatingPointError(f"Nonfinite test scores for {tag}")
                    scores[shot].append(value)
            for shot in SHOTS:
                by_shot[shot][tag] = np.stack(scores[shot])
    return by_shot


def report(scores, units, rotation_choices):
    result = {}
    for shot, trials in scores.items():
        avg = {name: x.mean(0) for name, x in trials.items()}
        for mode in ("fixed", "metric"):
            avg[f"shuffled_{mode}"] = np.mean(
                [avg[f"{s}_{mode}"] for s in SHUFFLES], axis=0,
            )
            name = rotation_choices[shot][mode]
            avg[f"rotated_{mode}"] = avg[f"{name}_{mode}"]
        pairs = [
            (f"{base}_metric", f"{base}_fixed")
            for base in ("signed", "stat", "svd", "rotated", "shuffled")
        ]
        for mode in ("fixed", "metric"):
            pairs.extend(
                (f"{base}_{mode}", f"signed_{mode}")
                for base in ("rotated", "stat", "svd")
            )
            pairs.append((f"signed_{mode}", f"shuffled_{mode}"))
        result[shot] = {
            "test": {name: summarize(value, units) for name, value in avg.items()},
            "paired": {
                f"{a}_minus_{b}": summarize(avg[a] - avg[b], units)
                for a, b in pairs
            },
        }
    return result


def experiment(dataset, *, fixed_start=False):
    started = time.monotonic()
    reference = OUT / dataset
    out = FIXED_START_OUT / dataset if fixed_start else reference
    out.mkdir(parents=True, exist_ok=True)
    if (out / "results.json").exists():
        return
    device = torch.device("cuda")
    cfg = CONFIG["real"][dataset]
    layout = Layout(*cfg["layout"])
    metric_parameters = layout.sites * (layout.fan_in**2 + layout.channels**2)
    protocol = {
        "dataset": dataset, "layout": cfg["layout"], "codes": cfg["codes"],
        "outer_seeds": SEEDS, "outer_adam_lr": OUTER_LR,
        "initial_inner_sgd_lr": 0.4,
        "updates": UPDATES, "checkpoints": CHECKPOINTS, "batch": BATCH,
        "train_episodes": TRAIN_COUNT, "train_shots": SHOTS[0],
        "evaluation_shots": SHOTS, "initial_scale_grid": SCALES,
        "inner_train_steps": 1, "inner_eval_steps": 3,
        "extra_metric_parameters": metric_parameters,
        "shuffles": SHUFFLES, "rotation_options": ROTATIONS,
        "selection": "max valid accuracy then min valid CE",
    }
    if fixed_start:
        bank_path = reference / "bases.npz"
        source = json.loads((reference / "source.json").read_text())
        basis_hash = sha256(bank_path.read_bytes()).hexdigest()
        if basis_hash != source["basis_sha256"]:
            raise ValueError("The original basis bank has changed")
        protocol.update({
            "basis_sha256": basis_hash,
            "start": "one Dense meta-learned start frozen for all trials",
            "dense_start_seed": SEEDS[0],
            "metric_applies_to": "only the first-layer update",
        })
    freeze(out / "protocol.json", json.loads(json.dumps(protocol)))
    bases = source_bank(reference, dataset, cfg, layout, device)
    bases = {
        name: torch.as_tensor(value, device=device)
        for name, value in bases.items()
    }
    train, valid, valid_records, test_n, query = make_panels(
        dataset, layout, device,
    )

    def training_objective(p, rates, sx, sy, qx, qy):
        return model.objective(p, rates, sx, sy, qx, qy, fixed_start=fixed_start)

    def evaluation_step(p, rates, scale, sx, sy, qx, qy):
        return model.evaluate_batch(
            p, rates, scale, sx, sy, qx, qy, fixed_start=fixed_start,
        )

    functions = (
        torch.compile(training_objective, fullgraph=True, dynamic=False),
        torch.compile(evaluation_step, fullgraph=True, dynamic=False),
    )
    if fixed_start:
        with np.load(reference / "test_scores.npz") as before:
            if not np.array_equal(before["valid_records"], valid_records):
                raise ValueError("Validation images differ from the original run")
        common, start_info = learn_common_start(
            out, layout, train, valid, device, functions,
        )
        freeze(out / "common_start.json", start_info)
    choices = {}
    common_hashes = set()
    for start, seed in enumerate(SEEDS):
        raw = common if fixed_start else initialization(
            layout, layout.connections, 1, 1, device, seed,
        ).detach().flatten()
        draws = episode_draws(seed, device)
        initial_hashes = set()
        for name, basis in bases.items():
            for mode in ("fixed", "metric"):
                tag = f"{name}_{mode}"
                path = out / f"{tag}_seed{start}.pt"
                initial_hash, selections = fit_trial(
                    path, layout, basis, raw, mode == "metric", train, valid,
                    draws, functions, fixed_start=fixed_start,
                )
                initial_hashes.add(initial_hash)
                choices.setdefault(tag, []).append({
                    shot: {k: v for k, v in row.items()
                           if k in ("step", "scale", "valid")}
                    for shot, row in selections.items()
                })
        if len(initial_hashes) != 1:
            raise ValueError("The methods did not share exactly the same start.")
        if fixed_start:
            common_hashes.update(initial_hashes)
    if fixed_start and len(common_hashes) != 1:
        raise ValueError("The two train streams used different starts")

    def rotation_key(trial, shot):
        scores = [key(seed[shot]["valid"]) for seed in choices[trial]]
        return tuple(np.mean(scores, axis=0))

    rotation_choices = {
        shot: {
            mode: max(ROTATIONS, key=lambda b: rotation_key(f"{b}_{mode}", shot))
            for mode in ("fixed", "metric")
        }
        for shot in SHOTS
    }
    plan = {"checkpoints": choices, "rotation": rotation_choices,
            "test_count": test_n, "test_seed": SEED + 933}
    if fixed_start:
        plan["common_start"] = start_info
    freeze(out / "test_plan.json", json.loads(json.dumps(plan)))
    print(dataset, "valid selection frozen; evaluating test", flush=True)
    test_panel = data.panel(
        dataset, "test", test_n, max(SHOTS), query, SEED + 933,
    )
    if fixed_start:
        with np.load(reference / "test_scores.npz") as before:
            if not np.array_equal(before["records"], test_panel.records):
                raise ValueError("The test images differ from the original run")
    test_raw = data.tensors(test_panel, device)
    test = {
        shot: data.support_prefix(test_raw, layout.outputs, shot)
        for shot in SHOTS
    }
    scores = test_scores(out, bases, test, functions[1])
    raw = {f"s{shot}_{name}": v for shot, s in scores.items() for name, v in s.items()}
    np.savez_compressed(
        out / "test_scores.npz", units=test_panel.units,
        records=test_panel.records, valid_records=valid_records, **raw,
    )
    result = report(scores, test_panel.units, rotation_choices)
    run.write_json(out / "results.json", {
        **protocol, **plan, "seconds": time.monotonic() - started,
        "valid_count": len(valid_records), "test_queries_per_class": query,
        "confidence_units": "digit pair" if dataset == "mnist_torus" else "episode",
        "test": result,
    })
    print(dataset, "finished", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--fixed-start", action="store_true")
    args = parser.parse_args()
    for name in args.datasets:
        experiment(name, fixed_start=args.fixed_start)
