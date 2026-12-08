"""Compare learnable aSRR rotation scales on the matched MLP table."""

import argparse
import json
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.msr_reproduction_v1.build_asrr_conv4 import basis_rotation
from experiments.paper_transfer_v2.common import freeze
from experiments.real_group_transfer_v1.optimization import initialization

from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_absolute_metric as absolute
from . import mlp_metric_table as benchmark
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target
from . import mlp_scaled_rotation as scaled
from . import mlp_three_methods as matched


OUT = Path("artifacts/mlp_learned_rotation_2026-12-07")
START_SCALES = {
    "mnist_torus": 0., "aug_omniglot": 1., "fc100": 4.,
    "aug_miniimagenet": 4., "har": 2., "wisdm": 2.,
}
ROTATIONS = ("fixed", "scalar", "block", "direction")
ARMS = tuple(
    (rotation + suffix, rotation, metric)
    for metric, suffix in ((False, ""), (True, "_metric"))
    for rotation in ROTATIONS
)


def read_json(path):
    return json.loads(path.read_text())


def angles(geometry, scale, shared):
    theta, residual = geometry[2], geometry[4]
    fraction = residual * scale
    if shared:
        fraction = fraction.clamp(max=1.)
    return theta * fraction


def rotated_basis(geometry, scale, shared):
    x, q, _, restore, _ = geometry
    phi = angles(geometry, scale, shared).unsqueeze(-2)
    return (x * phi.cos() + q * phi.sin()) @ restore


def orthogonality_error(basis):
    eye = torch.eye(basis.shape[-1], dtype=basis.dtype, device=basis.device)
    error = float((basis.mT @ basis - eye).abs().amax())
    if not np.isfinite(error) or error > 1e-5:
        raise ValueError(f"Rotation lost orthonormality: {error:g}")
    return error


def load_geometry(dataset, base, out, raw, source, spec, device):
    if (base / "dense_sources.npz").is_file():
        weights = benchmark.dense_bank(dataset, base, raw, source, spec)
    else:
        weights = benchmark.dense_bank(dataset, out, raw, source, spec)
    banks, residual = model.bases_from_source(
        weights, source, spec.layout, spec.rank, data.SEED,
    )
    blocks = [
        [basis_rotation(g.astype(np.float64), u.astype(np.float64))
         for g, u in zip(groups, guides, strict=True)]
        for groups, guides in zip(banks["signed"], banks["stat"], strict=True)
    ]
    geometry = tuple(
        torch.as_tensor(np.asarray([[item[i] for item in site] for site in blocks]),
                        device=device, dtype=torch.float32)
        for i in range(4)
    ) + (torch.as_tensor(residual[..., None], device=device, dtype=torch.float32),)
    initial_scale = geometry[2].new_tensor(START_SCALES[dataset])
    basis = rotated_basis(geometry, initial_scale, True)
    orthogonality_error(basis)
    path = scaled.OUT / "basis.npz" if dataset == "wisdm" else base / "bases.npz"
    with np.load(path, allow_pickle=False) as archive:
        difference = float(np.abs(basis.cpu().numpy() - archive["asrr"]).max())
    if difference > 1e-5:
        raise ValueError(f"{dataset} initial basis differs from the table by {difference:g}")
    return geometry, initial_scale, basis, difference


def new_scale(geometry, initial, rotation):
    theta, residual = geometry[2], geometry[4]
    upper = torch.where(residual > 0., residual.reciprocal(), 0.)
    # Keep the scalar just inside the last saturation point. Per-block and
    # per-direction scales are projected after every optimizer step.
    upper = torch.nextafter(upper, torch.zeros_like(upper))
    if rotation == "scalar":
        upper = upper.amax()
    shape = theta.shape if rotation == "direction" else upper.shape
    scale = torch.minimum(initial, upper).expand(shape).clone().requires_grad_()
    return scale, upper


def start_parameters(spec, basis, metric, device):
    layout = spec.layout
    start = initialization(
        layout, layout.connections, 1, 1, device, benchmark.START_SEED,
    ).detach().flatten()
    p, rate = model.initial(layout, basis, start, metric)
    sites, blocks, inputs, _ = basis.shape
    initial_weight = p.pop("weight").detach().reshape(sites, inputs, blocks, -1)
    p["code_start"] = torch.einsum(
        "sbir,sibh->sbrh", basis, initial_weight,
    ).requires_grad_()
    return p, rate


def learned_objective(p, rates, sx, sy, qx, qy, *, geometry, shared):
    basis = rotated_basis(geometry, p["rotation"], shared)
    return absolute.objective({**p, "basis": basis}, rates, sx, sy, qx, qy)


def rotation_stats(geometry, initial, scale, shared, basis):
    start = angles(geometry, initial, True)
    stop = angles(geometry, scale, shared)
    theta = geometry[2]
    fraction = torch.where(theta > 1e-6, stop / theta.clamp_min(1e-6), 0.)
    change = (stop - start).abs().rad2deg()
    if float(stop.min()) < 0 or float((stop - theta).max()) > 1e-6:
        raise ValueError("An angle left its principal plane's allowed arc")
    return {
        "shared_rotation_parameters": scale.numel(),
        "max_orthogonality_error": orthogonality_error(basis),
        "mean_absolute_angle_change_deg": float(change.mean()),
        "max_absolute_angle_change_deg": float(change.max()),
        "mean_within_block_fraction_std": float(fraction.std(-1, correction=0).mean()),
        "lambda_range": [float(scale.min()), float(scale.max())],
        "fraction_range": [float(fraction.min()), float(fraction.max())],
    }


def fit_arm(path, spec, rotation, metric, lr, batch, device, fixed, geometry,
            initial, objectives, initial_hash):
    binding = {
        "rotation": rotation, "metric": metric, "outer_lr": lr,
        "initial_basis_sha256": initial_hash, "steps": benchmark.META_STEPS,
    }
    shared = rotation == "scalar"
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["binding"] != binding:
            raise ValueError(f"Checkpoint uses a different protocol at {path}")
        p = {name: value.to(device) for name, value in saved["parameters"].items()}
    else:
        p, rates = start_parameters(spec, fixed, metric, device)
        project = None
        if rotation == "fixed":
            objective = partial(objectives[0], p, rates)
        else:
            scale, cap = new_scale(geometry, initial, rotation)
            p["rotation"] = scale

            def project():
                torch.minimum(scale.clamp_min_(0.), cap, out=scale)

            start = rotated_basis(geometry, scale.detach(), shared)
            if float((start - fixed).abs().amax()) > 1e-6:
                raise ValueError(f"{rotation} initialized with a different basis")
            objective = partial(objectives[1], p, rates, geometry=geometry, shared=shared)
        variables = [value for value in (*p.values(), rates) if value.requires_grad]
        update = model.GraphAdam(variables, objective, batch(0), lr, project=project)
        for step in range(benchmark.META_STEPS):
            loss = update(batch(step))
            if (step + 1) % 1000 == 0:
                if not loss.isfinite().item():
                    raise FloatingPointError(f"Nonfinite outer loss at {path}")
                print(path.parent.parent.name, lr, step + 1, float(loss), flush=True)
        update.check_steps(benchmark.META_STEPS)
        p = {name: value.detach() for name, value in p.items() if name != "basis"}
        run.save_state(
            path, binding=binding, parameters={k: v.cpu() for k, v in p.items()},
            rates=rates.detach().cpu(),
        )
    if rotation == "fixed":
        basis = fixed
        statistics = {"shared_rotation_parameters": 0}
    else:
        scale = p.pop("rotation")
        basis = rotated_basis(geometry, scale, shared)
        statistics = rotation_stats(geometry, initial, scale, shared, basis)
    return absolute.expand_start({**p, "basis": basis}), statistics


def test_statistics(scores, units, spec):
    _, ordinal = np.unique(units, return_inverse=True)
    count = int(ordinal.max()) + 1
    draw = np.random.default_rng(data.SEED + 5).integers(count, size=(10000, count))
    query_count = spec.held * spec.layout.outputs
    values = {name: value.astype(np.float64) for name, value in scores.items()}
    for value in values.values():
        # Form paired differences in correct counts before converting to percent.
        value[..., 0] = np.rint(value[..., 0] * query_count)
    for suffix in ("", "_metric"):
        for reference in ("fixed", "scalar", "block"):
            a, b = "direction" + suffix, reference + suffix
            values[f"{a}_minus_{b}"] = values[a] - values[b]
    views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
    result = {}
    for i, view in enumerate(views):
        result[view] = {}
        for name, score in values.items():
            score = score.mean(1) if i == 0 else score[:, i - 1]
            by_unit = np.stack([score[ordinal == j].mean(0) for j in range(count)])
            result[view][name] = benchmark.estimate(by_unit * [100 / query_count, 1], draw)
    return result


def experiment(dataset):
    started = time.monotonic()
    out = OUT / dataset
    if (out / "results.json").is_file():
        return
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    spec = data.DATASETS[dataset]
    base = benchmark.OUT / dataset
    archived = read_json(matched.OUT / dataset / "results.json")
    meta = read_json(base / ("tuned_outer" if dataset == "mnist_torus" else
                             absolute.OUT) / "results.json")
    permute = (meta["meta_class_permutation"] if dataset == "mnist_torus" else
               read_json(base / "diagonal_metric/results.json")["meta_class_permutation"])
    raw_source = data.panel(dataset, "train", device)
    raw_valid = data.panel(dataset, "valid", device)
    raw_meta = (data.meta_panel(dataset, benchmark.META_IMAGE_EPISODES, device)
                if permute else raw_source)
    for key, panel in (("source", raw_source), ("meta", raw_meta), ("valid", raw_valid)):
        if benchmark.panel_signature(panel) != meta[f"{key}_panel"]:
            raise ValueError(f"The {key} episodes differ from the MLP table")
    rates = archived["outer_adam_grid"]
    if (benchmark.META_STEPS, list(target.RATES), target.MAX_EPOCHS) != (
        archived["outer_steps"], archived["target_full_batch_adam"],
        archived["target_max_epochs"],
    ):
        raise ValueError("The training budget differs from the MLP table")
    geometry, initial, fixed, difference = load_geometry(
        dataset, base, out, raw_source, conversion.tensors(raw_source, device), spec, device,
    )
    initial_hash = benchmark.signature(fixed.cpu().numpy())
    protocol = {
        "dataset": dataset, "support_per_class": list(spec.endpoints),
        "training_examples": [s * spec.layout.outputs for s in spec.endpoints],
        "rank": spec.rank, "task_coefficients": spec.layout.hidden * spec.rank,
        "initial_lambda": START_SCALES[dataset], "initial_basis_sha256": initial_hash,
        "initial_basis_max_abs_difference": difference,
        "outer_steps": benchmark.META_STEPS, "outer_adam_grid": rates,
        "outer_objective": "query CE after one support SGD step",
        "target_adam_grid": list(target.RATES), "target_max_epochs": target.MAX_EPOCHS,
        "source_panel": meta["source_panel"], "meta_panel": meta["meta_panel"],
        "valid_panel": meta["valid_panel"], "test_panel": archived["test_panel"],
        "arms": [{"name": name, "rotation": rotation, "metric": metric}
                 for name, rotation, metric in ARMS],
    }
    freeze(out / "protocol.json", protocol)
    valid = conversion.tensors(raw_valid, device)
    batch = benchmark.meta_draws(conversion.tensors(raw_meta, device), spec, device,
                                 permute_classes=permute)
    numeric = (torch.compile(target.adam_step, fullgraph=True, dynamic=False),
               torch.compile(target.score, fullgraph=True, dynamic=False))
    objectives = (torch.compile(absolute.objective, fullgraph=True, dynamic=False),
                  torch.compile(learned_objective, fullgraph=True, dynamic=False))
    models, selected, geometry_report = {}, {}, {}
    for name, rotation, metric in ARMS:
        models[name], geometry_report[name], settings = {}, {}, {}
        for lr in rates:
            folder = out / name / f"outer_{lr:g}"
            folder.mkdir(parents=True, exist_ok=True)
            parameters, diagnostic = fit_arm(
                folder / "model.pt", spec, rotation, metric, lr, batch, device,
                fixed, geometry, initial, objectives, initial_hash,
            )
            models[name][lr], geometry_report[name][lr] = parameters, diagnostic
            settings[lr] = benchmark.select_steps(folder, name, parameters, valid, spec, numeric)
        selected[name] = {}
        for shot in map(str, spec.endpoints):
            choice = max(rates, key=lambda lr: (
                settings[lr][shot]["accuracy"], -settings[lr][shot]["ce"],
            ))
            selected[name][shot] = {**settings[choice][shot], "outer_lr": choice}
    freeze(out / "test_plan.json", selected)

    held = data.panel(dataset, "test", device, seed_offset=archived["test_seed_offset"])
    if benchmark.panel_signature(held) != archived["test_panel"]:
        raise ValueError("The test episodes differ from the MLP table")
    test = conversion.tensors(held, device)
    units = held.units if spec.clustered else np.arange(len(held.units))
    all_scores, result = {}, {}
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
        scores = {}
        for name, _, _ in ARMS:
            choice = selected[name][str(shot)]
            p = models[name][choice["outer_lr"]]
            scores[name], _ = matched.fit_test(p, choice, sx, sy, qx, qy, spec, numeric)
            all_scores[f"s{shot}_{name}"] = scores[name]
        result[shot] = test_statistics(scores, units, spec)
        print(dataset, shot * spec.layout.outputs, {
            name: result[shot]["mean"][name]["accuracy_pct"]["mean"]
            for name in scores
        }, flush=True)
    np.savez_compressed(out / "test_scores.npz", units=held.units, records=held.records,
                        **all_scores)
    run.write_json(out / "results.json", {
        **protocol, "selection": selected, "rotation_diagnostics": geometry_report,
        "test": result, "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dataset", choices=tuple(data.DATASETS))
    args = cli.parse_args()
    torch.set_num_threads(1)
    if torch.cuda.device_count() != 1:
        cli.error("Expose one GPU per dataset process")
    with torch._dynamo.config.patch(recompile_limit=64):
        experiment(args.dataset)
