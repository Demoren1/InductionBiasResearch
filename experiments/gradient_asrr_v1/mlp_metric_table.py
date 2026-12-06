"""Measure the two learned-metric rows at every endpoint in the MLP table."""

import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.msr_reproduction_v1 import matched_omniglot as run
from experiments.paper_transfer_v2.common import freeze
from experiments.real_group_transfer_v1.optimization import initialization

from . import metric_benchmark as previous
from . import metric_benchmark_data as conversion
from . import metric_benchmark_model as model
from . import mlp_metric_table_data as data
from . import mlp_metric_table_fit as target


OUT = Path("artifacts/gradient_asrr_2026-12-05/mlp_metric_table")
META_STEPS, META_BATCH, OUTER_LR = 4000, 16, .001
SMALL_OUTER_LR = .0001
TUNED_TEST_OFFSET = 100003
META_IMAGE_EPISODES = 1024
RANDOM_SEEDS = (496751, 496752, 496753)
START_SEED = 496755
SCALES = (0., .5, 1., 2., 4.)
SOURCE_STEPS = {
    "mnist_torus": 500, "aug_omniglot": 500, "fc100": 800,
    "aug_miniimagenet": 800, "har": 500, "wisdm": 450,
}


def signature(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def panel_signature(panel):
    return {k: signature(getattr(panel, k)) for k in (
        "support_x", "query_x", "support_y", "query_y", "records", "units",
    )}


def dense_bank(dataset, out, raw, source, spec):
    paths = (out / "dense_sources.npz",
             previous.OUT / dataset / "dense_sources.npz")
    for path in paths:
        if path.exists():
            with np.load(path, allow_pickle=False) as archive:
                if np.array_equal(archive["records"], raw.records):
                    return archive["parameters"]
    weights, ce = model.dense_source(
        source, spec.layout, SOURCE_STEPS[dataset], data.SEED,
    )
    np.savez_compressed(paths[0], parameters=weights, ce=ce, records=raw.records)
    return weights


def rotated_candidates(weights, source, spec):
    bases, residuals = model.bases_from_source(
        weights, source, spec.layout, spec.rank, data.SEED,
    )
    candidates = {"signed": bases["signed"], "analytic": bases["rot_analytic"]}
    for scale in SCALES[1:]:
        array = np.empty_like(bases["signed"])
        for site, blocks in enumerate(bases["signed"]):
            for block, g in enumerate(blocks):
                array[site, block] = model.rotate(
                    g, bases["stat"][site, block], residuals[site, block], scale,
                )
        candidates[f"scale_{scale:g}"] = array
    return candidates


def choose_basis(out, candidates, valid, spec, device, numeric):
    state = initialization(
        spec.layout, spec.layout.connections, 1, 1, device, START_SEED,
    ).detach().flatten()
    sx, sy, qx, qy = valid
    grid = {}
    for name, array in candidates.items():
        basis = torch.as_tensor(array, device=device)
        p, _ = model.initial(spec.layout, basis, state, False)
        sites, blocks, _, rank = basis.shape
        initial_weight = p["weight"].detach().reshape(
            sites, spec.layout.fan_in, blocks, -1,
        )
        coeff = torch.einsum("sbir,sibh->sbrh", basis, initial_weight)
        p["weight"] = torch.zeros_like(p["weight"])
        anchor = target.initial_state(p, len(sx))
        codes = coeff[None].expand(len(sx), -1, -1, -1, -1).contiguous()
        support, query = target.features(p, sx, qx)
        grid[name] = target.fit(
            (codes, *anchor[1:]), support, sy, query, qy, p["output_map"],
            2 if spec.augmented else 1, .01, numeric, screen=True,
        )
    chosen = max(grid, key=lambda a: (grid[a]["accuracy"], -grid[a]["ce"]))
    freeze(out / "basis_selection.json", {"chosen": chosen, "grid": grid})
    print("aSRR rotation", chosen, grid[chosen], flush=True)
    return candidates[chosen]


def load_banks(out, dataset, spec, raw, source, valid, device, numeric, *,
               require_existing=False):
    path = out / "bases.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as archive:
            return dict(archive)
    if require_existing:
        raise FileNotFoundError(f"Expected the original basis bank at {path}")
    weights = dense_bank(dataset, out, raw, source, spec)
    candidates = rotated_candidates(weights, source, spec)
    selected = choose_basis(out, candidates, valid, spec, device, numeric)
    banks = {"asrr": selected}
    for i, seed in enumerate(RANDOM_SEEDS):
        random = np.random.default_rng(seed).standard_normal(selected.shape)
        banks[f"random_{i}"] = np.linalg.qr(random, mode="reduced")[0].astype(
            np.float32,
        )
    for name, bases in banks.items():
        error = np.max(np.abs(bases.mT @ bases - np.eye(spec.rank)))
        if error > 1e-5 or not np.isfinite(error):
            raise ValueError(f"Invalid basis {name}, orthogonality error {error}")
    np.savez_compressed(path, **banks)
    return banks


def geometry(bases):
    response = []
    for name, array in bases.items():
        if name == "asrr":
            continue
        for site, (r, a) in enumerate(zip(array, bases["asrr"], strict=True)):
            source = np.concatenate(tuple(r), axis=1).astype(np.float64)
            target_basis = np.concatenate(tuple(a), axis=1).astype(np.float64)
            left_t, _, rank, _ = np.linalg.lstsq(source.T, target_basis.T,
                                                  rcond=None)
            error = np.linalg.norm(left_t.T @ source - target_basis)
            response.append({
                "draw": name, "site": site, "dimension": source.shape[0],
                "columns": source.shape[1], "random_concat_rank": int(rank),
                "relative_residual": float(error / np.linalg.norm(target_basis)),
            })
    return response


def meta_draws(source, spec, device, *, permute_classes):
    sx, sy, qx, qy = source
    n_classes = spec.layout.outputs
    n = len(sx)
    n_support, n_query = sy.size(1) // n_classes, qy.size(1) // n_classes
    subjects = torch.arange(n, device=device)[:, None, None]
    sx = sx[subjects, sy.argsort(stable=True).reshape(n, n_classes, -1)]
    qx = qx[subjects, qy.argsort(stable=True).reshape(n, n_classes, -1)]
    generator = torch.Generator(device=device).manual_seed(START_SEED + 1)
    tasks = torch.randint(n, (META_STEPS, META_BATCH), generator=generator,
                          device=device)
    shape = (META_STEPS, META_BATCH, n_classes)
    support_n, query_n = spec.endpoints[0], min(8, n_query)

    def samples(n_total, n_draw):
        return torch.rand((*shape, n_total), generator=generator,
                          device=device).topk(n_draw, largest=False).indices

    support = samples(n_support, support_n)
    query = samples(n_query, query_n)
    labels = torch.arange(n_classes, device=device)
    sy = labels.repeat_interleave(support_n).expand(META_BATCH, -1)
    qy = labels.repeat_interleave(query_n).expand(META_BATCH, -1)
    if permute_classes:
        order = torch.rand(shape, device=device, generator=generator).argsort(-1)
    else:
        order = labels.expand(META_STEPS, META_BATCH, -1)

    def batch(step):
        chosen = tasks[step, :, None, None]
        classes = order[step, :, :, None]
        s = sx[chosen, classes, support[step]].flatten(1, 2)
        q = qx[chosen, classes, query[step]].flatten(1, 2)
        return s, sy, q, qy

    return batch


def train(path, array, spec, batch, device, objective, *, outer_lr=OUTER_LR,
          diagonal_metric=False, anchor=None, coefficient_start=False,
          train_basis=False, learn_metric=True, within_basis=False):
    if train_basis and (not coefficient_start or diagonal_metric):
        raise ValueError("Training input factors requires coefficient starts and full output factors")
    if within_basis and (not coefficient_start or not learn_metric
                         or diagonal_metric or train_basis):
        raise ValueError("A coordinate metric needs a frozen basis and codes")
    basis = torch.as_tensor(array, device=device) if array is not None else None
    basis_hash = signature(array) if array is not None else None
    anchor_hash = anchor["sha256"] if anchor is not None else None
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["basis_sha256"] != basis_hash:
            raise ValueError("The saved metric uses a different basis")
        if saved.get("outer_lr", outer_lr) != outer_lr:
            raise ValueError("The saved metric uses a different outer rate")
        if saved.get("diagonal_metric", False) != diagonal_metric:
            raise ValueError("The saved metric uses a different parameterization")
        if saved.get("anchor_sha256") != anchor_hash:
            raise ValueError("The saved metric uses a different frozen start")
        if saved.get("coefficient_start", False) != coefficient_start:
            raise ValueError("The saved metric has a different first-layer initialization")
        if saved.get("train_basis", False) != train_basis:
            raise ValueError("The saved model has a different basis training mode")
        if saved.get("learn_metric", True) != learn_metric:
            raise ValueError("The saved metric has a different training mode")
        if saved.get("within_basis", False) != within_basis:
            raise ValueError("The saved metric uses a different space")
        p = {k: v.to(device) for k, v in saved["parameters"].items()}
        if basis is not None and not train_basis:
            p["basis"] = basis
        return p
    if anchor is None:
        start = initialization(
            spec.layout, spec.layout.connections, 1, 1, device, START_SEED,
        ).detach().flatten()
    else:
        start = anchor["state"].to(device)
    p, rate = model.initial(spec.layout, basis, start,
                            learn_metric and not within_basis,
                            fixed_start=anchor is not None,
                            diagonal_metric=diagonal_metric)
    if coefficient_start:
        if anchor is not None or basis is None:
            raise ValueError("A coefficient start needs a basis and a fresh initialization")
        sites, blocks, inputs, _ = basis.shape
        weight = p.pop("weight").detach().reshape(sites, inputs, blocks, -1)
        p["code_start"] = torch.einsum("sbir,sibh->sbrh", basis, weight).requires_grad_()
    if train_basis:
        del p["input_map"]
        p["basis"].requires_grad_()
    if within_basis:
        del p["input_map"]
        sites, _, _, rank = basis.shape
        p["metric_log_diag"] = start.new_zeros((sites, rank)).requires_grad_()
        n_lower = rank * (rank - 1) // 2
        p["metric_lower"] = start.new_zeros((sites, n_lower)).requires_grad_()
    if anchor is not None:
        rate = anchor["rates"].to(device)
    variables = [x for x in (*p.values(), rate) if x.requires_grad]
    update = model.GraphAdam(variables, partial(objective, p, rate),
                             batch(0), outer_lr)
    since = time.monotonic()
    for i in range(META_STEPS):
        loss = update(batch(i))
        if (i + 1) % 1000 == 0:
            if not loss.isfinite().item():
                raise FloatingPointError(f"Nonfinite metric loss in {path.stem}")
            print(path.stem, "outer", i + 1, float(loss), flush=True)
    update.check_steps(META_STEPS)
    run.save_state(
        path, parameters={k: x.detach().cpu() for k, x in p.items()
                          if k != "basis" or train_basis},
        rates=rate.detach().cpu(), steps=META_STEPS, basis_sha256=basis_hash,
        seconds=time.monotonic() - since, outer_lr=outer_lr,
        diagonal_metric=diagonal_metric, anchor_sha256=anchor_hash,
        coefficient_start=coefficient_start, train_basis=train_basis,
        learn_metric=learn_metric, within_basis=within_basis,
    )
    return {k: x.detach() for k, x in p.items()}


def select_steps(out, name, p, validation, spec, numeric, *, fixed_start=False):
    path = out / f"valid_{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    selection = {}
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(
            validation, spec.layout.outputs, shot,
        )
        start = target.initial_state(p, len(sx))
        support, query = target.features(p, sx, qx, fixed_start=fixed_start)
        rows = [target.fit(
            start, support, sy, query, qy, p["output_map"],
            2 if spec.augmented else 1, rate, numeric,
        ) for rate in target.RATES]
        winner = max(rows, key=lambda x: (
            x["accuracy"], -x["ce"], -x["epoch"], -x["rate"],
        ))
        selection[str(shot)] = {**winner, "grid": rows}
        print(name, "valid", shot, winner, flush=True)
    run.write_json(path, selection)
    return selection


def estimate(score, draw):
    mean = score.mean(0)
    low, high = np.quantile(score[draw].mean(1), (.025, .975), axis=0)
    return {name: {"mean": float(m), "low": float(a), "high": float(b)}
            for name, m, a, b in zip(("accuracy_pct", "ce"), mean, low, high,
                                     strict=True)}


def summarize(scores, units, spec):
    _, ordinal = np.unique(units, return_inverse=True)
    n = len(np.unique(ordinal))
    draw = np.random.default_rng(data.SEED + 5).integers(n, size=(10000, n))
    results = {}
    for shot, rows in scores.items():
        random = np.mean([rows[f"random_{i}"]
                          for i in range(len(RANDOM_SEEDS))], axis=0)
        views = ("mean", "clean", "transformed") if spec.augmented else ("mean",)
        result = {}
        for j, view in enumerate(views):
            estimates = {}
            for label, values in (
                ("asrr_metric", rows["asrr"]), ("random_metric", random),
                ("random_minus_asrr", random - rows["asrr"]),
            ):
                if j == 0:
                    values = values.mean(1)
                else:
                    values = values[:, j - 1]
                values = np.stack([
                    values[ordinal == u].mean(0) for u in range(n)
                ])
                estimates[label] = estimate(values * [100, 1], draw)
            result[view] = estimates
        results[shot] = result
    return results


def run_dataset(dataset, *, tune_outer=False, diagonal_metric=False):
    started = time.monotonic()
    base = OUT / dataset
    if diagonal_metric:
        out = base / "diagonal_metric"
        reference = json.loads((base / "tuned_outer/results.json").read_text())
        locations = {lr: out / f"outer_{lr:g}"
                     for lr in reference["outer_adam_grid"]}
        test_offset = reference["test_seed_offset"]
    else:
        out = base / "tuned_outer" if tune_outer else base
        locations = {OUTER_LR: base}
        if tune_outer:
            locations[SMALL_OUTER_LR] = base / "stability_valid"
        test_offset = TUNED_TEST_OFFSET if tune_outer else 0
    if (out / "results.json").exists():
        return
    for location in (*locations.values(), out):
        location.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    spec = data.DATASETS[dataset]
    numeric = (
        torch.compile(target.adam_step, fullgraph=True, dynamic=False),
        torch.compile(target.score, fullgraph=True, dynamic=False),
    )
    objective = torch.compile(model.objective, fullgraph=True, dynamic=False)
    raw_source = data.panel(dataset, "train", device)
    raw_valid = data.panel(dataset, "valid", device)
    source = conversion.tensors(raw_source, device)
    valid = conversion.tensors(raw_valid, device)
    image = dataset not in ("har", "wisdm")
    raw_meta = data.meta_panel(dataset, META_IMAGE_EPISODES, device) if image else raw_source
    protocol = {
        "dataset": dataset, "layout": list(vars(spec.layout).values()),
        "support_per_class": list(spec.endpoints), "query_per_class": spec.held,
        "codes": spec.layout.hidden * spec.rank, "rank": spec.rank,
        "valid_episodes": spec.valid, "test_episodes": spec.test,
        "blocks_per_site": 4, "random_basis_seeds": list(RANDOM_SEEDS),
        "outer_steps": META_STEPS, "meta_batch": META_BATCH,
        "meta_support": spec.endpoints[0], "outer_adam_grid": list(locations),
        "meta_panel": panel_signature(raw_meta), "meta_class_permutation": image,
        "joint_start_and_metric": True, "target_full_batch_adam": list(target.RATES),
        "target_max_epochs": target.MAX_EPOCHS,
        "source_panel": panel_signature(raw_source),
        "valid_panel": panel_signature(raw_valid),
        "test_seed_offset": test_offset,
    }
    if diagonal_metric:
        changed = [key for key, value in protocol.items() if value != reference[key]]
        if changed:
            raise ValueError(f"Full-metric reference differs for {changed}")
        protocol["metric_structure"] = "diagonal"
        protocol["metric_parameters"] = spec.layout.sites * (
            spec.layout.fan_in + spec.layout.channels
        )
    banks = load_banks(base, dataset, spec, raw_source, source, valid, device,
                       numeric, require_existing=diagonal_metric)
    if diagonal_metric:
        protocol["basis_sha256"] = {key: signature(b) for key, b in banks.items()}
    freeze(out / "protocol.json", protocol)
    if not (base / "geometry.json").exists():
        freeze(base / "geometry.json", geometry(banks))
    train_panel = conversion.tensors(raw_meta, device) if image else source
    batch = meta_draws(train_panel, spec, device, permute_classes=image)
    fitted, candidates = {}, {}
    for lr, location in locations.items():
        fitted[lr], candidates[lr] = {}, {}
        for name, basis in banks.items():
            p = train(location / f"{name}.pt", basis, spec, batch, device,
                      objective, outer_lr=lr, diagonal_metric=diagonal_metric)
            fitted[lr][name] = p
            candidates[lr][name] = select_steps(location, name, p, valid, spec,
                                                 numeric)
    chosen = {}
    for name in banks:
        chosen[name] = {}
        for shot in map(str, spec.endpoints):
            rows = {lr: selected[name][shot]
                    for lr, selected in candidates.items()}
            lr = max(rows, key=lambda a: (rows[a]["accuracy"], -rows[a]["ce"]))
            chosen[name][shot] = {**rows[lr], "outer_lr": lr}
    freeze(out / "test_plan.json", chosen)
    del batch, source, valid
    held = data.panel(dataset, "test", device,
                      seed_offset=protocol["test_seed_offset"])
    test_panel = panel_signature(held)
    if diagonal_metric and test_panel != reference["test_panel"]:
        raise ValueError("Test episodes differ from the full-metric reference")
    test = conversion.tensors(held, device)
    scores, convergence = {}, {}
    for shot in spec.endpoints:
        sx, sy, qx, qy = conversion.support_prefix(test, spec.layout.outputs, shot)
        rows, notes = {}, {}
        for name in banks:
            selected = chosen[name][str(shot)]
            p = fitted[selected["outer_lr"]][name]
            start = target.initial_state(p, len(sx))
            support, query = target.features(p, sx, qx)
            rows[name], notes[name] = target.fit(
                start, support, sy, query, qy, p["output_map"],
                2 if spec.augmented else 1, selected["rate"], numeric,
                selected_epoch=selected["epoch"],
            )
            print(name, "test", shot, notes[name], flush=True)
        scores[shot], convergence[shot] = rows, notes
    raw = {f"s{shot}_{name}": x for shot, rows in scores.items()
           for name, x in rows.items()}
    np.savez_compressed(out / "test_scores.npz", units=held.units,
                        records=held.records, **raw)
    units = held.units if spec.clustered else np.arange(len(held.units))
    run.write_json(out / "results.json", {
        **protocol, "test_panel": test_panel,
        "selection": chosen, "convergence": convergence,
        "outer_selection_candidates": candidates,
        "test": summarize(scores, units, spec),
        "seconds": time.monotonic() - started,
    })
    print(dataset, "finished", time.monotonic() - started, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=tuple(data.DATASETS))
    parser.add_argument("--tune-outer", action="store_true")
    parser.add_argument("--diagonal-metric", action="store_true")
    args = parser.parse_args()
    for dataset in args.datasets:
        run_dataset(dataset, tune_outer=args.tune_outer,
                    diagonal_metric=args.diagonal_metric)
