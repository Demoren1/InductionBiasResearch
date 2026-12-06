"""Build a frozen 13,992-coefficient Conv4 basis from Aug-Omniglot train fits."""

import argparse
import fcntl
import itertools
import json
import time

import numpy as np
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision import transforms

from experiments.asrr_transfer_refinement_v1.contrasts import discriminant_basis
from experiments.asrr_universal_v1.structure import signed_groups, unit_frobenius

from .images import conv_activation, forward, initialize, same_pad
from .matched_omniglot import LAYERS, load_asrr_basis, save_state, write_json
from .matched_omniglot_data import (
    DEFAULT_TASK,
    HELD,
    REPORT,
    ROOT,
    SHOTS,
    WAYS,
    OmniglotAugmentation,
    loader,
)


TASKS, RESTARTS, TASK_BATCH = 144, 4, 8
START_SEED, VIEW_SEED = 798214, 104527
RANKS = (2, 72, 72, 72, 8)
BLOCKS = (16, 16, 16, 16, 1)
RATE, PATIENCE, MIN_DELTA = 0.003, 30, 1e-4
RIDGE, ROTATION_SCALE = 0.03, 0.5
SOURCE = ROOT / "asrr_source"


def view_cycles(clean, first_task, *, ways=WAYS, shots=SHOTS):
    side = clean.shape[-1]
    grayscale = clean.shape[-3] == 1
    crop = transforms.RandomResizedCrop(side, scale=(0.8, 1.0))
    flip = transforms.Compose(
        [transforms.RandomVerticalFlip(), transforms.RandomHorizontalFlip()]
    )
    rotation = transforms.RandomRotation(
        30, interpolation=transforms.InterpolationMode.BILINEAR
    )
    views = (None, crop, flip, rotation, OmniglotAugmentation(side))
    count = len(views)
    originals = clean.numpy()
    for cycle in itertools.count():
        mixed = np.empty((count, *originals.shape), dtype=originals.dtype)
        for task, drawings in enumerate(originals):
            layout_seed, augment_seed = np.random.SeedSequence(
                [VIEW_SEED, first_task + task, cycle]
            ).spawn(2)
            rng = np.random.default_rng(layout_seed)
            offsets = np.concatenate([rng.permutation(shots) for _ in range(ways)])
            torch.default_generator.manual_seed(
                int(augment_seed.generate_state(1, dtype=np.uint64)[0])
            )
            for epoch in range(count):
                for drawing, offset in enumerate(offsets):
                    transform = views[(epoch + offset) % count]
                    pixels = drawings[drawing]
                    if transform is None:
                        mixed[epoch, task, drawing] = pixels
                    elif grayscale:
                        mixed[epoch, task, drawing, 0] = transform(
                            Image.fromarray(pixels[0])
                        )
                    else:
                        image = transform(Image.fromarray(pixels.transpose(1, 2, 0)))
                        mixed[epoch, task, drawing] = np.asarray(image).transpose(2, 0, 1)
        yield from torch.from_numpy(mixed)


def dense_forward(parameters, images):
    return forward(parameters, images, 4, "omniglot", "maml", same_padding=True)


def dense_fits(
    clean, held, first_task, device, *, task=DEFAULT_TASK, compile_updates=False,
    max_epochs=None,
):
    initial = []
    for restart in range(RESTARTS):
        torch.manual_seed(START_SEED + restart)
        state, _, depth = initialize(task.dataset, task.shots, task.ways, "maml", "cpu")
        initial.append(state)
    parameters = {
        name: torch.stack([state[name].detach() for state in initial])
        .repeat(len(clean), *([1] * value.ndim))
        .to(device)
        .requires_grad_()
        for name, value in initial[0].items()
    }
    optimizer = torch.optim.Adam(
        list(parameters.values()), lr=RATE, fused=device.type == "cuda",
        capturable=compile_updates,
    )
    count = len(clean) * RESTARTS
    if task == DEFAULT_TASK:
        predictions = torch.vmap(dense_forward)
    else:
        def predict(state, images):
            return forward(
                state, images, depth, task.dataset, "maml",
                same_padding=task.dataset == "omniglot",
            )

        predictions = torch.vmap(predict)
    source_shots = clean.shape[1] // task.ways
    labels = torch.arange(task.ways, device=device)
    cy = labels.repeat_interleave(source_shots).expand(count, -1)
    vy = labels.repeat_interleave(task.held).expand(count, -1)
    vx = held.to(device).repeat_interleave(RESTARTS, 0).float().div_(255)
    active = torch.ones(count, dtype=torch.bool, device=device)
    best_ce = torch.full((count,), float("inf"), device=device)
    significant_ce = best_ce.clone()
    stale = torch.zeros(count, dtype=torch.long, device=device)
    best_epoch = stale.clone()
    best_hits = stale.clone()
    best = {name: value.detach().clone() for name, value in parameters.items()}
    views = view_cycles(clean, first_task, ways=task.ways, shots=source_shots)
    if max_epochs is not None:
        views = itertools.islice(views, max_epochs)

    def source_loss(state, images, enabled):
        logits = predictions(state, images)
        train_ce = F.cross_entropy(logits.transpose(1, 2), cy, reduction="none")
        return torch.where(enabled, train_ce.mean(1), 0).sum()

    objective = torch.compile(source_loss, fullgraph=True) if compile_updates else source_loss
    graph = None
    for epoch, view in enumerate(views, 1):
        sx = view.to(device).repeat_interleave(RESTARTS, 0).float().div_(255)
        if compile_updates:
            if graph is None:
                static_sx = sx.clone()
                graph = capture_source_update(optimizer, parameters, objective, static_sx, active)
            else:
                static_sx.copy_(sx)
                graph.replay()
        else:
            optimizer.zero_grad(set_to_none=True)
            objective(parameters, sx, active).backward()
            optimizer.step()
        with torch.no_grad():
            logits = predictions(parameters, vx)
            valid_ce = F.cross_entropy(
                logits.transpose(1, 2), vy, reduction="none"
            ).mean(1)
            improved = active & (valid_ce < best_ce)
            best_ce = torch.where(improved, valid_ce, best_ce)
            best_epoch = torch.where(improved, epoch, best_epoch)
            best_hits = torch.where(improved, (logits.argmax(-1) == vy).sum(1), best_hits)
            for name, value in parameters.items():
                mask = improved.view(-1, *([1] * (value.ndim - 1)))
                best[name].copy_(torch.where(mask, value, best[name]))
            significant = active & (valid_ce < significant_ce - MIN_DELTA)
            significant_ce = torch.where(significant, valid_ce, significant_ce)
            stale = torch.where(significant, 0, stale + active)
            active &= stale < PATIENCE
            if not active.any().item():
                break
    if not torch.isfinite(best_ce).all().item():
        raise FloatingPointError("A source Conv4 did not reach a finite validation loss.")
    return {
        "parameters": {
            name: value.cpu().reshape(len(clean), RESTARTS, *value.shape[1:])
            for name, value in best.items()
        },
        "selected_epoch": best_epoch.cpu().reshape(len(clean), RESTARTS),
        "held_ce": best_ce.cpu().reshape(len(clean), RESTARTS),
        "held_hits": best_hits.cpu().reshape(len(clean), RESTARTS),
        "epochs": epoch,
    }


def capture_source_update(optimizer, parameters, objective, images, active):
    stream = torch.cuda.Stream(device=images.device)
    current = torch.cuda.current_stream(images.device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            objective(parameters, images, active).backward()
        for parameter in parameters.values():
            optimizer.state[parameter].update(
                step=parameter.new_zeros((), dtype=torch.float32),
                exp_avg=torch.zeros_like(parameter),
                exp_avg_sq=torch.zeros_like(parameter),
            )
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        optimizer.zero_grad(set_to_none=True)
        objective(parameters, images, active).backward()
        optimizer.step()
    first_state = next(iter(optimizer.state.values()))
    if int(first_state["step"].item()) == 0:
        graph.replay()
    return graph


def unit_filters(state, layers=LAYERS):
    weights = {}
    for layer in layers:
        weight = state[layer + ".weight"].numpy().astype(np.float64)
        norm = np.linalg.norm(weight.reshape(len(weight), -1), axis=1)
        weights[layer] = weight / norm.clip(1e-12).reshape(
            -1, *([1] * (weight.ndim - 1))
        )
    return weights


def align_filters(source, reference):
    result, orders = {}, {}
    previous = None
    for layer, weight in source.items():
        if previous is not None:
            weight = weight.reshape(len(weight), len(previous), -1)[:, previous].reshape(weight.shape)
        if layer == "head":
            order = np.arange(len(weight))
        else:
            target = reference[layer].reshape(len(weight), -1)
            profile = weight.reshape(len(weight), -1)
            order = linear_sum_assignment(-(target @ profile.T))[1]
        result[layer] = weight[order]
        orders[layer] = order
        previous = order
    return result, orders


def align_state(source, orders, device):
    state = {}
    previous = None
    for layer, row_order in orders.items():
        order = torch.from_numpy(row_order)
        weight = source[layer + ".weight"]
        if previous is not None:
            weight = weight.reshape(len(weight), len(previous), -1).index_select(
                1, previous
            ).reshape(weight.shape)
        state[layer + ".weight"] = weight.index_select(0, order).to(device)
        suffixes = ("bias",) if layer == "head" else ("bias", "gamma", "beta")
        for suffix in suffixes:
            key = layer + "." + suffix
            state[key] = source[key].index_select(0, order).to(device)
        previous = order
    return state


def moments(values):
    by_class = values.reshape(WAYS, -1, values.shape[-1])
    means = by_class.mean(1)
    centered = (by_class - means[:, None]).flatten(0, 1)
    return means - means.mean(0), centered.mT @ centered / len(centered)


def input_moments(state, images):
    result = {}
    for layer in LAYERS[:-1]:
        patches = F.unfold(same_pad(images, 3, 2), 3, stride=2).transpose(1, 2)
        result[layer] = moments(patches)
        images = conv_activation(
            images, state[layer + ".weight"], state[layer + ".bias"],
            state[layer + ".gamma"], state[layer + ".beta"], 2, same_padding=True,
        )
    result["head"] = moments(images.mean((-2, -1)))
    return result


def align_tasks(bank, clean, held, device):
    restarts = bank["held_ce"].argmin(1)
    anchor = bank["held_ce"].amin(1).argmin().item()
    raw = bank["parameters"]
    selected = [
        {name: value[task, restart] for name, value in raw.items()}
        for task, restart in enumerate(restarts)
    ]
    anchor_filters = unit_filters(selected[anchor])
    profiles, signals, covariances = {}, {}, {}
    preservation_error = 0.0
    for task, state in enumerate(selected):
        reference = unit_filters(state)
        fits = [
            align_filters(unit_filters({
                name: value[task, restart] for name, value in raw.items()
            }), reference)[0]
            for restart in range(RESTARTS)
        ]
        mean = {layer: np.mean([fit[layer] for fit in fits], axis=0) for layer in LAYERS}
        aligned, orders = align_filters(mean, anchor_filters)
        for layer, weight in aligned.items():
            profiles.setdefault(layer, []).append(weight.reshape(len(weight), -1))
        sx = clean[task].to(device).float().div_(255)
        vx = held[task].to(device).float().div_(255)
        fitted = align_state(state, orders, device)
        if task == 0:
            unaligned = {name: value.to(device) for name, value in state.items()}
            before, after = dense_forward(unaligned, sx), dense_forward(fitted, sx)
            preservation_error = (before - after).abs().max().item()
            if preservation_error > 1e-3:
                raise ValueError("Channel alignment changed the Dense predictions.")
        train, valid = input_moments(fitted, sx), input_moments(fitted, vx)
        for layer in LAYERS:
            a, within_a = train[layer]
            b, within_b = valid[layer]
            signal = (a.mT @ b / WAYS).cpu().double().numpy()
            covariance = ((within_a + within_b) / 2).cpu().double().numpy()
            if layer not in signals:
                signals[layer], covariances[layer] = signal, covariance
            else:
                signals[layer] += signal
                covariances[layer] += covariance
    return profiles, signals, covariances, anchor, preservation_error


def basis_rotation(groups, guide):
    left, cosines, right = np.linalg.svd(groups.T @ guide, full_matrices=False)
    aligned = groups @ left
    delta = guide @ right.T - aligned * cosines
    sines = np.linalg.norm(delta, axis=0)
    direction = delta / sines.clip(1e-12)
    return aligned, direction, np.arctan2(sines, cosines), left.T


def rotate_basis(groups, guide, fraction):
    aligned, direction, angles, restore_coordinates = basis_rotation(
        groups, guide
    )
    angles = fraction * angles
    return (
        aligned * np.cos(angles) + direction * np.sin(angles)
    ) @ restore_coordinates


def assemble(
    profiles, signals, covariances, *, ranks=RANKS, block_counts=BLOCKS,
    layers=LAYERS,
):
    bases, details = {}, {}
    for layer, rank, blocks in zip(layers, ranks, block_counts, strict=True):
        weights = np.stack(profiles[layer])
        width, dimension = weights.shape[1:]
        signal = unit_frobenius(signals[layer] + signals[layer].T)
        guide = discriminant_basis(
            signal, covariances[layer] / len(weights), rank, RIDGE,
            np.empty((dimension, 0)),
        )
        residuals, factors = [], []
        for block in np.split(weights, blocks, axis=1):
            rows = block.reshape(-1, dimension).T
            groups = signed_groups(unit_frobenius(rows @ rows.T), rank)
            residual = np.linalg.norm(rows - groups @ (groups.T @ rows))
            residual /= max(np.linalg.norm(rows), 1e-12)
            factors.append(rotate_basis(groups, guide, min(1, ROTATION_SCALE * residual)))
            residuals.append(float(residual))
        basis = np.stack(factors).astype(np.float32)
        error = float(np.abs(basis.transpose(0, 2, 1) @ basis - np.eye(rank)).max())
        if not np.isfinite(basis).all() or error > 1e-5:
            raise ValueError(f"Invalid orthonormal basis on {layer}")
        bases[layer] = torch.from_numpy(basis)
        details[layer] = {
            "shape": list(basis.shape),
            "coefficients": width * rank,
            "signed_residual": residuals,
            "orthogonality_error": error,
        }
    return bases, details


def source_bank(device, *, fit_missing=True):
    started = time.monotonic()
    records, clean_parts, held_parts = [], [], []
    for batch, (clean, held, classes) in enumerate(
        loader("train", TASK_BATCH, 0, TASKS // TASK_BATCH, 0)
    ):
        first = batch * TASK_BATCH
        checkpoint = SOURCE / f"tasks-{first:03d}.pt"
        if checkpoint.is_file():
            fit = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if not torch.equal(fit["classes"], classes):
                raise ValueError(f"Unexpected source tasks in {checkpoint}")
        elif fit_missing:
            fit = dense_fits(clean, held, first, device)
            fit["classes"] = classes
            save_state(checkpoint, **fit)
        else:
            raise FileNotFoundError(checkpoint)
        records.append(fit)
        clean_parts.append(clean)
        held_parts.append(held)
        if fit_missing:
            print(json.dumps({
                "stage": "source_conv4",
                "tasks": first + len(clean),
                "model_fits": (first + len(clean)) * RESTARTS,
                "max_epochs_in_batch": fit["epochs"],
                "seconds": time.monotonic() - started,
            }), flush=True)
    bank = {
        key: torch.cat([record[key] for record in records])
        for key in ("held_ce", "held_hits", "selected_epoch")
    }
    bank["parameters"] = {
        name: torch.cat([record["parameters"][name] for record in records])
        for name in records[0]["parameters"]
    }
    return bank, torch.cat(clean_parts), torch.cat(held_parts)


def build(device):
    started = time.monotonic()
    output = ROOT / "asrr_basis.pt"
    report = REPORT / "asrr" / "basis.json"
    if output.is_file() and report.is_file():
        _, digest = load_asrr_basis(output)
        if json.loads(report.read_text())["sha256"] != digest:
            raise ValueError("The saved basis does not match its manifest.")
        return
    SOURCE.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    bank, clean, held = source_bank(device)
    fits_at = time.monotonic()
    with torch.no_grad():
        geometry = align_tasks(bank, clean, held, device)
    profiles, signals, covariances, anchor, error = geometry
    bases, layers = assemble(profiles, signals, covariances)
    count = sum(row["coefficients"] for row in layers.values())
    if count != 13992:
        raise ValueError(f"Expected 13,992 coefficients, found {count}")
    save_state(output, **bases)
    _, digest = load_asrr_basis(output)
    metadata = {
        "file": str(output),
        "sha256": digest,
        "source_views": ["clean", "crop", "flip", "rotation", "combined"],
        "source_tasks": TASKS,
        "restarts": RESTARTS,
        "source_init_seed": START_SEED,
        "view_seed": VIEW_SEED,
        "source_adam_rate": RATE,
        "patience": PATIENCE,
        "min_delta": MIN_DELTA,
        "rotation_scale": ROTATION_SCALE,
        "ridge": RIDGE,
        "learnable_filter_coefficients": count,
        "layers": layers,
        "anchor_task": anchor,
        "alignment_logit_error": error,
        "source_median_selected_epoch": bank["selected_epoch"].float().median().item(),
        "source_held_accuracy": bank["held_hits"].float().mean().item() / (WAYS * HELD),
        "source_held_ce": bank["held_ce"].mean().item(),
        "source_fit_seconds": fits_at - started,
        "basis_seconds": time.monotonic() - fits_at,
    }
    write_json(report, metadata)
    print(json.dumps({"stage": "basis_frozen", **metadata}), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda")
    args = cli.parse_args()
    torch.set_num_threads(2)
    SOURCE.mkdir(parents=True, exist_ok=True)
    with (SOURCE / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        build(torch.device(args.device))
