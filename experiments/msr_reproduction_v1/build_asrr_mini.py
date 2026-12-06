"""Extract the Aug-miniImageNet aSRR bases from ordinary train-task CNNs."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.asrr_transfer_refinement_v1.contrasts import discriminant_basis
from experiments.asrr_universal_v1.structure import signed_groups, unit_frobenius

from . import build_asrr_conv4 as source
from .images import conv_activation
from .matched_omniglot import load_asrr_basis, save_state, write_json
from .matched_omniglot_data import MINI_IMAGES, ImageTask, loader


def source_fits(task, batch, count, work, device, *, source_cache=None):
    support_task = ImageTask("miniimagenet", shots=5, mini_images=task.mini_images)
    panel = list(loader("train", batch, 0, count // batch, 0, task=support_task))
    paths, losses = [], []
    for index, (clean, held, classes) in enumerate(panel):
        first = index * batch
        path = work / f"source-{first:03d}.pt"
        if not path.is_file() and source_cache is not None:
            path = source_cache / path.name
        if path.is_file():
            fit = torch.load(path, map_location="cpu", weights_only=True)
            if not torch.equal(fit["classes"], classes):
                raise ValueError("Saved source tasks use different classes.")
        else:
            fit = source.dense_fits(
                clean, held, first, device, task=task, compile_updates=True,
                max_epochs=300,
            )
            save_state(path, **fit, classes=classes)
            print(json.dumps({
                "source_tasks": first + batch, "total": count,
                "max_epochs_in_batch": fit["epochs"],
                "held_accuracy": float(fit["held_hits"].float().mean() / 75),
            }), flush=True)
        paths.append(path)
        losses.append(fit["held_ce"])
    return panel, paths, torch.cat(losses)


def input_blocks(state, layers):
    return {
        key: (state[key + ".weight"].shape[1] // 16
              if key != "head" and state[key + ".weight"][0].numel() > 576
              else 1)
        for key in layers
    }


def moments(values, ways):
    blocks, width = values.shape[-2:]
    by_class = values.reshape(ways, -1, blocks, width)
    means = by_class.mean(1)
    centered = (by_class - means[:, None]).flatten(0, 1).transpose(0, 1)
    covariance = centered.transpose(1, 2) @ centered / centered.shape[1]
    return (means - means.mean(0)).transpose(0, 1), covariance


def input_statistics(state, images, layers, blocks, ways):
    statistics = {}
    for index, key in enumerate(layers[:-1]):
        weight = state[key + ".weight"]
        kernel = weight.shape[-1]
        pad = kernel // 2
        windows = F.pad(images, (pad,) * 4).unfold(2, kernel, 1).unfold(3, kernel, 1)
        rows = torch.linspace(0, images.shape[-2] - 1, min(4, images.shape[-2]),
                              device=images.device).round().long()
        cols = torch.linspace(0, images.shape[-1] - 1, min(4, images.shape[-1]),
                              device=images.device).round().long()
        patches = windows[:, :, rows[:, None], cols[None, :]]
        patches = patches.permute(0, 2, 3, 1, 4, 5)
        patches = patches.reshape(len(images), len(rows) * len(cols), blocks[key], -1)
        statistics[key] = moments(patches, ways)
        images = conv_activation(
            images, weight, state[key + ".bias"], state[key + ".gamma"],
            state[key + ".beta"], 1, same_padding=False,
        )
        if index < 4:
            images = F.max_pool2d(images, 2)
    statistics["head"] = moments(images.reshape(len(images), 1, 1, -1), ways)
    return statistics


@torch.no_grad()
def geometry(task, panel, paths, losses, device):
    layers = tuple(f"conv{i}" for i in range(task.layers)) + ("head",)
    restart = losses.argmin(1)
    anchor = losses.amin(1).argmin().item()
    batch = len(panel[0][0])
    fit = torch.load(paths[anchor // batch], map_location="cpu", weights_only=True)
    anchor_state = {k: v[anchor % batch, restart[anchor]]
                    for k, v in fit["parameters"].items()}
    anchor_profile = source.unit_filters(anchor_state, layers)
    blocks = input_blocks(anchor_state, layers)
    profiles = {key: [] for key in layers}
    signals, covariances = {}, {}
    for batch_id, ((clean, held, _), path) in enumerate(zip(panel, paths, strict=True)):
        fit = torch.load(path, map_location="cpu", weights_only=True)
        for index, (support, query) in enumerate(zip(clean, held, strict=True)):
            init = restart[batch_id * batch + index]
            raw = fit["parameters"]
            state = {k: v[index, init] for k, v in raw.items()}
            reference = source.unit_filters(state, layers)
            aligned = []
            for initialization in range(source.RESTARTS):
                candidate = {k: v[index, initialization] for k, v in raw.items()}
                weights = source.unit_filters(candidate, layers)
                aligned.append(source.align_filters(weights, reference)[0])
            average = {
                k: np.mean([value[k] for value in aligned], axis=0) for k in layers
            }
            aligned, order = source.align_filters(average, anchor_profile)
            for key in layers:
                weight = aligned[key]
                profiles[key].append(weight.reshape(len(weight), -1).astype(np.float32))
            fitted = source.align_state(state, order, device)
            support = support.to(device).float().div_(255)
            query = query.to(device).float().div_(255)
            train = input_statistics(fitted, support, layers, blocks, task.ways)
            held_out = input_statistics(fitted, query, layers, blocks, task.ways)
            for key in layers:
                a, within_a = train[key]
                b, within_b = held_out[key]
                signal = a.transpose(-1, -2) @ b / task.ways
                noise = (within_a + within_b) / 2
                if key not in signals:
                    signals[key], covariances[key] = signal.double(), noise.double()
                else:
                    signals[key].add_(signal)
                    covariances[key].add_(noise)
        if (batch_id + 1) % 8 == 0:
            aligned_tasks = (batch_id + 1) * batch
            print(json.dumps({"aligned_source_tasks": aligned_tasks}), flush=True)
    return (
        {k: np.stack(v) for k, v in profiles.items()},
        {k: v.cpu().numpy() for k, v in signals.items()},
        {k: v.cpu().numpy() / len(losses) for k, v in covariances.items()},
        blocks,
        anchor,
    )


def layer_basis(weights, signal, noise, input_count, output_count):
    dimension = weights.shape[-1] // input_count
    rank = (dimension + 1) // 2
    guides = [
        discriminant_basis(
            unit_frobenius(a + a.T), b, rank, source.RIDGE,
            np.empty((dimension, 0)),
        )
        for a, b in zip(signal, noise, strict=True)
    ]

    def build_output_block(block):
        factors = []
        for rows, guide in zip(np.split(block, input_count, axis=-1), guides, strict=True):
            rows = rows.reshape(-1, dimension).T
            groups = signed_groups(unit_frobenius(rows @ rows.T), rank)
            residue = np.linalg.norm(rows - groups @ (groups.T @ rows))
            residue /= max(np.linalg.norm(rows), 1e-12)
            rotated = source.rotate_basis(groups, guide, source.ROTATION_SCALE * residue)
            factors.append(rotated)
        return np.stack(factors).astype(np.float32)

    with ThreadPoolExecutor(max_workers=min(8, output_count)) as workers:
        groups = np.split(weights, output_count, axis=1)
        basis = np.stack(list(workers.map(build_output_block, groups)))
    error = np.max(np.abs(basis.swapaxes(-1, -2) @ basis - np.eye(rank)))
    if not np.isfinite(basis).all() or error > 1e-5:
        raise ValueError(f"Invalid rotated basis, orthogonality error {error}")
    tensor = torch.from_numpy(basis[:, 0] if input_count == 1 else basis)
    return tensor, {
        "shape": list(tensor.shape), "orthogonality_error": float(error),
        "coefficients": weights.shape[1] * input_count * rank,
    }


def build(args):
    device = torch.device("cuda")
    task = ImageTask("miniimagenet", shots=args.shots, mini_images=args.images)
    batch = 4 if args.shots == 1 else 2
    if args.tasks % batch:
        raise ValueError("The source task count must be divisible by the batch size.")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.source_cache is not None:
        args.source_cache.mkdir(parents=True, exist_ok=True)
    output = args.out / "basis.pt"
    if output.is_file() and (args.out / "basis.json").is_file():
        _, digest = load_asrr_basis(output)
        if json.loads((args.out / "basis.json").read_text())["sha256"] != digest:
            raise ValueError("The existing basis does not match its manifest.")
        return
    started = time.monotonic()
    panel, paths, losses = source_fits(
        task, batch, args.tasks, args.out, device, source_cache=args.source_cache,
    )
    profiles, signals, covariances, blocks, anchor = geometry(
        task, panel, paths, losses, device,
    )
    bases, layers = {}, {}
    for layer, weights in profiles.items():
        output_count = 1 if layer == "head" else weights.shape[1] // 4
        bases[layer], layers[layer] = layer_basis(
            weights, signals[layer], covariances[layer], blocks[layer], output_count,
        )
        print(layer, layers[layer], flush=True)
    save_state(output, **bases)
    _, digest = load_asrr_basis(output)
    write_json(args.out / "basis.json", {
        "sha256": digest, "model_shots": args.shots,
        "source_tasks": args.tasks, "source_support_shots": 5,
        "source_fits": args.tasks * source.RESTARTS,
        "source_epoch_limit": 300, "anchor_task": anchor,
        "source_selected_ce": float(losses.mean()),
        "source_patch_grid_side": 4, "wide_input_channel_blocks": 16,
        "source_classes": "training split only",
        "layers": layers, "seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, choices=(1, 5), required=True)
    parser.add_argument("--images", type=Path, default=MINI_IMAGES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path)
    parser.add_argument("--tasks", type=int, default=source.TASKS)
    args = parser.parse_args()
    torch.set_num_threads(2)
    build(args)
