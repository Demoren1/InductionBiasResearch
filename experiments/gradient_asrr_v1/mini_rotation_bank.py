"""Extract rotation candidates from the original Aug-miniImageNet CNN fits."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.msr_reproduction_v1 import build_asrr_mini as build
from experiments.msr_reproduction_v1 import matched_omniglot as run

from .omniglot_rotation_bank import REFERENCE, SCALES, apply_rotation, scale_name


NAME = "mini_rotation_scale_2026-12-06"
OUT = run.REPORT / NAME
WORK = run.ROOT / NAME
CELLS = ("miniimagenet_5w1s", "miniimagenet_5w5s")


def basis_folder(shots):
    return run.ROOT / "cnn_table_2026-12-04" / f"miniimagenet_{shots}shot"


def layer_rotations(weights, signal, noise, input_count, saved, workers):
    dimension = weights.shape[-1] // input_count
    rank = saved.shape[-1]
    if input_count == 1:
        saved = saved[:, None]
    guides = [
        build.discriminant_basis(
            build.unit_frobenius(a + a.T), b, rank, build.source.RIDGE,
            np.empty((dimension, 0)),
        )
        for a, b in zip(signal, noise, strict=True)
    ]

    def output_rotations(entry):
        weight, previous = entry
        output = []
        for block, guide, old in zip(
            np.split(weight, input_count, axis=-1), guides, previous, strict=True,
        ):
            rows = block.reshape(-1, dimension).T
            signed = build.signed_groups(build.unit_frobenius(rows @ rows.T), rank)
            residual = np.linalg.norm(rows - signed @ (signed.T @ rows))
            residual /= max(np.linalg.norm(rows), 1e-12)
            old = old.astype(np.float64)
            computed = build.source.basis_rotation(signed, guide)
            fraction = REFERENCE * residual
            aligned, direction, angles, restore = build.source.basis_rotation(signed, old)
            full_angles = angles / fraction if fraction > 0.0 else np.zeros_like(angles)
            recovered = aligned, direction, full_angles, restore
            recovered_error = max(
                float(np.abs(apply_rotation(recovered, fraction) - old).max()),
                max(0.0, float(full_angles.max()) - np.pi / 2),
            )
            rebuilt_error = float(np.abs(apply_rotation(computed, fraction) - old).max())
            output.append((float(residual), computed, recovered, recovered_error, rebuilt_error))
        return output

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(
            output_rotations,
            zip(np.split(weights, len(saved), axis=1), saved, strict=True),
        ))


def tensor_at_scale(blocks, scale, input_count, use_archive, pool):
    def output_basis(rotations):
        return np.stack([
            apply_rotation(recovered if use_archive else computed, min(1.0, scale * residue))
            for residue, computed, recovered, _, _ in rotations
        ]).astype(np.float32)

    array = np.stack(list(pool.map(output_basis, blocks)))
    return torch.from_numpy(array[:, 0] if input_count == 1 else array)


def prepare(shots, bank_path, workers):
    cell = f"miniimagenet_5w{shots}s"
    out = OUT / cell
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "bases.json"
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if all(Path(row["path"]).is_file() for row in record["candidates"]):
            return
    bank_path.mkdir(parents=True, exist_ok=True)
    previous = basis_folder(shots)
    metadata = json.loads((previous / "basis.json").read_text())
    archive_path = previous / "basis.pt"
    archived, digest = run.load_asrr_basis(archive_path)
    if digest != metadata["sha256"]:
        raise ValueError("Archived basis does not match its manifest")
    task = run.ImageTask("miniimagenet", shots=shots)
    batch = 4 if shots == 1 else 2
    count = metadata["source_tasks"]
    pointer = previous.with_name(previous.name + "_source_cache.path")
    cache = Path(pointer.read_text().strip()) if pointer.is_file() else previous
    for first in range(0, count, batch):
        path = previous / f"source-{first:03d}.pt"
        if not path.is_file() and not (cache / path.name).is_file():
            raise FileNotFoundError(path)

    device = torch.device("cuda")
    panel, fits, losses = build.source_fits(
        task, batch, count, previous, device, source_cache=cache,
    )
    profiles, signals, covariances, input_blocks, anchor = build.geometry(
        task, panel, fits, losses, device,
    )
    if anchor != metadata["anchor_task"]:
        raise ValueError("The source fits selected a different alignment anchor")
    rotations = {}
    for name, weights in profiles.items():
        rotations[name] = layer_rotations(
            weights, signals[name], covariances[name], input_blocks[name],
            archived[name].numpy(), workers,
        )
        print(f"Computed rotation directions for {name}", flush=True)
    entries = [r for outputs in rotations.values() for entries in outputs for r in entries]
    archive_error = max(r[3] for r in entries)
    rebuilt_error = max(r[4] for r in entries)
    use_archive = archive_error <= 1e-4
    print(f"Archived geodesic error {archive_error:g}, rebuilt basis error {rebuilt_error:g}",
          flush=True)

    canonical = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for scale in SCALES:
            fractions = tuple(min(1.0, scale * r[0]) for r in entries)
            if fractions in canonical:
                canonical[fractions]["scales"].append(scale)
                continue
            if scale == REFERENCE and use_archive:
                path, candidate_digest = archive_path, digest
            else:
                basis = {
                    name: tensor_at_scale(blocks, scale, input_blocks[name], use_archive, pool)
                    for name, blocks in rotations.items()
                }
                for name, tensor in basis.items():
                    array = tensor.numpy()
                    gram = array.swapaxes(-1, -2) @ array
                    error = np.abs(gram - np.eye(array.shape[-1])).max()
                    if not np.isfinite(array).all() or error > 1e-5:
                        raise ValueError(f"Invalid {name} basis at lambda={scale:g}")
                path = bank_path / f"{scale_name(scale)}.pt"
                run.save_state(path, **basis)
                _, candidate_digest = run.load_asrr_basis(path)
            canonical[fractions] = {
                "lambda": scale, "scales": [scale], "path": str(path),
                "sha256": candidate_digest,
                "fraction_range": [min(fractions), max(fractions)],
            }
            print(cell, scale_name(scale), candidate_digest, flush=True)

    result = {
        "cell": cell, "archived_basis_sha256": digest, "source_tasks": count,
        "anchor_task": anchor, "archive_geodesic_error": archive_error,
        "reference_max_abs_error": rebuilt_error, "uses_archive_geodesic": use_archive,
        "coefficients": sum(row["coefficients"] for row in metadata["layers"].values()),
        "candidates": list(canonical.values()),
    }
    run.write_json(manifest, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=int, choices=(1, 5))
    parser.add_argument("bank_path", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    prepare(args.shots, args.bank_path, args.workers)
