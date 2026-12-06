"""Extract the CNN rotation sweep from one set of Aug-Omniglot train fits."""

import json

import numpy as np
import torch

from experiments.msr_reproduction_v1 import asrr_budget_sweep as budget
from experiments.msr_reproduction_v1 import build_asrr_conv4 as build
from experiments.msr_reproduction_v1 import matched_omniglot as run


SCALES = (
    0, 0.0625, 0.125, 0.25, 0.375, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 16,
)
REFERENCE = 0.5
BUDGET = 55776
NAME = "rotation_scale_2026-12-06"
OUT = run.REPORT / NAME
WORK = run.ROOT / NAME


def scale_name(scale):
    return f"lambda_{scale:g}"


def prepare(device):
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT / "bases.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text())
    with torch.no_grad():
        bank, clean, held = build.source_bank(device, fit_missing=False)
        profiles, signals, covariances, anchor, alignment_error = build.align_tasks(
            bank, clean, held, device
        )

    geometry = {}
    ranks = budget.RANKS[BUDGET]
    archive_path = budget.basis_path(BUDGET)
    archived, reference_digest = run.load_asrr_basis(archive_path)
    record_path = budget.REPORT / f"basis_{BUDGET}.json"
    archive_details = json.loads(record_path.read_text())
    if archive_details["sha256"] != reference_digest:
        raise ValueError("The archived baseline basis and its manifest disagree.")
    reference_error = 0.
    restored_error = 0.
    archived_geometry = {}
    for layer, rank, blocks in zip(run.LAYERS, ranks, build.BLOCKS, strict=True):
        weights = np.stack(profiles[layer])
        dimension = weights.shape[-1]
        signal = build.unit_frobenius(signals[layer] + signals[layer].T)
        guide = build.discriminant_basis(
            signal, covariances[layer] / len(weights), rank, build.RIDGE,
            np.empty((dimension, 0)),
        )
        geometry[layer] = []
        archived_geometry[layer] = []
        for index, block in enumerate(np.split(weights, blocks, axis=1)):
            rows = block.reshape(-1, dimension).T
            groups = build.signed_groups(build.unit_frobenius(rows @ rows.T), rank)
            residual = np.linalg.norm(rows - groups @ (groups.T @ rows))
            residual /= max(np.linalg.norm(rows), 1e-12)
            old = archived[layer][index].numpy().astype(np.float64)
            computed = build.basis_rotation(groups, guide)
            reference_error = max(reference_error, float(np.abs(
                apply_rotation(computed, REFERENCE * residual) - old
            ).max()))
            geometry[layer].append((float(residual), computed))

            # Recover the original geodesic from its stored point at lambda=0.5.
            # The signed basis fixes the orientation of all its principal angles.
            aligned, direction, angles, restore = build.basis_rotation(groups, old)
            previous = archive_details["layers"][layer]["signed_residual"][index]
            fraction = REFERENCE * previous
            original = aligned, direction, angles / fraction, restore
            restored_error = max(
                restored_error, abs(residual - previous),
                float(np.abs(apply_rotation(original, fraction) - old).max()),
                max(0., float(original[2].max()) - np.pi / 2),
            )
            archived_geometry[layer].append((previous, original))
        print(f"Computed rotation directions for {layer}", flush=True)

    use_archive = restored_error <= 1e-4
    if use_archive:
        geometry = archived_geometry
    print(f"Recomputed basis maximum error {reference_error:g}; "
          f"archive rotation reconstruction error {restored_error:g}", flush=True)
    canonical = {}
    candidates = []
    for scale in SCALES:
        fractions = tuple(
            min(1., scale * residual)
            for blocks in geometry.values() for residual, _ in blocks
        )
        if fractions in canonical:
            canonical[fractions]["scales"].append(scale)
            continue
        basis = {}
        for layer, blocks in geometry.items():
            factors = [apply_rotation(g, min(1., scale * residual))
                       for residual, g in blocks]
            array = np.stack(factors).astype(np.float32)
            gram = array.transpose(0, 2, 1) @ array
            error = np.abs(gram - np.eye(array.shape[-1])).max()
            if not np.isfinite(array).all() or error > 1e-5:
                raise ValueError(f"Invalid {layer} basis at lambda={scale:g}")
            basis[layer] = torch.from_numpy(array)

        path = WORK / f"{scale_name(scale)}.pt"
        if scale == REFERENCE and use_archive:
            path, digest = archive_path, reference_digest
        else:
            run.save_state(path, **basis)
            _, digest = run.load_asrr_basis(path)
        candidate = {
            "lambda": scale, "scales": [scale], "path": str(path), "sha256": digest,
            "fraction_range": [min(fractions), max(fractions)],
        }
        canonical[fractions] = candidate
        candidates.append(candidate)

    manifest = {
        "coefficients": BUDGET, "source_tasks": build.TASKS,
        "anchor_task": anchor, "alignment_logit_error": alignment_error,
        "reference_lambda": REFERENCE, "reference_max_abs_error": reference_error,
        "archive_geodesic_error": restored_error, "uses_archive_geodesic": use_archive,
        "candidates": candidates,
    }
    run.write_json(manifest_path, manifest)
    print(json.dumps(manifest), flush=True)
    return manifest


def apply_rotation(geometry, fraction):
    aligned, direction, angles, restore = geometry
    angles = fraction * angles
    return (aligned * np.cos(angles) + direction * np.sin(angles)) @ restore


if __name__ == "__main__":
    prepare(torch.device("cuda"))
