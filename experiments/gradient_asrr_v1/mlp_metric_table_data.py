"""Endpoint episodes for the six benchmarks in the paper's MLP table."""

from dataclasses import dataclass
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from experiments.asrr_benchmark_families_v1 import panels as family
from experiments.aug_miniimagenet_v1.panels import local_features
from experiments.msr_reproduction_v1.images_data import augment_query
from experiments.msr_reproduction_v1.matched_omniglot_data import MINI_IMAGES
from experiments.msr_reproduction_v1.matched_omniglot_data import ROOT as OMNI
from experiments.paper_recovery_extension_v1.har import class_pools
from experiments.real_group_transfer_v1.data import Panel
from experiments.real_group_transfer_v1.optimization import Layout

from . import metric_benchmark_data as previous


RAW = Path("artifacts/local/mlp_metric_table_data")
SEED = 496731
WISDM = family.ROOT / "wisdm/panel_registration.json"


@dataclass(frozen=True)
class Dataset:
    layout: Layout
    endpoints: tuple[int, int]
    held: int
    valid: int
    test: int
    rank: int
    augmented: bool = False
    clustered: bool = False


DATASETS = {
    "mnist_torus": Dataset(Layout(1, 784, 64, 2), (1, 500), 20, 20, 40, 32,
                          clustered=True),
    "aug_omniglot": Dataset(Layout(1, 784, 64, 5), (1, 15), 5, 24, 64, 32,
                            augmented=True),
    "fc100": Dataset(Layout(16, 48, 8, 5), (5, 500), 100, 8, 24, 24),
    "aug_miniimagenet": Dataset(Layout(16, 48, 8, 5), (5, 500), 15, 8, 24, 24,
                                augmented=True),
    "har": Dataset(Layout(1, 561, 16, 6), (1, 14), 5, 15, 36, 8,
                   clustered=True),
    "wisdm": Dataset(Layout(4, 64, 8, 18), (1, 22), 12, 14, 36, 9,
                     clustered=True),
}


def augmented_omniglot(x, seed, device):
    images = torch.as_tensor(x, device=device).reshape(-1, 1, 28, 28)
    generator = torch.Generator(device=device).manual_seed(seed)
    parts = []
    for chunk in images.split(2048):
        value = augment_query(chunk.float().div(255), generator)
        parts.append(value.mul(255).round().to(torch.uint8).cpu())
    return torch.cat(parts).numpy().reshape(x.shape)


def image_panel(dataset, phase, count, shots, query, seed, device, *, source=False):
    split = "val" if phase == "valid" else phase
    path = (OMNI / "images" if dataset == "aug_omniglot" else MINI_IMAGES)
    images = np.load(path / f"{split}.npy", mmap_mode="r")
    rng = np.random.default_rng(seed)
    classes = np.stack([
        rng.choice(len(images), 5, replace=False) for _ in range(count)
    ])
    ids = np.stack([
        rng.choice(images.shape[1], shots + query, replace=False)
        for _ in range(count * 5)
    ]).reshape(count, 5, -1)
    records = np.concatenate((classes[:, :, None], ids), axis=-1)
    if dataset == "aug_omniglot":
        turns = rng.integers(0, 4, size=classes.shape)
        frames = np.stack([
            np.rot90(images[c, row], int(turn), axes=(-2, -1))
            for c, row, turn in zip(
                classes.ravel(), ids.reshape(count * 5, -1), turns.ravel(),
                strict=True,
            )
        ]).reshape(count, 5, -1, 1, 784)
        sx = frames[:, :, :shots].copy()
        if source:
            sx[:, :, 5:] = augmented_omniglot(sx[:, :, 5:], seed + 1, device)
        qx = frames[:, :, shots:].reshape(count, -1, 1, 784)
        changed = augmented_omniglot(qx, seed + 2, device)
        records = np.concatenate((records, turns[:, :, None]), axis=-1)
    else:
        index = classes[..., None] * images.shape[1] + ids[:, :, :shots]
        unique, inverse = np.unique(index, return_inverse=True)
        pixels = images[unique // images.shape[1], unique % images.shape[1]]
        sx = local_features(pixels, device)[inverse].reshape(
            count, 5, shots, 16, 48,
        )
        raw = images[classes[..., None], ids[:, :, shots:]].reshape(
            -1, 3, 84, 84,
        )
        generator = torch.Generator(device=device).manual_seed(seed + 2)
        qx = local_features(raw, device).reshape(count, -1, 16, 48)
        changed = local_features(raw, device, generator).reshape(qx.shape)
    sy = previous.labels(count, 5, shots)
    qy = previous.labels(count, 5, query)
    return Panel(
        sx.reshape(count, 5 * shots, *sx.shape[-2:]), sy,
        np.concatenate((qx, changed), axis=1), np.concatenate((qy, qy), axis=1),
        np.arange(count), records,
    )


@lru_cache(maxsize=2)
def har_data(split):
    names = (f"X_{split}.txt", f"y_{split}.txt", f"subject_{split}.txt")
    with zipfile.ZipFile(RAW / "uci_har.zip") as outer:
        nested = [n for n in outer.namelist() if n.endswith(".zip")]
        if nested:
            with zipfile.ZipFile(BytesIO(outer.read(nested[0]))) as inner:
                arrays = [np.loadtxt(inner.open(f"UCI HAR Dataset/{split}/{n}"))
                          for n in names]
        else:
            arrays = [np.loadtxt(outer.open(f"UCI HAR Dataset/{split}/{n}"))
                      for n in names]
    x, y, subject = arrays
    return x.astype(np.float32), y.astype(np.int64) - 1, subject.astype(np.int64)


def har_panel(phase, count, shots, query, seed):
    x, y, subject = har_data("test" if phase == "test" else "train")
    ids = np.unique(subject)
    rng = np.random.default_rng(seed)
    if phase == "train":
        rng = np.random.default_rng(2611141123)
        units = np.arange(4)
        groups = [class_pools(y, subject, group)
                  for group in ids[:16].reshape(4, 4)]
        smallest = min(len(pool) for group in groups for pool in group)
        shots, query = int(smallest * .70), int(smallest * .15)
        selected = [[rng.permutation(pool) for pool in group] for group in groups]
        # Use the archived structure hold-out after the separate numerical split.
        rows = np.stack([np.stack([
            np.r_[pool[:shots], pool[shots + query:shots + 2 * query]]
            for pool in group
        ]) for group in selected]).astype(np.int64)
    else:
        held = ids[16:] if phase == "valid" else ids
        units = np.tile(held, (count + len(held) - 1) // len(held))[:count]
        rows = np.stack([np.stack([
            rng.choice(pool, shots + query, replace=False)
            for pool in class_pools(y, subject, [person])
        ]) for person in units])
    support = rows[:, :, :shots].reshape(count, -1)
    held = rows[:, :, shots:].reshape(count, -1)
    return Panel(x[support][:, :, None], y[support], x[held][:, :, None], y[held],
                 units, rows)


@lru_cache(maxsize=1)
def wisdm_pools():
    record = json.loads(WISDM.read_text())
    classes = record["classes"]
    center, scale = (np.array(record[k], dtype=np.float32)
                     for k in ("center", "scale"))
    pools = {}
    for subject in sum(record["splits"].values(), []):
        path = RAW / "wisdm_watch" / f"data_{subject}_accel_watch.txt"
        values, _ = family.windows(path, classes, 64)
        pools[subject] = (
            [(x[:int(len(x) * .4)] - center) / scale for x in values],
            [(x[int(len(x) * .5):] - center) / scale for x in values],
        )
    return record["splits"], pools


def wisdm_panel(phase, count, shots, query, seed):
    splits, pools = wisdm_pools()
    people = splits[{"train": "source", "valid": "dev", "test": "test"}[phase]]
    units = np.tile(people, (count + len(people) - 1) // len(people))[:count]
    rng = np.random.default_rng(seed)
    supports, queries, records = [], [], []
    for person in units:
        sx, qx = pools[person]
        s = np.stack([rng.choice(len(v), shots, replace=False) for v in sx])
        q = np.stack([rng.choice(len(v), query, replace=False) for v in qx])
        supports.append(np.stack([v[i] for v, i in zip(sx, s, strict=True)]))
        queries.append(np.stack([v[i] for v, i in zip(qx, q, strict=True)]))
        records.append(np.concatenate((s, q), axis=1))
    return Panel(
        np.stack(supports).reshape(count, -1, 4, 64),
        previous.labels(count, 18, shots),
        np.stack(queries).reshape(count, -1, 4, 64),
        previous.labels(count, 18, query), units, np.stack(records),
    )


def panel(dataset, phase, device, *, seed_offset=0):
    spec = DATASETS[dataset]
    if phase == "train" and dataset in ("mnist_torus", "fc100"):
        return previous.source_panel(dataset)
    seed = SEED + 137 * list(DATASETS).index(dataset) + seed_offset
    if phase == "train":
        count, shots, held = {
            "aug_omniglot": (48, 15, 5), "aug_miniimagenet": (64, 64, 30),
            "har": (4, None, None), "wisdm": (27, 22, 15),
        }[dataset]
    else:
        seed += 1 if phase == "valid" else 3
        count = spec.valid if phase == "valid" else spec.test
        shots, held = spec.endpoints[1], spec.held
    if spec.augmented:
        return image_panel(
            dataset, phase, count, shots, held, seed, device,
            source=phase == "train",
        )
    make = {"mnist_torus": previous.mnist_panel, "fc100": previous.fc100_panel,
            "har": har_panel, "wisdm": wisdm_panel}[dataset]
    return make(phase, count, shots, held, seed)


def meta_panel(dataset, count, device):
    spec = DATASETS[dataset]
    seed = SEED + 913 + 137 * list(DATASETS).index(dataset)
    shot, query = spec.endpoints[0], 8
    if spec.augmented:
        return image_panel(dataset, "train", count, shot, query, seed, device)
    make = {"mnist_torus": previous.mnist_panel, "fc100": previous.fc100_panel}
    return make[dataset]("train", count, shot, query, seed)
