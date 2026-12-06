"""Small meta-training panels on the manuscript's two MLP benchmarks."""

from functools import lru_cache

import numpy as np
import torch

from experiments.paper_transfer_v2.common import CONFIG, SEED
from experiments.paper_transfer_v2.panels import balanced_pairs, read_idx, torus
from experiments.real_group_transfer_v1.data import FC100_SUPERCLASSES, Panel
from experiments.real_group_transfer_v1.study import DATA as FC100_DATA
from experiments.real_group_transfer_v1.study import SEED as FC100_SOURCE_SEED


@lru_cache(maxsize=1)
def mnist_pool():
    rng = np.random.default_rng(SEED + 295)
    train_x, train_y = read_idx("train")
    test_x, test_y = read_idx("t10k")
    pairs = balanced_pairs(rng)
    pixels = rng.permutation(784)
    digits = [
        rng.permutation(np.flatnonzero(train_y == digit))
        for digit in range(10)
    ]
    limits = [int(len(rows) * 0.9) for rows in digits]
    member_ids = {
        "train": [row[:n] for row, n in zip(digits, limits, strict=True)],
        "valid": [row[n:] for row, n in zip(digits, limits, strict=True)],
        "test": [np.flatnonzero(test_y == digit) for digit in range(10)],
    }
    return train_x, test_x, pairs, pixels, member_ids, rng.bit_generator.state


def labels(episodes, ways, count):
    y = np.repeat(np.arange(ways, dtype=np.int64), count)
    return np.tile(y, (episodes, 1))


def mnist_panel(phase, count, shots, query, seed, *, source=False):
    train_x, test_x, pairs, pixels, members, source_rng = mnist_pool()
    rng = np.random.default_rng(seed)
    tasks = pairs[{"train": 0, "valid": 1, "test": 2}[phase]]
    original = test_x if phase == "test" else train_x
    if source:
        rng.bit_generator.state = source_rng
    units = np.arange(count) % len(tasks)
    supports, queries, records = [], [], []
    for unit in units:
        classes = rng.permutation(tasks[unit])
        ids = np.stack([
            rng.choice(members[phase][digit], shots + query, replace=False)
            for digit in classes
        ])
        supports.append(torus(original, ids[:, :shots].ravel(), rng, pixels))
        queries.append(torus(original, ids[:, shots:].ravel(), rng, pixels))
        records.append(ids)
    return Panel(
        np.stack(supports), labels(count, 2, shots),
        np.stack(queries), labels(count, 2, query), units, np.stack(records),
    )


@lru_cache(maxsize=1)
def fc100_pool():
    path = FC100_DATA / "fc100.npz"
    with np.load(path, allow_pickle=False) as data:
        x, fine, coarse = (data[key] for key in ("x", "fine", "coarse"))
    if x.shape != (60000, 16, 48):
        raise ValueError(f"Unexpected FC100 feature shape {x.shape}")
    ids = np.arange(len(fine))
    support = [ids[(fine == c) & (ids < 50000)] for c in range(100)]
    query = [ids[(fine == c) & (ids >= 50000)] for c in range(100)]
    if {len(v) for v in support} != {500} or {len(v) for v in query} != {100}:
        raise ValueError("FC100 no longer matches the official image splits")
    classes = {
        name: np.unique(fine[np.isin(coarse, FC100_SUPERCLASSES[key])])
        for name, key in (
            ("train", "source"), ("valid", "development"), ("test", "test"),
        )
    }
    if [len(v) for v in classes.values()] != [60, 20, 20]:
        raise ValueError("Unexpected FC100 class split")
    return x, support, query, classes


def fc100_panel(phase, count, shots, query, seed, *, source=False):
    x, support_ids, query_ids, class_pools = fc100_pool()
    rng = np.random.default_rng(FC100_SOURCE_SEED + 1 if source else seed)
    classes = np.stack([
        rng.choice(class_pools[phase], 5, replace=False) for _ in range(count)
    ])
    sources = np.array([
        [rng.choice(support_ids[c], shots, replace=False) for c in row]
        for row in classes
    ])
    queries = np.array([
        [rng.choice(query_ids[c], query, replace=False) for c in row]
        for row in classes
    ])
    return Panel(
        x[sources.reshape(count, -1)], labels(count, 5, shots),
        x[queries.reshape(count, -1)], labels(count, 5, query), np.arange(count),
        np.concatenate((sources, queries), axis=-1),
    )


def panel(dataset, phase, count, shots, query, seed, *, source=False):
    make = mnist_panel if dataset == "mnist_torus" else fc100_panel
    return make(phase, count, shots, query, seed, source=source)


def tensors(panel, device):
    def image(x):
        value = torch.as_tensor(x, device=device, dtype=torch.float32)
        return value.div_(255) if x.dtype == np.uint8 else value

    return (
        image(panel.support_x), torch.as_tensor(panel.support_y, device=device),
        image(panel.query_x), torch.as_tensor(panel.query_y, device=device),
    )


def support_prefix(data, ways, shots):
    sx, sy, qx, qy = data
    sx = sx.reshape(len(sx), ways, -1, *sx.shape[-2:])
    sy = sy.reshape(len(sy), ways, -1)
    return sx[:, :, :shots].flatten(1, 2), sy[:, :, :shots].flatten(1, 2), qx, qy


def source_panel(dataset):
    n = CONFIG["mnist"]["source_per_class"]
    q = CONFIG["mnist"]["numerical_per_class"]
    return panel(
        dataset, "train", 25 if dataset == "mnist_torus" else 16,
        n, q, SEED + 295, source=True,
    )
