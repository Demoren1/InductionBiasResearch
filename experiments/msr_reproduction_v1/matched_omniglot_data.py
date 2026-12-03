"""Paired clean-train, transformed-valid/test Omniglot episodes for Conv4."""

import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms


ROOT = Path("artifacts/local/omniglot_matched_conv4_2026-12-03")
REPORT = Path("artifacts/omniglot_matched_conv4_2026-12-03")
WAYS, SHOTS, HELD = 5, 5, 15
SEEDS = {"train": 421100, "val": 723311, "test": 260318079}
ASSETS = {
    "images_background.zip": "ad41ab679c8b5d90b271ef46be6987cc81211774a695c29dcc5367b2b26ee640",
    "images_evaluation.zip": "1f61a8f3366785b057fc117d9228e78a16e3d976c8953b2a10fcc74cf0609cee",
    "train.json": "3432d95c10f2959c3894a2bebe63f70600b5c567a912d13200699b0634d7b191",
    "val.json": "4aca6cbef626e818dace533b4c46363830eaaa158f2d06e29beb3e9772258d5f",
    "test.json": "c3604a268c3e6bfb5f010e839dd986d0f149bfc81a93cf5de239a0543effea86",
}


def raw_asset(name):
    dest = ROOT / "raw" / name
    directory = Path(
        os.environ.get(
            "OMNIGLOT_RAW_DIR",
            "artifacts/local/asrr_pooled_validation_2026-11-28/omniglot",
        )
    )
    for path in (directory / name, dest):
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != ASSETS[name]:
                raise ValueError(f"Omniglot checksum differs for {path}")
            return path
    repo = (
        "brendenlake/omniglot/master/python"
        if name.endswith(".zip")
        else "tristandeleu/pytorch-meta/master/torchmeta/datasets/assets/omniglot"
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(
        f"https://raw.githubusercontent.com/{repo}/{name}",
        str(dest),
        hash_prefix=ASSETS[name],
    )
    return dest


def prepare(split):
    dest = ROOT / "images" / f"{split}.npy"
    if not dest.exists():
        labels = {}
        for phase in SEEDS:
            folders = json.loads(raw_asset(f"{phase}.json").read_text())
            labels[phase] = {
                (folder.removeprefix("images_"), alphabet, char)
                for folder, alphabets in folders.items()
                for alphabet, chars in alphabets.items()
                for char in chars
            }
        if [len(labels[k]) for k in SEEDS] != [1028, 172, 423] or any(
            labels[a] & labels[b] for a in SEEDS for b in SEEDS if a != b
        ):
            raise ValueError("Unexpected Vinyals class split")
        dest.parent.mkdir(parents=True, exist_ok=True)
        classes = sorted(labels[split])
        images = np.empty((len(classes), 20, 28, 28), dtype=np.uint8)
        loaded = 0
        for group_name in ("background", "evaluation"):
            folder = f"images_{group_name}"
            with zipfile.ZipFile(raw_asset(f"{folder}.zip")) as archive:
                members = {}
                for member in sorted(archive.namelist()):
                    if member.startswith(folder + "/") and member.endswith(".png"):
                        members.setdefault(member.rsplit("/", 1)[0], []).append(member)
                for index, (group, alphabet, char) in enumerate(classes):
                    if group != group_name:
                        continue
                    paths = members[f"{folder}/{alphabet}/{char}"]
                    if len(paths) != 20:
                        raise ValueError(f"Wrong drawing count for {alphabet}/{char}")
                    for j, member in enumerate(paths):
                        with Image.open(io.BytesIO(archive.read(member))) as image:
                            gray = ImageOps.invert(image.convert("L"))
                            images[index, j] = gray.resize(
                                (28, 28), Image.Resampling.BILINEAR
                            )
                    loaded += 1
        if loaded != len(classes):
            raise ValueError(f"Incomplete Omniglot split {split}")
        tmp = dest.with_suffix(f".{os.getpid()}.tmp.npy")
        np.save(tmp, images)
        tmp.replace(dest)
    return dest


class EpisodeBatches(torch.utils.data.Dataset):
    def __init__(self, split, batch, seed=None):
        self.path = prepare(split)
        self.seed = SEEDS[split] if seed is None else seed
        self.batch = batch
        self.images = None
        self.transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(28, scale=(0.8, 1.0)),
                transforms.RandomVerticalFlip(0.5),
                transforms.RandomHorizontalFlip(0.5),
                transforms.RandomRotation(
                    30, interpolation=transforms.InterpolationMode.BILINEAR
                ),
            ]
        )

    def __len__(self):
        return (2**31 - 1) // self.batch

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")
        clean = np.empty((self.batch, WAYS * SHOTS, 1, 28, 28), dtype=np.uint8)
        held = np.empty((self.batch, WAYS * HELD, 1, 28, 28), dtype=np.uint8)
        ids = np.empty((self.batch, WAYS), dtype=np.int64)
        for i in range(self.batch):
            seq = np.random.SeedSequence([self.seed, self.batch * index + i])
            draw_seed, aug_seed = seq.spawn(2)
            rng = np.random.default_rng(draw_seed)
            torch.default_generator.manual_seed(
                int(aug_seed.generate_state(1, dtype="uint64")[0])
            )
            classes = rng.choice(4 * len(self.images), WAYS, replace=False)
            ids[i] = classes
            for label, identity in enumerate(classes):
                base, quarter = divmod(int(identity), 4)
                drawings = self.images[base, rng.permutation(20)]
                drawings = np.rot90(drawings, quarter, axes=(-2, -1))
                clean[i, label * SHOTS : (label + 1) * SHOTS, 0] = drawings[:SHOTS]
                for j, pixels in enumerate(drawings[SHOTS:]):
                    held[i, label * HELD + j, 0] = self.transform(
                        Image.fromarray(pixels)
                    )
        return torch.from_numpy(clean), torch.from_numpy(held), torch.from_numpy(ids)


def loader(split, batch, start, stop, workers, seed=None):
    dataset = EpisodeBatches(split, batch, seed=seed)
    options = (
        {"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        sampler=range(start, stop),
        num_workers=workers,
        generator=torch.Generator().manual_seed(13477),
        **options,
    )


def inputs(clean, held, device):
    sx = clean.to(device).float().div_(255)
    vx = held.to(device).float().div_(255)
    label = torch.arange(WAYS, device=device)
    return (
        sx,
        label.repeat_interleave(SHOTS).expand(len(clean), -1),
        vx,
        label.repeat_interleave(HELD).expand(len(held), -1),
    )


if __name__ == "__main__":
    for phase in SEEDS:
        print(phase, prepare(phase), flush=True)
