"""Paired clean-support and transformed-query episodes for CNN benchmarks."""

import hashlib
import io
import json
import math
import os
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps


ROOT = Path("artifacts/local/omniglot_matched_conv4_2026-12-03")
REPORT = Path("artifacts/omniglot_matched_conv4_2026-12-03")
WAYS, SHOTS, HELD = 5, 5, 15
MINI_IMAGES = Path(
    "artifacts/local/aug_miniimagenet_2026-12-03/images/miniimagenet"
)
SEEDS = {"train": 421100, "val": 723311, "test": 260318079}
ASSETS = {
    "images_background.zip": "ad41ab679c8b5d90b271ef46be6987cc81211774a695c29dcc5367b2b26ee640",
    "images_evaluation.zip": "1f61a8f3366785b057fc117d9228e78a16e3d976c8953b2a10fcc74cf0609cee",
    "train.json": "3432d95c10f2959c3894a2bebe63f70600b5c567a912d13200699b0634d7b191",
    "val.json": "4aca6cbef626e818dace533b4c46363830eaaa158f2d06e29beb3e9772258d5f",
    "test.json": "c3604a268c3e6bfb5f010e839dd986d0f149bfc81a93cf5de239a0543effea86",
}


@dataclass(frozen=True)
class ImageTask:
    dataset: str = "omniglot"
    ways: int = WAYS
    shots: int = SHOTS
    held: int = HELD
    mini_images: Path = MINI_IMAGES

    @property
    def meta_batch(self):
        return 32 if self.dataset == "omniglot" else 10

    @property
    def layers(self):
        return 5 if self.dataset == "miniimagenet" and self.shots == 5 else 4


DEFAULT_TASK = ImageTask()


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


class OmniglotAugmentation:
    """Apply the published PIL transforms in TorchVision's RNG order."""

    def __init__(self, side=28):
        self.side = side
        self.sample = torch.empty(1)
        self.offset = torch.empty(1, dtype=torch.int64)
        self.log_ratio = torch.log(torch.tensor((0.75, 4 / 3))).tolist()

    def __call__(self, image):
        side = self.side
        for _ in range(10):
            area = side * side * self.sample.uniform_(0.8, 1.0).item()
            self.sample.uniform_(*self.log_ratio).exp_()
            ratio = self.sample.item()
            width = round(math.sqrt(area * ratio))
            height = round(math.sqrt(area / ratio))
            if 0 < width <= side and 0 < height <= side:
                top = torch.randint(0, side - height + 1, (1,), out=self.offset).item()
                left = torch.randint(0, side - width + 1, (1,), out=self.offset).item()
                if width != side or height != side:
                    image = image.crop((left, top, left + width, top + height))
                    image = image.resize((side, side), Image.Resampling.BILINEAR)
                break
        if torch.rand((1,), out=self.sample).item() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        if torch.rand((1,), out=self.sample).item() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        angle = self.sample.uniform_(-30.0, 30.0).item()
        return image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)


class EpisodeBatches(torch.utils.data.Dataset):
    def __init__(self, split, batch, seed=None, *, task=DEFAULT_TASK):
        self.task = task
        self.omniglot = task.dataset == "omniglot"
        self.path = prepare(split) if self.omniglot else task.mini_images / f"{split}.npy"
        self.seed = SEEDS[split] if seed is None else seed
        self.batch = batch
        self.images = None
        self.transform = None

    def __len__(self):
        return (2**31 - 1) // self.batch

    def __getitem__(self, index):
        if self.images is None:
            self.images = np.load(self.path, mmap_mode="r")
            self.transform = OmniglotAugmentation(self.images.shape[-1])
        task = self.task
        shape = (1, 28, 28) if self.omniglot else self.images.shape[-3:]
        clean = np.empty((self.batch, task.ways * task.shots, *shape), dtype=np.uint8)
        held = np.empty((self.batch, task.ways * task.held, *shape), dtype=np.uint8)
        ids = np.empty((self.batch, task.ways), dtype=np.int64)
        classes_count = len(self.images) * (4 if self.omniglot else 1)
        for i in range(self.batch):
            seq = np.random.SeedSequence([self.seed, self.batch * index + i])
            draw_seed, aug_seed = seq.spawn(2)
            rng = np.random.default_rng(draw_seed)
            torch.default_generator.manual_seed(
                int(aug_seed.generate_state(1, dtype="uint64")[0])
            )
            classes = rng.choice(classes_count, task.ways, replace=False)
            ids[i] = classes
            for label, identity in enumerate(classes):
                if self.omniglot:
                    base, quarter = divmod(int(identity), 4)
                    drawings = self.images[base, rng.permutation(20)]
                    drawings = np.rot90(drawings, quarter, axes=(-2, -1))[:, None]
                else:
                    positions = rng.choice(
                        self.images.shape[1], task.shots + task.held, replace=False
                    )
                    drawings = self.images[identity, positions]
                first = label * task.shots
                clean[i, first : first + task.shots] = drawings[: task.shots]
                for j, pixels in enumerate(drawings[task.shots : task.shots + task.held]):
                    if self.omniglot:
                        held[i, label * task.held + j, 0] = self.transform(
                            Image.fromarray(pixels[0])
                        )
                    else:
                        image = Image.fromarray(pixels.transpose(1, 2, 0))
                        held[i, label * task.held + j] = np.asarray(
                            self.transform(image)
                        ).transpose(2, 0, 1)
        return torch.from_numpy(clean), torch.from_numpy(held), torch.from_numpy(ids)


def loader(
    split, batch, start, stop, workers, seed=None, *, pin_memory=False,
    task=DEFAULT_TASK,
):
    dataset = EpisodeBatches(split, batch, seed=seed, task=task)
    options = (
        {"multiprocessing_context": "spawn", "prefetch_factor": 2} if workers else {}
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=None,
        sampler=range(start, stop),
        num_workers=workers,
        pin_memory=pin_memory,
        generator=torch.Generator().manual_seed(13477),
        **options,
    )


def inputs(clean, held, device, *, task=DEFAULT_TASK):
    sx = clean.to(device).float().div_(255)
    vx = held.to(device).float().div_(255)
    label = torch.arange(task.ways, device=device)
    return (
        sx,
        label.repeat_interleave(task.shots).expand(len(clean), -1),
        vx,
        label.repeat_interleave(task.held).expand(len(held), -1),
    )


if __name__ == "__main__":
    for phase in SEEDS:
        print(phase, prepare(phase), flush=True)
