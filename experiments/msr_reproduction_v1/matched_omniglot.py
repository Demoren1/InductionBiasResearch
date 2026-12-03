"""Reproduce MSR and compare Conv4 aSRR on paired Aug-Omniglot 5-way 5-shot tasks."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .images import episode_logits, initialize
from .matched_omniglot_data import HELD, REPORT, ROOT, SHOTS, WAYS, inputs, loader


STEPS, BATCH, VALID_EPISODES, TEST_EPISODES = 60000, 32, 100, 1000
LAYERS = ("conv0", "conv1", "conv2", "conv3", "head")
RANKS = (5, 288, 288, 288, 32)
VERSION = 1


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_state(path, **values):
    temporary = path.with_suffix(".tmp")
    torch.save(values, temporary)
    temporary.replace(path)


def model(method, device, *, bases=None):
    torch.manual_seed(141100)
    p, lr, _ = initialize("omniglot", SHOTS, WAYS, method, "cpu")
    if method == "asrr":
        if bases is None:
            bases = torch.load(
                ROOT / "asrr_basis.pt", map_location="cpu", weights_only=True
            )
        for key, rank in zip(LAYERS, RANKS, strict=True):
            weight = p.pop(key + ".weight")
            basis = bases[key]
            blocks, d, r = basis.shape
            if r != rank or weight.numel() != len(weight) * d or len(weight) % blocks:
                raise ValueError(f"Incompatible basis for {key}")
            coords = torch.einsum("bhd,bdr->bhr", weight.reshape(blocks, -1, d), basis)
            p[key + ".basis"] = basis
            p[key + ".codes"] = coords.reshape(len(weight), r)
            lr[key + ".codes"] = lr.pop(key + ".weight")
    p = {
        k: v.detach().to(device).requires_grad_(not k.endswith(".basis"))
        for k, v in p.items()
    }
    return p, {k: v.detach().to(device).requires_grad_() for k, v in lr.items()}


def logits(p, lr, sx, sy, vx, method, steps):
    def episode(a, b, c):
        return episode_logits(
            p,
            lr,
            a,
            b,
            c,
            4,
            "omniglot",
            method,
            steps,
            WAYS,
            SHOTS,
            same_padding=True,
        )

    return torch.vmap(episode)(sx, sy, vx)


def detached(mapping):
    return {k: v.detach().cpu() for k, v in mapping.items() if not k.endswith(".basis")}


def restore(p, lr, ckpt):
    with torch.no_grad():
        for target, key in ((p, "parameters"), (lr, "rates")):
            for name, value in ckpt[key].items():
                target[name].copy_(value)


def outer_step(p, lr, method, optimizer, clean, transformed, device, chunk):
    sx, sy, vx, vy = inputs(clean, transformed, device)
    objective = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for offset in range(0, len(sx), chunk):
        block = slice(offset, offset + chunk)
        pred = logits(p, lr, sx[block], sy[block], vx[block], method, 1)
        loss = F.cross_entropy(
            pred.flatten(0, 1), vy[block].reshape(-1), reduction="sum"
        )
        loss = loss / (len(sx) * WAYS * HELD)
        loss.backward()
        objective += loss.detach()
    if not torch.isfinite(objective).item():
        raise FloatingPointError("Nonfinite training loss")
    optimizer.step()
    return objective


def evaluate(p, lr, method, split, device, chunk, workers):
    count = VALID_EPISODES if split == "val" else TEST_EPISODES
    panel = loader(split, 4, 0, count // 4, workers)
    all_hits, all_ce, all_ids, hashes = [], [], [], []
    with torch.no_grad():
        for clean, transformed, ids in panel:
            sx, sy, vx, vy = inputs(clean, transformed, device)
            for first in range(0, len(sx), chunk):
                block = slice(first, first + chunk)
                out = logits(p, lr, sx[block], sy[block], vx[block], method, 3)
                all_hits.append((out.argmax(-1) == vy[block]).sum(-1).cpu().numpy())
                all_ce.append(
                    F.cross_entropy(out.transpose(1, 2), vy[block], reduction="none")
                    .mean(-1)
                    .cpu()
                    .numpy()
                )
            all_ids.append(ids.numpy())
            if split == "test":
                for a, b in zip(clean.numpy(), transformed.numpy(), strict=True):
                    digest = hashlib.sha256(a)
                    digest.update(b)
                    hashes.append(digest.hexdigest())
    return {
        "hits": np.concatenate(all_hits),
        "ce": np.concatenate(all_ce),
        "classes": np.concatenate(all_ids),
        "pixels_sha256": np.asarray(hashes),
    }


def train(method, device, chunk, workers, resume_from=None):
    out, work = REPORT / method, ROOT / method
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if (out / "complete.json").exists():
        return
    p, lr = model(method, device)
    binding = {
        "version": VERSION,
        "method": method,
        "ways": WAYS,
        "shots": SHOTS,
        "held_per_class": HELD,
        "steps": STEPS,
        "batch": BATCH,
        "train_inner_steps": 1,
        "test_inner_steps": 3,
        "outer_adam_lr": 0.001,
        "initial_layer_sgd_lr": 0.4,
        "input_basis": hashlib.sha256((ROOT / "asrr_basis.pt").read_bytes()).hexdigest()
        if method == "asrr"
        else None,
        "adaptable_filter_coefficients": sum(
            p[k].numel() for k in lr if k.endswith((".weight", ".codes"))
        ),
        "all_adaptable_scalars": sum(p[k].numel() for k in lr),
        "valid_episodes": VALID_EPISODES,
        "test_episodes": TEST_EPISODES,
    }
    write_json(out / "design.json", binding)
    optimizer = torch.optim.Adam(
        [v for v in p.values() if v.requires_grad] + list(lr.values()), lr=0.001
    )
    step = 0
    best = (-1, float("-inf"))
    best_step = 0
    latest = work / "latest.pt"
    resume = latest if latest.is_file() else resume_from
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["binding"] != binding:
            raise ValueError("The checkpoint is bound to another experiment.")
        if state["best_step"] and not (work / "best.pt").is_file():
            raise FileNotFoundError(
                "Copy the corresponding best.pt alongside latest.pt."
            )
        restore(p, lr, state)
        optimizer.load_state_dict(state["optimizer"])
        step, best, best_step = state["step"], tuple(state["best"]), state["best_step"]
    write_json(
        out / "status.json", {"phase": "training", "step": step, "device": str(device)}
    )
    train_stream = loader("train", BATCH, step, STEPS, workers)
    start_step, start_time = step, time.monotonic()
    for step, (clean, transformed, _) in enumerate(train_stream, step + 1):
        objective = outer_step(
            p, lr, method, optimizer, clean, transformed, device, chunk
        )
        if step % 2000 == 0:
            valid = evaluate(p, lr, method, "val", device, chunk, workers)
            score = (int(valid["hits"].sum()), -float(valid["ce"].mean(dtype=float)))
            if score > best:
                best, best_step = score, step
                save_state(
                    work / "best.pt",
                    parameters=detached(p),
                    rates=detached(lr),
                    step=step,
                    binding=binding,
                )
            record = {
                "step": step,
                "valid_accuracy": score[0] / (VALID_EPISODES * WAYS * HELD),
                "valid_ce": -score[1],
                "best_step": best_step,
            }
            with (out / "valid.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
        if step % 100 == 0 or step == 1:
            save_state(
                work / "latest.pt",
                parameters=detached(p),
                rates=detached(lr),
                optimizer=optimizer.state_dict(),
                step=step,
                best=best,
                best_step=best_step,
                binding=binding,
            )
        if step in (1, 5, 20) or step % 50 == 0:
            progress = {
                "step": step,
                "steps": STEPS,
                "device": str(device),
                "train_ce": objective.item(),
                "best_valid_step": best_step,
                "steps_per_second": (step - start_step)
                / (time.monotonic() - start_time),
            }
            write_json(out / "status.json", progress)
            print(method, json.dumps(progress), flush=True)
    write_json(
        out / "complete.json",
        {
            "steps": step,
            "best_valid_step": best_step,
            "best_valid_accuracy": best[0] / (VALID_EPISODES * WAYS * HELD),
            "best_valid_ce": -best[1],
        },
    )


def test(method, device, chunk, workers):
    out, work = REPORT / method, ROOT / method
    if (out / "test.npz").exists():
        return
    if not (out / "complete.json").exists():
        raise ValueError("All 60,000 train steps must finish before test.")
    p, lr = model(method, device)
    state = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    restore(p, lr, state)
    scores = evaluate(p, lr, method, "test", device, chunk, workers)
    temp = out / "test.tmp.npz"
    np.savez_compressed(temp, **scores, checkpoint=state["step"])
    temp.replace(out / "test.npz")
    acc = scores["hits"] / (WAYS * HELD)
    summary = {
        "selected_valid_step": state["step"],
        "episodes": len(acc),
        "accuracy": float(acc.mean()),
        "ci95_half_width": float(1.96 * acc.std(ddof=1) / np.sqrt(len(acc))),
        "ce": float(scores["ce"].mean(dtype=float)),
    }
    write_json(out / "test.json", summary)
    print(method, json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=("msr", "asrr"))
    cli.add_argument("--phase", choices=("train", "test", "both"), default="both")
    cli.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    cli.add_argument("--chunk", type=int, default=8)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument(
        "--resume-from",
        type=Path,
        help="Initial portable checkpoint. A later local latest.pt takes precedence.",
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.chunk < 1:
        cli.error("--chunk must be positive")
    folder = ROOT / args.method
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase in ("train", "both"):
            train(
                args.method,
                torch.device(args.device),
                args.chunk,
                args.workers,
                args.resume_from,
            )
        if args.phase in ("test", "both"):
            test(args.method, torch.device(args.device), args.chunk, args.workers)
