"""Train MAML, MSR and aSRR on paired augmented image episodes."""

import argparse
import fcntl
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .images import episode_logits, initialize
from .matched_omniglot_data import (
    DEFAULT_TASK, HELD, MINI_IMAGES, REPORT, ROOT, SHOTS, WAYS,
    ImageTask, inputs, loader,
)


STEPS, BATCH, VALID_EPISODES, TEST_EPISODES = 60000, 32, 100, 1000
CUDA_EVAL_BATCH = 20
LAYERS = ("conv0", "conv1", "conv2", "conv3", "head")
VERSION = 1


def write_json(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_state(path, **values):
    temporary = path.with_suffix(".tmp")
    torch.save(values, temporary)
    temporary.replace(path)


def run_directories(method, name=None):
    folder = Path(method)
    if name is not None:
        component = Path(name)
        if len(component.parts) != 1 or component.name != name or name == "..":
            raise ValueError("The run name must be a single directory name.")
        folder /= component
    return REPORT / folder, ROOT / folder


def load_asrr_basis(path=None):
    payload = (path or ROOT / "asrr_basis.pt").read_bytes()
    bases = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(bases, dict) or set(bases) not in (
        set(LAYERS), set(LAYERS) | {"conv4"},
    ):
        raise ValueError("The aSRR basis must contain all convolutions and the head.")
    return bases, hashlib.sha256(payload).hexdigest()


def basis_for_method(method, path):
    if method == "asrr":
        return load_asrr_basis(path)
    if method != "paired_gradient":
        return None, None
    if path is None:
        raise ValueError("The paired-gradient method requires its frozen Conv4 bases.")
    payload = Path(path).read_bytes()
    matrices = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if not isinstance(matrices, list) or len(matrices) != 4:
        raise ValueError("Expected one gradient basis for each Conv4 layer.")
    return matrices, hashlib.sha256(payload).hexdigest()


def model(method, device, *, bases=None, initial_inner_lr=0.4, task=DEFAULT_TASK):
    torch.manual_seed(141100)
    p, lr, depth = initialize(task.dataset, task.shots, task.ways, method, "cpu")
    if method == "asrr":
        if bases is None:
            bases, _ = load_asrr_basis()
        keys = tuple(f"conv{index}" for index in range(depth)) + ("head",)
        if set(bases) != set(keys):
            raise ValueError("The basis does not match the convolutional architecture.")
        for key in keys:
            weight = p.pop(key + ".weight")
            basis = bases[key]
            if not isinstance(basis, torch.Tensor) or basis.ndim not in (3, 4):
                raise ValueError(f"Expected a block basis tensor for {key}")
            blocks = basis.shape[0]
            dimension, rank = basis.shape[-2:]
            input_blocks = basis.shape[1] if basis.ndim == 4 else 1
            if (
                blocks < 1
                or not 1 <= rank <= dimension
                or weight.numel() != len(weight) * input_blocks * dimension
                or len(weight) % blocks
            ):
                raise ValueError(f"Incompatible basis for {key}")
            basis = basis.to(weight)
            if not torch.isfinite(basis).all().item():
                raise ValueError(f"Nonfinite basis for {key}")
            if basis.ndim == 3:
                filters = weight.reshape(blocks, -1, dimension)
                coords = torch.einsum("bhd,bdr->bhr", filters, basis)
            else:
                filters = weight.reshape(blocks, -1, input_blocks, dimension)
                coords = torch.einsum("bhid,bidr->bhir", filters, basis)
            p[key + ".basis"] = basis
            p[key + ".codes"] = coords.reshape(len(weight), input_blocks * rank)
            lr[key + ".codes"] = lr.pop(key + ".weight")
    if method == "paired_gradient":
        if task.dataset != "omniglot" or depth != 4 or bases is None or len(bases) != 4:
            raise ValueError("This basis is tied to the Omniglot Conv4.")
        for i, basis in enumerate(bases):
            layer = f"conv{i}"
            weight = p.pop(layer + ".weight")
            flat = weight.reshape(len(weight), -1)
            if basis.ndim != 2 or basis.size(0) != flat.size(1):
                raise ValueError(f"Incorrect input dimension for {layer}")
            rank = basis.size(1)
            identity = torch.eye(rank, dtype=basis.dtype, device=basis.device)
            if not 1 <= rank <= len(basis) or not torch.allclose(
                basis.T @ basis, identity, atol=2e-5,
            ):
                raise ValueError(f"The columns of {layer} must be orthonormal")
            p[layer + ".weight_offset"] = flat
            p[layer + ".basis"] = basis.to(weight).unsqueeze(0)
            p[layer + ".codes"] = weight.new_zeros(len(weight), rank)
            lr[layer + ".codes"] = lr.pop(layer + ".weight")
    frozen = (".basis", ".codes") if method == "paired_gradient" else (".basis",)
    p = {
        k: v.detach().to(device).requires_grad_(not k.endswith(frozen))
        for k, v in p.items()
    }
    rates = {
        k: torch.full_like(v, initial_inner_lr, device=device).requires_grad_()
        for k, v in lr.items()
    }
    return p, rates


def logits(p, lr, sx, sy, vx, method, steps, *, task=DEFAULT_TASK):
    forward_method = "asrr" if method == "paired_gradient" else method

    def episode(a, b, c):
        return episode_logits(
            p,
            lr,
            a,
            b,
            c,
            task.layers,
            task.dataset,
            forward_method,
            steps,
            task.ways,
            task.shots,
            same_padding=task.dataset == "omniglot",
        )

    return torch.vmap(episode)(sx, sy, vx)


def detached(mapping, *, include_bases=False):
    return {
        k: v.detach().cpu() for k, v in mapping.items()
        if include_bases or not k.endswith(".basis")
    }


def restore(p, lr, ckpt):
    with torch.no_grad():
        for target, key in ((p, "parameters"), (lr, "rates")):
            for name, value in ckpt[key].items():
                target[name].copy_(value)


def query_objective(p, lr, sx, sy, vx, vy, method, *, task=DEFAULT_TASK):
    pred = logits(p, lr, sx, sy, vx, method, 1, task=task)
    return F.cross_entropy(pred.flatten(0, 1), vy.reshape(-1), reduction="sum")


def outer_gradients(
    p, lr, method, optimizer, clean, transformed, device, chunk,
    *, query_loss=query_objective, task=DEFAULT_TASK,
):
    sx, sy, vx, vy = inputs(clean, transformed, device, task=task)
    objective = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for offset in range(0, len(sx), chunk):
        block = slice(offset, offset + chunk)
        loss = query_loss(
            p, lr, sx[block], sy[block], vx[block], vy[block], method, task=task
        )
        loss = loss / vy.numel()
        loss.backward()
        objective += loss.detach()
    return objective


def apply_update(optimizer, objective):
    if not torch.isfinite(objective).item():
        raise FloatingPointError("Nonfinite training loss")
    optimizer.step()
    return objective


def outer_step(
    p, lr, method, optimizer, clean, transformed, device, chunk, *, task=DEFAULT_TASK,
):
    objective = outer_gradients(
        p, lr, method, optimizer, clean, transformed, device, chunk, task=task
    )
    return apply_update(optimizer, objective)


class CudaOuterStep:
    def __init__(
        self, p, lr, method, optimizer, device, chunk, *, compile_outer=False,
        task=DEFAULT_TASK, query_loss=query_objective,
    ):
        self.p = p
        self.lr = lr
        self.method = method
        self.optimizer = optimizer
        self.device = device
        self.chunk = chunk
        self.task = task
        self.compile_outer = compile_outer
        self.query_loss = (
            torch.compile(query_loss, fullgraph=True, dynamic=False)
            if compile_outer else query_loss
        )
        self.graph = None

    def capture(self, clean, transformed):
        self.clean = clean.to(self.device)
        self.transformed = transformed.to(self.device)
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(self.device)
        stream.wait_stream(current)
        args = (
            self.p, self.lr, self.method, self.optimizer, self.clean,
            self.transformed, self.device, self.chunk,
        )
        with torch.cuda.stream(stream):
            for _ in range(3):
                outer_gradients(*args, query_loss=self.query_loss, task=self.task)
            if self.compile_outer:
                # Initialize Adam's buffers once, outside graph replay.
                for group in self.optimizer.param_groups:
                    for parameter in group["params"]:
                        state = self.optimizer.state[parameter]
                        if not state:
                            state["step"] = parameter.new_zeros(
                                (), dtype=torch.float32
                            )
                            state["exp_avg"] = torch.zeros_like(parameter)
                            state["exp_avg_sq"] = torch.zeros_like(parameter)
        current.wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        # Host allocations from the pin-memory thread are independent of this stream.
        with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
            self.objective = outer_gradients(
                *args, query_loss=self.query_loss, task=self.task
            )
            if self.compile_outer:
                self.finite = self.objective.isfinite()
                self.optimizer.step()

    def __call__(self, clean, transformed):
        if self.graph is None:
            self.capture(clean, transformed)
        else:
            self.clean.copy_(clean, non_blocking=clean.is_pinned())
            self.transformed.copy_(transformed, non_blocking=transformed.is_pinned())
        self.graph.replay()
        if self.compile_outer:
            if not self.finite.item():
                raise FloatingPointError("Nonfinite training loss")
            return self.objective
        return apply_update(self.optimizer, self.objective)


def evaluate(
    p, lr, method, split, device, chunk, workers, *, panel=None, batch=4, steps=3,
    task=DEFAULT_TASK,
):
    count = VALID_EPISODES if split == "val" else TEST_EPISODES
    if panel is None:
        panel = loader(split, batch, 0, count // batch, workers, task=task)
    all_hits, all_ce, all_ids, hashes = [], [], [], []
    with torch.no_grad():
        for clean, transformed, ids in panel:
            sx, sy, vx, vy = inputs(clean, transformed, device, task=task)
            for first in range(0, len(sx), chunk):
                block = slice(first, first + chunk)
                out = logits(
                    p, lr, sx[block], sy[block], vx[block], method, steps, task=task
                )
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


def train(
    method, device, chunk, workers, resume_from=None, *, until_step=STEPS,
    cuda_graph=False, compile_outer=False, basis_path=None, run_name=None,
    outer_lr=None, initial_inner_lr=None, task=DEFAULT_TASK, basis_refresh=None,
    train_batches=None,
):
    out, work = run_directories(method, run_name)
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    bases, digest = basis_for_method(method, basis_path)
    refresh_binding = None if basis_refresh is None else basis_refresh.binding
    if (out / "complete.json").exists():
        design = json.loads((out / "design.json").read_text())
        if design.get("basis_refresh") != refresh_binding:
            raise ValueError("The completed experiment used a different refresh protocol.")
        if digest is not None and design["input_basis"] != digest:
            raise ValueError("The completed experiment used a different basis.")
        if outer_lr is not None and design["outer_adam_lr"] != outer_lr:
            raise ValueError("The completed experiment used a different Adam rate.")
        if (
            initial_inner_lr is not None
            and design["initial_layer_sgd_lr"] != initial_inner_lr
        ):
            raise ValueError(
                "The completed experiment used a different initial SGD rate."
            )
        return
    latest = work / "latest.pt"
    has_latest = latest.is_file()
    resume = latest if has_latest else resume_from
    state = (
        torch.load(resume, map_location="cpu", weights_only=True)
        if resume is not None else None
    )
    if outer_lr is None:
        outer_lr = 0.001 if state is None else state["binding"]["outer_adam_lr"]
    if initial_inner_lr is None:
        initial_inner_lr = (
            0.4 if state is None else state["binding"]["initial_layer_sgd_lr"]
        )
    p, lr = model(
        method, device, bases=bases, initial_inner_lr=initial_inner_lr, task=task
    )
    binding = {
        "version": VERSION,
        "method": method,
        "ways": task.ways,
        "shots": task.shots,
        "held_per_class": task.held,
        "steps": STEPS,
        "batch": task.meta_batch,
        "train_inner_steps": 1,
        "test_inner_steps": 3,
        "outer_adam_lr": outer_lr,
        "initial_layer_sgd_lr": initial_inner_lr,
        "input_basis": digest,
        "adaptable_filter_coefficients": sum(
            p[k].numel() for k in lr if k.endswith((".weight", ".codes"))
        ),
        "all_adaptable_scalars": sum(p[k].numel() for k in lr),
        "valid_episodes": VALID_EPISODES,
        "test_episodes": TEST_EPISODES,
    }
    if task.dataset != "omniglot":
        binding["dataset"] = task.dataset
    if basis_refresh is not None:
        binding["basis_refresh"] = refresh_binding
    if compile_outer:
        binding["compiled_outer"] = "inductor"
        binding["cuda_graph_captures_adam"] = True
    optimizer = torch.optim.Adam(
        [v for v in p.values() if v.requires_grad] + list(lr.values()),
        lr=outer_lr,
        fused=True if cuda_graph else None,
        capturable=compile_outer,
    )
    step = 0
    best = (-1, float("-inf"))
    best_step = 0
    if state is not None:
        source_binding = dict(state["binding"])
        if not has_latest:
            source_binding["outer_adam_lr"] = outer_lr
        if source_binding != binding:
            raise ValueError("The checkpoint is bound to another experiment.")
        if state["best_step"] and not (work / "best.pt").is_file():
            raise FileNotFoundError(
                "Copy the corresponding best.pt alongside latest.pt."
            )
        restore(p, lr, state)
        for group in state["optimizer"]["param_groups"]:
            group["fused"] = True if cuda_graph else None
            group["lr"] = outer_lr
        optimizer.load_state_dict(state["optimizer"])
        step, best, best_step = state["step"], tuple(state["best"]), state["best_step"]
    write_json(out / "design.json", binding)
    if step >= until_step and step < STEPS:
        return
    write_json(
        out / "status.json", {"phase": "training", "step": step, "device": str(device)}
    )
    if task.dataset == "miniimagenet" and task.shots == 5 and device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        free_gib = free_bytes / 2**30
        if free_gib < 48:
            chunk = min(chunk, 2 if free_gib < 34 else 5)
        write_json(out / "execution.json", {
            "start_step": step, "chunk": chunk,
            "free_gpu_memory_at_start_gib": free_gib,
        })
    if train_batches is None:
        train_stream = loader(
            "train", task.meta_batch, step, until_step, workers, pin_memory=cuda_graph,
            task=task,
        )
    else:
        train_stream = train_batches(step, until_step)
    graph_step = (
        CudaOuterStep(
            p, lr, method, optimizer, device, chunk, compile_outer=compile_outer,
            task=task,
        )
        if cuda_graph
        else None
    )
    valid_panel = None
    start_step, start_time = step, time.monotonic()
    for step, (clean, transformed, _) in enumerate(train_stream, step + 1):
        if graph_step is None:
            objective = outer_step(
                p, lr, method, optimizer, clean, transformed, device, chunk, task=task
            )
        else:
            objective = graph_step(clean, transformed)
        if step % 2000 == 0:
            if (cuda_graph or basis_refresh is not None) and valid_panel is None:
                valid_panel = list(loader(
                    "val", CUDA_EVAL_BATCH, 0, VALID_EPISODES // CUDA_EVAL_BATCH, 0,
                    task=task,
                ))
            if basis_refresh is not None and step in basis_refresh.steps:
                valid = basis_refresh.replace(step, p, lr, valid_panel)
                if graph_step is not None:
                    graph_step.graph = None
            else:
                valid = evaluate(
                    p, lr, method, "val", device, chunk, workers, panel=valid_panel,
                    task=task,
                )
            score = (int(valid["hits"].sum()), -float(valid["ce"].mean(dtype=float)))
            if score > best:
                best, best_step = score, step
                save_state(
                    work / "best.pt",
                    parameters=detached(p, include_bases=basis_refresh is not None),
                    rates=detached(lr),
                    step=step,
                    binding=binding,
                )
            record = {
                "step": step,
                "valid_accuracy": score[0] / (VALID_EPISODES * task.ways * task.held),
                "valid_ce": -score[1],
                "best_step": best_step,
            }
            with (out / "valid.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
        last_step = step == until_step
        if step % 100 == 0 or step == 1 or last_step:
            save_state(
                work / "latest.pt",
                parameters=detached(p, include_bases=basis_refresh is not None),
                rates=detached(lr),
                optimizer=optimizer.state_dict(),
                step=step,
                best=best,
                best_step=best_step,
                binding=binding,
            )
        if step in (1, 5, 20) or step % 50 == 0 or last_step:
            progress = {
                "phase": "paused" if last_step and step < STEPS else "training",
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
    if step < STEPS:
        return
    write_json(
        out / "complete.json",
        {
            "steps": step,
            "best_valid_step": best_step,
            "best_valid_accuracy": best[0] / (VALID_EPISODES * task.ways * task.held),
            "best_valid_ce": -best[1],
        },
    )


def test_statistics(hits, ce, *, task=DEFAULT_TASK):
    accuracy = hits / (task.ways * task.held)
    return {
        "accuracy": float(accuracy.mean()),
        "ci95_half_width": float(1.96 * accuracy.std(ddof=1) / np.sqrt(len(accuracy))),
        "ce": float(ce.mean(dtype=float)),
    }


def test(
    method, device, chunk, workers, *, cuda_graph=False, basis_path=None, run_name=None,
    task=DEFAULT_TASK,
):
    out, work = run_directories(method, run_name)
    if not (out / "complete.json").exists():
        raise ValueError("All 60,000 train steps must finish before test.")
    bases, digest = basis_for_method(method, basis_path)
    state = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    if state["binding"]["input_basis"] != digest:
        raise ValueError("The checkpoint is bound to another basis.")
    if (out / "test.npz").exists() and (out / "test.json").exists():
        return
    p, lr = model(method, device, bases=bases, task=task)
    random_codes = {
        name: value.detach().clone() for name, value in p.items()
        if method == "asrr" and name.endswith(".codes")
    }
    restore(p, lr, state)
    batch = CUDA_EVAL_BATCH if cuda_graph else 4
    panel = (
        list(loader("test", batch, 0, TEST_EPISODES // batch, workers, task=task))
        if random_codes
        else None
    )
    scores = evaluate(
        p, lr, method, "test", device, chunk, workers,
        panel=panel, batch=batch, task=task,
    )
    summary = {
        "selected_valid_step": state["step"],
        "episodes": len(scores["hits"]),
        **test_statistics(scores["hits"], scores["ce"], task=task),
    }
    if random_codes:
        with torch.no_grad():
            for name, value in random_codes.items():
                p[name].copy_(value)
        control = evaluate(
            p, lr, method, "test", device, chunk, workers, panel=panel, batch=batch,
            task=task,
        )
        if not np.array_equal(scores["pixels_sha256"], control["pixels_sha256"]):
            raise RuntimeError("The two coefficient starts used different episodes.")
        scores.update(random_start_hits=control["hits"], random_start_ce=control["ce"])
        summary["random_start"] = test_statistics(control["hits"], control["ce"], task=task)
        summary["trained_minus_random"] = test_statistics(
            scores["hits"] - control["hits"], scores["ce"] - control["ce"], task=task
        )
    temp = out / "test.tmp.npz"
    np.savez_compressed(temp, **scores, checkpoint=state["step"])
    temp.replace(out / "test.npz")
    write_json(out / "test.json", summary)
    print(method, json.dumps(summary), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("method", choices=("maml", "msr", "asrr", "paired_gradient"))
    cli.add_argument("--phase", choices=("train", "test", "both"), default="both")
    cli.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    cli.add_argument("--chunk", type=int, default=8)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument(
        "--dataset", choices=("omniglot", "miniimagenet"), default="omniglot"
    )
    cli.add_argument("--ways", choices=(5, 20), type=int, default=WAYS)
    cli.add_argument("--shots", choices=(1, 5), type=int, default=SHOTS)
    cli.add_argument("--mini-images", type=Path, default=MINI_IMAGES)
    cli.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture training gradients on CUDA and use fused Adam.",
    )
    cli.add_argument(
        "--compile-outer", action="store_true",
        help="Compile the outer objective and capture the full Adam update.",
    )
    cli.add_argument("--basis", type=Path, help="Frozen basis file for a basis method.")
    cli.add_argument("--run-name", help="Save a separate run under this method.")
    cli.add_argument(
        "--until-step",
        type=int,
        default=STEPS,
        help="Stop at this outer update and save a resumable checkpoint.",
    )
    cli.add_argument(
        "--resume-from",
        type=Path,
        help="Initial portable checkpoint. A later local latest.pt takes precedence.",
    )
    cli.add_argument(
        "--outer-lr", type=float,
        help="Adam learning rate for a new run or a fork from --resume-from.",
    )
    cli.add_argument(
        "--initial-inner-lr", type=float,
        help="Initial value of each learned inner SGD rate before meta-training.",
    )
    args = cli.parse_args()
    torch.set_num_threads(2)
    if args.chunk < 1:
        cli.error("--chunk must be positive")
    if args.outer_lr is not None and not 0 < args.outer_lr < float("inf"):
        cli.error("--outer-lr must be positive and finite")
    if (
        args.initial_inner_lr is not None
        and not 0 < args.initial_inner_lr < float("inf")
    ):
        cli.error("--initial-inner-lr must be positive and finite")
    if not 1 <= args.until_step <= STEPS:
        cli.error(f"--until-step must be between 1 and {STEPS}")
    if args.cuda_graph and args.device != "cuda":
        cli.error("--cuda-graph requires CUDA")
    if args.compile_outer and not args.cuda_graph:
        cli.error("--compile-outer requires --cuda-graph")
    if args.basis is not None and args.method not in ("asrr", "paired_gradient"):
        cli.error("--basis applies only to a frozen-basis method")
    if args.dataset == "miniimagenet" and args.ways != 5:
        cli.error("The miniImageNet benchmark uses five-way episodes")
    task = ImageTask(args.dataset, args.ways, args.shots, mini_images=args.mini_images)
    _, folder = run_directories(args.method, args.run_name)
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
                until_step=args.until_step,
                cuda_graph=args.cuda_graph,
                compile_outer=args.compile_outer,
                basis_path=args.basis,
                run_name=args.run_name,
                outer_lr=args.outer_lr,
                initial_inner_lr=args.initial_inner_lr,
                task=task,
            )
        if args.phase == "test" or (args.phase == "both" and args.until_step == STEPS):
            test(
                args.method, torch.device(args.device), args.chunk, args.workers,
                cuda_graph=args.cuda_graph, basis_path=args.basis,
                run_name=args.run_name, task=task,
            )
