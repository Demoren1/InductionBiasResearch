"""Run the Aug-miniImageNet rotation sweep on at most four free B200s."""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


OUT = Path("artifacts/omniglot_matched_conv4_2026-12-03/mini_rotation_scale_2026-12-06")
NARROW, WIDE = CELLS = ("miniimagenet_5w1s", "miniimagenet_5w5s")
RUNNER = "experiments.gradient_asrr_v1.mini_rotation"
REFERENCE = 0.5
GPU_LIMIT = 4


def read_json(path):
    return json.loads(path.read_text())


def job_name(job):
    cell, action, scale = job
    suffix = f"lambda_{scale:g}" if action == "pilot" else action
    return f"{cell}-{suffix}"


def output_for(job):
    cell, action, scale = job
    if action == "pilot":
        return OUT / cell / f"lambda_{scale:g}_valid.npz"
    return OUT / cell / action / "result.json"


def events(message, **record):
    row = {"time": time.time(), "event": message, **record}
    with (OUT / "queue.jsonl").open("a") as log:
        log.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def launch(job, gpu, cache_fd=None):
    cell, action, scale = job
    workers = 12 if action in ("cache", "pilot") else 16
    args = [sys.executable, "-u", "-m", RUNNER, cell, action, "--workers", str(workers)]
    if scale is not None:
        args += ["--scale", str(scale)]
    if cache_fd is not None:
        args += ["--cache-fd", str(cache_fd)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "" if gpu is None else str(gpu)}
    with (OUT / f"{job_name(job)}.log").open("a") as log:
        process = subprocess.Popen(
            args, env=env, pass_fds=() if cache_fd is None else (cache_fd,),
            stdout=log, stderr=subprocess.STDOUT,
        )
    events("start", job=job_name(job), gpu=gpu, pid=process.pid, episode_cache=cache_fd is not None)
    return process


def available_gpus(excluded):
    samples = {}
    for _ in range(3):
        lines = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ], text=True).splitlines()
        for line in lines:
            gpu, utilization, memory, free = map(int, line.split(","))
            if gpu not in excluded:
                samples.setdefault(gpu, []).append((utilization, memory, free))
        time.sleep(0.3)
    ranked = sorted(samples, key=lambda gpu: (
        sum(x[0] for x in samples[gpu]), sum(x[1] for x in samples[gpu]), gpu,
    ))
    return [(gpu, min(x[2] for x in samples[gpu])) for gpu in ranked]


def active_bootstrap():
    path = OUT / "bootstrap.json"
    if path.is_file():
        record = read_json(path)
        process = Path(f"/proc/{record['pid']}/cmdline")
        try:
            cmd = process.read_bytes()
        except OSError:
            return None
        if RUNNER.encode() in cmd:
            return (record["cell"], record["action"], record["scale"]), record["gpu"]
    return None


def pending_basis_gpu():
    if (OUT / WIDE / "bases.json").is_file():
        return None
    lines = (OUT / "basis_gpus.txt").read_text().splitlines()
    return int(next(line for line in reversed(lines) if line.startswith("5-shot ")).split()[-1])


def plan(cell):
    folder = OUT / cell
    manifest = folder / "bases.json"
    if not manifest.is_file():
        return None
    candidates = read_json(manifest)["candidates"]
    pilots = [(cell, "pilot", row["lambda"]) for row in candidates]
    pending = [job for job in pilots if not output_for(job).is_file()]
    if pending:
        return sorted(pending, key=lambda job: (job[2] != REFERENCE, job[2]))
    selection = folder / "selection.json"
    if not selection.is_file():
        process = launch((cell, "select", None), None)
        if process.wait():
            raise RuntimeError(f"Selection failed for {cell}; see {cell}-select.log")
    chosen = read_json(selection)["selected"]["lambda"]
    methods = ("plain", "metric", "reference") if chosen != REFERENCE else ("plain", "metric")
    final = [(cell, action, None) for action in methods]
    return [job for job in final if not output_for(job).is_file()]


def execute():
    active = {}
    failures = {}
    cache_jobs, cache_fds = {}, {}
    for cell in CELLS:
        if not (OUT / cell / "selection.json").is_file():
            fd = os.memfd_create(cell, os.MFD_CLOEXEC)
            cache_jobs[cell] = fd, launch((cell, "cache", None), None, fd)
    try:
        while True:
            for cell, (fd, process) in list(cache_jobs.items()):
                code = process.poll()
                if code is not None:
                    cache_jobs.pop(cell)
                    events("cache_ready" if code == 0 else "cache_fallback", cell=cell, status=code)
                    if code == 0:
                        cache_fds[cell] = fd
                    else:
                        os.close(fd)
            for job, (gpu, process) in list(active.items()):
                code = process.poll()
                if code is not None:
                    active.pop(job)
                    events("exit", job=job_name(job), gpu=gpu, status=code)
                    if code or not output_for(job).is_file():
                        failures[job] = failures.get(job, 0) + 1

            pending = {cell: plan(cell) for cell in CELLS}
            if all(pending[cell] == [] for cell in CELLS) and not active:
                events("complete")
                return
            for cell in CELLS:
                if (OUT / cell / "selection.json").is_file() and cell in cache_fds:
                    os.close(cache_fds.pop(cell))

            occupied = {gpu for gpu, _ in active.values()}
            active_jobs = set(active)
            boot = active_bootstrap()
            if boot is not None:
                job, gpu = boot
                occupied.add(gpu)
                active_jobs.add(job)
            basis_gpu = pending_basis_gpu()
            if basis_gpu is not None:
                occupied.add(basis_gpu)
            ready = {
                cell: [job for job in pending[cell] or [] if job not in active_jobs
                       and failures.get(job, 0) < 2]
                for cell in CELLS
            }
            if len(occupied) < GPU_LIMIT and any(ready.values()):
                order = ready[WIDE] + ready[NARROW]
                narrow_running = any(job[0] == NARROW for job in active_jobs)
                if ready[NARROW] and not narrow_running and (
                    not ready[WIDE] or ready[WIDE][0][1] == "pilot"
                ):
                    order = ready[NARROW][:1] + ready[WIDE] + ready[NARROW][1:]
                gpus = available_gpus(occupied)
                for job in order:
                    if len(occupied) >= GPU_LIMIT:
                        break
                    min_free = 60 * 1024 if job[0] == WIDE else 20 * 1024
                    chosen = next(((gpu, gib) for gpu, gib in gpus if gib >= min_free), None)
                    if chosen is None:
                        continue
                    gpus.remove(chosen)
                    gpu, _ = chosen
                    fd = cache_fds.get(job[0]) if job[1] == "pilot" else None
                    active[job] = gpu, launch(job, gpu, fd)
                    occupied.add(gpu)
            elif not active and boot is None and basis_gpu is None and not any(ready.values()):
                raise RuntimeError(f"Unfinished jobs after two attempts: {failures}")
            time.sleep(10)
    finally:
        for _, process in active.values():
            process.terminate()
        for fd, process in cache_jobs.values():
            process.terminate()
            os.close(fd)
        for fd in cache_fds.values():
            os.close(fd)


if __name__ == "__main__":
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute()
