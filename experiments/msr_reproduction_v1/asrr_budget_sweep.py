"""Compare frozen Conv4 rank budgets and adaptation settings on Aug-Omniglot."""

import argparse
import fcntl
import json
import subprocess
import sys
import time

import numpy as np
import torch

from . import matched_omniglot as run
from .build_asrr_conv4 import align_tasks, assemble, source_bank


BASELINE = 13992
RANKS = {27920: (3, 144, 144, 144, 16), 55776: (5, 288, 288, 288, 32)}
PILOT_STEPS = 10000
SGD_SCALES = (0.5, 0.75, 1.0, 1.25, 1.5)
INNER_STEPS = (1, 3, 5, 8)
REPORT = run.REPORT / "asrr_budget_sweep"
WORK = run.ROOT / "asrr_budget_sweep"
METHOD = "asrr"
BATCH = run.CUDA_EVAL_BATCH
CHUNK, WORKERS = 32, 16


def basis_path(budget):
    return WORK / f"{budget}.pt" if budget != BASELINE else run.ROOT / "asrr_basis.pt"


def run_name(budget):
    return str(budget) if budget != BASELINE else None


def basis_bank(device, ranks=RANKS):
    pending = [budget for budget in ranks if not basis_path(budget).is_file()]
    if not pending:
        return
    with torch.no_grad():
        bank, clean, held = source_bank(device, fit_missing=False)
        profiles, signals, covariances, anchor, error = align_tasks(
            bank, clean, held, device
        )
    for budget in pending:
        start = time.monotonic()
        bases, details = assemble(
            profiles, signals, covariances, ranks=ranks[budget]
        )
        if sum(layer["coefficients"] for layer in details.values()) != budget:
            raise ValueError(f"Incorrect basis size for {budget} coefficients.")
        path = basis_path(budget)
        run.save_state(path, **bases)
        _, digest = run.load_asrr_basis(path)
        record = {
            "basis": str(path),
            "sha256": digest,
            "anchor_task": anchor,
            "alignment_logit_error": error,
            "coefficients": budget,
            "layers": details,
            "seconds_after_alignment": time.monotonic() - start,
        }
        run.write_json(REPORT / f"basis_{budget}.json", record)
        print(json.dumps({"frozen_basis": budget, "sha256": digest}), flush=True)


def valid_history(budget):
    out, _ = run.run_directories(METHOD, run_name(budget))
    return [json.loads(line) for line in (out / "valid.jsonl").read_text().splitlines()]


def selected_checkpoint(budget, device):
    _, work = run.run_directories(METHOD, run_name(budget))
    basis, digest = run.load_asrr_basis(basis_path(budget))
    state = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    if state["binding"]["input_basis"] != digest:
        raise ValueError(f"The checkpoint for {budget} used a different basis.")
    p, lr = run.model(METHOD, device, bases=basis)
    run.restore(p, lr, state)
    return p, lr, state["step"]


def adaptation_grid(budget, device, panel):
    p, lr, checkpoint = selected_checkpoint(budget, device)
    rows = []
    for scale in SGD_SCALES:
        rates = {name: value.detach() * scale for name, value in lr.items()}
        for steps in INNER_STEPS:
            result = run.evaluate(
                p, rates, METHOD, "val", device, CHUNK, 0, panel=panel, steps=steps
            )
            rows.append({
                "steps": steps,
                "sgd_scale": scale,
                **run.test_statistics(result["hits"], result["ce"]),
            })

    def key(row):
        return -row["accuracy"], row["ce"], row["steps"], abs(row["sgd_scale"] - 1)

    grid = {
        "coefficients": budget,
        "checkpoint": checkpoint,
        "episodes": len(result["hits"]),
        "best_three_steps": min((row for row in rows if row["steps"] == 3), key=key),
        "best": min(rows, key=key),
        "rows": rows,
    }
    run.write_json(REPORT / f"adaptation_valid_{budget}.json", grid)
    print(json.dumps({"adaptation_valid": budget, "best": grid["best"],
                      "best_three_steps": grid["best_three_steps"]}), flush=True)
    return grid


def fit_budget(budget, device, steps):
    subprocess.run(
        [
            sys.executable, "-u", "-m", run.__name__, METHOD,
            "--phase", "train", "--device", str(device), "--cuda-graph",
            "--chunk", str(CHUNK), "--workers", str(WORKERS),
            "--basis", str(basis_path(budget)), "--run-name", run_name(budget),
            "--until-step", str(steps),
        ],
        check=True,
    )


def run_pilots(device):
    basis_bank(device)
    if not (REPORT / f"adaptation_valid_{BASELINE}.json").is_file():
        panel = list(run.loader("val", BATCH, 0, run.VALID_EPISODES // BATCH, 0))
        adaptation_grid(BASELINE, device, panel)
    for budget in RANKS:
        out, _ = run.run_directories(METHOD, run_name(budget))
        if (out / "valid.jsonl").is_file() and any(
            row["step"] == PILOT_STEPS for row in valid_history(budget)
        ):
            continue
        print(json.dumps({"pilot": budget, "until_step": PILOT_STEPS}), flush=True)
        fit_budget(budget, device, PILOT_STEPS)
    rows = []
    for budget in (BASELINE, *RANKS):
        prefix = [row for row in valid_history(budget) if row["step"] <= PILOT_STEPS]
        at_budget = next(row for row in prefix if row["step"] == PILOT_STEPS)
        best = min(prefix, key=lambda row: (
            -row["valid_accuracy"], row["valid_ce"], row["step"]
        ))
        rows.append({"coefficients": budget, "at_pilot_end": at_budget, "best": best})
    chosen = min(rows[1:], key=lambda row: (
        -row["best"]["valid_accuracy"], row["best"]["valid_ce"], row["coefficients"]
    ))
    result = {
        "pilot_updates": PILOT_STEPS,
        "chosen_budget": chosen["coefficients"],
        "rows": rows,
    }
    run.write_json(REPORT / "pilots.json", result)
    print(json.dumps(result), flush=True)


def paired(scores, reference):
    hits = scores["hits"] - reference["hits"]
    ce = scores["ce"] - reference["ce"]
    return {
        **run.test_statistics(hits, ce),
        "ce_ci95_half_width": float(1.96 * ce.std(ddof=1, dtype=float) / np.sqrt(len(ce))),
    }


def evaluate_selected(budget, scale, device, panel, reference):
    if budget == BASELINE and scale == 1:
        return reference
    p, lr, _ = selected_checkpoint(budget, device)
    rates = {name: value.detach() * scale for name, value in lr.items()}
    scores = run.evaluate(
        p, rates, METHOD, "test", device, CHUNK, WORKERS, panel=panel, steps=3
    )
    for field in ("classes", "pixels_sha256"):
        if not np.array_equal(scores[field], reference[field]):
            raise ValueError(f"{budget} used different test {field}.")
    return scores


def finish(device):
    pilots = json.loads((REPORT / "pilots.json").read_text())
    winner = pilots["chosen_budget"]
    print(json.dumps({"continuation": winner, "until_step": run.STEPS}), flush=True)
    fit_budget(winner, device, run.STEPS)
    policy_path = REPORT / "selected_protocol.json"
    if policy_path.is_file():
        policy = json.loads(policy_path.read_text())
    else:
        valid = list(run.loader("val", BATCH, 0, run.VALID_EPISODES // BATCH, 0))
        baseline = json.loads(
            (REPORT / f"adaptation_valid_{BASELINE}.json").read_text()
        )
        selected = adaptation_grid(winner, device, valid)
        policy = {"budgets": [baseline, selected], "test_steps": 3}
        run.write_json(policy_path, policy)

    panel = list(run.loader("test", BATCH, 0, run.TEST_EPISODES // BATCH, WORKERS))
    with np.load(run.REPORT / METHOD / "test.npz") as data:
        fields = ("classes", "pixels_sha256", "hits", "ce")
        reference = {key: data[key] for key in fields}
    with np.load(run.REPORT / "maml" / "test.npz") as data:
        maml = {key: data[key] for key in fields}
    for field in ("classes", "pixels_sha256"):
        if not np.array_equal(maml[field], reference[field]):
            raise ValueError(f"MAML used different {field}.")
    rows = []
    for grid in policy["budgets"]:
        budget = grid["coefficients"]
        scale = grid["best_three_steps"]["sgd_scale"]
        for multiplier in dict.fromkeys((1.0, scale)):
            scores = evaluate_selected(budget, multiplier, device, panel, reference)
            row = {
                "coefficients": budget,
                "checkpoint": grid["checkpoint"],
                "steps": 3,
                "sgd_scale": multiplier,
                "episodes": len(scores["hits"]),
                **run.test_statistics(scores["hits"], scores["ce"]),
                "minus_original_asrr": paired(scores, reference),
                "minus_maml": paired(scores, maml),
            }
            rows.append(row)
            print(json.dumps({"test": row}), flush=True)
            temp = REPORT / f"test_{budget}_{multiplier:g}.tmp.npz"
            np.savez_compressed(temp, **scores)
            temp.replace(REPORT / f"test_{budget}_{multiplier:g}.npz")
    run.write_json(REPORT / "test.json", {
        "pilot_winner": winner,
        "rows": rows,
        "maml": run.test_statistics(maml["hits"], maml["ce"]),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", default="cuda", choices=("cuda",))
    cli.add_argument("--phase", choices=("pilots", "finish"), default="pilots")
    args = cli.parse_args()
    torch.set_num_threads(2)
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        device = torch.device(args.device)
        if args.phase == "pilots":
            run_pilots(device)
        else:
            finish(device)
