"""Select adaptation on validation episodes and evaluate a completed CNN cell."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from . import matched_omniglot as run
from .matched_omniglot_data import MINI_IMAGES, SEEDS, ImageTask, loader


SCALES = (0.125, 0.25, 0.35, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5)
TEST_SEED = 90672314


def evaluate(args):
    task = ImageTask(args.dataset, args.ways, args.shots, mini_images=args.mini_images)
    report, work = run.run_directories("asrr", args.run_name)
    completed = json.loads((report / "complete.json").read_text())
    latest = torch.load(work / "latest.pt", map_location="cpu", weights_only=True)
    checkpoint = torch.load(work / "best.pt", map_location="cpu", weights_only=True)
    adam_steps = {int(state["step"]) for state in latest["optimizer"]["state"].values()}
    if completed["steps"] != run.STEPS or adam_steps != {run.STEPS}:
        raise ValueError("The run has not completed all of its Adam updates.")
    binding = checkpoint["binding"]
    if (binding["ways"], binding["shots"], binding.get("dataset", "omniglot")) != (
        task.ways, task.shots, task.dataset,
    ):
        raise ValueError("The saved checkpoint has a different episode layout.")
    bases, digest = run.load_asrr_basis(args.basis)
    if binding["input_basis"] != digest or completed["best_valid_step"] != checkpoint["step"]:
        raise ValueError("The run has a different basis or validation checkpoint.")
    path = report / "table_test.json"
    if path.is_file():
        return
    device = torch.device("cuda")
    params, rates = run.model("asrr", device, bases=bases, task=task)
    run.restore(params, rates, checkpoint)
    batch = 10 if task.dataset == "miniimagenet" else 20
    valid = list(loader("val", batch, 0, run.VALID_EPISODES // batch, 0, task=task))

    def score(split, panel, scale):
        scaled = {name: value.detach() * scale for name, value in rates.items()}
        return run.evaluate(
            params, scaled, "asrr", split, device, args.chunk, 0,
            panel=panel, batch=batch, steps=3, task=task,
        )

    def metrics(predictions):
        return run.test_statistics(predictions["hits"], predictions["ce"], task=task)

    choices = (args.scale,) if args.scale is not None else SCALES
    results = [{"scale": scale, **metrics(score("val", valid, scale))} for scale in choices]
    chosen = min(results, key=lambda row: (-row["accuracy"], row["ce"]))
    if args.scale is None:
        for _ in range(4):
            lo = min(row["scale"] for row in results)
            hi = max(row["scale"] for row in results)
            if chosen["scale"] == lo:
                scale = lo / 2
            elif chosen["scale"] == hi:
                scale = hi * 1.5
            else:
                break
            results.append({"scale": scale, **metrics(score("val", valid, scale))})
            chosen = min(results, key=lambda row: (-row["accuracy"], row["ce"]))
    protocol = {
        "dataset": args.dataset, "ways": task.ways, "shots": task.shots,
        "query_per_class": task.held, "outer_steps": run.STEPS,
        "adaptation_steps": 3, "adam_lr": binding["outer_adam_lr"],
        "initial_sgd_lr": binding["initial_layer_sgd_lr"],
        "basis_sha256": digest,
        "basis_coordinates": binding["adaptable_filter_coefficients"],
        "selected_checkpoint": checkpoint["step"],
        "checkpoint_sha256": hashlib.sha256((work / "best.pt").read_bytes()).hexdigest(),
        "valid_seed": SEEDS["val"], "valid_episodes": run.VALID_EPISODES,
        "scale": chosen["scale"], "scale_fixed_from_omniglot": args.scale is not None,
        "test_seed": TEST_SEED, "test_episodes": run.TEST_EPISODES,
    }
    run.write_json(report / "table_test_protocol.json", {**protocol, "valid": results})
    test = loader("test", batch, 0, run.TEST_EPISODES // batch, args.workers,
                  seed=TEST_SEED, task=task)
    predictions = score("test", test, chosen["scale"])
    if len(predictions["hits"]) != run.TEST_EPISODES:
        raise ValueError("The test evaluation used the wrong number of episodes.")
    temporary = report / "table_test.tmp.npz"
    np.savez_compressed(temporary, **predictions, checkpoint=checkpoint["step"])
    temporary.replace(report / "table_test.npz")
    result = {**protocol, "selected_valid": chosen, "test": metrics(predictions)}
    run.write_json(path, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("omniglot", "miniimagenet"), required=True)
    parser.add_argument("--ways", type=int, choices=(5, 20), required=True)
    parser.add_argument("--shots", type=int, choices=(1, 5), required=True)
    parser.add_argument("--basis", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--mini-images", type=Path, default=MINI_IMAGES)
    parser.add_argument("--scale", type=float)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(2)
    evaluate(args)
