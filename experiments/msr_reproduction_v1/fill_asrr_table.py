"""Populate the aSRR row from completed 1,000-episode CNN test reports."""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

from . import matched_omniglot as run


CASES = (("omniglot", 5, 1), ("omniglot", 5, 5),
         ("omniglot", 20, 1), ("omniglot", 20, 5),
         ("miniimagenet", 5, 1), ("miniimagenet", 5, 5))
CELL = re.compile(r"\$(?:\\(?:mathbf|underline)\{)?(\d+\.\d+)\}?\\pm(\d+\.\d+)\$")
TABLE = Path("paper/sections/transfer_cnn_results.tex")
OUTPUT = run.REPORT / "cnn_table_2026-12-04"
ASRR_ROW = r"aSRR (Alg.~\ref{alg:asrr})"


def read_results():
    results = []
    for dataset, ways, shots in CASES:
        name = f"table_{dataset}_{ways}w{shots}s_2026-12-04"
        directory, _ = run.run_directories("asrr", name)
        path = directory / "table_test.json"
        row = {"dataset": dataset, "ways": ways, "shots": shots}
        if path.is_file():
            report = json.loads(path.read_text())
            if (
                report["dataset"] != dataset
                or report["ways"] != ways
                or report["shots"] != shots
                or report["test_episodes"] != 1000
                or report["outer_steps"] != 60000
            ):
                raise ValueError(f"The result at {path} uses a different protocol.")
            row.update(report["test"], source=str(path))
        elif (dataset, ways, shots) == ("omniglot", 5, 5):
            path = run.ROOT / "fixed_basis_repeat_2026-12-04/episodic_test_scores.npz"
            with np.load(path, allow_pickle=False) as data:
                if len(data["hits"]) != 1000:
                    raise ValueError("Invalid episode count for the archived reference.")
                stats = run.test_statistics(data["hits"], data["ce"])
                row.update(stats, source=str(path))
        results.append(row)
    return results


def update_table(results, *, method=ASRR_ROW):
    original = TABLE.read_text()
    start, rest = original.split("\\midrule\n", 1)
    body, end = rest.split("\\bottomrule", 1)
    rows = [line.removesuffix(" \\\\").split(" & ") for line in body.splitlines()]
    if any(len(row) != 7 for row in rows) or ASRR_ROW not in {r[0] for r in rows}:
        raise ValueError("The aSRR benchmark table has a different layout.")
    target = next((row for row in rows if row[0] == method), None)
    if target is None:
        target = [method, *(["---"] * len(CASES))]
        rows.append(target)
    for column, result in enumerate(results, 1):
        if "accuracy" not in result:
            continue
        accuracy = result["accuracy"] * 100
        interval = result["ci95_half_width"] * 100
        target[column] = f"${accuracy:.1f}\\pm{interval:.1f}$"
        reported = [row for row in rows if row[column] != "---"]
        values = [CELL.fullmatch(row[column]) for row in reported]
        if any(value is None for value in values):
            raise ValueError(f"Unrecognized benchmark entry in column {column}.")
        best, second, *_ = sorted({float(value[1]) for value in values}, reverse=True)
        for row, value in zip(reported, values, strict=True):
            mean, width = value.groups()
            if float(mean) == best:
                mean = r"\mathbf{" + mean + "}"
            elif float(mean) == second:
                mean = r"\underline{" + mean + "}"
            row[column] = f"${mean}\\pm{width}$"
    rendered = "".join(" & ".join(row) + " \\\\\n" for row in rows)
    updated = start + "\\midrule\n" + rendered + "\\bottomrule" + end
    if updated != original:
        temporary = TABLE.with_suffix(".tex.tmp")
        temporary.write_text(updated)
        if TABLE.read_text() != original:
            raise RuntimeError("The manuscript changed during the table update.")
        temporary.replace(TABLE)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    previous = None
    while True:
        results = read_results()
        if results != previous:
            row = update_table(results)
            summary = {"cells": results, "latex_row": row}
            run.write_json(OUTPUT / "results.json", summary)
            print(" & ".join(row), flush=True)
            previous = results
        if not args.watch or all("accuracy" in result for result in results):
            return
        time.sleep(20)


if __name__ == "__main__":
    main()
