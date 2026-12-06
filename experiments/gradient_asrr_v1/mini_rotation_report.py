"""Apply the completed Aug-miniImageNet measurements to the CNN table."""

import json
import shutil
from pathlib import Path

import numpy as np

from experiments.msr_reproduction_v1 import fill_asrr_table as latex
from experiments.msr_reproduction_v1 import matched_omniglot as run

from . import metric_table
from .mini_rotation_bank import CELLS, OUT, REFERENCE, WORK
from .omniglot_rotation_test import summarize_pair


def durable_basis(candidate, cell):
    source = Path(candidate["path"])
    if not source.is_absolute():
        return str(source)
    folder = WORK / cell
    folder.mkdir(parents=True, exist_ok=True)
    permanent = folder / source.name
    if not permanent.exists():
        temporary = permanent.with_suffix(".tmp")
        shutil.copyfile(source, temporary)
        _, digest = run.load_asrr_basis(temporary)
        if digest != candidate["sha256"]:
            raise ValueError(f"Unexpected digest when archiving {source}")
        temporary.replace(permanent)
    return str(permanent)


def collect(cell):
    folder = OUT / cell
    task = metric_table.task_for(cell)
    selection = json.loads((folder / "selection.json").read_text())
    chosen = selection["selected"]
    control = next(row for row in selection["rows"] if row["lambda"] == REFERENCE)
    methods = ("plain", "metric", "reference") if chosen["lambda"] != REFERENCE else (
        "plain", "metric",
    )
    arms = {}
    for name in methods:
        result = json.loads((folder / name / "result.json").read_text())
        basis = control if name == "reference" else chosen
        if (result["cell"], result["lambda"], result["basis_sha256"],
            result["outer_steps"], result["test_episodes"]) != (
            cell, basis["lambda"], basis["sha256"], run.STEPS, run.TEST_EPISODES,
        ):
            raise ValueError(f"Unexpected result for {cell} {name}")
        arms[name] = {**result, "basis": durable_basis(basis, cell)}
    if len({arm["weight_coordinates"] for arm in arms.values()}) != 1:
        raise ValueError(f"Unequal rank budgets for {cell}")
    with np.load(arms["plain"]["test_scores"], allow_pickle=False) as plain, np.load(
        arms["metric"]["test_scores"], allow_pickle=False,
    ) as metric:
        metric_difference = summarize_pair(metric, plain, task)
        plain_difference = None
        if "reference" in arms:
            with np.load(arms["reference"]["test_scores"], allow_pickle=False) as reference:
                plain_difference = summarize_pair(plain, reference, task)
    return {
        "cell": cell, "ways": task.ways, "shots": task.shots, "lambda": chosen["lambda"],
        "valid_at_4000": chosen["accuracy"], "valid_delta_vs_reference": chosen["delta_vs_reference"],
        "selection": str(folder / "selection.json"), **arms,
        "plain_delta_vs_matched_lambda_0.5": plain_difference,
        "metric_delta_vs_plain_at_selected_lambda": metric_difference,
    }


def publish():
    rows = [collect(cell) for cell in CELLS]
    scales = {row["shots"]: row["lambda"] for row in rows}
    old = r"""For Omniglot, we select the rotation scale in
\eqref{eq:asrr-rotation} by validation accuracy after 4,000 outer updates
of aSRR. Both shot counts select $\lambda=0.375$ for 5-way episodes and
$\lambda=1$ for 20-way episodes. We use $\lambda=0.5$ for
miniImageNet. Both aSRR variants use the same frozen bases during
meta-training."""
    if scales[1] == scales[5]:
        mini_selection = r"Both miniImageNet shot counts select $\lambda=@ONE@$."
    else:
        mini_selection = (r"The miniImageNet layouts select $\lambda=@ONE@$"
                          " for 1-shot and " r"$\lambda=@FIVE@$ for 5-shot.")
    new = r"""We select the rotation scale in \eqref{eq:asrr-rotation} for each
episode layout by validation accuracy after 4,000 outer updates of aSRR.
The Omniglot layouts select $\lambda=0.375$ for 5-way episodes and
$\lambda=1$ for 20-way episodes. @SELECTION@ Both aSRR variants use the
same frozen bases during meta-training.""".replace("@SELECTION@", mini_selection)
    new = new.replace("@ONE@", f"{scales[1]:g}").replace("@FIVE@", f"{scales[5]:g}")
    original = latex.TABLE.read_text()
    if original.count(old) != 1 and original.count(new) != 1:
        raise ValueError("Review the CNN rotation paragraph before updating the table")
    rendered = {}
    for method, label in (("plain", latex.ASRR_ROW), ("metric", "aSRR + metric")):
        rendered[method] = latex.update_table(
            [{}, {}, {}, {}] + [row[method]["test"] for row in rows], method=label,
        )
    content = latex.TABLE.read_text()
    if old in content:
        temporary = latex.TABLE.with_suffix(".tex.tmp")
        temporary.write_text(content.replace(old, new))
        temporary.replace(latex.TABLE)
    run.write_json(OUT / "summary.json", {
        "rows": rows, "lambda_by_shot": scales, "latex_table": str(latex.TABLE),
        "latex_rows": rendered,
    })
    for row in rows:
        print(row["cell"], row["lambda"], row["plain"]["test"], row["metric"]["test"])


if __name__ == "__main__":
    publish()
