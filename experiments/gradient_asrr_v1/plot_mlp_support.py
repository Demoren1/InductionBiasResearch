"""Build the MLP paper figures from measured support-size results."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, NullLocator


PAPER = Path("paper")
DATA_FILE = PAPER / "tables/mlp_support_curves.json"
ENDPOINTS = Path("artifacts/mlp_three_methods_2026-12-06/table_with_metric.json")
INTERMEDIATE = Path("artifacts/mlp_support_curves_2026-12-06")
NAMES = {
    "mnist_torus": "Toroidal MNIST", "aug_omniglot": "Aug-Omniglot",
    "fc100": "FC100", "aug_miniimagenet": "Aug-miniImageNet",
    "har": "UCI HAR", "wisdm": "WISDM",
}
METHODS = {
    "dense": ("Dense", "#575757", "o", "--"),
    "wsr": ("WSR", "#92825b", "*", ":"),
    "lut_q": ("LUT-Q", "#9d6892", "x", ":"),
    "msr": ("MSR-FC", "#36845b", "s", "--"),
    "yeh_hard": ("LPS (hard)", "#7566a1", "v", "-."),
    "yeh_soft": ("LPS (soft)", "#987445", "^", "-."),
    "svd": ("Dense SVD", "#25618b", "D", "-."),
    "stat": ("Statistical basis", "#30909a", "+", ":"),
    "asrr": ("aSRR", "#b64018", "o", "-"),
    "asrr_metric": ("aSRR + metric", "#d18419", "P", "--"),
    "shuffle": ("Shuffled groups", "#3a3b3e", "x", "--"),
}
MAIN_METHODS = tuple(name for name in METHODS if name not in ("stat", "shuffle"))
UPDATED = ("asrr", "asrr_metric", "msr")
MEASURES = ("accuracy_pct", "ce")
Y_LABELS = {"accuracy_pct": "Accuracy (%)", "ce": "Cross-entropy"}


def curve_data(legacy_path):
    legacy = json.loads(legacy_path.read_text())
    endpoint = json.loads(ENDPOINTS.read_text())["rows"]
    rows = {}
    for dataset, original in legacy.items():
        sizes = original["support"]
        end_rows = [row for row in endpoint if row["dataset"] == dataset]
        results = {row["support_total"]: row["test"] for row in end_rows}
        ways = end_rows[0]["support_total"] // end_rows[0]["support_per_class"]
        measured = json.loads((INTERMEDIATE / dataset / "results.json").read_text())
        for size in sizes[1:-1]:
            results[size] = measured["test"][str(size // ways)]
        if set(sizes) != set(results):
            raise ValueError(f"Missing support sizes for {dataset}")
        rows[dataset] = {
            "support": sizes,
            "shuffle_control": {
                m: {name: original["mean"][m][name] for name in ("asrr", "shuffle")}
                for m in MEASURES
            },
        }
        for view in ("mean", "clean", "transformed"):
            if view not in original:
                continue
            rows[dataset][view] = {m: dict(original[view][m]) for m in MEASURES}
            for metric in MEASURES:
                values = rows[dataset][view][metric]
                values.pop("shuffle")
                for name in UPDATED:
                    values[name] = [results[n][view][name][metric]["mean"] for n in sizes]
    return rows


def style(name):
    label, color, marker, linestyle = METHODS[name]
    primary = name in ("asrr", "asrr_metric")
    return {
        "label": label, "color": color, "marker": marker,
        "linestyle": linestyle, "linewidth": 1.45 if primary else 0.85,
        "markersize": 3.4 if primary else 2.6, "zorder": 3 if primary else 2,
    }


def tick_label(size):
    return str(size) if size < 1000 else f"{size / 1000:g}k"


def draw(ax, sizes, data, metric, methods):
    for name in methods:
        ax.plot(sizes, data[name], **style(name))
    ax.set_xscale("log")
    # Equal padding at the two ends in log coordinates.
    pad = (sizes[-1] / sizes[0]) ** 0.065
    ax.set_xlim(sizes[0] / pad, sizes[-1] * pad)
    ax.set_xticks(sizes, [tick_label(size) for size in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.margins(y=0.10)
    if metric == "accuracy_pct":
        ax.set_ylim(top=min(100, ax.get_ylim()[1]))
    else:
        ax.set_ylim(bottom=max(0, ax.get_ylim()[0]))
    ax.grid(axis="y", color="#d8dce0", linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(width=0.55, length=2.5, pad=2)


def legend(fig, methods, *, columns):
    handles = [Line2D([], [], **style(name)) for name in methods]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=columns, frameon=False, handlelength=2.0,
               columnspacing=1.2)


def support_plot(rows, path):
    fig = plt.figure(figsize=(7.12, 8.15))
    grid = fig.add_gridspec(3, 2, left=0.098, right=0.990, top=0.963,
                            bottom=0.103, wspace=0.23, hspace=0.27)
    left_axes = []
    for i, (dataset, title) in enumerate(NAMES.items()):
        series = rows[dataset]
        row, column = divmod(i, 2)
        pair = grid[row, column].subgridspec(2, 1, hspace=0.22)
        for j, metric in enumerate(MEASURES):
            ax = fig.add_subplot(pair[j, 0])
            draw(ax, series["support"], series["mean"][metric], metric,
                 MAIN_METHODS)
            if column == 0:
                ax.set_ylabel(Y_LABELS[metric])
                left_axes.append(ax)
            if j == 0:
                ax.set_title(title, fontweight="bold", pad=4)
                ax.tick_params(labelbottom=False)
    fig.align_ylabels(left_axes)
    fig.supxlabel("Train examples per episode", y=0.061, fontsize=8.6)
    legend(fig, MAIN_METHODS, columns=5)
    fig.savefig(path)
    plt.close(fig)


def views_plot(rows, path):
    fig, axes = plt.subplots(4, 2, figsize=(7.12, 4.86))
    fig.subplots_adjust(left=0.104, right=0.990, top=0.92, bottom=0.20,
                        wspace=0.20, hspace=0.27)
    views = (("clean", "accuracy_pct"), ("transformed", "accuracy_pct"),
             ("clean", "ce"), ("transformed", "ce"))
    for i, dataset in enumerate(("aug_omniglot", "aug_miniimagenet")):
        series = rows[dataset]
        for j, (view, metric) in enumerate(views):
            ax = axes[j, i]
            draw(ax, series["support"], series[view][metric], metric,
                 MAIN_METHODS)
            if i == 0:
                name = "accuracy (%)" if metric == "accuracy_pct" else "cross-entropy"
                ax.set_ylabel(f"{view.title()}\n{name}")
            if j == 0:
                ax.set_title(NAMES[dataset], fontweight="bold", pad=4)
            if j < len(views) - 1:
                ax.tick_params(labelbottom=False)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Train examples per episode", y=0.115, fontsize=8.6)
    legend(fig, MAIN_METHODS, columns=5)
    fig.savefig(path)
    plt.close(fig)


def control_plot(rows, path, comparison, view):
    fig, axes = plt.subplots(4, 3, figsize=(7.12, 4.97))
    fig.subplots_adjust(left=0.10, right=0.990, top=0.92, bottom=0.15,
                        wspace=0.28, hspace=0.59)
    methods = ("asrr", comparison)
    for index, dataset in enumerate(NAMES):
        series = rows[dataset]
        pair, column = divmod(index, 3)
        for j, metric in enumerate(MEASURES):
            ax = axes[2 * pair + j, column]
            # Use the aSRR results measured on the same episodes as the controls.
            values = {
                "asrr": series["shuffle_control"][metric]["asrr"],
                comparison: series[view][metric][comparison],
            }
            draw(ax, series["support"], values, metric, methods)
            if column == 0:
                ax.set_ylabel(Y_LABELS[metric])
            if j == 0:
                ax.set_title(NAMES[dataset], fontweight="bold", pad=4)
                ax.tick_params(labelbottom=False)
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("Train examples per episode", y=0.082, fontsize=8.6)
    legend(fig, methods, columns=2)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path,
                        help="reference curve values recovered from the prior figures")
    args = parser.parse_args()
    if args.legacy:
        rows = curve_data(args.legacy)
        DATA_FILE.write_text(json.dumps(rows, indent=2) + "\n")
    else:
        rows = json.loads(DATA_FILE.read_text())
    plt.rcParams.update({
        "font.size": 8.6, "axes.labelsize": 8.6, "axes.titlesize": 9.8,
        "axes.linewidth": 0.6, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "legend.fontsize": 8, "pdf.fonttype": 42,
    })
    plots = PAPER / "plots"
    support_plot(rows, plots / "support_benchmarks.pdf")
    views_plot(rows, plots / "support_augmented_views.pdf")
    control_plot(rows, plots / "support_shuffle_control.pdf", "shuffle", "shuffle_control")
    control_plot(rows, plots / "support_statistical_control.pdf", "stat", "mean")


if __name__ == "__main__":
    main()
