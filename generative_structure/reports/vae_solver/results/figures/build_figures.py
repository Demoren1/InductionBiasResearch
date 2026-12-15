#!/usr/bin/env python3
"""Build the five VAE Solver result figures from the saved report summaries."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


FIGURES_DIR = Path(__file__).resolve().parent
RESULTS_DIR = FIGURES_DIR.parent
SUMMARY_PATH = RESULTS_DIR / "summary.json"
CODEBOOK_SUMMARY_PATH = RESULTS_DIR / "codebook_summary.json"

PALETTE = {
    "blue": "#277DA1",
    "teal": "#43AA8B",
    "green": "#2A9D8F",
    "orange": "#F4A261",
    "gold": "#D99A00",
    "red": "#D1495B",
    "purple": "#7B6DCC",
    "slate": "#667788",
    "light": "#D8E1E8",
    "dark": "#23313F",
}


def load_json(path: Path) -> dict[str, Any]:
    """Load one saved experiment summary."""
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def set_plot_style() -> None:
    """Apply a consistent style with readable Cyrillic labels."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#BAC5CE",
            "axes.labelcolor": PALETTE["dark"],
            "xtick.color": "#43515E",
            "ytick.color": "#43515E",
            "text.color": PALETTE["dark"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "grid.color": "#DCE4EA",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def add_source(fig: plt.Figure, source: str) -> None:
    """Add a small provenance line below the chart."""
    fig.text(0.012, 0.012, source, ha="left", va="bottom", fontsize=7.5, color="#53616D")


def save_figure(fig: plt.Figure, name: str) -> None:
    """Save a requested PNG and release its figure memory."""
    fig.savefig(FIGURES_DIR / name, dpi=190, bbox_inches="tight")
    plt.close(fig)


def method_labels() -> dict[str, str]:
    return {
        "oracle": "Правильная маска",
        "enumerate_roles": "Перебор 16 структур",
        "uniform_roles": "Равномерно по известным ролям",
        "vae": "VAE по частям",
        "product": "Эмпирическое произведение частот",
        "uniform_global": "Равномерная маска по всем связям",
        "dense_adam": "Плотная сеть — Adam",
        "vanilla": "Обычный VAE",
        "dense_momentum": "Плотная сеть — momentum",
        "dense_sgd": "Плотная сеть — SGD",
        "replay": "Повторение элитных масок",
        "dense_fanin": "SGD с масштабом по входной степени",
    }


def make_matched_figure(summary: dict[str, Any]) -> None:
    rows_by_method = {row["method"]: row for row in summary["matched_v2"]}
    order = [
        "oracle",
        "enumerate_roles",
        "uniform_roles",
        "vae",
        "product",
        "uniform_global",
        "dense_adam",
        "vanilla",
        "dense_momentum",
        "dense_sgd",
        "replay",
    ]
    rows = [rows_by_method[method] for method in order]
    labels = method_labels()
    y = np.arange(len(rows))
    rates = np.asarray([row["rate"] * 100 for row in rows])
    mean_mse = np.asarray([row["mean_mse"] for row in rows])
    counts = [f'{row["success"]}/{row["searches"]}' for row in rows]
    colors = [
        PALETTE["gold"] if row["method"] == "oracle"
        else PALETTE["teal"] if row["method"] in {
            "enumerate_roles", "uniform_roles", "vae", "product"
        }
        else PALETTE["slate"]
        for row in rows
    ]

    fig, (ax_rate, ax_mse) = plt.subplots(
        1, 2, figsize=(16.5, 8.3), sharey=True, gridspec_kw={"width_ratios": [1.35, 1]}
    )
    ax_rate.barh(y, rates, color=colors, height=0.68, zorder=3)
    ax_rate.set_yticks(y, [labels[row["method"]] for row in rows])
    ax_rate.invert_yaxis()
    ax_rate.set_xlim(0, 115)
    ax_rate.set_xlabel("Успех, %")
    ax_rate.set_title("Доля решений с MSE < 0,1")
    ax_rate.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_rate.xaxis.grid(True, zorder=0)
    ax_rate.set_axisbelow(True)
    for position, (rate, count) in enumerate(zip(rates, counts)):
        ax_rate.text(rate + 1.2, position, f"{rate:.1f}%  ({count})", va="center", fontsize=8)

    ax_mse.barh(y, mean_mse, color=PALETTE["orange"], height=0.68, zorder=3)
    ax_mse.set_xlim(0, 0.39)
    ax_mse.set_xlabel("Средняя MSE")
    ax_mse.set_title("Ошибка выбранного решения")
    ax_mse.xaxis.grid(True, zorder=0)
    ax_mse.set_axisbelow(True)
    ax_mse.tick_params(axis="y", labelleft=False)
    for position, mse in enumerate(mean_mse):
        ax_mse.text(mse + 0.006, position, f"{mse:.3f}", va="center", fontsize=8)

    fig.suptitle("Одинаковый бюджет поиска: сравнение методов", y=0.97, fontsize=15, weight="bold")
    fig.subplots_adjust(left=0.28, right=0.98, top=0.89, bottom=0.13, wspace=0.28)
    add_source(
        fig,
        "Источник: summary.json → matched_v2. 384 поиска на метод; успех — аналитическая популяционная MSE < 0,1.",
    )
    save_figure(fig, "matched.png")


def make_scaling_allocation_figure(summary: dict[str, Any]) -> None:
    labels = method_labels()
    scaling_methods = [
        "vae",
        "product",
        "uniform_global",
        "dense_adam",
        "dense_fanin",
        "dense_momentum",
        "dense_sgd",
        "oracle",
    ]
    colors = {
        "vae": PALETTE["blue"],
        "product": PALETTE["teal"],
        "uniform_global": PALETTE["orange"],
        "dense_adam": PALETTE["red"],
        "dense_fanin": PALETTE["purple"],
        "dense_momentum": "#8C6D62",
        "dense_sgd": PALETTE["slate"],
        "oracle": PALETTE["gold"],
    }
    markers = ["o", "s", "^", "D", "P", "v", "X", "*"]
    dimensions = sorted({row["dimension"] for row in summary["scaling"]})
    rates = {
        (row["method"], row["dimension"]): row["rate"] * 100
        for row in summary["scaling"]
    }

    fig, (ax_scale, ax_budget) = plt.subplots(
        1, 2, figsize=(16, 8.2), gridspec_kw={"width_ratios": [1.55, 1]}
    )
    for method, marker in zip(scaling_methods, markers):
        values = [rates[(method, dimension)] for dimension in dimensions]
        ax_scale.plot(
            dimensions,
            values,
            marker=marker,
            linewidth=2 if method in {"vae", "product", "oracle"} else 1.5,
            markersize=6,
            color=colors[method],
            label=labels[method],
        )
    ax_scale.set_xticks(dimensions)
    ax_scale.set_ylim(-2, 105)
    ax_scale.set_xlabel("Размерность входа, d")
    ax_scale.set_ylabel("Успех, %")
    ax_scale.set_title("Добавление известных нулевых координат")
    ax_scale.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_scale.grid(True, axis="y")
    ax_scale.set_axisbelow(True)
    ax_scale.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        fontsize=8,
        columnspacing=1.2,
        handlelength=2.2,
    )

    allocation_rows = summary["allocation"]
    explorations = sorted({row["exploration"] for row in allocation_rows})
    x = np.arange(len(explorations))
    allocation_labels = [
        f"{exploration}+{64 - exploration}" for exploration in explorations
    ]
    allocation_method_labels = {"vae": "VAE", "product": "Эмпирическое произведение частот"}
    allocation_colors = {"vae": PALETTE["blue"], "product": PALETTE["teal"]}
    for method in ("vae", "product"):
        method_rows = {
            row["exploration"]: row["rate"] * 100
            for row in allocation_rows
            if row["method"] == method
        }
        values = [method_rows[exploration] for exploration in explorations]
        ax_budget.plot(
            x,
            values,
            marker="o",
            linewidth=2,
            markersize=6,
            color=allocation_colors[method],
            label=allocation_method_labels[method],
        )
        for xpos, value in zip(x, values):
            ax_budget.annotate(
                f"{value:.1f}",
                (xpos, value),
                xytext=(0, 7 if method == "vae" else -14),
                textcoords="offset points",
                ha="center",
                fontsize=7.5,
                color=allocation_colors[method],
            )
    ax_budget.set_xticks(x, allocation_labels)
    ax_budget.set_ylim(-2, 80)
    ax_budget.set_xlabel("Разведка + переобучение, из 64 обучений")
    ax_budget.set_ylabel("Успех, %")
    ax_budget.set_title("Распределение общего бюджета")
    ax_budget.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_budget.grid(True, axis="y")
    ax_budget.set_axisbelow(True)
    ax_budget.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        fontsize=8.5,
    )

    fig.suptitle("Маски: влияние размерности и распределения бюджета", y=0.96, fontsize=15, weight="bold")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.87, bottom=0.28, wspace=0.3)
    add_source(
        fig,
        "Источник: summary.json → scaling, allocation. 192 поиска на вариант; 32+32 совпадает со строкой d=8 и не является независимой репликацией.",
    )
    save_figure(fig, "scaling_allocation.png")


def make_budget_replication_figure(summary: dict[str, Any]) -> None:
    labels = method_labels()
    order = [
        "enumerate_roles",
        "uniform_roles",
        "product",
        "vae",
        "dense_adam",
        "replay",
    ]
    rows_by_method = {row["method"]: row for row in summary["replication_v2"]}
    rows = [rows_by_method[method] for method in order]
    y = np.arange(len(rows))
    bank_colors = {
        "751": PALETTE["blue"],
        "752": PALETTE["orange"],
        "753": PALETTE["teal"],
    }

    fig, ax = plt.subplots(figsize=(13.5, 6.7))
    ax.barh(
        y,
        [row["rate"] * 100 for row in rows],
        color=PALETTE["light"],
        edgecolor="#B7C4CE",
        height=0.56,
        label="Итого, 384 поиска",
        zorder=2,
    )
    offsets = {"751": -0.17, "752": 0.0, "753": 0.17}
    for seed, color in bank_colors.items():
        values = [row["seed_rates"][seed] * 100 for row in rows]
        ax.scatter(
            values,
            y + offsets[seed],
            s=43,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
            label=f"Банк {seed}, 128 поисков",
        )
    ax.set_yticks(y, [labels[row["method"]] for row in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Успех, %")
    ax.set_title("Независимые банки: итог и вариация по банкам", pad=12)
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.xaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    for position, row in enumerate(rows):
        value = row["rate"] * 100
        ax.text(
            max(value + 1.0, 1.0),
            position + 0.31,
            f"{value:.1f}%",
            va="center",
            fontsize=7.8,
        )
    ax.legend(loc="lower right", ncol=2, fontsize=8, framealpha=0.95)
    fig.subplots_adjust(left=0.29, right=0.98, top=0.88, bottom=0.16)
    add_source(
        fig,
        "Источник: summary.json → replication_v2. Отдельные маркеры показывают банки 751–753; интервалы не строились.",
    )
    save_figure(fig, "budget_replication.png")


def make_theory_controls_figure(summary: dict[str, Any]) -> None:
    population = summary["population"]
    dimensions = sorted({row["dimension"] for row in population})
    final_by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for row in population:
        key = (row["dimension"], row["mode"])
        if key not in final_by_key or row["step"] > final_by_key[key]["step"]:
            final_by_key[key] = row

    methods = [
        ("dense_fixed", "Плотная сеть: фиксированный масштаб", PALETTE["red"], "-"),
        ("dense_fanin", "Плотная сеть: масштаб по входной степени", PALETTE["blue"], "-"),
        ("oracle", "Правильная маска", PALETTE["green"], "-"),
    ]
    fig, ax = plt.subplots(figsize=(12.5, 7.2))
    for mode, label, color, linestyle in methods:
        values = [
            final_by_key[(dimension, mode)]["success"]
            / final_by_key[(dimension, mode)]["initializations"]
            * 100
            for dimension in dimensions
        ]
        ax.plot(
            dimensions,
            values,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=color,
            linestyle=linestyle,
            label=label,
        )

    trapped = [
        final_by_key[(dimension, "dense_fixed")]["certified_trapped_fraction"] * 100
        for dimension in dimensions
    ]
    ax.plot(
        dimensions,
        trapped,
        marker="s",
        linewidth=1.8,
        markersize=5,
        color=PALETTE["slate"],
        linestyle=":",
        label="Доказанное удержание плотной сети",
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks(dimensions, [str(dimension) for dimension in dimensions])
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Размерность, d")
    ax.set_ylabel("Доля, %")
    ax.set_title("Популяционный GD: успех и сертифицированное удержание", pad=12)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.grid(True, axis="y")
    ax.set_axisbelow(True)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.18)
    add_source(
        fig,
        "Источник: summary.json → population, step=4096 (8192 инициализаций). Удержание — достаточное условие радиуса 1, не отдельная оценка MSE < 0,1.",
    )
    save_figure(fig, "theory_controls.png")


def make_codebook_figure(codebook: dict[str, Any]) -> None:
    method_names = {
        "code_vae": "VAE, новые значения C",
        "code_blocks": "Эмпирические блоки, новые C",
        "code_bits": "Независимые биты, новые C",
        "code_replay": "Повторение назначений, новые C",
        "code_transfer": "Блоки, перенесённый C",
        "code_fixed": "Блоки, фиксированный исходный C",
        "code_raw_init": "Блоки, ненормированный C",
        "code_sum_gradient": "Блоки, суммирование градиента",
        "code_oracle": "Оракул I, новые значения C",
        "code_oracle_transfer": "Оракул I, перенесённый C",
        "dense_sgd": "Плотная сеть, SGD",
        "dense_adam": "Плотная сеть, Adam",
        "dense_replay": "Повторение весов плотной сети",
        "sparse_two": "Разреженная маска (2 связи)",
    }
    method_order = list(method_names)
    block_order = [2, 4, 6]
    weight_counts = [16, 32, 48]
    rows = codebook["rows"]
    row_by_key = {(row["blocks"], row["method"]): row for row in rows}
    values = np.asarray(
        [
            [
                row_by_key[(blocks, method)]["rate"] * 100
                for blocks in block_order
            ]
            for method in method_order
        ]
    )

    fig = plt.figure(figsize=(18, 9.2))
    grid = fig.add_gridspec(1, 2, width_ratios=[2.15, 1], wspace=0.42)
    ax_heat = fig.add_subplot(grid[0, 0])
    image = ax_heat.imshow(
        values,
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        aspect="auto",
        interpolation="nearest",
    )
    ax_heat.set_xticks(
        np.arange(len(block_order)),
        [
            f"{blocks} блока\n{weights} весов"
            for blocks, weights in zip(block_order, weight_counts)
        ],
    )
    ax_heat.set_yticks(np.arange(len(method_order)), [method_names[name] for name in method_order])
    ax_heat.tick_params(axis="y", labelsize=8.2)
    ax_heat.tick_params(axis="x", labelsize=8.5)
    ax_heat.set_title("Доля успешных поисков", pad=12)
    ax_heat.set_xlabel("Число блоков и весов")
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            text_color = "white" if value >= 58 else PALETTE["dark"]
            ax_heat.text(
                column_index,
                row_index,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=8,
                color=text_color,
            )
    colorbar = fig.colorbar(image, ax=ax_heat, fraction=0.036, pad=0.02)
    colorbar.set_label("Успех, %")
    colorbar.set_ticks([0, 25, 50, 75, 100])
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))

    coverage_rows = {
        (row["blocks"], row["method"]): row
        for row in rows
    }
    ax_coverage = fig.add_subplot(grid[0, 1])
    coverage_specs = [
        ("code_vae", "correct_assignment_seen", "VAE: встретили I", PALETTE["blue"], "-"),
        ("code_vae", "correct_assignment_chosen", "VAE: выбрали I", PALETTE["blue"], "--"),
        ("code_blocks", "correct_assignment_seen", "Эмпирические блоки: встретили I", PALETTE["teal"], "-"),
        ("code_blocks", "correct_assignment_chosen", "Эмпирические блоки: выбрали I", PALETTE["teal"], "--"),
    ]
    for method, field, label, color, linestyle in coverage_specs:
        y_values = [
            coverage_rows[(blocks, method)][field] * 100
            for blocks in block_order
        ]
        ax_coverage.plot(
            block_order,
            y_values,
            marker="o",
            linewidth=2,
            markersize=5.5,
            color=color,
            linestyle=linestyle,
            label=label,
        )
    ax_coverage.set_xticks(block_order)
    ax_coverage.set_ylim(-2, 105)
    ax_coverage.set_xlabel("Число блоков")
    ax_coverage.set_ylabel("Доля предложений, %")
    ax_coverage.set_title("Встреча и выбор правильного I", pad=12)
    ax_coverage.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax_coverage.grid(True, axis="y")
    ax_coverage.set_axisbelow(True)
    ax_coverage.legend(loc="upper right", fontsize=7.6, ncol=1)

    fig.suptitle("Кодовая книга: качество поиска и покрытие назначений", y=0.97, fontsize=15, weight="bold")
    fig.subplots_adjust(left=0.31, right=0.98, top=0.89, bottom=0.13)
    add_source(
        fig,
        "Источник: codebook_summary.json → rows. Для каждого размера: 192 поиска при 2 блоках, 768 — при 4 и 6.",
    )
    save_figure(fig, "codebook.png")


def main() -> None:
    set_plot_style()
    summary = load_json(SUMMARY_PATH)
    codebook = load_json(CODEBOOK_SUMMARY_PATH)
    make_matched_figure(summary)
    make_scaling_allocation_figure(summary)
    make_budget_replication_figure(summary)
    make_theory_controls_figure(summary)
    make_codebook_figure(codebook)


if __name__ == "__main__":
    main()

