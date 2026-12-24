"""Figures. Okabe-Ito colours (colour-blind safe); series also differ by line style or marker."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.battery import config

BLACK, ORANGE, BLUE, GREY = "#000000", "#E69F00", "#0072B2", "#999999"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 11})


def plot_soh_loco(predictions: pd.DataFrame, series: dict[str, dict], path: Path) -> None:
    """Measured vs held-out SOH estimates vs cycle number, one panel per held-out cell."""
    cells = sorted(predictions["cell"].unique(), key=str)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), sharex=True, sharey=True)
    for ax, cell in zip(axes.flat, cells):
        group = predictions[predictions["cell"] == cell]
        for column, style in series.items():
            ax.plot(group["cycle_number"], group[column], **style)
        ax.set_title(f"{cell} (held out)")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Cycle number")
    for ax in axes[:, 0]:
        ax.set_ylabel("SOH (% of 740 mAh)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(series), frameon=False)
    fig.suptitle("Leave-one-cell-out SOH estimates, Oxford Battery Degradation Dataset 1", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_window_robustness(robustness: pd.DataFrame, path: Path) -> None:
    """Heatmap of pooled leave-one-cell-out RMSE by window start and width."""
    table = robustness.pivot(index="width_V", columns="start_V", values="rmse_pp")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    # Single-hue sequential map: darker means larger error.
    image = ax.imshow(table.to_numpy(), cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(table.shape[1]), [f"{v:.2f}" for v in table.columns])
    ax.set_yticks(range(table.shape[0]), [f"{v:.2f}" for v in table.index])
    threshold = np.nanmean(table.to_numpy())
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iloc[i, j]
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=10,
                color="white" if value > threshold else BLACK,
            )
    ax.set_xlabel("Window start voltage (V)")
    ax.set_ylabel("Window width (V)")
    fig.colorbar(image, ax=ax, label="Pooled RMSE (SOH pp)")
    # The M3 nested choices use other smoothing widths and the temperature feature, so they are not marked here.
    ax.set_title(
        "Leave-one-cell-out RMSE by window, all 8 cells (exploratory): ridge alpha = 1,\n"
        "11-point (20 mV) smoothing, window features only (no temperature); not the M3 nested configuration"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rul_fan(
    checkpoints: pd.DataFrame, curves: dict, grid: np.ndarray, cells: list[str], model: str, path: Path
) -> None:
    """SOH forecast bands from one model's Monte Carlo curves, one row per cell, one column per forecast origin."""
    horizons = config.FORECAST_HORIZONS_CYCLES
    fig, axes = plt.subplots(len(cells), len(horizons), figsize=(14, 4 * len(cells)), sharex=True, sharey=True)
    shown = grid <= 10000
    for row, cell in enumerate(cells):
        history = checkpoints[checkpoints["cell"] == cell].sort_values("cycle_number")
        for col, horizon in enumerate(horizons):
            ax = axes[row, col]
            p5, p25, p50, p75, p95 = np.percentile(
                curves[(cell, horizon, model)][:, shown], [5, 25, 50, 75, 95], axis=0
            )
            x = grid[shown]
            ax.fill_between(x, p5, p95, color=BLUE, alpha=0.15, linewidth=0, label="90 % interval")
            ax.fill_between(x, p25, p75, color=BLUE, alpha=0.30, linewidth=0, label="50 % interval")
            ax.plot(x, p50, color=BLUE, linewidth=2, label="Power law with prior, median")
            early = history["cycle_number"] <= horizon
            slope, intercept = np.polyfit(history.loc[early, "cycle_number"], history.loc[early, "soh_percent"], 1)
            ax.plot(x, intercept + slope * x, color=ORANGE, linestyle="--", linewidth=2, label="Linear extrapolation")
            ax.plot(
                history.loc[early, "cycle_number"],
                history.loc[early, "soh_percent"],
                "o",
                color=BLACK,
                markersize=4,
                label="Measured, used for fit",
            )
            ax.plot(
                history.loc[~early, "cycle_number"],
                history.loc[~early, "soh_percent"],
                "o",
                markerfacecolor="none",
                color=GREY,
                markersize=4,
                label="Measured, held back",
            )
            for threshold in config.EOL_THRESHOLDS_PERCENT:
                ax.axhline(threshold, color=GREY, linestyle=":", linewidth=1.5)
                ax.text(9900, threshold + 0.4, f"EOL {threshold:g} %", ha="right", fontsize=10, color=BLACK)
            ax.axvline(horizon, color=GREY, linewidth=1)
            ax.set_title(f"{cell}, forecast from cycle {horizon}")
            ax.set_ylim(60, 101)
            ax.grid(alpha=0.3)
            if row == len(cells) - 1:
                ax.set_xlabel("Cycle number")
            if col == 0:
                ax.set_ylabel("SOH (% of 740 mAh)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("RUL forecasts for held-out cells (prior from the other 7 cells)", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
