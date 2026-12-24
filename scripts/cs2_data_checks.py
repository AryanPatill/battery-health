"""CALCE CS2: ingest, data checks and the two data figures. No model is fitted here.

The CS2 files are untrusted downloads, so run as a standalone script in isolated mode from the project root:
    .venv/Scripts/python.exe -I scripts/cs2_data_checks.py
Writes data/processed/calce_cs2/{cycles,charge_curves}.parquet, files.csv, cs2_data_summary.json,
docs/cs2_data_tables.md and figures/cs2_capacity_fade.png, figures/cs2_cc_charge_dqdv.png.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from src.battery import config
from src.battery.features import monotonic_charge_curve
from src.battery.ingest_calce import CS2_CELLS, DROP_RULES, run_ingest_cs2
from src.battery.rul import eol_crossing_cycle

# Okabe-Ito, all eight colours, one per cell.
OKABE_ITO = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
GREY = "#999999"
EOL_PERCENT = 80.0
REFERENCE_CYCLES = 5  # initial capacity = median of the first 5 kept cycles (design doc, section a)
BLOCK_CYCLES = 10  # EOL from 10-cycle block medians, as in the RUL design (section e)
WINDOW_RANGE_V = (3.80, 4.15)  # span of the CS2 candidate windows, Arbin cells (design doc, section b)
TXT_SPAN_V = (3.80, 4.10)  # the txt CC charge tapers from about 4.12 V, so its span is checked to 4.10 V
SOH_RANGE_FLOOR_PERCENT = 60.0  # evaluation range ends at the first 10-cycle block below 60 % (design doc, a)


def soh_columns(cycles: pd.DataFrame) -> pd.DataFrame:
    kept = cycles[cycles["keep"]].sort_values(["cell", "cycle_number"]).copy()
    reference_Ah = kept.groupby("cell")["discharge_capacity_Ah"].transform(lambda q: q.iloc[:REFERENCE_CYCLES].median())
    kept["reference_capacity_Ah"] = reference_Ah
    kept["soh_initial_percent"] = 100 * kept["discharge_capacity_Ah"] / reference_Ah
    kept["soh_nominal_percent"] = 100 * kept["discharge_capacity_Ah"] * 1000 / config.CS2_NOMINAL_CAPACITY_mAh
    return kept


def block_medians(kept_cell: pd.DataFrame, column: str) -> pd.DataFrame:
    block = (kept_cell["cycle_number"] - 1) // BLOCK_CYCLES
    medians = kept_cell.groupby(block)[column].agg(["median", "size"])
    medians = medians[medians["size"] >= 3]
    # Block b holds global cycles 10b+1 .. 10b+10 and is placed at their midpoint.
    return pd.DataFrame(
        {
            "cycle_number": medians.index * BLOCK_CYCLES + (BLOCK_CYCLES + 1) / 2,
            "soh_percent": medians["median"].to_numpy(),
        }
    )


def in_soh_range(kept: pd.DataFrame) -> pd.DataFrame:
    """Kept cycles before each cell's first 10-cycle block whose median SOH (initial) is below the floor."""
    parts = []
    for _, g in kept.groupby("cell"):
        blocks = block_medians(g, "soh_initial_percent")
        below = blocks.loc[blocks["soh_percent"] < SOH_RANGE_FLOOR_PERCENT, "cycle_number"]
        parts.append(g[g["cycle_number"] < below.iloc[0] - (BLOCK_CYCLES - 1) / 2] if len(below) else g)
    return pd.concat(parts)


def eol_summary(kept: pd.DataFrame) -> list[dict]:
    rows = []
    for cell, g in kept.groupby("cell"):
        row = {"cell": cell, "last_cycle": int(g["cycle_number"].max())}
        for basis in ("initial", "nominal"):
            column = f"soh_{basis}_percent"
            below = g[g[column] < EOL_PERCENT]
            blocks = block_medians(g, column)
            crossing = eol_crossing_cycle(
                blocks["cycle_number"].to_numpy(), blocks["soh_percent"].to_numpy(), EOL_PERCENT
            )
            row[f"eol_{basis}_first_kept_cycle"] = int(below["cycle_number"].iloc[0]) if len(below) else None
            row[f"eol_{basis}_block_crossing_cycle"] = crossing
            row[f"soh_{basis}_last_percent"] = float(g[column].iloc[-REFERENCE_CYCLES:].median())
        rows.append(row)
    return rows


def cell_table(cycles: pd.DataFrame, kept: pd.DataFrame, files: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cell in CS2_CELLS:
        c, k, f = cycles[cycles["cell"] == cell], kept[kept["cell"] == cell], files[files["cell"] == cell]
        rows.append(
            {
                "cell": cell,
                "format": f["format"].dropna().iloc[0],
                "discharge_A": config.CS2_DISCHARGE_CURRENT_A[cell],
                "files": int(len(f)),
                "redundant_files": int((f["duplicate_of"].fillna("") != "").sum()),
                "cycle_numbers": int(c["cycle_number"].max()),
                "cycles_logged": int(len(c)),
                "cycles_not_logged": int(c["cycle_number"].max() - len(c)),
                "cycles_kept": int(len(k)),
                "initial_capacity_mAh": 1000 * float(k["reference_capacity_Ah"].iloc[0]),
                "initial_vs_rating_percent": 100
                * 1000
                * float(k["reference_capacity_Ah"].iloc[0])
                / config.CS2_NOMINAL_CAPACITY_mAh,
                "min_kept_capacity_mAh": 1000 * float(k["discharge_capacity_Ah"].min()),
                "max_kept_capacity_mAh": 1000 * float(k["discharge_capacity_Ah"].max()),
                "cc_interval_s_median": float(c["cc_sample_interval_s"].median()),
                "cc_interval_s_min": float(c["cc_sample_interval_s"].min()),
                "temperature_min_degC": float(c["temperature_mean_degC"].min()),
                "temperature_max_degC": float(c["temperature_mean_degC"].max()),
                "max_rest_between_files_h": float(f["rest_before_file_h"].max())
                if "rest_before_file_h" in f
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def protocol_table(cycles: pd.DataFrame, curves: pd.DataFrame) -> pd.DataFrame:
    """What the charge and discharge actually did, per cell, over kept cycles."""
    kept_keys = cycles.loc[cycles["keep"], ["cell", "cycle_number"]]
    charge = curves.merge(kept_keys, on=["cell", "cycle_number"])
    rows = []
    for cell in CS2_CELLS:
        ch, c = charge[charge["cell"] == cell], cycles[(cycles["cell"] == cell) & cycles["keep"]]
        cc, cv = ch[ch["phase"] == "CC"], ch[ch["phase"] == "CV"]
        rows.append(
            {
                "cell": cell,
                "cc_current_A_median": float(cc["current_A"].median()),
                "cc_end_V_median": float(c["cc_end_V"].median()),
                "cv_voltage_V_median": float(cv["voltage_V"].median()),
                "cv_max_current_A": float(cv["current_A"].max()),
                "cv_end_current_A_median": float(c["cv_end_current_A"].median()),
                "discharge_current_A_median": float(c["discharge_current_A"].median()),
                "discharge_end_V_median": float(c["discharge_end_V"].median()),
                "cc_start_V_p5": float(c["cc_start_V"].quantile(0.05)),
                "cc_start_V_p95": float(c["cc_start_V"].quantile(0.95)),
            }
        )
    return pd.DataFrame(rows)


def window_coverage(in_range: pd.DataFrame) -> pd.DataFrame:
    """Share of in-range kept cycles whose CC charge spans 3.80-4.15 V and 3.80-4.10 V."""
    rows = []
    for cell, g in in_range.groupby("cell"):
        row = {"cell": cell, "cycles_in_range": len(g), "last_cycle_in_range": int(g["cycle_number"].max())}
        for low, high in (WINDOW_RANGE_V, TXT_SPAN_V):
            row[f"covered_{low:.2f}_{high:.2f}_V_percent"] = 100 * float(
                ((g["cc_start_V"] <= low) & (g["cc_end_V"] >= high)).mean()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def peak_by_file(in_range: pd.DataFrame, curves: pd.DataFrame, cells: tuple[str, ...]) -> pd.DataFrame:
    """Median CC-charge dQ/dV peak (searched in 3.80-4.10 V) and window charge per file, in-range kept cycles."""
    low, high = TXT_SPAN_V
    covered = in_range[in_range["cell"].isin(cells) & (in_range["cc_start_V"] <= low) & (in_range["cc_end_V"] >= high)]
    cc = curves[curves["phase"] == "CC"].merge(
        covered[["cell", "cycle_number", "file", "discharge_capacity_Ah"]], on=["cell", "cycle_number"]
    )
    rows = []
    for (cell, number, file), curve in cc.groupby(["cell", "cycle_number", "file"], sort=False):
        grid_V, ic = dqdv(curve)
        unique_V, charge_mAh = monotonic_charge_curve(
            curve["voltage_V"].to_numpy(), 1000 * curve["charge_Ah"].to_numpy()
        )
        search = (grid_V >= low) & (grid_V <= high)
        rows.append(
            {
                "cell": cell,
                "file": file,
                "cycle_number": number,
                "peak_V": grid_V[search][np.argmax(ic[search])],
                "window_charge_per_nominal": float(np.diff(np.interp([low, high], unique_V, charge_mAh))[0])
                / config.CS2_NOMINAL_CAPACITY_mAh,
                "discharge_mAh": 1000 * curve["discharge_capacity_Ah"].iloc[0],
            }
        )
    per_cycle = pd.DataFrame(rows)
    return (
        per_cycle.groupby(["cell", "file"], sort=False)
        .agg(
            first_cycle=("cycle_number", "min"),
            last_cycle=("cycle_number", "max"),
            cycles=("cycle_number", "size"),
            peak_V_median=("peak_V", "median"),
            window_charge_per_nominal_median=("window_charge_per_nominal", "median"),
            discharge_mAh_median=("discharge_mAh", "median"),
        )
        .reset_index()
    )


def dqdv(curve: pd.DataFrame, points: int = 21) -> tuple[np.ndarray, np.ndarray]:
    unique_V, charge_mAh = monotonic_charge_curve(curve["voltage_V"].to_numpy(), 1000 * curve["charge_Ah"].to_numpy())
    grid_V = np.arange(np.ceil(unique_V[0] / config.GRID_STEP_V) * config.GRID_STEP_V, unique_V[-1], config.GRID_STEP_V)
    return grid_V, savgol_filter(
        np.interp(grid_V, unique_V, charge_mAh), points, config.SAVGOL_POLYORDER, deriv=1, delta=config.GRID_STEP_V
    )


def plot_fade(cycles: pd.DataFrame, kept: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for colour, cell in zip(OKABE_ITO, CS2_CELLS):
        k = kept[kept["cell"] == cell]
        style = "-" if config.CS2_DISCHARGE_CURRENT_A[cell] < 1 else "--"
        label = f"{cell} ({config.CS2_DISCHARGE_CURRENT_A[cell]:g} A discharge)"
        axes[0].plot(
            k["cycle_number"], 1000 * k["discharge_capacity_Ah"], style, color=colour, linewidth=1.2, label=label
        )
        axes[1].plot(k["cycle_number"], k["soh_initial_percent"], style, color=colour, linewidth=1.2, label=label)
    dropped = cycles[~cycles["keep"] & cycles["has_discharge"]]
    axes[0].plot(
        dropped["cycle_number"],
        1000 * dropped["discharge_capacity_Ah"],
        "x",
        color=GREY,
        markersize=4,
        label="Dropped cycle (any rule)",
    )
    axes[0].axhline(config.CS2_NOMINAL_CAPACITY_mAh, color=GREY, linestyle=":", linewidth=1.5)
    axes[0].text(5, config.CS2_NOMINAL_CAPACITY_mAh + 15, "Rating 1100 mAh", fontsize=10)
    axes[0].axhline(0.8 * config.CS2_NOMINAL_CAPACITY_mAh, color=GREY, linestyle=":", linewidth=1.5)
    axes[0].text(5, 0.8 * config.CS2_NOMINAL_CAPACITY_mAh + 15, "80 % of rating", fontsize=10)
    axes[1].axhline(EOL_PERCENT, color=GREY, linestyle=":", linewidth=1.5)
    axes[1].text(5, EOL_PERCENT + 1.5, "EOL 80 % of initial", fontsize=10)
    axes[0].set_ylabel("Discharge capacity (mAh)")
    axes[1].set_ylabel("SOH (% of initial capacity, median of first 5 kept cycles)")
    axes[0].set_title("Discharge capacity per cycle (dropped cycles: grey x)")
    axes[1].set_title("Kept cycles relative to each cell's initial capacity")
    for ax in axes:
        ax.set_xlabel("Global cycle number")
        ax.grid(alpha=0.3)
        ax.set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("CALCE CS2, 8 cells: capacity fade (solid 0.5C discharge, dashed 1C discharge)", fontsize=13)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dqdv(kept: pd.DataFrame, curves: pd.DataFrame, path: Path) -> list[dict]:
    """CC-charge dQ/dV at the first kept cycle reaching 100/90/80/70 % SOH, four cells; returns the peaks drawn."""
    cells = ["CS2_8", "CS2_21", "CS2_33", "CS2_35"]
    levels = [100.0, 90.0, 80.0, 70.0]
    colours = [OKABE_ITO[0], OKABE_ITO[1], OKABE_ITO[5], OKABE_ITO[6]]
    cc = curves[curves["phase"] == "CC"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    peaks = []
    for ax, cell in zip(axes.flat, cells):
        k = kept[(kept["cell"] == cell) & (kept["cc_start_V"] <= TXT_SPAN_V[0]) & (kept["cc_end_V"] >= TXT_SPAN_V[1])]
        for level, colour in zip(levels, colours):
            at = k[k["soh_initial_percent"] <= level] if level < 100 else k
            if not len(at):
                continue
            row = at.iloc[0]
            grid_V, ic = dqdv(cc[(cc["cell"] == cell) & (cc["cycle_number"] == row["cycle_number"])])
            ic_per_nominal = ic / config.CS2_NOMINAL_CAPACITY_mAh
            ax.plot(
                grid_V,
                ic_per_nominal,
                color=colour,
                linewidth=1.5,
                label=f"cycle {int(row['cycle_number'])}, SOH {row['soh_initial_percent']:.1f} %",
            )
            search = (grid_V >= 3.85) & (grid_V <= 4.10)
            peaks.append(
                {
                    "cell": cell,
                    "cycle_number": int(row["cycle_number"]),
                    "soh_initial_percent": float(row["soh_initial_percent"]),
                    "peak_V": float(grid_V[search][np.argmax(ic[search])]),
                    "peak_height_per_nominal_per_V": float(ic_per_nominal[search].max()),
                }
            )
        ax.axvspan(*WINDOW_RANGE_V, color=GREY, alpha=0.15, label="CS2 candidate-window span 3.80-4.15 V")
        ax.set_title(f"{cell} ({config.CS2_DISCHARGE_CURRENT_A[cell]:g} A discharge)")
        ax.set_ylabel("dQ/dV per rated capacity (1/V)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("Voltage (V), 0.55 A CC charge")
    fig.suptitle(
        "CC-charge incremental capacity, 21-point (40 mV) Savitzky-Golay on a 2 mV grid\n"
        "first kept cycle at or below each SOH level (% of initial) whose CC spans 3.80-4.10 V",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return peaks


def markdown(frame: pd.DataFrame, digits: int = 3) -> str:
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.{digits}f}".rstrip("0").rstrip(".") if digits else f"{v:.0f}"
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "---|" * len(frame.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    cycles, curves, files = run_ingest_cs2()
    kept = soh_columns(cycles)
    cells = cell_table(cycles, kept, files)
    drops = (
        pd.crosstab(cycles["cell"], cycles["drop_reason"])
        .reindex(index=list(CS2_CELLS), columns=["", *DROP_RULES], fill_value=0)
        .rename(columns={"": "kept"})
        .reset_index()
    )
    protocol = protocol_table(cycles, curves)
    eol = pd.DataFrame(eol_summary(kept))
    in_range = in_soh_range(kept)
    coverage = window_coverage(in_range)
    peaks_by_file = peak_by_file(in_range, curves, ("CS2_8", "CS2_21", "CS2_33"))
    redundant = files[files["duplicate_of"].fillna("") != ""][["cell", "file", "duplicate_of"]]
    outliers = cycles[cycles["drop_reason"] == "capacity_outlier"][
        ["cell", "cycle_number", "file", "discharge_capacity_Ah", "capacity_rolling_median_Ah", "charge_capacity_Ah"]
    ]

    config.FIGURES_DIR.mkdir(exist_ok=True)
    plot_fade(cycles, kept, config.FIGURES_DIR / "cs2_capacity_fade.png")
    peaks = pd.DataFrame(plot_dqdv(kept, curves, config.FIGURES_DIR / "cs2_cc_charge_dqdv.png"))

    summary = {
        "cells": cells.to_dict("records"),
        "drop_counts": drops.to_dict("records"),
        "protocol": protocol.to_dict("records"),
        "eol": eol.to_dict("records"),
        "window_coverage": coverage.to_dict("records"),
        "dqdv_peaks": peaks.to_dict("records"),
        "dqdv_peak_by_file": peaks_by_file.to_dict("records"),
        "redundant_files": redundant.to_dict("records"),
        "capacity_outliers": outliers.to_dict("records"),
    }
    (config.CS2_PROCESSED_DIR / "cs2_data_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    sections = [
        ("Cells", cells),
        ("Cycles kept and dropped, by first rule that applies", drops),
        ("Protocol seen in kept cycles", protocol),
        ("End of life at 80 % (initial = median of first 5 kept cycles; nominal = 1100 mAh)", eol),
        (
            "CC coverage of the candidate-window spans; in range = kept cycles before the first 10-cycle block below 60 % of initial",
            coverage,
        ),
        ("CC-charge dQ/dV main peak in 3.85-4.10 V (cycles drawn in figures/cs2_cc_charge_dqdv.png)", peaks),
        (
            "CC-charge dQ/dV peak (3.80-4.10 V search, 21 points) and 3.80-4.10 V window charge by file, in-range kept cycles",
            peaks_by_file,
        ),
        ("Files dropped as exact copies or prefixes of another file", redundant),
        ("Capacity outliers dropped", outliers),
    ]
    text = [
        "# CALCE CS2 data tables",
        "",
        "Generated by scripts/cs2_data_checks.py from the raw files; do not edit by hand.",
        "",
    ]
    for title, frame in sections:
        text += [f"## {title}", "", markdown(frame), ""]
    (config.PROJECT_ROOT / "docs" / "cs2_data_tables.md").write_text("\n".join(text))
    print(cells.to_string(index=False))
    print(drops.to_string(index=False))
    print(eol.to_string(index=False))


if __name__ == "__main__":
    main()
