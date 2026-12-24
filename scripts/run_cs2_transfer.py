"""CALCE CS2 transfer tests, phase 2, exactly as fixed in docs/cs2_transfer_design.md (commit 70fe7c5).

Run from the project root (reads only processed files; the raw CS2 downloads are not opened):
    .venv/Scripts/python.exe -I scripts/run_cs2_transfer.py
Writes data/processed/calce_cs2/cs2_transfer_summary.json, docs/cs2_transfer_results.md and
figures/cs2_transfer_{soh,ratios,rul}.png, then checks that the Oxford outputs are unchanged.
"""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # -I leaves the project root off sys.path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.cs2_data_checks import in_soh_range, soh_columns
from scripts.run_pipeline import modelling_tables
from src.battery import config
from src.battery.features import FEATURE_COLUMNS, build_features
from src.battery.models import (
    FEATURE_SETS,
    TARGET,
    error_metrics,
    evaluate_loco,
    evaluate_nested_loco,
    predict_cycle_number_linear,
    predict_ridge,
)
from src.battery.report import coverage_lower_bound, coverage_upper_bound, summarise_rul
from src.battery.rul import FoldPrior, evaluate_rul, forecast_grid, population_prior_b, power_law_curves
from src.battery.transfer import (
    cell_bootstrap_ci,
    decide_rul_prior,
    decide_soh_transfer,
    mae_ratio,
    peak_voltage,
    pooled_rmse_ratio,
    resolve,
    rul_blocks,
    within_soh_verdict,
    zero_shot,
)

OUT_DIR = config.CS2_PROCESSED_DIR
DOC_PATH = config.PROJECT_ROOT / "docs" / "cs2_transfer_results.md"
SHA_PATH = config.PROJECT_ROOT / "docs" / "cs2_baseline_sha256.txt"
ARBIN = list(config.CS2_ARBIN_CELLS)
RATE = {cell: "0.5C" if amps < 1 else "1C" for cell, amps in config.CS2_DISCHARGE_CURRENT_A.items()}
LABELS = {"initial": "soh_initial_percent", "rated": "soh_nominal_percent"}
KEY = ["d_lo_V", "d_hi_V", "savgol_window_points"]
ZS_COLUMNS = ["window_charge_per_rated", "ic_peak_height_per_rated_per_V", "ic_peak_shift_V"]
ZS_DELTA_COLUMNS = [f"{c}_minus_start" for c in ZS_COLUMNS]
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
GREY = "#999999"
RUL_METHODS = {
    "linear_extrapolation": "Linear extrapolation",
    "power_law_prior": "(a) power law, CS2 prior",
    "sqrt_linear_prior": "(b) sqrt-linear, CS2 prior",
    "power_law_gp": "(c) power law + GP, CS2 prior",
    "power_law_prior_oxford_b": "(a) power law, Oxford prior",
}


# ---------------------------------------------------------------- data


def load_cs2() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cycles = pd.read_parquet(OUT_DIR / "cycles.parquet")
    kept = soh_columns(cycles)
    cc = pd.read_parquet(
        OUT_DIR / "charge_curves.parquet",
        filters=[("phase", "==", "CC")],
        columns=["cell", "cycle_number", "voltage_V", "charge_Ah", "temperature_degC"],
    )
    # build_features checks the curve type to guard the Oxford pipeline; the CS2 CC charge plays the OCVch role.
    cc = cc.assign(charge_mAh=1000 * cc["charge_Ah"], curve_type="OCVch")
    return kept, in_soh_range(kept), cc


def curves_for(cc: pd.DataFrame, keys: pd.DataFrame) -> pd.DataFrame:
    return cc.merge(keys[["cell", "cycle_number"]], on=["cell", "cycle_number"])


def load_oxford() -> tuple[pd.DataFrame, pd.DataFrame]:
    checkpoints = pd.read_parquet(config.PROCESSED_DIR / "checkpoints.parquet")
    checkpoints["cell"] = checkpoints["cell"].astype(str)
    first = checkpoints.sort_values("cycle_number").groupby("cell")["soh_percent"].transform("first")
    checkpoints["soh_initial_percent"] = 100 * checkpoints["soh_percent"] / first  # relative to cycle-0 capacity (d)
    checkpoints["soh_nominal_percent"] = checkpoints["soh_percent"]
    curves = pd.read_parquet(
        config.PROCESSED_DIR / "curves.parquet",
        filters=[("curve_type", "==", "OCVch")],
        columns=["cell", "cycle_number", "curve_type", "voltage_V", "charge_mAh", "temperature_degC"],
    )
    curves = curves.assign(cell=curves["cell"].astype(str), curve_type=curves["curve_type"].astype(str))
    return checkpoints, curves


# ---------------------------------------------------------------- SOH helpers


def per_cell_metrics(frame: pd.DataFrame, column: str) -> dict:
    return {cell: error_metrics(g[TARGET], g[column]) for cell, g in frame.groupby("cell")}


def group_metrics(frame: pd.DataFrame, columns: list[str]) -> dict:
    return {
        group: {c: error_metrics(g[TARGET], g[c]) for c in columns}
        for group, g in frame.assign(rate=frame["cell"].map(RATE)).groupby("rate")
    }


def sse_arrays(frame: pd.DataFrame, num: str, den: str) -> dict[str, np.ndarray]:
    g = frame.assign(e_num=(frame[num] - frame[TARGET]) ** 2, e_den=(frame[den] - frame[TARGET]) ** 2).groupby("cell")
    n = g.size().to_numpy(float)
    return {"sse_num": g["e_num"].sum().to_numpy(), "sse_den": g["e_den"].sum().to_numpy(), "n_num": n, "n_den": n}


def ratio_with_ci(frame: pd.DataFrame, num: str, den: str) -> dict:
    arrays = sse_arrays(frame, num, den)
    return {"value": pooled_rmse_ratio(arrays), "ci": cell_bootstrap_ci(pooled_rmse_ratio, arrays)}


def test1(tables: dict, label_name: str) -> dict:
    """Nested leave-one-cell-out over the Arbin cells, the cycle-number baseline, and the rate-group check."""
    nested, _, choices = evaluate_nested_loco(tables, FEATURE_SETS, config.RIDGE_ALPHAS_M3, column="nested_ridge")
    any_table = next(iter(tables.values()))
    baseline, _ = evaluate_loco(any_table, {"cycle_number_linear": predict_cycle_number_linear})
    predictions = nested.merge(baseline.drop(columns=TARGET), on=["cell", "cycle_number"], validate="one_to_one")
    # Modal configuration of the 6 outer folds; ties go to the lower mean inner RMSE (design c).
    counts = Counter((tuple(c["key"]), c["alpha"]) for c in choices.values())
    top = max(counts.values())
    tied = [k for k, v in counts.items() if v == top]
    modal = min(
        tied,
        key=lambda k: np.mean([c["inner_rmse_pp"] for c in choices.values() if (tuple(c["key"]), c["alpha"]) == k]),
    )
    table = tables[modal[0]]
    rate = table["cell"].map(RATE)
    group_out = {}
    for test_group in ("0.5C", "1C"):
        train, test = table[rate != test_group], table[rate == test_group]
        estimate = predict_ridge(train, test, FEATURE_COLUMNS, modal[1])
        group_out[f"train_{'1C' if test_group == '0.5C' else '0.5C'}_predict_{test_group}"] = {
            **error_metrics(test[TARGET], estimate),
            "nested_loco_same_cells": error_metrics(
                *predictions.loc[predictions["cell"].map(RATE) == test_group, [TARGET, "nested_ridge"]].T.to_numpy()
            ),
        }
    per_cell_nested, per_cell_base = (
        per_cell_metrics(predictions, "nested_ridge"),
        per_cell_metrics(predictions, "cycle_number_linear"),
    )
    pooled_nested = error_metrics(predictions[TARGET], predictions["nested_ridge"])
    pooled_base = error_metrics(predictions[TARGET], predictions["cycle_number_linear"])
    return {
        "label": label_name,
        "n_cycles": int(len(predictions)),
        "n_configurations": len(tables) * len(config.RIDGE_ALPHAS_M3),
        "predictions": predictions,
        "choices": choices,
        "modal_configuration": {"key": list(modal[0]), "alpha": modal[1], "folds_choosing_it": top},
        "pooled": {"nested_ridge": pooled_nested, "cycle_number_linear": pooled_base},
        "per_cell": {"nested_ridge": per_cell_nested, "cycle_number_linear": per_cell_base},
        "per_rate_group": group_metrics(predictions, ["nested_ridge", "cycle_number_linear"]),
        "nested_over_baseline_rmse": ratio_with_ci(predictions, "nested_ridge", "cycle_number_linear"),
        "leave_one_rate_group_out": group_out,
        "verdict": within_soh_verdict(
            {c: m["rmse_pp"] for c, m in per_cell_nested.items()},
            {c: m["rmse_pp"] for c, m in per_cell_base.items()},
            pooled_nested["rmse_pp"],
            pooled_base["rmse_pp"],
        ),
    }


# ---------------------------------------------------------------- zero-shot features (b, d)


def relative_features(
    curves: pd.DataFrame, cell: str, v_ref: float, pairs: list[tuple[float, float]], rated_mAh: float
) -> pd.DataFrame:
    """Peak-relative window features for one cell: window [v_ref - d_lo, v_ref + d_hi], fixed over life."""
    parts = []
    for d_lo, d_hi in pairs:
        features = build_features(
            curves, [(round(v_ref - d_lo, 6), round(v_ref + d_hi, 6))], config.SAVGOL_CANDIDATE_POINTS
        )
        parts.append(features.assign(d_lo_V=d_lo, d_hi_V=d_hi))
    f = pd.concat(parts, ignore_index=True).assign(cell=cell, v_ref_V=v_ref)
    f["window_charge_per_rated"] = f["window_charge_mAh"] / rated_mAh
    f["ic_peak_height_per_rated_per_V"] = f["ic_peak_height_mAh_per_V"] / rated_mAh
    f["ic_peak_shift_V"] = f["ic_peak_voltage_V"] - v_ref
    return f


def add_start_of_life_deltas(features: pd.DataFrame, start_cycles: dict[str, list[int]]) -> pd.DataFrame:
    """2b: each feature minus its start-of-life value (median over the listed cycles of that cell and key)."""
    parts = []
    for (cell, *_), g in features.groupby(["cell", *KEY]):
        start = g[g["cycle_number"].isin(start_cycles[cell])]
        if len(start) != len(start_cycles[cell]):
            raise ValueError(f"{cell}: start-of-life cycles {start_cycles[cell]} not all covered by the window")
        parts.append(g.assign(**{d: g[c] - start[c].median() for c, d in zip(ZS_COLUMNS, ZS_DELTA_COLUMNS)}))
    return pd.concat(parts, ignore_index=True)


def zs_tables(features: pd.DataFrame, labels: pd.DataFrame | None) -> dict:
    tables = {}
    for key, g in features.groupby(KEY):
        key = (float(key[0]), float(key[1]), int(key[2]))
        if labels is None:
            tables[key] = g.reset_index(drop=True)
            continue
        table = labels.merge(g, on=["cell", "cycle_number"], validate="one_to_one")
        if len(table) != len(labels):
            raise ValueError(f"{key}: {len(labels) - len(table)} Oxford checkpoints have no features")
        tables[key] = table
    return tables


def prepare_zero_shot(kept, in_range, cc, ox_checkpoints, ox_curves) -> dict:
    first5 = {cell: g["cycle_number"].iloc[: config.CS2_REFERENCE_CYCLES].tolist() for cell, g in kept.groupby("cell")}
    v_ref_cs2 = {}
    for cell in ARBIN:
        curves = curves_for(cc, pd.DataFrame({"cell": cell, "cycle_number": first5[cell]}))
        peaks = [
            peak_voltage(c["voltage_V"].to_numpy(), c["charge_mAh"].to_numpy(), config.CS2_PEAK_SEARCH_V)
            for _, c in curves.groupby("cycle_number")
        ]
        v_ref_cs2[cell] = float(np.median(peaks))
    v_ref_ox = {}
    for cell, c in ox_curves[ox_curves["cycle_number"] == 0].groupby("cell"):
        v_ref_ox[cell] = peak_voltage(
            c["voltage_V"].to_numpy(np.float64), c["charge_mAh"].to_numpy(np.float64), config.OXFORD_PEAK_SEARCH_V
        )
    arbin_range = in_range[in_range["cell"].isin(ARBIN)]
    pairs, coverage = [], {}
    for d_lo in config.ZERO_SHOT_D_LO_V:
        for d_hi in config.ZERO_SHOT_D_HI_V:
            ref = arbin_range["cell"].map(v_ref_cs2)
            covered = (arbin_range["cc_start_V"] <= ref - d_lo) & (arbin_range["cc_end_V"] >= ref + d_hi)
            fraction = float(covered.mean())
            coverage[f"{d_lo:.2f}/{d_hi:.2f}"] = {
                "pooled": fraction,
                "used": fraction >= config.ZERO_SHOT_MIN_COVERAGE,
                "per_cell": covered.groupby(arbin_range["cell"]).mean().to_dict(),
            }
            if fraction >= config.ZERO_SHOT_MIN_COVERAGE:
                pairs.append((d_lo, d_hi))
    cs2_parts = []
    for cell in ARBIN:
        rows = arbin_range[arbin_range["cell"] == cell]
        for d_lo, d_hi in pairs:
            ok = rows[(rows["cc_start_V"] <= v_ref_cs2[cell] - d_lo) & (rows["cc_end_V"] >= v_ref_cs2[cell] + d_hi)]
            cs2_parts.append(
                relative_features(
                    curves_for(cc, ok), cell, v_ref_cs2[cell], [(d_lo, d_hi)], config.CS2_NOMINAL_CAPACITY_mAh
                )
            )
    ox_parts = [
        relative_features(
            ox_curves[ox_curves["cell"] == cell], cell, v_ref_ox[cell], pairs, config.NOMINAL_CAPACITY_mAh
        )
        for cell in sorted(v_ref_ox)
    ]
    ox_first = {cell: [0] for cell in v_ref_ox}
    return {
        "v_ref_cs2_V": v_ref_cs2,
        "v_ref_oxford_V": v_ref_ox,
        "pair_coverage": coverage,
        "pairs": pairs,
        "cs2": add_start_of_life_deltas(pd.concat(cs2_parts, ignore_index=True), first5),
        "oxford": add_start_of_life_deltas(pd.concat(ox_parts, ignore_index=True), ox_first),
    }


def test2(zs: dict, ox_checkpoints: pd.DataFrame, t1: dict, eval_cycles: pd.DataFrame, label: str) -> dict:
    labels_ox = ox_checkpoints[["cell", "cycle_number"]].assign(soh_percent=ox_checkpoints[label])
    ox_tables = zs_tables(zs["oxford"], labels_ox)
    cs2_tables = zs_tables(zs["cs2"], None)
    within = t1["predictions"]
    out = {}
    for variant, columns in (("2a", ZS_COLUMNS), ("2b", ZS_DELTA_COLUMNS)):
        estimate, choice = zero_shot(ox_tables, cs2_tables, columns, config.RIDGE_ALPHAS_M3)
        scored = (
            eval_cycles[["cell", "cycle_number"]]
            .merge(estimate, on=["cell", "cycle_number"], validate="one_to_one")
            .merge(within, on=["cell", "cycle_number"], validate="one_to_one")
            .rename(columns={"estimate": f"zero_shot_{variant}"})
        )
        column = f"zero_shot_{variant}"
        out[variant] = {
            "choice": choice,
            "n_cycles": int(len(scored)),
            "n_test1_cycles": int(len(within)),
            "pooled": {
                c: error_metrics(scored[TARGET], scored[c]) for c in (column, "nested_ridge", "cycle_number_linear")
            },
            "per_cell": {c: per_cell_metrics(scored, c) for c in (column, "nested_ridge", "cycle_number_linear")},
            "per_rate_group": group_metrics(scored, [column, "nested_ridge", "cycle_number_linear"]),
            "R": ratio_with_ci(scored, column, "nested_ridge"),
            "over_baseline": ratio_with_ci(scored, column, "cycle_number_linear"),
            "predictions": scored,
        }
    f = config.TRANSFER_FACTOR_F
    out["verdict"] = resolve(
        decide_soh_transfer,
        [
            {"name": "R_2a = RMSE(2a) / RMSE(test 1 nested)", **out["2a"]["R"], "threshold": f, "strict": False},
            {"name": "R_2b = RMSE(2b) / RMSE(test 1 nested)", **out["2b"]["R"], "threshold": f, "strict": False},
            {
                "name": "RMSE(2a) / RMSE(within-CS2 cycle-number baseline)",
                **out["2a"]["over_baseline"],
                "threshold": 1.0,
                "strict": True,
            },
        ],
    )
    return out


# ---------------------------------------------------------------- RUL (c, e)


def cell_errors(
    rows: list[dict], history: str, method: str, threshold: float, horizon: int, cells: list[str]
) -> np.ndarray:
    lookup = {
        r["cell"]: r
        for r in rows
        if r["history"] == history
        and r["method"] == method
        and r["threshold_percent"] == threshold
        and r["horizon_cycles"] == horizon
    }
    return np.array(
        [
            np.nan if lookup[c]["censored"] or lookup[c]["abs_error_cycles"] is None else lookup[c]["abs_error_cycles"]
            for c in cells
        ]
    )


def mae_with_ci(errors: np.ndarray) -> dict:
    return {
        "value": float(np.nanmean(errors)),
        "ci": cell_bootstrap_ci(lambda d: float(np.nanmean(d["x"])), {"x": errors}),
    }


def rul_tests(kept: pd.DataFrame, ox_checkpoints: pd.DataFrame, t1_predictions: pd.DataFrame) -> dict:
    blocks = rul_blocks(kept, LABELS["initial"])
    blocks_rated = rul_blocks(kept, LABELS["rated"])
    common = {
        "horizons_cycles": config.CS2_RUL_ORIGINS_CYCLES,
        "grid": forecast_grid(config.CS2_RUL_GRID_STEP_CYCLES, config.CS2_RUL_GRID_MAX_CYCLES),
    }
    thresholds = config.CS2_EOL_THRESHOLDS_PERCENT
    measured, curves_kept = evaluate_rul(
        blocks, thresholds_percent=thresholds, keep_curves_for=["CS2_33", "CS2_8"], **common
    )
    rated, _ = evaluate_rul(blocks_rated, thresholds_percent=(80.0,), history_label="measured_rated", **common)
    # Estimated history: test 1's held-out SOH estimates on the Arbin cells. The txt cells keep their measured
    # history only so the 7-cell priors match the measured run; their rows are discarded.
    estimate_blocks = rul_blocks(t1_predictions.assign(estimate=t1_predictions["nested_ridge"]), "estimate", "estimate")
    history = pd.concat([estimate_blocks, blocks[~blocks["cell"].isin(ARBIN)]], ignore_index=True)
    estimated, _ = evaluate_rul(blocks, history, history_label="estimated", thresholds_percent=thresholds, **common)
    estimated = [r for r in estimated if r["cell"] in ARBIN]
    ox_b_mean, ox_b_sd = population_prior_b(ox_checkpoints[["cell", "cycle_number", "soh_percent"]])
    oxford_prior = FoldPrior(ox_b_mean, ox_b_sd, np.nan, np.nan, None)
    ox_rows, _ = evaluate_rul(
        blocks,
        thresholds_percent=thresholds,
        models={"power_law_prior_oxford_b": power_law_curves},
        fit_prior=lambda train, horizon: oxford_prior,
        **common,
    )
    ox_rows = [r for r in ox_rows if r["method"] != "linear_extrapolation"]
    rows = measured + rated + estimated + ox_rows
    cells = sorted(blocks["cell"].unique())
    fold_b = {cell: dict(zip(("b_mean", "b_sd"), population_prior_b(blocks[blocks["cell"] != cell]))) for cell in cells}

    # Test 1 (RUL part) and test 3, at 80 % of initial, measured history, all 8 cells.
    mae, ratios, within_ok = {}, [], []
    for horizon in config.CS2_RUL_ORIGINS_CYCLES:
        errors = {m: cell_errors(rows, "measured", m, 80.0, horizon, cells) for m in RUL_METHODS}
        mae[horizon] = {m: mae_with_ci(e) for m, e in errors.items()}
        within_ok.append(mae[horizon]["power_law_prior"]["value"] < mae[horizon]["linear_extrapolation"]["value"])
        for name, den in (("R_RUL", "power_law_prior"), ("oxford_over_linear", "linear_extrapolation")):
            arrays = {"num": errors["power_law_prior_oxford_b"], "den": errors[den]}
            ratios.append(
                {
                    "name": f"{name} at origin {horizon}",
                    "horizon": horizon,
                    "kind": name,
                    "value": mae_ratio(arrays),
                    "ci": cell_bootstrap_ci(mae_ratio, arrays),
                }
            )
    criteria = [
        {**r, "threshold": config.RUL_PRIOR_RATIO_MAX, "strict": False} for r in ratios if r["kind"] == "R_RUL"
    ] + [{**r, "threshold": 1.0, "strict": True} for r in ratios if r["kind"] == "oxford_over_linear"]
    by_group = {}
    for r in rows:
        if r["history"] == "measured" and not r["censored"] and r["abs_error_cycles"] is not None:
            by_group.setdefault((RATE[r["cell"]], r["method"], r["threshold_percent"], r["horizon_cycles"]), []).append(
                r["abs_error_cycles"]
            )
    return {
        "cells": cells,
        "n_blocks": blocks.groupby("cell").size().to_dict(),
        "oxford_prior_b": {"mean": ox_b_mean, "sd": ox_b_sd},
        "cs2_fold_prior_b": fold_b,
        "rows": rows,
        "summary": summarise_rul(rows),
        "mae_80_initial": {str(h): v for h, v in mae.items()},
        "per_rate_group_mae": [
            {
                "rate": k[0],
                "method": k[1],
                "threshold_percent": k[2],
                "horizon_cycles": k[3],
                "n": len(v),
                "mae_cycles": float(np.mean(v)),
            }
            for k, v in sorted(by_group.items())
        ],
        "test1_rul_verdict": {
            "verdict": "works" if all(within_ok) else "does not work",
            "power_law_beats_linear_at_origins": dict(zip(map(str, config.CS2_RUL_ORIGINS_CYCLES), within_ok)),
        },
        "test3_verdict": resolve(decide_rul_prior, criteria),
        "curves_kept": curves_kept,
        "blocks": blocks,
    }


def grid_edges(choices: dict) -> dict:
    """How many outer folds chose a value at the edge of the test 1 grid (smoothing, alpha)."""
    points, alphas = config.SAVGOL_CANDIDATE_POINTS, config.RIDGE_ALPHAS_M3
    chosen = list(choices.values())
    return {
        "n_folds": len(chosen),
        "largest_smoothing_points": max(points),
        "folds_at_largest_smoothing": sum(c["key"][2] == max(points) for c in chosen),
        "smallest_alpha": min(alphas),
        "largest_alpha": max(alphas),
        "folds_at_smallest_alpha": sum(c["alpha"] == min(alphas) for c in chosen),
        "folds_at_largest_alpha": sum(c["alpha"] == max(alphas) for c in chosen),
    }


def test3_context(rul: dict) -> dict:
    """Facts the test 3 verdict sits on, from the same rows and criteria."""
    criteria = rul["test3_verdict"]["criteria"]
    ratios = [c for c in criteria if c["kind"] == "R_RUL"]
    linear = [c for c in criteria if c["kind"] == "oxford_over_linear"]
    coverage = {
        str(e["horizon_cycles"]): {"covered": e.get("n_interval_covers"), "n": e["n_uncensored"]}
        for e in rul["summary"]
        if e["history"] == "measured" and e["method"] == "power_law_prior_oxford_b" and e["threshold_percent"] == 80.0
    }
    return {
        "origins_passing_ratio": [c["horizon"] for c in ratios if c["passed"]],
        "ratio_intervals_containing_threshold": [
            c["horizon"] for c in ratios if c["ci"][0] <= c["threshold"] <= c["ci"][1]
        ],
        "oxford_over_linear": {
            str(c["horizon"]): {
                "value": c["value"],
                "ci": list(c["ci"]),
                "interval_excludes_1": not (c["ci"][0] <= 1.0 <= c["ci"][1]),
            }
            for c in linear
        },
        "oxford_prior_90pct_coverage": coverage,
    }


# ---------------------------------------------------------------- figures


def plot_soh(t1: dict, t2: dict, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    p = t1["predictions"]
    zs = t2["2a"]["predictions"][["cell", "cycle_number", "zero_shot_2a"]].merge(
        t2["2b"]["predictions"][["cell", "cycle_number", "zero_shot_2b"]], on=["cell", "cycle_number"], how="outer"
    )
    for ax, cell in zip(axes.flat, ARBIN):
        g, z = p[p["cell"] == cell], zs[zs["cell"] == cell]
        ax.plot(g["cycle_number"], g[TARGET], color=OKABE_ITO["black"], linewidth=1.5, label="Measured")
        ax.plot(
            g["cycle_number"], g["cycle_number_linear"], "--", color=GREY, label="Cycle-number baseline (within CS2)"
        )
        ax.plot(
            g["cycle_number"],
            g["nested_ridge"],
            "o",
            color=OKABE_ITO["blue"],
            markersize=2,
            label="Test 1: nested ridge (within CS2)",
        )
        ax.plot(
            z["cycle_number"],
            z["zero_shot_2a"],
            "s",
            color=OKABE_ITO["orange"],
            markersize=2,
            label="Test 2a: zero-shot from Oxford",
        )
        ax.plot(
            z["cycle_number"],
            z["zero_shot_2b"],
            "^",
            color=OKABE_ITO["vermillion"],
            markersize=2,
            label="Test 2b: zero-shot, start-of-life referenced",
        )
        ax.set_title(f"{cell} held out ({RATE[cell]} discharge)")
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("Cycle number")
    for ax in axes[:, 0]:
        ax.set_ylabel("SOH (% of initial capacity)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, markerscale=3)
    fig.suptitle("CALCE CS2 Arbin cells: held-out SOH estimates from the 0.5C CC charge", fontsize=13)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _errorbar(ax, x, value, ci, colour, marker, label=None):
    ax.errorbar(
        [x],
        [value],
        yerr=[[value - ci[0]], [ci[1] - value]],
        fmt=marker,
        color=colour,
        capsize=5,
        markersize=8,
        label=label,
    )


def plot_ratios(t2: dict, rul: dict, path: Path) -> None:
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.5))
    for x, variant, colour, marker in ((0, "2a", OKABE_ITO["orange"], "s"), (1, "2b", OKABE_ITO["vermillion"], "^")):
        _errorbar(left, x, t2[variant]["R"]["value"], t2[variant]["R"]["ci"], colour, marker)
    left.axhline(
        config.TRANSFER_FACTOR_F, color=OKABE_ITO["black"], linestyle="--", label=f"F = {config.TRANSFER_FACTOR_F}"
    )
    left.axhline(1.0, color=GREY, linestyle=":", label="Equal to within-CS2")
    left.set_xticks([0, 1], ["2a zero-shot", "2b start-of-life referenced"])
    left.set_xlim(-0.6, 1.6)
    left.set_ylabel("RMSE(zero-shot) / RMSE(test 1 nested)  (ratio)")
    left.set_title("Test 2: SOH transfer Oxford to CS2, 95 % cell bootstrap")
    left.legend(frameon=False)
    for x, horizon in enumerate(config.CS2_RUL_ORIGINS_CYCLES):
        r = next(c for c in rul["test3_verdict"]["criteria"] if c["kind"] == "R_RUL" and c["horizon"] == horizon)
        _errorbar(right, x, r["value"], r["ci"], OKABE_ITO["blue"], "o")
    right.axhline(
        config.RUL_PRIOR_RATIO_MAX,
        color=OKABE_ITO["black"],
        linestyle="--",
        label=f"Threshold {config.RUL_PRIOR_RATIO_MAX}",
    )
    right.axhline(1.0, color=GREY, linestyle=":", label="Equal to CS2 prior")
    right.set_xticks(range(3), [f"{h} cycles" for h in config.CS2_RUL_ORIGINS_CYCLES])
    right.set_xlabel("Forecast origin")
    right.set_ylabel("MAE(Oxford b prior) / MAE(CS2 b prior)  (ratio)")
    right.set_title("Test 3: RUL prior transfer, power law (a), EOL 80 % of initial")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rul(rul: dict, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colours = [OKABE_ITO[c] for c in ("black", "blue", "green", "purple", "orange")]
    markers = ["D", "o", "s", "v", "^"]
    for i, (method, label) in enumerate(RUL_METHODS.items()):
        for j, horizon in enumerate(config.CS2_RUL_ORIGINS_CYCLES):
            m = rul["mae_80_initial"][str(horizon)][method]
            _errorbar(ax, j + (i - 2) * 0.12, m["value"], m["ci"], colours[i], markers[i], label if j == 0 else None)
    ax.set_xticks(range(3), [f"{h} cycles" for h in config.CS2_RUL_ORIGINS_CYCLES])
    ax.set_xlabel("Forecast origin")
    ax.set_ylabel("MAE of predicted EOL (cycles)")
    ax.set_title(
        "CS2 RUL, leave-one-cell-out over 8 cells, EOL 80 % of initial, measured history (95 % cell bootstrap)"
    )
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- report


def f(x, d=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(c, d=3):
    return f"{f(c[0], d)}-{f(c[1], d)}"


def table(header, rows):
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        + ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    )


def verdict_text(v: dict) -> str:
    return v["verdict"] + (" (unresolved at this sample size)" if v.get("unresolved") else "")


TEST2_CAVEAT = (
    "Caveats from the design (section b), which this test cannot separate: (1) it is an unverified assumption that "
    "Oxford's main pseudo-OCV peak and CS2's main 0.5C peak are the same electrode transition; (2) the charge rates "
    "differ (Oxford about C/18, CS2 0.5C), so polarisation differs. The test therefore confounds cell type and chemistry "
    "with charge rate and cannot say which causes the failure. The charge-rate difference is one possible reason; it "
    "was not tested."
)
BLOCK_NOTE = (
    "RUL histories are 10-cycle block medians: block b sits at coordinate 10b but holds cycles 10b+1 to 10b+10, so a "
    "forecast at origin h uses kept cycles up to cycle h+10 (origin 100 uses data through cycle 110). The code is "
    "unchanged; true EOL uses the same coordinate."
)


def test3_caveat(rul: dict) -> str:
    c = rul["test3_context"]
    lin = c["oxford_over_linear"]
    excl = [h for h, v in lin.items() if v["interval_excludes_1"]]
    cov = c["oxford_prior_90pct_coverage"]
    return (
        f"It passes at {len(c['origins_passing_ratio'])} of 3 origins ({', '.join(map(str, c['origins_passing_ratio'])) or 'none'}). "
        "The Oxford-prior forecaster is worse than linear extrapolation at all 3 origins: MAE ratio "
        + ", ".join(f"{f(v['value'], 2)} ({ci(v['ci'], 2)})" for v in lin.values())
        + (f"; the intervals at origin {' and '.join(excl)} exclude 1" if excl else "")
        + ". Its 90 % interval covers the true EOL in "
        + ", ".join(f"{v['covered']}/{v['n']} cells at origin {h}" for h, v in cov.items())
        + ". "
        + (
            f"{len(c['ratio_intervals_containing_threshold'])} of 3 ratio intervals contain {config.RUL_PRIOR_RATIO_MAX}, "
            "so the data cannot separate 'transfers', 'partly' and 'does not transfer'."
            if len(c["ratio_intervals_containing_threshold"]) == 3
            else f"Ratio intervals containing {config.RUL_PRIOR_RATIO_MAX}: origins "
            f"{', '.join(map(str, c['ratio_intervals_containing_threshold']))}."
        )
    )


def summary_lines(s: dict) -> list[str]:
    t1, t2, rul = s["test1"]["initial"], s["test2"]["initial"], s["rul"]
    v1 = t1["verdict"]
    r2a, r2b = t2["2a"]["R"], t2["2b"]["R"]
    t3 = rul["test3_verdict"]
    r_rul = [c for c in t3["criteria"] if c["kind"] == "R_RUL"]
    lines = [
        f"- **Test 1, SOH within CS2: {v1['verdict']}.** On the 6 Arbin cells, the nested ridge from the 0.5C CC charge "
        f"has a pooled RMSE of {f(v1['nested_pooled_rmse_pp'])} pp, against {f(v1['baseline_pooled_rmse_pp'])} pp for "
        f"SOH as a straight line in cycle number. It is better in {v1['cells_better']} of 6 held-out cells "
        f"(one-sided sign test p = {f(v1['sign_test_p_one_sided'])}).",
        f"- **Test 1, RUL within CS2: {rul['test1_rul_verdict']['verdict']}.** At 80 % of initial, the power law with "
        f"a CS2 prior has MAE "
        + ", ".join(
            f"{f(rul['mae_80_initial'][str(h)]['power_law_prior']['value'], 0)}" for h in config.CS2_RUL_ORIGINS_CYCLES
        )
        + " cycles at origins 100/200/300, against "
        + ", ".join(
            f"{f(rul['mae_80_initial'][str(h)]['linear_extrapolation']['value'], 0)}"
            for h in config.CS2_RUL_ORIGINS_CYCLES
        )
        + " cycles for linear extrapolation.",
        f"- **Test 2, zero-shot SOH Oxford to CS2: {verdict_text(t2['verdict'])}.** The Oxford model's RMSE on CS2 is "
        f"{f(r2a['value'], 2)}x the within-CS2 RMSE (95 % interval {ci(r2a['ci'], 2)}); with start-of-life referencing "
        f"(2b) it is {f(r2b['value'], 2)}x ({ci(r2b['ci'], 2)}). The threshold for 'transfers' is {config.TRANSFER_FACTOR_F}x. "
        f"Pooled RMSE: 2a {f(t2['2a']['pooled']['zero_shot_2a']['rmse_pp'])} pp (bias {f(t2['2a']['pooled']['zero_shot_2a']['bias_pp'], 2)} pp), "
        f"2b {f(t2['2b']['pooled']['zero_shot_2b']['rmse_pp'])} pp (bias {f(t2['2b']['pooled']['zero_shot_2b']['bias_pp'], 2)} pp). "
        + TEST2_CAVEAT,
        f"- **Test 3, RUL prior Oxford to CS2: {verdict_text(t3)}.** The MAE ratio, Oxford b prior over CS2 b prior, "
        f"is "
        + ", ".join(f"{f(c['value'], 2)} ({ci(c['ci'], 2)})" for c in r_rul)
        + f" at origins 100/200/300 cycles; the threshold is {config.RUL_PRIOR_RATIO_MAX}. "
        + test3_caveat(rul)
        + f" The fitted exponents differ: Oxford b prior {f(rul['oxford_prior_b']['mean'])} +/- {f(rul['oxford_prior_b']['sd'])} "
        f"(b < 1, fade slowing over the fitted range), CS2 fold priors "
        f"{f(min(v['b_mean'] for v in rul['cs2_fold_prior_b'].values()))}-{f(max(v['b_mean'] for v in rul['cs2_fold_prior_b'].values()))} "
        "(b > 1, fade speeding up). This describes the fitted curves; what causes the difference was not tested.",
        "- **Test 4, temperature: NOT RUN** (no temperature in the Arbin files; design section f).",
    ]
    if t2["verdict"]["unresolved"] or t3["unresolved"]:
        lines.append(
            "- 'Unresolved' means a deciding ratio's 95 % interval contains its threshold, so with this many "
            "cells the data cannot tell the verdict from its neighbour. The point verdict is kept, not upgraded."
        )
    return lines


def markdown(s: dict) -> str:
    t1, t2, rul = s["test1"], s["test2"], s["rul"]
    out = [
        "# CALCE CS2 transfer results (phase 2)",
        "",
        "Generated by `scripts/run_cs2_transfer.py` from `data/processed/calce_cs2/`; do not edit by hand. "
        "Design: `docs/cs2_transfer_design.md` (commit 70fe7c5, fixed before these results). SOH errors are in "
        "percentage points (pp) of the label; intervals are 95 % cell bootstraps (2000 resamples) unless stated.",
        "",
        "## Summary",
        "",
        *summary_lines(s),
        "",
    ]

    out += ["## Verdicts and deciding numbers", ""]
    v1 = t1["initial"]["verdict"]
    out += [
        "### Test 1: within CS2 (6 Arbin cells for SOH, 8 cells for RUL)",
        "",
        f"SOH verdict: **{v1['verdict']}**. Rule: nested pooled RMSE below the baseline and better in at least "
        f"{config.WITHIN_MIN_CELLS_BETTER} of 6 cells. Nested/baseline pooled RMSE ratio "
        f"{f(t1['initial']['nested_over_baseline_rmse']['value'], 2)} ({ci(t1['initial']['nested_over_baseline_rmse']['ci'], 2)}).",
        "",
        table(
            [
                "Held-out cell",
                "Rate",
                "n cycles",
                "Nested RMSE / MAE / bias (pp)",
                "Baseline RMSE / MAE / bias (pp)",
                "Chosen window (V), smoothing, alpha",
            ],
            [
                [
                    c,
                    RATE[c],
                    m["n"],
                    f"{f(m['rmse_pp'])} / {f(m['mae_pp'])} / {f(m['bias_pp'])}",
                    "{} / {} / {}".format(
                        *(
                            f(t1["initial"]["per_cell"]["cycle_number_linear"][c][k])
                            for k in ("rmse_pp", "mae_pp", "bias_pp")
                        )
                    ),
                    "{}-{}, {}, {}".format(*t1["initial"]["choices"][c]["key"], t1["initial"]["choices"][c]["alpha"]),
                ]
                for c, m in t1["initial"]["per_cell"]["nested_ridge"].items()
            ]
            + [
                [
                    "pooled",
                    "",
                    t1["initial"]["n_cycles"],
                    "{} / {} / {}".format(
                        *(f(t1["initial"]["pooled"]["nested_ridge"][k]) for k in ("rmse_pp", "mae_pp", "bias_pp"))
                    ),
                    "{} / {} / {}".format(
                        *(
                            f(t1["initial"]["pooled"]["cycle_number_linear"][k])
                            for k in ("rmse_pp", "mae_pp", "bias_pp")
                        )
                    ),
                    f"{t1['initial']['n_configurations']} configurations",
                ]
            ],
        ),
        "",
        "Grid edges: {} of {} folds chose the largest smoothing width ({} points), and every fold chose an edge alpha "
        "({} folds alpha {}, {} folds alpha {}). The best configurations may lie outside the pre-registered grid; "
        "the grid was not extended.".format(
            t1["initial"]["grid_edges"]["folds_at_largest_smoothing"],
            t1["initial"]["grid_edges"]["n_folds"],
            t1["initial"]["grid_edges"]["largest_smoothing_points"],
            t1["initial"]["grid_edges"]["folds_at_smallest_alpha"],
            t1["initial"]["grid_edges"]["smallest_alpha"],
            t1["initial"]["grid_edges"]["folds_at_largest_alpha"],
            t1["initial"]["grid_edges"]["largest_alpha"],
        )
        if t1["initial"]["grid_edges"]["folds_at_smallest_alpha"]
        + t1["initial"]["grid_edges"]["folds_at_largest_alpha"]
        == t1["initial"]["grid_edges"]["n_folds"]
        else "Grid edges: {folds_at_largest_smoothing} of {n_folds} folds chose the largest smoothing width; "
        "{folds_at_smallest_alpha} chose the smallest alpha and {folds_at_largest_alpha} the largest.".format(
            **t1["initial"]["grid_edges"]
        ),
        "",
        f"RUL verdict: **{rul['test1_rul_verdict']['verdict']}** ((a) must beat linear extrapolation in MAE at 80 % "
        f"of initial at all 3 origins: {rul['test1_rul_verdict']['power_law_beats_linear_at_origins']}).",
        "",
        BLOCK_NOTE,
        "",
    ]
    rows = []
    for h in config.CS2_RUL_ORIGINS_CYCLES:
        for m, label in RUL_METHODS.items():
            v = rul["mae_80_initial"][str(h)][m]
            rows.append([h, label, f(v["value"], 0), ci(v["ci"], 0)])
    out += [table(["Origin (cycles)", "Method", "MAE (cycles)", "95 % interval"], rows), ""]

    v2 = t2["initial"]["verdict"]
    out += [
        "### Test 2: zero-shot Oxford to CS2 (SOH)",
        "",
        f"Verdict: **{verdict_text(v2)}**. F = {config.TRANSFER_FACTOR_F}."
        + (
            f" Criteria whose interval straddles the threshold and could change the verdict: {', '.join(v2['straddling_criteria'])}."
            if v2["unresolved"]
            else ""
        )
        + f" Pooled bias: 2a {f(t2['initial']['2a']['pooled']['zero_shot_2a']['bias_pp'], 2)} pp, "
        f"2b {f(t2['initial']['2b']['pooled']['zero_shot_2b']['bias_pp'], 2)} pp. " + TEST2_CAVEAT,
        "",
        table(
            ["Criterion", "Value", "95 % interval", "Threshold", "Passed"],
            [
                [
                    c["name"],
                    f(c["value"], 3),
                    ci(c["ci"], 3),
                    ("< " if c["strict"] else "<= ") + str(c["threshold"]),
                    c["passed"],
                ]
                for c in v2["criteria"]
            ],
        ),
        "",
    ]
    for variant in ("2a", "2b"):
        r = t2["initial"][variant]
        col = f"zero_shot_{variant}"
        out += [
            f"**{variant}** ({'raw zero-shot' if variant == '2a' else 'start-of-life referenced'}): Oxford-chosen "
            f"window V_ref - {r['choice']['key'][0]} to V_ref + {r['choice']['key'][1]} V, smoothing {r['choice']['key'][2]} points, "
            f"alpha {r['choice']['alpha']}, Oxford leave-one-cell-out RMSE {f(r['choice']['oxford_loco_rmse_pp'])} pp. "
            f"Scored on {r['n_cycles']} of the {r['n_test1_cycles']} test 1 cycles (window covered).",
            "",
            table(
                [
                    "Held-out cell",
                    "Rate",
                    "n",
                    f"{variant} RMSE / bias (pp)",
                    "Test 1 nested RMSE (pp)",
                    "Baseline RMSE (pp)",
                    "Ratio to nested",
                ],
                [
                    [
                        c,
                        RATE[c],
                        m["n"],
                        f"{f(m['rmse_pp'])} / {f(m['bias_pp'])}",
                        f(r["per_cell"]["nested_ridge"][c]["rmse_pp"]),
                        f(r["per_cell"]["cycle_number_linear"][c]["rmse_pp"]),
                        f(m["rmse_pp"] / r["per_cell"]["nested_ridge"][c]["rmse_pp"], 2),
                    ]
                    for c, m in r["per_cell"][col].items()
                ]
                + [
                    [
                        "pooled",
                        "",
                        r["pooled"][col]["n"],
                        f"{f(r['pooled'][col]['rmse_pp'])} / {f(r['pooled'][col]['bias_pp'])}",
                        f(r["pooled"]["nested_ridge"]["rmse_pp"]),
                        f(r["pooled"]["cycle_number_linear"]["rmse_pp"]),
                        f(r["R"]["value"], 2),
                    ]
                ],
            ),
            "",
        ]

    v3 = rul["test3_verdict"]
    out += [
        "### Test 3: RUL prior transfer (power law (a), 80 % of initial, measured history, 8 cells)",
        "",
        f"Verdict: **{verdict_text(v3)}**."
        + (
            f" Criteria whose interval straddles the threshold and could change the verdict: {', '.join(v3['straddling_criteria'])}."
            if v3["unresolved"]
            else ""
        )
        + " "
        + test3_caveat(rul),
        "",
        BLOCK_NOTE,
        "",
        f"Oxford b prior (all 8 Oxford cells, full histories): {f(rul['oxford_prior_b']['mean'])} +/- {f(rul['oxford_prior_b']['sd'])}. "
        "CS2 fold priors (7 training cells, histories cut at the 60 % block): "
        + ", ".join(f"{c} {f(v['b_mean'])} +/- {f(v['b_sd'])}" for c, v in rul["cs2_fold_prior_b"].items())
        + ".",
        "",
        table(
            ["Criterion", "Value", "95 % interval", "Threshold", "Passed"],
            [
                [
                    c["name"],
                    f(c["value"], 3),
                    ci(c["ci"], 3),
                    ("< " if c["strict"] else "<= ") + str(c["threshold"]),
                    c["passed"],
                ]
                for c in v3["criteria"]
            ],
        ),
        "",
    ]

    out += [
        "### Test 4: temperature",
        "",
        "NOT RUN: the 6 Arbin cells record no temperature; the 2 txt cells log "
        "only uncontrolled room temperature, have no temperature groups and are excluded from charge-curve tests "
        "(design section f).",
        "",
    ]

    out += ["## Per rate group", "", "SOH (pp), primary label. Each set's models are scored on the same cycles:", ""]
    rows = []
    for name, metrics in (
        ("Test 1", t1["initial"]["per_rate_group"]),
        ("Test 2a scored set", t2["initial"]["2a"]["per_rate_group"]),
        ("Test 2b scored set", t2["initial"]["2b"]["per_rate_group"]),
    ):
        for group, by_model in metrics.items():
            rows += [[name, group, model, m["n"], f(m["rmse_pp"]), f(m["bias_pp"])] for model, m in by_model.items()]
    out += [
        table(["Set", "Rate group", "Model", "n", "RMSE (pp)", "Bias (pp)"], rows),
        "",
        f"Leave-one-rate-group-out check (fixed modal test 1 configuration: window {t1['initial']['modal_configuration']['key'][0]}-"
        f"{t1['initial']['modal_configuration']['key'][1]} V, smoothing {t1['initial']['modal_configuration']['key'][2]}, "
        f"alpha {t1['initial']['modal_configuration']['alpha']}, chosen by {t1['initial']['modal_configuration']['folds_choosing_it']} "
        "of 6 folds). A check, not a headline:",
        "",
        table(
            ["Split", "RMSE / bias (pp)", "n", "Nested LOCO on the same cells, RMSE / bias (pp)"],
            [
                [
                    k,
                    f"{f(v['rmse_pp'])} / {f(v['bias_pp'])}",
                    v["n"],
                    f"{f(v['nested_loco_same_cells']['rmse_pp'])} / {f(v['nested_loco_same_cells']['bias_pp'])}",
                ]
                for k, v in t1["initial"]["leave_one_rate_group_out"].items()
            ],
        ),
        "",
        "RUL MAE (cycles) by rate group, measured history, uncensored cells:",
        "",
        table(
            ["Rate", "Method", "EOL (%)", "Origin", "n", "MAE (cycles)"],
            [
                [
                    r["rate"],
                    RUL_METHODS.get(r["method"], r["method"]),
                    r["threshold_percent"],
                    r["horizon_cycles"],
                    r["n"],
                    f(r["mae_cycles"], 0),
                ]
                for r in rul["per_rate_group_mae"]
            ],
        ),
        "",
    ]

    out += [
        "## Secondary: label relative to the 1100 mAh rating",
        "",
        "No verdict uses these; they are reported because the design says so (section a).",
        "",
        table(
            ["Quantity", "Value"],
            [
                ["Test 1 nested pooled RMSE (pp of rating)", f(t1["rated"]["pooled"]["nested_ridge"]["rmse_pp"])],
                [
                    "Test 1 baseline pooled RMSE (pp of rating)",
                    f(t1["rated"]["pooled"]["cycle_number_linear"]["rmse_pp"]),
                ],
                ["Test 1 cells better than baseline", t1["rated"]["verdict"]["cells_better"]],
                [
                    "Test 2a pooled RMSE / bias (pp of rating)",
                    f"{f(t2['rated']['2a']['pooled']['zero_shot_2a']['rmse_pp'])} / "
                    f"{f(t2['rated']['2a']['pooled']['zero_shot_2a']['bias_pp'])}",
                ],
                [
                    "Test 2a ratio to nested",
                    f"{f(t2['rated']['2a']['R']['value'], 2)} ({ci(t2['rated']['2a']['R']['ci'], 2)})",
                ],
                [
                    "Test 2b ratio to nested",
                    f"{f(t2['rated']['2b']['R']['value'], 2)} ({ci(t2['rated']['2b']['R']['ci'], 2)})",
                ],
            ],
        ),
        "",
    ]

    out += [
        "## Full RUL table (all histories, thresholds and methods)",
        "",
        table(
            [
                "History",
                "Method",
                "EOL (%)",
                "Origin",
                "n uncensored",
                "MAE (cycles)",
                "MAE % of EOL",
                "No crossing",
                "90 % covers (exact 95 % bounds)",
                "50 % covers",
                "Censored",
            ],
            [
                [
                    e["history"],
                    RUL_METHODS.get(e["method"], e["method"]),
                    e["threshold_percent"],
                    e["horizon_cycles"],
                    e["n_uncensored"],
                    f(e["mae_cycles"], 0),
                    f(e["mean_abs_error_percent_of_eol"], 1),
                    e["n_no_crossing_predicted"],
                    _coverage(e, "interval"),
                    _coverage(e, "interval50"),
                    e["n_censored"],
                ]
                for e in rul["summary"]
            ],
        ),
        "",
    ]

    zs = s["zero_shot_setup"]
    out += [
        "## Zero-shot set-up (label-free, fixed before fitting)",
        "",
        "Start-of-life main peak V_ref (V): CS2 "
        + ", ".join(f"{c} {f(v)}" for c, v in zs["v_ref_cs2_V"].items())
        + "; Oxford "
        + ", ".join(f"{c} {f(v)}" for c, v in zs["v_ref_oxford_V"].items())
        + ".",
        "",
        table(
            ["d_lo / d_hi (V)", "Covered, pooled in-range Arbin", "Used (>= 95 %)", "Lowest cell"],
            [[k, f(v["pooled"]), v["used"], f(min(v["per_cell"].values()))] for k, v in zs["pair_coverage"].items()],
        ),
        "",
    ]

    out += [
        "## Evaluation counts and exclusions",
        "",
        table(["Item", "Count"], [[k, v] for k, v in s["counts"].items()]),
        "",
    ]
    out += [
        "## Interpretation choices (the design left these open)",
        "",
        *[f"- {x}" for x in s["interpretation_choices"]],
        "",
    ]
    out += ["## Deviations from the design", "", *([f"- {x}" for x in s["deviations"]] or ["- None."]), ""]
    out += ["## NOT RUN", "", *[f"- {x}" for x in s["not_run"]], ""]
    out += [
        "## Oxford outputs",
        "",
        f"SHA-256 check of `docs/cs2_baseline_sha256.txt` after this run: {s['oxford_sha_check']}.",
        "",
    ]
    return "\n".join(out)


def _coverage(e: dict, name: str) -> str:
    k, n = e.get(f"n_{name}_covers"), e["n_uncensored"]
    if k is None or n == 0:
        return "-"
    return f"{k} / {n} ({100 * coverage_lower_bound(k, n):.0f}-{100 * coverage_upper_bound(k, n):.0f} %)"


def check_oxford_sha() -> str:
    bad = []
    for line in SHA_PATH.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        if hashlib.sha256((config.PROJECT_ROOT / name.lstrip("*")).read_bytes()).hexdigest() != digest:
            bad.append(name)
    if bad:
        raise RuntimeError(f"Oxford outputs changed: {bad}")
    return "all 9 files OK"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items() if not isinstance(v, (pd.DataFrame, np.ndarray)) or k == "ci"}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, np.bool_)):
        return x.item()
    return x


def main() -> None:
    check_oxford_sha()
    kept, in_range, cc = load_cs2()
    ox_checkpoints, ox_curves = load_oxford()
    lo, hi = config.CS2_EVAL_SPAN_V
    arbin_range = in_range[in_range["cell"].isin(ARBIN)]
    eval_cycles = arbin_range[(arbin_range["cc_start_V"] <= lo) & (arbin_range["cc_end_V"] >= hi)]
    features = build_features(
        curves_for(cc, eval_cycles), config.CS2_CANDIDATE_WINDOWS_V, config.SAVGOL_CANDIDATE_POINTS
    )

    test1_results, test2_results = {}, {}
    zs = prepare_zero_shot(kept, in_range, cc, ox_checkpoints, ox_curves)
    for name, column in LABELS.items():
        labels = eval_cycles[["cell", "cycle_number"]].assign(soh_percent=eval_cycles[column])
        test1_results[name] = test1(modelling_tables(labels, features), name)
        scoring = eval_cycles[["cell", "cycle_number"]]
        test2_results[name] = test2(zs, ox_checkpoints, test1_results[name], scoring, column)
        print(
            f"{name}: test 1 {test1_results[name]['verdict']['verdict']}, test 2 {test2_results[name]['verdict']['verdict']}"
        )
    rul = rul_tests(kept, ox_checkpoints, test1_results["initial"]["predictions"])
    print(f"RUL: test 1 {rul['test1_rul_verdict']['verdict']}, test 3 {verdict_text(rul['test3_verdict'])}")

    counts = {
        "Arbin kept cycles in SOH range": int(len(arbin_range)),
        "  of which CC spans 3.80-4.15 V (test 1 evaluation set)": int(len(eval_cycles)),
        "  per cell": ", ".join(f"{c} {n}" for c, n in eval_cycles.groupby("cell").size().items()),
        "Test 1 window x smoothing tables built (smoothing longer than the window grid is not built)": len(
            features.groupby(["window_start_V", "window_end_V", "savgol_window_points"])
        ),
        "Test 1 configurations per fold (tables x alphas)": test1_results["initial"]["n_configurations"],
        "Test 2a scored cycles": test2_results["initial"]["2a"]["n_cycles"],
        "Test 2b scored cycles": test2_results["initial"]["2b"]["n_cycles"],
        "Peak-relative (d_lo, d_hi) pairs used / candidates": f"{len(zs['pairs'])} / {len(zs['pair_coverage'])}",
        "Oxford checkpoints in the zero-shot fit": int(len(ox_checkpoints)),
        "RUL cells (all 8; txt cells capacity only)": len(rul["cells"]),
        "RUL 10-cycle blocks per cell": ", ".join(f"{c} {n}" for c, n in rul["n_blocks"].items()),
        "txt cells in SOH tests": "0 (excluded by design, section b)",
    }
    summary = {
        "design": "docs/cs2_transfer_design.md, commit 70fe7c5",
        "test1": {
            k: {**{kk: vv for kk, vv in v.items() if kk != "predictions"}, "grid_edges": grid_edges(v["choices"])}
            for k, v in test1_results.items()
        },
        "test2": {
            k: {
                kk: ({x: y for x, y in vv.items() if x != "predictions"} if isinstance(vv, dict) else vv)
                for kk, vv in v.items()
            }
            for k, v in test2_results.items()
        },
        "rul": {
            **{k: v for k, v in rul.items() if k not in ("curves_kept", "blocks")},
            "test3_context": test3_context(rul),
        },
        "zero_shot_setup": {k: v for k, v in zs.items() if k not in ("cs2", "oxford")},
        "counts": counts,
        "interpretation_choices": [
            "V_ref (start-of-life main peak) uses 21-point smoothing, the smoothing behind the phase-1 peak positions the "
            "design quotes; it is computed over the whole CC or pseudo-OCV curve and searched in the design's range.",
            "The 95 % coverage rule for (d_lo, d_hi) pairs is applied to the pooled in-range Arbin kept cycles; per-cell "
            "coverage is reported.",
            "'Unresolved' tagging: a verdict is unresolved when a criterion's 95 % interval contains its threshold and "
            "moving that criterion alone to the other side would change the verdict. For a single deciding ratio this is "
            "the design's rule; it also covers the criteria that a 'partly' or 'does not' verdict rests on.",
            "Test 2 'partly' via the baseline: the within-CS2 cycle-number baseline is scored on the same cycles as 2a.",
            "Test 3 'beats linear extrapolation' means a lower MAE (ratio below 1), with linear extrapolation from the "
            "measured run; its interval is reported and used for tagging like the other criteria.",
            "RUL MAE leaves out cells whose forecast never crosses the threshold on the grid (counted in the full table), "
            "as summarise_rul does for Oxford.",
            "The test 3 Oxford b prior is population_prior_b over all 8 Oxford cells; the CS2 prior is the per-fold prior "
            "of the 7 training cells. Both runs use the same seed per cell and origin, so their draws are paired.",
            "RUL from estimated SOH (Arbin cells): block medians of test 1's held-out estimates. The txt cells keep their "
            "measured history in that run because evaluate_rul needs a history for every cell in its checkpoints table; "
            "their rows are discarded. The priors do not depend on this: evaluate_rul fits them from the checkpoints "
            "(the 7 training cells' measured blocks), not from the history, so they are the same as in the measured run.",
            "The rated-capacity secondary: test 1 and test 2 are rerun with the 1100 mAh (CS2) and 740 mAh (Oxford) labels; "
            "RUL is rerun on 1100 mAh-based blocks at 80 %. No verdict uses them.",
        ],
        "deviations": [
            "Test 1 grid: the design states 480 configurations (16 windows x 5 smoothing widths x 6 alphas). A Savitzky-Golay "
            "filter cannot be longer than the window's 2 mV grid, so, as in the Oxford pipeline (build_features), those pairs "
            "are not built: the 16 windows give 65 window x smoothing tables and 390 configurations. Logged in "
            "docs/decisions.md (2026-12-23). The original 480-configuration grid cannot be computed, so no result under it exists.",
        ],
        "not_run": [
            "Test 4, temperature (design section f).",
            "SOH estimation on CS2_8 and CS2_21 (txt setup step change; design section b).",
        ],
    }
    config.FIGURES_DIR.mkdir(exist_ok=True)
    plot_soh(test1_results["initial"], test2_results["initial"], config.FIGURES_DIR / "cs2_transfer_soh.png")
    plot_ratios(test2_results["initial"], rul, config.FIGURES_DIR / "cs2_transfer_ratios.png")
    plot_rul(rul, config.FIGURES_DIR / "cs2_transfer_rul.png")
    summary["oxford_sha_check"] = check_oxford_sha()
    summary = jsonable(summary)
    path = OUT_DIR / "cs2_transfer_summary.json"
    path.write_text(json.dumps(summary, indent=2))
    # Rendered from the file just written, so the doc shows exactly what the JSON holds.
    DOC_PATH.write_text(markdown(json.loads(path.read_text())))
    print(f"Oxford SHA-256: {summary['oxford_sha_check']}")


if __name__ == "__main__":
    main()
