"""CS2 transfer tests (docs/cs2_transfer_design.md): peak reference, zero-shot fit, cell bootstrap, verdicts."""

from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binom

from src.battery import config
from src.battery.features import incremental_capacity, monotonic_charge_curve
from src.battery.models import TARGET, predict_ridge, select_configuration


def peak_voltage(
    voltage_V: np.ndarray,
    charge_mAh: np.ndarray,
    search_V: tuple[float, float],
    points: int = config.PEAK_REFERENCE_SMOOTHING_POINTS,
) -> float:
    """Voltage of the largest dQ/dV value inside search_V; dQ/dV is smoothed over the whole curve, as in phase 1."""
    unique_V, unique_mAh = monotonic_charge_curve(voltage_V, charge_mAh)
    if unique_V[0] > search_V[0] or unique_V[-1] < search_V[1]:
        raise ValueError(f"curve spans {unique_V[0]:.3f}-{unique_V[-1]:.3f} V, not the peak search {search_V} V")
    grid_V = np.arange(np.ceil(unique_V[0] / config.GRID_STEP_V) * config.GRID_STEP_V, unique_V[-1], config.GRID_STEP_V)
    dq_dv = incremental_capacity(np.interp(grid_V, unique_V, unique_mAh), config.GRID_STEP_V, points)
    search = (grid_V >= search_V[0]) & (grid_V <= search_V[1])
    return float(grid_V[search][np.argmax(dq_dv[search])])


def zero_shot(
    oxford_by_key: Mapping[Hashable, pd.DataFrame],
    cs2_by_key: Mapping[Hashable, pd.DataFrame],
    feature_columns: Sequence[str],
    alphas: Sequence[float],
) -> tuple[pd.DataFrame, dict]:
    """Configuration chosen by leave-one-cell-out on Oxford only, ridge fitted on all Oxford rows, CS2 predicted.

    CS2 tables are used only to look up the rows to predict; their labels never reach the fit or the choice.
    """
    oxford_cells = set().union(*(set(t["cell"].astype(str)) for t in oxford_by_key.values()))
    cs2_cells = set().union(*(set(t["cell"].astype(str)) for t in cs2_by_key.values()))
    if oxford_cells & cs2_cells:
        raise ValueError(f"cells in both the Oxford fit and the CS2 test: {sorted(oxford_cells & cs2_cells)}")
    key, _, alpha, inner_rmse = select_configuration(oxford_by_key, {"window": list(feature_columns)}, alphas)
    test = cs2_by_key[key]
    predictions = test[["cell", "cycle_number"]].copy()
    predictions["estimate"] = predict_ridge(oxford_by_key[key], test[list(feature_columns)], feature_columns, alpha)
    return predictions, {"key": list(key), "alpha": alpha, "oxford_loco_rmse_pp": inner_rmse}


def rul_blocks(kept: pd.DataFrame, column: str, floor_column: str = "soh_initial_percent") -> pd.DataFrame:
    """10-cycle block medians at coordinate 10b (block 0 is the 'cycle 0' reference), cut before the first
    block whose median floor_column is below the SOH floor (design c)."""
    rows = []
    for cell, g in kept.groupby("cell"):
        block = (g["cycle_number"] - 1) // config.CS2_BLOCK_CYCLES
        stats = g.groupby(block).agg(value=(column, "median"), floor=(floor_column, "median"), size=(column, "size"))
        stats = stats[stats["size"] >= config.CS2_BLOCK_MIN_CYCLES]
        below = np.flatnonzero(stats["floor"].to_numpy() < config.CS2_SOH_FLOOR_PERCENT)
        stats = stats.iloc[: below[0]] if below.size else stats
        if stats.index[0] != 0:
            raise ValueError(f"{cell}: block 0 (cycles 1-10) has fewer than {config.CS2_BLOCK_MIN_CYCLES} cycles")
        rows.append(
            pd.DataFrame(
                {
                    "cell": cell,
                    "cycle_number": stats.index * config.CS2_BLOCK_CYCLES,
                    "soh_percent": stats["value"].to_numpy(),
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def cell_bootstrap_ci(
    statistic: Callable[[dict[str, np.ndarray]], float],
    per_cell: Mapping[str, np.ndarray],
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    seed: int = config.RANDOM_SEED,
) -> tuple[float, float]:
    """95 % percentile interval of a statistic over resamples of cells with replacement.

    per_cell holds one array per quantity, one entry per cell, in the same cell order. The same seed and cell
    count give the same resamples, so statistics on the same cells are paired.
    """
    n_cells = len(next(iter(per_cell.values())))
    indices = np.random.default_rng(seed).integers(0, n_cells, size=(n_resamples, n_cells))
    values = np.array([statistic({k: np.asarray(v)[i] for k, v in per_cell.items()}) for i in indices])
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)


def pooled_rmse_ratio(d: dict[str, np.ndarray]) -> float:
    """Pooled RMSE of 'num' over pooled RMSE of 'den', from per-cell sums of squared errors and counts."""
    return float(np.sqrt(d["sse_num"].sum() / d["n_num"].sum()) / np.sqrt(d["sse_den"].sum() / d["n_den"].sum()))


def mae_ratio(d: dict[str, np.ndarray]) -> float:
    """Mean of per-cell absolute errors 'num' over 'den' (NaN = no finite error, left out as in summarise_rul)."""
    return float(np.nanmean(d["num"]) / np.nanmean(d["den"]))


def resolve(decide: Callable[[list[bool]], str], criteria: Sequence[dict]) -> dict:
    """Verdict from the point values, tagged unresolved when a criterion's 95 % interval contains its threshold
    and moving that one criterion to the other side of the threshold would change the verdict.

    Each criterion: name, value, ci (low, high), threshold, strict (True: pass if value < threshold, else <=).
    A NaN value fails.
    """

    def passes(c: dict, value: float) -> bool:
        return bool(value < c["threshold"]) if c["strict"] else bool(value <= c["threshold"])

    passed = [passes(c, c["value"]) for c in criteria]
    verdict = decide(passed)
    deciding = []
    for i, c in enumerate(criteria):
        low, high = c["ci"]
        if low <= c["threshold"] <= high and decide([*passed[:i], not passed[i], *passed[i + 1 :]]) != verdict:
            deciding.append(c["name"])
    return {
        "verdict": verdict,
        "unresolved": bool(deciding),
        "straddling_criteria": deciding,
        "criteria": [{**c, "ci": list(c["ci"]), "passed": p} for c, p in zip(criteria, passed)],
    }


def decide_soh_transfer(passed: list[bool]) -> str:
    """passed = [R_2a <= F, R_2b <= F, RMSE_2a < RMSE of the within-CS2 cycle-number baseline] (design g)."""
    r2a, r2b, beats_baseline = passed
    if r2a:
        return "transfers"
    return "partly transfers" if (r2b or beats_baseline) else "does not transfer"


def decide_rul_prior(passed: list[bool]) -> str:
    """passed = [R_RUL <= 1.25 at each origin] + [Oxford-prior (a) beats linear extrapolation at each origin]."""
    n = len(passed) // 2
    ratio_ok, beats_linear = passed[:n], passed[n:]
    if all(ratio_ok):
        return "transfers"
    return "partly transfers" if (any(ratio_ok) or all(beats_linear)) else "does not transfer"


def within_soh_verdict(
    nested_rmse_pp: Mapping[str, float],
    baseline_rmse_pp: Mapping[str, float],
    nested_pooled_pp: float,
    baseline_pooled_pp: float,
    min_cells: int = config.WITHIN_MIN_CELLS_BETTER,
) -> dict:
    """Test 1: works if pooled nested RMSE < baseline and the nested model wins in >= min_cells held-out cells."""
    wins = sum(nested_rmse_pp[c] < baseline_rmse_pp[c] for c in nested_rmse_pp)
    n = len(nested_rmse_pp)
    works = nested_pooled_pp < baseline_pooled_pp and wins >= min_cells
    # One-sided exact sign test: P(at least `wins` wins out of n if each cell were a coin flip).
    return {
        "verdict": "works" if works else "does not work",
        "cells_better": int(wins),
        "n_cells": n,
        "sign_test_p_one_sided": float(binom.sf(wins - 1, n, 0.5)),
        "nested_pooled_rmse_pp": nested_pooled_pp,
        "baseline_pooled_rmse_pp": baseline_pooled_pp,
    }


# ---- Charge-rate follow-up (docs/cs2_charge_rate_design.md)


def cross_curve_loco(
    train_by_key: Mapping[Hashable, pd.DataFrame],
    test_by_key: Mapping[Hashable, pd.DataFrame],
    feature_columns: Sequence[str],
    alphas: Sequence[float],
) -> tuple[pd.DataFrame, dict]:
    """Leave-one-cell-out where the held-out cell is predicted from another curve type (e.g. another charge rate).

    The configuration is chosen by inner leave-one-cell-out on the other cells' training curves only.
    """
    held_out, choices = [], {}
    for cell in sorted(next(iter(train_by_key.values()))["cell"].unique()):
        train = {k: t[t["cell"] != cell] for k, t in train_by_key.items()}
        key, _, alpha, inner_rmse = select_configuration(train, {"window": list(feature_columns)}, alphas)
        test = test_by_key[key][test_by_key[key]["cell"] == cell]
        held_out.append(
            test[["cell", "cycle_number", TARGET]].assign(
                estimate=predict_ridge(train[key], test, feature_columns, alpha)
            )
        )
        choices[cell] = {"key": list(key), "alpha": alpha, "inner_rmse_pp": inner_rmse}
    return pd.concat(held_out, ignore_index=True), choices


def excess_error_share(d: dict[str, np.ndarray]) -> float:
    """(RMSE_c - RMSE_w) / (RMSE_p - RMSE_w), pooled, from per-cell sums of squared errors on the same cycles."""
    c, p, w = (np.sqrt(d[f"sse_{arm}"].sum() / d["n"].sum()) for arm in "cpw")
    if p <= w:
        raise ValueError("the reference transfer has no excess error, so its share is undefined")
    return float((c - w) / (p - w))


def decide_charge_rate(passed: list[bool]) -> str:
    """passed = [R_C <= F, E <= 0.5]."""
    explains, half_gone = passed
    if explains:
        return "charge rate explains the failure"
    return "charge rate explains part of the failure" if half_gone else "not explained by charge rate"


def decide_rate_control(passed: list[bool]) -> str:
    """passed = [K <= F]."""
    return "a rate change alone does not break the model" if passed[0] else "a rate change alone breaks the model"
