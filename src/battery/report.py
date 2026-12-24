"""Markdown tables generated from results.json, so documented numbers come from the pipeline."""

import numpy as np
import pandas as pd
from scipy.stats import beta


def _coverage_fields(observed: pd.DataFrame, prefix: str) -> dict:
    covers = observed[f"{prefix}_covers_actual"].dropna() if f"{prefix}_covers_actual" in observed else []
    if not len(covers):
        return {}
    # An unbounded upper end (forecast never crossing) counts as an infinite width.
    widths = observed[f"{prefix}_high_cycle"].astype(float).fillna(np.inf) - observed[f"{prefix}_low_cycle"].astype(
        float
    )
    return {
        f"n_{prefix}_covers": int(covers.sum()),
        f"{prefix}_coverage_lower_bound_95": coverage_lower_bound(int(covers.sum()), len(covers)),
        f"{prefix}_coverage_upper_bound_95": coverage_upper_bound(int(covers.sum()), len(covers)),
        f"median_{prefix}_width_cycles": float(np.median(widths)),
    }


def summarise_rul(rows: list[dict]) -> list[dict]:
    """Per (history, method, threshold, horizon): error over uncensored cells, coverage, censored checks."""
    frame = pd.DataFrame(rows)
    summary = []
    keys = ["history", "method", "threshold_percent", "horizon_cycles"]
    for (history, method, threshold, horizon), group in frame.groupby(keys, sort=True):
        observed, censored = group[~group["censored"]], group[group["censored"]]
        entry = {
            "history": history,
            "method": method,
            "threshold_percent": threshold,
            "horizon_cycles": int(horizon),
            "n_uncensored": int(len(observed)),
            # A forecast that never crosses has no finite error; it is counted, not averaged.
            "n_no_crossing_predicted": int(observed["predicted_eol_cycle"].isna().sum()),
            "mae_cycles": float(observed["abs_error_cycles"].mean()),
            "mean_abs_error_percent_of_eol": float(observed["abs_error_percent_of_eol"].mean()),
            "mean_abs_error_percent_of_remaining": float(observed["abs_error_percent_of_remaining"].mean()),
            "n_truth_interpolated_across_gap": int(observed["eol_interpolated_across_gap"].sum()),
            "n_censored": int(len(censored)),
            "n_censored_predicted_beyond_last": int(censored["predicted_beyond_last_observed"].sum()),
            **_coverage_fields(observed, "interval"),
            **_coverage_fields(observed, "interval50"),
        }
        summary.append(entry)
    return summary


def coverage_lower_bound(n_covered: int, n_total: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) lower bound on the true coverage rate."""
    return 0.0 if n_covered == 0 else float(beta.ppf(1.0 - confidence, n_covered, n_total - n_covered + 1))


def coverage_upper_bound(n_covered: int, n_total: int, confidence: float = 0.95) -> float:
    """One-sided exact (Clopper-Pearson) upper bound on the true coverage rate."""
    return 1.0 if n_covered == n_total else float(beta.ppf(confidence, n_covered + 1, n_total - n_covered))


def _fmt(value, digits: int = 0) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def _table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _choice_rows(choices: dict) -> list[list[str]]:
    return [
        [
            cell,
            f"{c['key'][0]:.2f}-{c['key'][1]:.2f}",
            str(c["key"][2]),
            c["feature_set"],
            _fmt(c["alpha"], 2),
            _fmt(c["inner_rmse_pp"], 3),
        ]
        for cell, c in choices.items()
    ]


def _soh_section(results: dict) -> str:
    fixed = results["soh_fixed_window"]["metrics"]
    models = [
        ("cycle_number_linear", fixed),
        ("window_features_ridge", fixed),
        ("window_features_temperature_ridge", fixed),
        ("nested_ridge", results["soh_nested"]["metrics"]),
        ("nested_ridge_m3", results["soh_nested_m3"]["metrics"]),
    ]
    header = ["Held-out cell", "n"] + [f"{name} RMSE / MAE" for name, _ in models]
    rows = []
    for cell in [*fixed["cycle_number_linear"]["per_cell"], "pooled"]:
        cells = []
        for name, source in models:
            m = source[name]["pooled"] if cell == "pooled" else source[name]["per_cell"][cell]
            cells.append(f"{m['rmse_pp']:.3f} / {m['mae_pp']:.3f}")
        n = fixed["cycle_number_linear"]["pooled" if cell == "pooled" else "per_cell"]
        n = n["n"] if cell == "pooled" else n[cell]["n"]
        rows.append([cell, str(n), *cells])
    w = results["soh_fixed_window"]["window_V"]
    choice_header = ["Held-out cell", "Window (V)", "Smoothing (points)", "Feature set", "Alpha", "Inner RMSE (pp)"]
    return "\n\n".join(
        [
            "## SOH estimation, leave-one-cell-out (SOH percentage points)",
            f"Fixed-window models use {w[0]}-{w[1]} V and alpha = {results['soh_fixed_window']['alpha']:g} (chosen in M1 "
            "with all cells in view). `nested_ridge` (M2) picks window and alpha per fold by inner leave-one-cell-out "
            "on the 7 training cells, with 11-point smoothing and the three window features. `nested_ridge_m3` also "
            "chooses the smoothing width (11/21/41 points) and whether to add window temperature. Its candidate grid "
            "was designed with all cells in view, so it is less optimistic than the fixed window but not leak-free.",
            _table(header, rows),
            "### M3 nested choices per outer fold (headline model)",
            _table(choice_header, _choice_rows(results["soh_nested_m3"]["choices"])),
            "### M2 nested choices per outer fold",
            _table(choice_header, _choice_rows(results["soh_nested"]["choices"])),
        ]
    )


def _robustness_section(results: dict) -> str:
    frame = pd.DataFrame(results["window_robustness"]).sort_values("rmse_pp")
    rows = [
        [
            f"{r.start_V:.2f}-{r.end_V:.2f}",
            f"{r.width_V:.2f}",
            f"{r.rmse_pp:.3f}",
            f"{r.mae_pp:.3f}",
            f"{r.rmse_with_temperature_pp:.3f}",
        ]
        for r in frame.itertuples()
    ]
    return "\n\n".join(
        [
            "## Window robustness (exploratory: every window evaluated leave-one-cell-out on all 8 cells, alpha = 1, 11-point smoothing)",
            "Each row's error is a held-out error for that window, but picking the best row uses all 8 cells.",
            _table(["Window (V)", "Width (V)", "RMSE (pp)", "MAE (pp)", "RMSE with temperature (pp)"], rows),
        ]
    )


def _temperature_section(results: dict) -> str:
    temperature = results["temperature"]
    rows = [
        [name, str(m["n"]), f"{m['rmse_pp']:.3f}", f"{m['mae_pp']:.3f}", f"{m['bias_pp']:+.3f}"]
        for name, m in temperature["cold_checkpoints"].items()
    ]
    fault_rows = [
        [
            r["cell"],
            str(r["cycle_number"]),
            f"{r['soh_percent']:.2f}",
            f"{r['window_features_ridge']:.2f}",
            f"{r['window_features_temperature_ridge']:.2f}",
        ]
        for r in temperature["sensor_fault_checkpoints"]
    ]
    return "\n\n".join(
        [
            f"## Temperature: the {temperature['n_cold']} off-setpoint pseudo-OCV checkpoints",
            _table(["Model", "n", "RMSE (pp)", "MAE (pp)", "Mean error (pp)"], rows),
            "Sensor-fault checkpoints (temperature feature imputed with the training-cell median):",
            _table(["Cell", "Cycle", "Measured SOH (%)", "Ridge (%)", "Ridge + temperature (%)"], fault_rows),
        ]
    )


def _quality_section(results: dict) -> str:
    rows = [
        [r["cell"], str(r["cycle_number"]), r["issue"], _fmt(r["value"], 2), r["action"]]
        for r in results["data_quality"]
    ]
    rules = sorted({(r["issue"], r["rule"]) for r in results["data_quality"]})
    return "\n\n".join(
        [
            "## Data-quality flags (no checkpoint is removed)",
            "\n".join(f"- `{issue}`: {rule}" for issue, rule in rules),
            _table(["Cell", "Cycle", "Issue", "Value (degC or mAh)", "Action"], rows),
        ]
    )


def _coverage_cell(s: dict, prefix: str) -> str:
    key = f"n_{prefix}_covers"
    if key not in s:
        return "-"
    return (
        f"{s[key]} / {s['n_uncensored']} ({100 * s[f'{prefix}_coverage_lower_bound_95']:.0f}"
        f"-{100 * s[f'{prefix}_coverage_upper_bound_95']:.0f} %)"
    )


def _history_comparison_rows(summary: list[dict]) -> list[list[str]]:
    by_key = {(s["history"], s["method"], s["threshold_percent"], s["horizon_cycles"]): s for s in summary}
    rows = []
    for (history, method, threshold, horizon), measured in by_key.items():
        estimated = by_key.get(("estimated", method, threshold, horizon))
        if history != "measured" or estimated is None:
            continue
        increase = estimated["mae_cycles"] - measured["mae_cycles"]
        rows.append(
            [
                method,
                f"{threshold:g}",
                str(horizon),
                _fmt(measured["mae_cycles"]),
                _fmt(estimated["mae_cycles"]),
                f"{increase:+.0f}",
                f"{100 * increase / measured['mae_cycles']:+.0f}",
            ]
        )
    return rows


def _rul_section(results: dict) -> str:
    summary_rows = [
        [
            s["history"],
            s["method"],
            f"{s['threshold_percent']:g}",
            str(s["horizon_cycles"]),
            str(s["n_uncensored"]),
            _fmt(s["mae_cycles"]),
            _fmt(s["mean_abs_error_percent_of_eol"], 1),
            _fmt(s["mean_abs_error_percent_of_remaining"], 1),
            str(s["n_no_crossing_predicted"]),
            _coverage_cell(s, "interval"),
            _fmt(s.get("median_interval_width_cycles")),
            _coverage_cell(s, "interval50"),
            _fmt(s.get("median_interval50_width_cycles")),
            str(s["n_truth_interpolated_across_gap"]),
            f"{s['n_censored_predicted_beyond_last']} / {s['n_censored']}",
        ]
        for s in results["rul"]["summary"]
    ]
    detail_rows = [
        [
            r["history"],
            r["cell"],
            f"{r['threshold_percent']:g}",
            str(r["horizon_cycles"]),
            r["method"],
            _fmt(r["predicted_eol_cycle"]),
            f"{_fmt(r.get('interval_low_cycle'))}-{_fmt(r.get('interval_high_cycle'))}"
            if "interval_low_cycle" in r
            else "-",
            "censored" if r["censored"] else _fmt(r["actual_eol_cycle"]),
            _fmt(r.get("abs_error_cycles")),
            _fmt(r.get("abs_error_percent_of_remaining"), 1),
            "-"
            if r["censored"]
            else f"{r['eol_bracket_cycles'][0]:.0f}-{r['eol_bracket_cycles'][1]:.0f}"
            + (" (gap)" if r["eol_interpolated_across_gap"] else ""),
            _fmt(r.get("interval_covers_actual")),
            _fmt(r.get("interval50_covers_actual")),
            _fmt(r.get("predicted_beyond_last_observed"))
            + (f" (last {r['last_observed_cycle']})" if r["censored"] else ""),
        ]
        for r in results["rul"]["rows"]
    ]
    return "\n\n".join(
        [
            "## RUL: cycle at which SOH first falls below the EOL threshold",
            "Leave-one-cell-out. Forecasts use only the held-out cell's checkpoints up to the horizon. Priors and the GP "
            "kernel come from the other 7 cells' measured SOH. History `measured`: the held-out cell's measured 1C SOH. "
            "History `estimated`: its M3 nested window-feature SOH estimates (held-out predictions); the true EOL is "
            "always from measured SOH. Intervals: 5th-95th (90 %) and 25th-75th (50 %) percentiles of 2000 Monte Carlo "
            "draws. Censored cells never reach the threshold in the data and are only checked for whether the forecast "
            "lies beyond the last observed cycle.",
            "Errors are given as % of the true EOL cycle and as % of the true remaining life (EOL minus horizon). "
            "Coverage is shown with its exact binomial lower and upper bounds (each one-sided 95 %); with 8 cells even 8 / 8 cannot show "
            "calibration. The three horizons reuse the same cells, so their counts are not pooled. 'Truth across gap': "
            "true EOL interpolated between checkpoints more than 100 cycles apart. The comparison is descriptive: no "
            "model is selected on these test cells.",
            "### Priors per outer fold (from the 7 training cells)",
            _table(
                ["Held-out cell", "Power-law b mean", "b sd", "sqrt+linear c mean (1/cycle)", "c sd"],
                [
                    [cell, f"{p['b_mean']:.3f}", f"{p['b_sd']:.3f}", f"{p['c_mean']:.2e}", f"{p['c_sd']:.2e}"]
                    for cell, p in results["rul"]["fold_priors"].items()
                ],
            ),
            "GP kernel per fold and forecast origin, fitted on the training cells' residuals around prior-b fits "
            "to their own checkpoints up to that origin (the same kind of residual (c) conditions on):",
            _table(
                ["Held-out cell", "Horizon", "GP kernel"],
                [
                    [cell, horizon, kernel]
                    for cell, p in results["rul"]["fold_priors"].items()
                    for horizon, kernel in p["gp_kernel_by_horizon"].items()
                ],
            ),
            "### Summary",
            _table(
                [
                    "History",
                    "Method",
                    "EOL (%)",
                    "Horizon",
                    "n uncensored",
                    "MAE (cycles)",
                    "Mean abs error (% of EOL)",
                    "Mean abs error (% of remaining life)",
                    "No crossing predicted",
                    "90 % covers (bounds)",
                    "Median 90 % width (cycles)",
                    "50 % covers (bounds)",
                    "Median 50 % width (cycles)",
                    "Truth across gap",
                    "Censored: predicted beyond last",
                ],
                summary_rows,
            ),
            "### Estimated vs measured SOH history (uncensored cells)",
            _table(
                [
                    "Method",
                    "EOL (%)",
                    "Horizon",
                    "MAE measured (cycles)",
                    "MAE estimated (cycles)",
                    "Increase (cycles)",
                    "Increase (%)",
                ],
                _history_comparison_rows(results["rul"]["summary"]),
            ),
            "### Per cell",
            _table(
                [
                    "History",
                    "Cell",
                    "EOL (%)",
                    "Horizon",
                    "Method",
                    "Predicted",
                    "90 % interval",
                    "Actual",
                    "Abs error (cycles)",
                    "Abs error (% of remaining life)",
                    "Truth bracket (cycles)",
                    "90 % covered",
                    "50 % covered",
                    "Beyond last observed",
                ],
                detail_rows,
            ),
        ]
    )


def render_markdown(results: dict) -> str:
    """All result tables as one Markdown document."""
    return (
        "\n\n".join(
            [
                "# Results tables",
                "Generated by `python -m scripts.run_pipeline` from "
                "`data/processed/results.json`. Do not edit by hand.",
                _soh_section(results),
                _robustness_section(results),
                _temperature_section(results),
                _quality_section(results),
                _rul_section(results),
            ]
        )
        + "\n"
    )
