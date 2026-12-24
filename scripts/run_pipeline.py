"""End to end: ingest -> window features -> SOH (fixed, nested) -> robustness -> temperature -> RUL
(measured and estimated SOH history) -> outputs.

Run from the project root:  python -m scripts.run_pipeline
"""

import json

import pandas as pd

from src.battery import config
from src.battery.features import build_features
from src.battery.ingest import run_ingest
from src.battery.models import (
    DEFAULT_PREDICTORS,
    FEATURE_SETS,
    FEATURE_SETS_WITH_TEMPERATURE,
    TARGET,
    error_metrics,
    evaluate_loco,
    evaluate_nested_loco,
    predict_ridge,
)
from src.battery.plots import BLACK, BLUE, ORANGE, plot_rul_fan, plot_soh_loco, plot_window_robustness
from src.battery.quality import data_quality_table, mask_faulty_temperature
from src.battery.report import render_markdown, summarise_rul
from src.battery.rul import estimated_soh_history, evaluate_rul, fit_fold_prior, forecast_grid

# Chosen before the RUL results were computed: the fastest-fading (Cell4) and slowest-fading
# (Cell7) cells by the M1 data, to show both ends of the range.
FAN_CHART_CELLS = ["Cell4", "Cell7"]


KEY_COLUMNS = ["window_start_V", "window_end_V", "savgol_window_points"]


def modelling_tables(checkpoints: pd.DataFrame, features: pd.DataFrame) -> dict[tuple[float, float, int], pd.DataFrame]:
    """One modelling table (targets plus features) per (window start, window end, smoothing points)."""
    tables = {}
    for key, key_features in features.groupby(KEY_COLUMNS, sort=True):
        data = checkpoints.merge(
            key_features.drop(columns=KEY_COLUMNS), on=["cell", "cycle_number"], how="inner", validate="one_to_one"
        )
        if len(data) != len(checkpoints):
            raise ValueError(f"{key}: {len(checkpoints) - len(data)} checkpoints have no features")
        tables[(float(key[0]), float(key[1]), int(key[2]))] = data
    return tables


def window_robustness(tables: dict) -> list[dict]:
    rows = []
    for (start, end, _points), data in tables.items():
        _, metrics = evaluate_loco(
            data, {"ridge": predict_ridge, "ridge_temperature": DEFAULT_PREDICTORS["window_features_temperature_ridge"]}
        )
        pooled, with_temperature = metrics["ridge"]["pooled"], metrics["ridge_temperature"]["pooled"]
        rows.append(
            {
                "start_V": start,
                "end_V": end,
                "width_V": round(end - start, 3),
                "rmse_pp": pooled["rmse_pp"],
                "mae_pp": pooled["mae_pp"],
                "rmse_with_temperature_pp": with_temperature["rmse_pp"],
            }
        )
    return rows


def temperature_comparison(predictions: pd.DataFrame, quality: pd.DataFrame) -> dict:
    """Fixed-window ridge with and without the temperature feature on flagged checkpoints."""

    def flagged(issue: str) -> pd.DataFrame:
        keys = quality.loc[quality["issue"] == issue, ["cell", "cycle_number"]]
        return predictions.assign(cell=predictions["cell"].astype(str)).merge(keys, on=["cell", "cycle_number"])

    cold = flagged("ocv_test_off_setpoint")
    models = ["window_features_ridge", "window_features_temperature_ridge"]
    fault = flagged("temperature_sensor_fault")
    return {
        "n_cold": int(len(cold)),
        "cold_checkpoints": {m: error_metrics(cold[TARGET], cold[m]) for m in models},
        "sensor_fault_checkpoints": fault[["cell", "cycle_number", TARGET, *models]].to_dict("records"),
    }


def main() -> None:
    checkpoints, curves = run_ingest(config.RAW_MAT_PATH, config.PROCESSED_DIR)
    features = build_features(
        curves[curves["curve_type"] == "OCVch"], config.CANDIDATE_WINDOWS_V, config.SAVGOL_CANDIDATE_POINTS
    )
    del curves  # ~19 M rows; not needed after feature extraction
    reference_key = (*config.WINDOW_V, config.SAVGOL_WINDOW_POINTS)
    reference_features = features[(features[KEY_COLUMNS] == pd.Series(reference_key, index=KEY_COLUMNS)).all(axis=1)]
    quality = data_quality_table(checkpoints, reference_features)
    tables = modelling_tables(checkpoints, mask_faulty_temperature(features))
    default_smoothing = {k: d for k, d in tables.items() if k[2] == config.SAVGOL_WINDOW_POINTS}

    fixed_predictions, fixed_metrics = evaluate_loco(tables[reference_key])
    # M2 setup (11-point smoothing, window features only), kept for comparison with M3.
    nested_predictions, nested_metrics, nested_choices = evaluate_nested_loco(default_smoothing, FEATURE_SETS)
    # M3 headline: window, smoothing width, feature set (with or without temperature) and alpha per fold.
    m3_predictions, m3_metrics, m3_choices = evaluate_nested_loco(
        tables, FEATURE_SETS_WITH_TEMPERATURE, config.RIDGE_ALPHAS_M3, column="nested_ridge_m3"
    )
    robustness = window_robustness(default_smoothing)
    measured_rows, curves_kept = evaluate_rul(checkpoints, keep_curves_for=FAN_CHART_CELLS)
    # What a vehicle would have: the held-out cell's own SOH estimates, each from the fold that held it out.
    estimated_rows, _ = evaluate_rul(
        checkpoints, estimated_soh_history(m3_predictions, "nested_ridge_m3"), history_label="estimated"
    )
    rul_rows = measured_rows + estimated_rows
    fold_priors = {}
    for cell in sorted(checkpoints["cell"].astype(str).unique()):
        # Recomputed here (deterministic) so the priors each fold used are on record.
        train = checkpoints[checkpoints["cell"].astype(str) != cell]
        priors = {h: fit_fold_prior(train, h) for h in config.FORECAST_HORIZONS_CYCLES}
        first = priors[config.FORECAST_HORIZONS_CYCLES[0]]  # b and c priors do not depend on the horizon
        fold_priors[cell] = {
            "b_mean": first.b_mean,
            "b_sd": first.b_sd,
            "c_mean": first.c_mean,
            "c_sd": first.c_sd,
            "gp_kernel_by_horizon": {str(h): str(p.gp_kernel) for h, p in priors.items()},
        }

    results = {
        "dataset": "Oxford Battery Degradation Dataset 1",
        "n_cells": int(checkpoints["cell"].nunique()),
        "n_checkpoints": int(len(checkpoints)),
        "nominal_capacity_mAh": config.NOMINAL_CAPACITY_mAh,
        "smoothing": {
            "grid_step_V": config.GRID_STEP_V,
            "savgol_window_points": config.SAVGOL_WINDOW_POINTS,
            "savgol_polyorder": config.SAVGOL_POLYORDER,
        },
        "evaluation": "leave-one-cell-out, metrics on held-out predictions only, SOH percentage points",
        "soh_fixed_window": {"window_V": list(config.WINDOW_V), "alpha": config.RIDGE_ALPHA, "metrics": fixed_metrics},
        "soh_nested": {
            "candidate_windows_V": [list(w) for w in config.CANDIDATE_WINDOWS_V],
            "candidate_smoothing_points": [config.SAVGOL_WINDOW_POINTS],
            "feature_sets": FEATURE_SETS,
            "candidate_alphas": list(config.RIDGE_ALPHAS),
            "metrics": nested_metrics,
            "choices": nested_choices,
        },
        "soh_nested_m3": {
            "candidate_windows_V": [list(w) for w in config.CANDIDATE_WINDOWS_V],
            "candidate_smoothing_points": list(config.SAVGOL_CANDIDATE_POINTS),
            "feature_sets": FEATURE_SETS_WITH_TEMPERATURE,
            "candidate_alphas": list(config.RIDGE_ALPHAS_M3),
            "n_candidate_tables": len(tables),
            "metrics": m3_metrics,
            "choices": m3_choices,
        },
        "window_robustness": robustness,
        "temperature": temperature_comparison(fixed_predictions, quality),
        "data_quality": quality.astype(object).where(quality.notna(), None).to_dict("records"),  # NaN is not valid JSON
        "rul": {
            "thresholds_percent": list(config.EOL_THRESHOLDS_PERCENT),
            "horizons_cycles": list(config.FORECAST_HORIZONS_CYCLES),
            "n_draws": config.RUL_N_DRAWS,
            "interval_percentiles": list(config.RUL_INTERVAL_PERCENTILES),
            "interval50_percentiles": list(config.RUL_INNER_INTERVAL_PERCENTILES),
            "fold_priors": fold_priors,
            "rows": rul_rows,
            "summary": summarise_rul(rul_rows),
        },
    }
    results_path = config.PROCESSED_DIR / "results.json"
    results_path.write_text(json.dumps(results, indent=2, default=float))
    quality.to_csv(config.PROCESSED_DIR / "data_quality.csv", index=False)
    predictions = fixed_predictions.merge(nested_predictions.drop(columns=TARGET), on=["cell", "cycle_number"]).merge(
        m3_predictions.drop(columns=TARGET), on=["cell", "cycle_number"]
    )
    predictions.to_parquet(config.PROCESSED_DIR / "loco_predictions.parquet", index=False)
    # Tables are rendered from the file just written, so the docs show exactly what results.json holds.
    (config.PROJECT_ROOT / "docs" / "results_tables.md").write_text(
        render_markdown(json.loads(results_path.read_text()))
    )

    config.FIGURES_DIR.mkdir(exist_ok=True)
    plot_soh_loco(
        predictions,
        {
            TARGET: dict(color=BLACK, linestyle="-", label="Measured (1C discharge)"),
            "cycle_number_linear": dict(color=ORANGE, linestyle="--", label="Cycle-number linear baseline"),
            "nested_ridge_m3": dict(
                color=BLUE,
                linestyle="",
                marker="o",
                markersize=3,
                label="Ridge, configuration chosen inside each fold (M3)",
            ),
        },
        config.FIGURES_DIR / "soh_estimate_loco.png",
    )
    plot_window_robustness(pd.DataFrame(robustness), config.FIGURES_DIR / "window_robustness.png")
    plot_rul_fan(
        checkpoints.assign(cell=checkpoints["cell"].astype(str)),
        curves_kept,
        forecast_grid(),
        FAN_CHART_CELLS,
        "power_law_prior",
        config.FIGURES_DIR / "rul_fan_chart.png",
    )

    for name, metrics in [*fixed_metrics.items(), *nested_metrics.items(), *m3_metrics.items()]:
        pooled = metrics["pooled"]
        print(f"{name}: pooled RMSE {pooled['rmse_pp']:.3f} pp, MAE {pooled['mae_pp']:.3f} pp")


if __name__ == "__main__":
    main()
