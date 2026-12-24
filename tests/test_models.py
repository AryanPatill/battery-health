import numpy as np
import pandas as pd
import pytest

from src.battery.models import (
    FEATURE_SETS_WITH_TEMPERATURE,
    error_metrics,
    evaluate_loco,
    evaluate_nested_loco,
    loco_splits,
)


def _synthetic_dataset(n_cells: int = 8, n_checkpoints: int = 10) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for cell in range(1, n_cells + 1):
        fade_rate = rng.uniform(0.002, 0.004)
        for k in range(n_checkpoints):
            soh = 100.0 - fade_rate * 100 * k
            rows.append(
                {
                    "cell": f"Cell{cell}",
                    "cycle_number": 100 * k,
                    "soh_percent": soh,
                    "window_charge_mAh": 2.0 * soh + rng.normal(0, 0.1),
                    "ic_peak_height_mAh_per_V": 40.0 * soh,
                    "ic_peak_voltage_V": 3.75,
                    "window_temperature_mean_degC": 40.0,
                }
            )
    return pd.DataFrame(rows)


def test_loco_split_never_trains_on_held_out_cell():
    data = _synthetic_dataset()
    held_out = []
    for cell, train, test in loco_splits(data):
        held_out.append(cell)
        assert cell not in set(train["cell"])
        assert set(test["cell"]) == {cell}
        assert len(train) + len(test) == len(data)
    assert sorted(held_out) == sorted(data["cell"].unique())


def test_held_out_targets_do_not_affect_their_own_predictions():
    data = _synthetic_dataset()
    predictions, _ = evaluate_loco(data)
    corrupted = data.copy()
    corrupted.loc[corrupted["cell"] == "Cell3", "soh_percent"] += 50.0
    corrupted_predictions, _ = evaluate_loco(corrupted)
    is_cell3 = predictions["cell"] == "Cell3"
    for model in ("cycle_number_linear", "window_features_ridge", "window_features_temperature_ridge"):
        np.testing.assert_allclose(predictions.loc[is_cell3, model], corrupted_predictions.loc[is_cell3, model])


def test_ridge_recovers_soh_when_features_are_informative():
    _, metrics = evaluate_loco(_synthetic_dataset())
    assert metrics["window_features_ridge"]["pooled"]["rmse_pp"] < 1.0
    assert set(metrics["window_features_ridge"]["per_cell"]) == {f"Cell{i}" for i in range(1, 9)}


def test_error_metrics_in_percentage_points():
    metrics = error_metrics(np.array([90.0, 80.0]), np.array([93.0, 76.0]))
    assert metrics["rmse_pp"] == pytest.approx(np.sqrt((9 + 16) / 2))
    assert metrics["mae_pp"] == pytest.approx(3.5)


def _candidate_tables() -> dict:
    """Keys are (window start, window end, smoothing points), as in the pipeline."""
    informative = _synthetic_dataset()
    rng = np.random.default_rng(2)
    # Same window with a different smoothing width: the features carry extra noise.
    smoother = informative.copy()
    smoother["window_charge_mAh"] += rng.normal(0.0, 2.0, len(smoother))
    smoother["ic_peak_height_mAh_per_V"] += rng.normal(0.0, 40.0, len(smoother))
    # Second window: features are pure noise, so inner selection should reject it.
    noise = informative.copy()
    for column in ("window_charge_mAh", "ic_peak_height_mAh_per_V", "ic_peak_voltage_V"):
        noise[column] = rng.normal(0.0, 1.0, len(noise))
    return {(3.6, 3.9, 11): informative, (3.6, 3.9, 41): smoother, (3.8, 4.0, 11): noise}


def test_nested_selection_picks_informative_window_and_smoothing():
    _, _, choices = evaluate_nested_loco(_candidate_tables(), alphas=(0.1, 1.0))
    assert all(choice["key"] == [3.6, 3.9, 11] for choice in choices.values())


def test_nested_selection_never_uses_held_out_cell():
    tables = _candidate_tables()
    run = lambda t: evaluate_nested_loco(t, FEATURE_SETS_WITH_TEMPERATURE, alphas=(0.1, 1.0, 10.0))
    predictions, _, choices = run(tables)
    # Corrupt the held-out cell's targets and features in every window and smoothing width:
    # its chosen window, smoothing, feature set and alpha must not move.
    corrupted = {}
    for key, data in tables.items():
        data = data.copy()
        is_cell3 = data["cell"] == "Cell3"
        data.loc[is_cell3, "soh_percent"] += 50.0
        data.loc[is_cell3 & (data["cycle_number"] > 0), "window_charge_mAh"] *= -1.0
        data.loc[is_cell3, "window_temperature_mean_degC"] = 0.0
        corrupted[key] = data
    corrupted_predictions, _, corrupted_choices = run(corrupted)
    assert corrupted_choices["Cell3"] == choices["Cell3"]
    # Feature corruption changes Cell3's own predictions, so compare only the cycle-0 row, whose window
    # features were left untouched.
    # The synthetic temperature is constant, so it ties with the window-only set and the tie goes to "window".
    assert choices["Cell3"]["feature_set"] == "window"
    first = (predictions["cell"] == "Cell3") & (predictions["cycle_number"] == 0)
    np.testing.assert_allclose(predictions.loc[first, "nested_ridge"], corrupted_predictions.loc[first, "nested_ridge"])
