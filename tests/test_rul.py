import numpy as np
import pandas as pd
import pytest

from src.battery import rul
from src.battery.report import coverage_lower_bound, coverage_upper_bound
from src.battery.rul import (
    eol_bracket,
    eol_crossing_cycle,
    eol_from_curves,
    estimated_soh_history,
    evaluate_rul,
    fit_power_law,
    linear_extrapolation_eol,
)


def test_crossing_is_interpolated_between_checkpoints():
    cycles = np.array([0, 100, 200, 300])
    soh = np.array([100.0, 90.0, 82.0, 78.0])
    # 82 -> 78 between cycles 200 and 300 crosses 80 halfway.
    assert eol_crossing_cycle(cycles, soh, 80.0) == pytest.approx(250.0)


def test_first_crossing_counts_even_if_soh_recovers():
    cycles = np.array([0, 100, 200, 300])
    soh = np.array([90.0, 79.0, 85.0, 70.0])
    assert eol_crossing_cycle(cycles, soh, 80.0) == pytest.approx(100 * 10 / 11)


def test_never_crossing_is_censored():
    assert eol_crossing_cycle(np.array([0, 100]), np.array([99.0, 81.0]), 80.0) is None


def test_linear_extrapolation_hits_threshold():
    cycles = np.array([0.0, 1000.0, 2000.0])
    assert linear_extrapolation_eol(cycles, 100.0 - 0.005 * cycles, 80.0) == pytest.approx(4000.0)
    assert linear_extrapolation_eol(cycles, np.full(3, 95.0), 80.0) == np.inf


def test_power_law_fit_and_inverse_recover_known_curve():
    cycles = np.arange(0, 5001, 100)
    soh = 99.0 * (1.0 - 3e-4 * cycles**0.75)
    a, b = fit_power_law(cycles, soh)
    assert (a, b) == pytest.approx((3e-4, 0.75), rel=1e-3)
    expected_eol = ((1.0 - 80.0 / 99.0) / 3e-4) ** (1 / 0.75)
    grid = np.arange(0.0, 30000.0, 25.0)
    curves = np.vstack([99.0 * (1.0 - a * grid**b), 99.0 * (1.0 + 1e-4 * grid**0.7)])
    eol = eol_from_curves(grid, curves, 80.0, start_cycle=1000)
    assert eol[0] == pytest.approx(expected_eol, rel=1e-3)
    assert eol[1] == np.inf  # a curve that rises never reaches EOL


def _checkpoints() -> pd.DataFrame:
    rows = []
    for cell, (rate, exponent) in enumerate([(4e-4, 0.75), (3e-4, 0.75), (2e-4, 0.78), (5e-4, 0.72)], start=1):
        cycles = np.arange(0, 6001, 100)
        # Cell3 fades slowly and never reaches 80 % within 6000 cycles: it is censored.
        rows += [
            {"cell": f"Cell{cell}", "cycle_number": c, "soh_percent": 99.0 * (1 - rate * c**exponent)} for c in cycles
        ]
    return pd.DataFrame(rows)


def test_censored_cell_is_scored_only_as_beyond_last_observed():
    checkpoints = _checkpoints()
    rows, _ = evaluate_rul(checkpoints, thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0)
    censored = [r for r in rows if r["cell"] == "Cell3"]
    assert censored and all(r["censored"] and r["actual_eol_cycle"] is None for r in censored)
    assert all("abs_error_cycles" not in r and "interval_covers_actual" not in r for r in censored)
    assert all(isinstance(r["predicted_beyond_last_observed"], bool) for r in censored)
    observed = [r for r in rows if r["cell"] == "Cell1"]
    assert all(not r["censored"] and r["abs_error_cycles"] is not None for r in observed)


def test_rul_prior_ignores_held_out_cell():
    checkpoints = _checkpoints()
    rows, _ = evaluate_rul(checkpoints, thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0)
    # Change Cell1's late history (after the forecast origin): its forecast must not change.
    changed = checkpoints.copy()
    late = (changed["cell"] == "Cell1") & (changed["cycle_number"] > 1000)
    changed.loc[late, "soh_percent"] -= 5.0
    changed_rows, _ = evaluate_rul(changed, thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0)
    # Covers every model, including the GP: its kernel comes from the other cells and it is
    # conditioned only on Cell1's checkpoints up to the forecast origin.
    pick = lambda rs: [
        (r["method"], r["predicted_eol_cycle"], r.get("interval_low_cycle"), r.get("interval_high_cycle"))
        for r in rs
        if r["cell"] == "Cell1"
    ]
    assert {m for m, *_ in pick(rows)} == {
        "linear_extrapolation",
        "power_law_prior",
        "sqrt_linear_prior",
        "power_law_gp",
    }
    assert pick(rows) == pick(changed_rows)


def test_gp_kernel_uses_training_residuals_only_up_to_horizon(monkeypatch):
    train = _checkpoints()
    # Hold the full-history exponents fixed so that only the residuals can carry late data.
    monkeypatch.setattr(rul, "fit_power_law", lambda cycles, soh: (1e-3, 0.75))
    changed = train.copy()
    changed.loc[changed["cycle_number"] > 1000, "soh_percent"] -= 5.0
    assert str(rul.residual_gp_kernel(train, 1000)) == str(rul.residual_gp_kernel(changed, 1000))
    assert str(rul.residual_gp_kernel(train, 3000)) != str(rul.residual_gp_kernel(changed, 3000))


def test_estimated_history_uses_only_held_out_predictions():
    predictions = pd.DataFrame(
        {
            "cell": ["Cell2", "Cell1", "Cell1"],
            "cycle_number": [0, 100, 0],
            "soh_percent": [99.0, 95.0, 98.0],
            "nested_ridge_m3": [98.5, 94.0, 97.5],
        }
    )
    history = estimated_soh_history(predictions, "nested_ridge_m3")
    assert history.values.tolist() == [["Cell1", 0, 97.5], ["Cell1", 100, 94.0], ["Cell2", 0, 98.5]]


def test_estimated_history_feeds_forecaster_not_truth():
    checkpoints = _checkpoints()
    # An estimated history offset by -1 pp must change forecasts but leave the true EOL untouched.
    estimated = checkpoints.assign(soh_percent=checkpoints["soh_percent"] - 1.0)
    rows, _ = evaluate_rul(checkpoints, thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0)
    est_rows, _ = evaluate_rul(
        checkpoints, estimated, "estimated", thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0
    )
    assert [r["actual_eol_cycle"] for r in rows] == [r["actual_eol_cycle"] for r in est_rows]
    assert all(r["history"] == "estimated" for r in est_rows)
    assert [r["predicted_eol_cycle"] for r in rows] != [r["predicted_eol_cycle"] for r in est_rows]


def test_bracket_reports_gap_around_crossing():
    cycles = np.array([0, 100, 300, 400])
    soh = np.array([95.0, 85.0, 70.0, 65.0])
    assert eol_bracket(cycles, soh, 80.0) == (100.0, 300.0)
    assert eol_bracket(cycles, soh, 60.0) is None


def test_error_reported_against_eol_and_remaining_life():
    checkpoints = _checkpoints()
    rows, _ = evaluate_rul(checkpoints, thresholds_percent=(80.0,), horizons_cycles=(1000,), n_draws=200, seed=0)
    row = next(r for r in rows if r["cell"] == "Cell1" and r["method"] == "linear_extrapolation")
    assert row["abs_error_percent_of_eol"] == pytest.approx(100 * row["abs_error_cycles"] / row["actual_eol_cycle"])
    assert row["abs_error_percent_of_remaining"] == pytest.approx(
        100 * row["abs_error_cycles"] / (row["actual_eol_cycle"] - 1000)
    )


def test_coverage_lower_bound_for_small_samples():
    # 8 of 8 covered: one-sided 95 % exact bound is 0.05 ** (1 / 8), about 69 %.
    assert coverage_lower_bound(8, 8) == pytest.approx(0.05 ** (1 / 8))
    assert coverage_lower_bound(0, 8) == 0.0
    # 0 of 8 covered: the upper bound is 1 - 0.05 ** (1 / 8), about 31 %; by symmetry with the lower bound.
    assert coverage_upper_bound(0, 8) == pytest.approx(1 - 0.05 ** (1 / 8))
    assert coverage_upper_bound(2, 8) == pytest.approx(1 - coverage_lower_bound(6, 8))
    assert coverage_upper_bound(8, 8) == 1.0
