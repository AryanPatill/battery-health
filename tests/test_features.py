import numpy as np
import pandas as pd
import pytest

from src.battery.features import TEMPERATURE_COLUMN, build_features, window_features

PLATEAU_V = 3.75


def _charge_with_plateau(voltage_V: np.ndarray) -> np.ndarray:
    # Linear background plus a 200 mAh step centred on PLATEAU_V: dQ/dV peaks exactly there.
    return 100.0 * (voltage_V - 3.5) + 200.0 / (1.0 + np.exp(-(voltage_V - PLATEAU_V) / 0.01))


def _synthetic_curve(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    true_V = np.arange(3.5, 4.0, 0.0001)
    # 0.05 mV noise makes measured voltage non-monotonic, as in the real pseudo-OCV data.
    measured_V = true_V + np.random.default_rng(seed).normal(0.0, 0.00005, true_V.size)
    # Temperature rises linearly with voltage, so the window mean has a known value.
    temperature_degC = 30.0 + 20.0 * (true_V - 3.5)
    return measured_V, _charge_with_plateau(true_V), temperature_degC


def test_peak_found_at_plateau_voltage():
    features = window_features(*_synthetic_curve())
    assert features["ic_peak_voltage_V"] == pytest.approx(PLATEAU_V, abs=0.004)
    # Peak of a logistic step of height 200 mAh and scale 10 mV is 200 / (4 * 0.01) + 100 mAh/V.
    assert features["ic_peak_height_mAh_per_V"] == pytest.approx(5100.0, rel=0.1)


def test_window_charge_matches_analytic_value():
    expected_mAh = float(np.diff(_charge_with_plateau(np.array([3.6, 3.9])))[0])
    assert window_features(*_synthetic_curve())["window_charge_mAh"] == pytest.approx(expected_mAh, abs=0.5)


def test_window_temperature_is_mean_inside_window():
    # Mean of the linear ramp over 3.6-3.9 V is its value at 3.75 V.
    assert window_features(*_synthetic_curve())[TEMPERATURE_COLUMN] == pytest.approx(35.0, abs=0.01)


def test_curve_not_covering_window_is_rejected():
    voltage_V, charge_mAh, temperature_degC = _synthetic_curve()
    keep = voltage_V < 3.8
    with pytest.raises(ValueError, match="does not cover window"):
        window_features(voltage_V[keep], charge_mAh[keep], temperature_degC[keep])


def _curves_table() -> pd.DataFrame:
    voltage_V, charge_mAh, temperature_degC = _synthetic_curve()
    return pd.DataFrame(
        {
            "cell": "Cell1",
            "cycle_number": 0,
            "curve_type": "OCVch",
            "voltage_V": voltage_V,
            "charge_mAh": charge_mAh,
            "temperature_degC": temperature_degC,
        }
    )


def test_features_are_deterministic():
    curves = _curves_table()
    windows = [(3.6, 3.9), (3.7, 3.8)]
    pd.testing.assert_frame_equal(build_features(curves, windows), build_features(curves.copy(), windows))


def test_multi_window_table_matches_single_window_call():
    table = build_features(_curves_table(), [(3.6, 3.9), (3.7, 3.85)])
    row = table[(table["window_start_V"] == 3.7) & (table["window_end_V"] == 3.85)].iloc[0]
    single = window_features(*_synthetic_curve(), window_V=(3.7, 3.85))
    assert {k: row[k] for k in single} == pytest.approx(single)
