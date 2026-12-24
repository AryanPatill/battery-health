"""Reader for the XJTU cells, on synthetic cycles with known answers."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.battery import config
from src.battery.ingest_xjtu import integrate_mAh, read_cycle


def cycle(description="2C charge and 1C discharge", end_V=2.5, counter_scale=1.0):
    """4 A for 20 min, a hold, a rest, then 2 A for 45 min: 1500 mAh out."""
    t_c, t_h, t_r, t_d = (
        np.linspace(0, 20, 1201),
        np.linspace(20.02, 25, 200),
        np.linspace(0, 5, 100),
        np.linspace(0, 45, 2701),
    )
    current = np.r_[np.full(1201, 4.0), np.linspace(3.5, 0.1, 200), np.zeros(100), np.full(2701, -2.0)]
    voltage = np.r_[np.linspace(3.5, 4.19, 1201), np.full(200, 4.2), np.full(100, 4.19), np.linspace(4.1, end_V, 2701)]
    counter = np.r_[np.linspace(0, 1.5, 1401), np.zeros(100), counter_scale * np.linspace(0, 1.5, 2701)]
    return SimpleNamespace(
        relative_time_min=np.r_[t_c, t_h, t_r, t_d],
        voltage_V=voltage,
        current_A=current,
        capacity_Ah=counter,
        temperature_C=np.full(len(current), 25.0),
        description=description,
    )


def test_capacity_and_constant_current_part():
    row, curve = read_cycle(cycle(), "B1-01", 1, 2, 1500.0)
    assert row["flag"] == ""
    assert row["capacity_mAh"] == pytest.approx(1500.0)
    assert row["integrated_mAh"] == pytest.approx(1500.0, abs=1e-6)
    assert row["cc_charge_mAh"] == pytest.approx(4000 * 20 / 60, rel=1e-3)
    assert curve["voltage_V"].max() < 4.2 and np.all(np.diff(curve["charge_mAh"]) > 0)


def test_bad_cycles_are_flagged_not_silently_used():
    assert "incomplete discharge" in read_cycle(cycle(end_V=3.2), "B1-01", 1, 2, 1500.0)[0]["flag"]
    assert "counter" in read_cycle(cycle(counter_scale=1.05), "B1-01", 1, 2, 1575.0)[0]["flag"]
    with pytest.raises(ValueError, match="unknown description"):
        read_cycle(cycle(description="something else"), "B1-01", 1, 2, 1500.0)


def test_integration_uses_minutes_and_amperes():
    assert integrate_mAh(np.array([0.0, 30.0, 60.0]), np.array([1.0, 1.0, 1.0]))[-1] == pytest.approx(1000.0)


def test_candidate_windows_stay_in_the_evaluation_span():
    low, high = config.XJTU_EVAL_SPAN_V
    assert len(config.XJTU_CANDIDATE_WINDOWS_V) == 22
    assert all(low <= a < b <= high for a, b in config.XJTU_CANDIDATE_WINDOWS_V)
