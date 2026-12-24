import numpy as np
import pandas as pd
import pytest
import scipy.io

from src.battery.ingest import build_tables, load_mat, run_ingest, validate_checkpoints, validate_curves


def _curve(sign: float, capacity_mAh: float) -> dict:
    n = 50
    return {
        "t": 738000.0 + np.arange(n) / 86400.0,  # MATLAB datenum days, 1 s apart
        "v": np.linspace(2.7, 4.2, n)[:: int(sign)],
        "q": sign * np.linspace(0.0, capacity_mAh, n),
        "T": np.full(n, 40.0),
    }


def _write_mat(path, capacity_mAh: float = 700.0, cycle_fields=("cyc0000", "cyc0100")) -> None:
    checkpoint = {
        "C1ch": _curve(1, capacity_mAh),
        "C1dc": _curve(-1, capacity_mAh),
        "OCVch": _curve(1, capacity_mAh),
        "OCVdc": _curve(-1, capacity_mAh),
    }
    scipy.io.savemat(path, {"Cell1": {field: checkpoint for field in cycle_fields}})


def test_round_trip_on_synthetic_mat(tmp_path):
    _write_mat(tmp_path / "synthetic.mat")
    checkpoints, curves = run_ingest(tmp_path / "synthetic.mat", tmp_path / "out")
    assert list(checkpoints["cycle_number"]) == [0, 100]
    assert checkpoints["capacity_mAh"].tolist() == pytest.approx([700.0, 700.0])
    assert checkpoints["soh_percent"].iloc[0] == pytest.approx(100 * 700 / 740)
    assert set(curves["curve_type"]) == {"C1ch", "C1dc", "OCVch", "OCVdc"}
    assert curves["t_s"].min() == 0.0
    assert (tmp_path / "out" / "curves.parquet").exists()


def test_capacity_above_physical_range_is_rejected(tmp_path):
    _write_mat(tmp_path / "bad.mat", capacity_mAh=900.0)
    checkpoints, _ = build_tables(load_mat(tmp_path / "bad.mat"))
    with pytest.raises(ValueError, match="capacity outside"):
        validate_checkpoints(checkpoints)


def test_non_increasing_cycle_numbers_are_rejected():
    checkpoints = pd.DataFrame(
        {"cell": ["Cell1"] * 3, "cycle_number": [0, 200, 100], "capacity_mAh": [730.0, 720.0, 710.0]}
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        validate_checkpoints(checkpoints)


def test_zero_capacity_is_rejected():
    checkpoints = pd.DataFrame({"cell": ["Cell1"], "cycle_number": [0], "capacity_mAh": [0.0]})
    with pytest.raises(ValueError, match="capacity outside"):
        validate_checkpoints(checkpoints)


def test_voltage_outside_range_is_rejected():
    curves = pd.DataFrame({"voltage_V": [3.7, 4.6], "charge_mAh": [0.0, 1.0]})
    with pytest.raises(ValueError, match="voltage samples outside"):
        validate_curves(curves)


def test_missing_values_are_rejected():
    curves = pd.DataFrame({"voltage_V": [3.7, np.nan], "charge_mAh": [0.0, 1.0]})
    with pytest.raises(ValueError, match="NaN"):
        validate_curves(curves)
