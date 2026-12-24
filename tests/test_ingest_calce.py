import numpy as np
import openpyxl
import pandas as pd
import pytest

from src.battery.ingest_calce import flag_cycles, ingest_cell, read_arbin_xlsx, read_tester_txt

TXT_HEADER = ["Time", "Status code", "Pgm step", "mV", "mA", "Temperature", "Discharge count", "Capacity"]


def _txt_rows(n_cycles: int, start_min: float = 0.0) -> list[list]:
    """Charge (10 CC samples at 550 mA to 4.2 V, 5 CV samples) then 120 discharge samples at -550 mA, 1 min apart."""
    rows, t = [], start_min
    for k in range(1, n_cycles + 1):
        for v in np.linspace(3500, 4200, 10):
            rows.append([t, 8, 1, round(v), 550, 23, k - 1, 0])
            t += 1
        for ma in (400, 300, 200, 100, 55):
            rows.append([t, 8, 1, 4204, ma, 23, k - 1, 0])
            t += 1
        for v in np.linspace(4100, 2700, 120):
            rows.append([t, 8, 2, round(v), -550, 24, k, 0])
            t += 1
    return rows


def _write_txt(path, rows) -> None:
    status = [rows[-1][0] + 0.02, 10, 0, 2950, 0, -20, 0, 0]  # tester status line, as at the end of real files
    lines = ["\t".join(TXT_HEADER) + "\t"] + ["\t".join(str(x) for x in r) + "\t" for r in [*rows, status]]
    path.write_text("\r\n".join(lines) + "\r\n")


def test_txt_units_sign_and_capacity(tmp_path):
    path = tmp_path / "CS2_9_1_5_10.txt"
    _write_txt(path, _txt_rows(2))
    meta, samples = read_tester_txt(path)
    assert meta["n_rows_dropped_status"] == 1 and samples["temperature_degC"].min() == 23  # -20 degC status row gone
    assert samples["t_s"].iloc[1] == pytest.approx(60.0)  # Time is minutes
    assert samples["voltage_V"].iloc[0] == pytest.approx(3.5)  # mV -> V
    assert samples["current_A"].iloc[0] == pytest.approx(0.55)  # mA -> A, positive = charge
    assert samples["current_A"].min() == pytest.approx(-0.55)
    cycles, curves = ingest_cell("CS2_9", [path])[:2]
    first = cycles.iloc[0]
    # 120 discharge samples each held 1 min at 0.55 A = 1.1 Ah, the rated capacity.
    assert first["discharge_capacity_Ah"] == pytest.approx(1.1)
    assert first["n_cc_samples"] == 10 and first["cc_end_V"] == pytest.approx(4.2)
    assert first["discharge_current_A"] == pytest.approx(0.55)
    cc = curves[(curves["cycle_number"] == 1) & (curves["phase"] == "CC")]
    assert cc["charge_Ah"].iloc[0] == 0.0 and np.all(np.diff(cc["t_s"]) > 0)
    assert set(curves["phase"]) == {"CC", "CV"}


def test_txt_discharging_sample_logged_in_charge_step_joins_the_discharge_cycle(tmp_path):
    rows = _txt_rows(2)
    rows[14] = [14, 8, 1, 4100, -212, 23, 1, 0]  # last CV row already discharging, count already incremented
    path = tmp_path / "CS2_9_1_5_10.txt"
    _write_txt(path, rows)
    _, samples = read_tester_txt(path)
    assert samples["file_cycle_index"].iloc[14] == 1 and samples["file_cycle_index"].iloc[15] == 1


def test_global_cycle_number_orders_by_file_date_and_drops_prefix_exports(tmp_path):
    later = tmp_path / "CS2_9_1_12_10.txt"  # sorts before 1_5 as text; must come after it by date
    earlier = tmp_path / "CS2_9_1_5_10.txt"
    snapshot = tmp_path / "CS2_9_1_4_10.txt"  # an earlier export of the same run: a prefix of 'earlier'
    other_run = _txt_rows(2)
    for r in other_run:
        r[5] = 21  # a different run: same program, different ambient temperature
    _write_txt(later, other_run)
    rows = _txt_rows(3)
    _write_txt(earlier, rows)
    _write_txt(snapshot, rows[:200])
    cycles, _, files = ingest_cell("CS2_9", [later, earlier, snapshot])
    assert cycles["cycle_number"].tolist() == [1, 2, 3, 4, 5]
    assert cycles["file"].tolist() == [earlier.name] * 3 + [later.name] * 2
    dropped = files[files["duplicate_of"].fillna("") != ""]
    assert dropped[["file", "duplicate_of"]].values.tolist() == [[snapshot.name, earlier.name]]


def test_lost_cycles_keep_their_numbers(tmp_path):
    rows = _txt_rows(3)
    for r in rows[135:]:  # cycle 2 onward: the tester counted two discharges that were not logged
        r[6] += 2
    path = tmp_path / "CS2_9_1_5_10.txt"
    _write_txt(path, rows)
    cycles = ingest_cell("CS2_9", [path])[0]
    assert cycles["cycle_number"].tolist() == [1, 4, 5]


def test_txt_time_must_increase(tmp_path):
    rows = _txt_rows(1)
    rows[5][0] = rows[3][0]
    path = tmp_path / "CS2_9_1_5_10.txt"
    _write_txt(path, rows)
    with pytest.raises(ValueError, match="not strictly increasing"):
        read_tester_txt(path)


def _write_xlsx(path, test_time_s) -> None:
    book = openpyxl.Workbook()
    info = book.active
    info.title = "Info"
    info.append(["TEST REPORT"])
    info.append(["Channel", "Start_DateTime", "Schedule_File_Name"])
    info.append(["1-006", pd.Timestamp("2010-08-19 14:20:45").to_pydatetime(), "CS2_point5C.sdu"])
    sheet = book.create_sheet("Channel_1-006")
    sheet.append(
        [
            "Data_Point",
            "Test_Time(s)",
            "Step_Index",
            "Cycle_Index",
            "Current(A)",
            "Voltage(V)",
            "Charge_Capacity(Ah)",
            "Discharge_Capacity(Ah)",
        ]
    )
    for k, t in enumerate(test_time_s):
        sheet.append([k + 1, t, 2, 1, 0.55, 3.6 + 0.01 * k, 0.55 * (t or 0.0) / 3600, 0.0])
    book.save(path)


def test_arbin_units_and_missing_time_row(tmp_path):
    path = tmp_path / "CS2_99_8_30_10.xlsx"
    _write_xlsx(path, [None, 60.0, 90.0, 120.0])
    meta, samples = read_arbin_xlsx(path)
    assert meta["n_rows_dropped_missing_time"] == 1 and meta["schedule"] == "CS2_point5C.sdu"
    assert meta["start_datetime"] == pd.Timestamp("2010-08-19 14:20:45")
    assert samples["t_s"].tolist() == [60.0, 90.0, 120.0]
    assert samples["charge_counter_Ah"].iloc[-1] == pytest.approx(0.55 * 120 / 3600)
    assert samples["temperature_degC"].isna().all()


def test_arbin_time_must_increase(tmp_path):
    path = tmp_path / "CS2_99_8_30_10.xlsx"
    _write_xlsx(path, [30.0, 60.0, 45.0])
    with pytest.raises(ValueError, match="not strictly increasing"):
        read_arbin_xlsx(path)


def _good_cycles(n: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cell": "CS2_33",
            "cycle_number": np.arange(1, n + 1),
            "has_discharge": True,
            "discharge_capacity_Ah": 1.10 - 0.001 * np.arange(n),
            "discharge_current_A": 0.55,
            "discharge_end_V": 2.70,
            "charge_reached_cv": True,
            "cv_end_current_A": 0.05,
            "cc_sample_interval_s": 30.0,
            "cc_max_gap_s": 30.0,
            "discharge_max_gap_s": 30.0,
        }
    )


def test_drop_rules_each_fire_and_normal_cycles_are_kept():
    cycles = _good_cycles()
    edits = {
        3: ("has_discharge", False),
        5: ("discharge_current_A", 0.22),
        7: ("discharge_end_V", 3.5),
        9: ("charge_reached_cv", False),
        11: ("cv_end_current_A", 0.55),
        13: ("cc_max_gap_s", 300.0),
        15: ("discharge_max_gap_s", 300.0),
    }
    for cycle, (column, value) in edits.items():
        cycles.loc[cycles["cycle_number"] == cycle, column] = value
    cycles.loc[cycles["cycle_number"] == 20, "discharge_capacity_Ah"] += 0.10  # 100 mAh spike
    cycles.loc[cycles["cycle_number"] == 25, "discharge_capacity_Ah"] += 0.05  # 50 mAh, like a rest recovery
    flagged = flag_cycles(cycles).set_index("cycle_number")
    expected = {
        3: "no_discharge",
        5: "off_protocol_discharge_rate",
        7: "discharge_not_to_cutoff",
        9: "charge_not_to_cv",
        11: "charge_not_to_cv_end_current",
        13: "logging_gap",
        15: "logging_gap",
        20: "capacity_outlier",
    }
    assert flagged.loc[flagged["drop_reason"] != "", "drop_reason"].to_dict() == expected
    assert flagged.loc[25, "keep"] and flagged["keep"].sum() == 30 - len(expected)
    assert len(flag_cycles(cycles)) == len(cycles)  # cycles are flagged, never removed or renumbered
