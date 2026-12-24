"""Readers for the CALCE CS2 files and tidy per-cycle tables.

Two formats (docs/cs2_data_report.md, "Readers"):
- Arbin xlsx (CS2_33..38): an "Info" sheet (start time, schedule file) and one "Channel_*" sheet with
  Test_Time(s), Step_Index, Cycle_Index, Current(A), Voltage(V) and cumulative charge and discharge
  counters in Ah. A "Statistics_*" sheet, present in some files, is not read.
- Tab-separated txt (CS2_8, CS2_21): Time in minutes, mV, mA (positive = charge), Temperature in degC,
  Pgm step and the tester's per-file Discharge count. The txt "Capacity" column is not used.

Both readers return the same sample columns, so cycles and charge curves are built by one code path.
"""

import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.battery import config

SAMPLE_COLUMNS = [
    "t_s",
    "step",
    "file_cycle_index",
    "current_A",
    "voltage_V",
    "temperature_degC",
    "charge_counter_Ah",
    "discharge_counter_Ah",
]
ARBIN_COLUMNS = [
    "Test_Time(s)",
    "Step_Index",
    "Cycle_Index",
    "Current(A)",
    "Voltage(V)",
    "Charge_Capacity(Ah)",
    "Discharge_Capacity(Ah)",
]
TXT_COLUMNS = ["Time", "Pgm step", "mV", "mA", "Temperature", "Discharge count"]
SECONDS_PER_MINUTE = 60.0
MILLI = 1e-3


def _require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: missing columns {missing}")


def _require_increasing_time(t_s: np.ndarray, path: Path) -> None:
    if not np.all(np.diff(t_s) > 0):
        raise ValueError(f"{path.name}: time is not strictly increasing")


def segment_kind(step: pd.Series, current_A: pd.Series) -> pd.Series:
    """'charge', 'discharge' or 'rest' per row, from the median current of each contiguous run of one step."""
    run = (step != step.shift()).cumsum()
    median_A = current_A.groupby(run).transform("median")
    return pd.Series(
        np.where(
            median_A > config.CS2_REST_CURRENT_A,
            "charge",
            np.where(median_A < -config.CS2_REST_CURRENT_A, "discharge", "rest"),
        ),
        index=step.index,
    )


def read_arbin_xlsx(path: Path) -> tuple[dict, pd.DataFrame]:
    """(metadata, samples) from one Arbin workbook."""
    with pd.ExcelFile(path, engine="openpyxl") as book:
        channels = [name for name in book.sheet_names if name.startswith("Channel")]
        if "Info" not in book.sheet_names or len(channels) != 1:
            raise ValueError(f"{path.name}: expected an Info sheet and one Channel sheet, found {book.sheet_names}")
        info = pd.read_excel(book, sheet_name="Info", header=None)
        raw = pd.read_excel(book, sheet_name=channels[0])
    header_row = info.index[info.eq("Start_DateTime").any(axis=1)]
    if len(header_row) != 1:
        raise ValueError(f"{path.name}: Info sheet has no single Start_DateTime header")
    meta = dict(zip(info.loc[header_row[0]], info.loc[header_row[0] + 1]))
    _require_columns(raw, ARBIN_COLUMNS, path)
    # One file (CS2_33_11_10_10) has a blank Test_Time in its first row, a rest sample; such rows are dropped.
    missing_time = raw["Test_Time(s)"].isna()
    raw = raw[~missing_time]
    samples = pd.DataFrame(
        {
            "t_s": raw["Test_Time(s)"].to_numpy(float),
            "step": raw["Step_Index"].to_numpy(int),
            "file_cycle_index": raw["Cycle_Index"].to_numpy(int),
            "current_A": raw["Current(A)"].to_numpy(float),
            "voltage_V": raw["Voltage(V)"].to_numpy(float),
            "temperature_degC": np.nan,  # the Arbin channel sheets have no temperature column
            "charge_counter_Ah": raw["Charge_Capacity(Ah)"].to_numpy(float),
            "discharge_counter_Ah": raw["Discharge_Capacity(Ah)"].to_numpy(float),
        }
    )
    _require_increasing_time(samples["t_s"].to_numpy(), path)
    return {
        "file": path.name,
        "format": "arbin_xlsx",
        "start_datetime": pd.Timestamp(meta["Start_DateTime"]),
        "schedule": str(meta["Schedule_File_Name"]),
        "n_rows_dropped_missing_time": int(missing_time.sum()),
    }, samples


def read_tester_txt(path: Path) -> tuple[dict, pd.DataFrame]:
    """(metadata, samples) from one tab-separated txt file.

    Units, from the data (evidence in docs/cs2_data_report.md): Time is minutes (Duration, in seconds,
    advances 60 per unit of Time, and 550 mA over ~120 Time units gives the rated ~1100 mAh); mV and mA
    are as labelled; mA is positive while voltage rises to 4.2 V (charge) and negative while it falls.
    """
    raw = pd.read_csv(path, sep="\t")
    raw = raw.loc[:, ~raw.columns.str.startswith("Unnamed")]  # every line ends with a tab
    _require_columns(raw, TXT_COLUMNS, path)
    # Pgm step 0 rows are tester status lines between programs (start/stop, one -20 degC reading); no program step.
    status = raw["Pgm step"] == 0
    raw = raw[~status].reset_index(drop=True)
    t_s = raw["Time"].to_numpy(float) * SECONDS_PER_MINUTE
    _require_increasing_time(t_s, path)
    current_A = raw["mA"].to_numpy(float) * MILLI
    # Discharge count increments at the first discharging sample (sometimes logged as the last row of the
    # charge step), so a discharging sample belongs to cycle 'count' and any other sample to the next
    # cycle, 'count + 1'. Cycles lost in a logging gap show as skipped counts.
    file_cycle_index = raw["Discharge count"].to_numpy(int) + (current_A >= -config.CS2_REST_CURRENT_A)
    # The txt has no capacity counter in Ah, so charge is integrated with each current held until the next
    # sample (zero-order hold); counter[k] is the charge passed before sample k.
    held_Ah = current_A[:-1] * np.diff(t_s) / 3600.0
    samples = pd.DataFrame(
        {
            "t_s": t_s,
            "step": raw["Pgm step"].to_numpy(int),
            "file_cycle_index": file_cycle_index,
            "current_A": current_A,
            "voltage_V": raw["mV"].to_numpy(float) * MILLI,
            "temperature_degC": raw["Temperature"].to_numpy(float),
            "charge_counter_Ah": np.concatenate([[0.0], np.cumsum(np.clip(held_Ah, 0.0, None))]),
            "discharge_counter_Ah": np.concatenate([[0.0], np.cumsum(np.clip(-held_Ah, 0.0, None))]),
        }
    )
    return {
        "file": path.name,
        "format": "tester_txt",
        "start_datetime": pd.NaT,
        "schedule": "",
        "n_rows_dropped_status": int(status.sum()),
    }, samples


def filename_date(path: Path) -> tuple[date, str]:
    """(date, suffix) from names like CS2_21_7_9b_10 (month 7, day 9, second file 'b', 2010)."""
    match = re.search(r"_(\d{1,2})_(\d{1,2})([a-z]?)_(\d{2})$", path.stem)
    if match is None:
        raise ValueError(f"{path.name}: no M_D_YY date in the file name")
    return date(2000 + int(match[4]), int(match[1]), int(match[2])), match[3]


def cycles_and_curves(samples: pd.DataFrame, cc_current_A: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-cycle summary and charge-curve samples for one file, indexed by the file's own cycle index."""
    kind = segment_kind(pd.Series(samples["step"]), samples["current_A"]).to_numpy()
    cycle = samples["file_cycle_index"].to_numpy()
    t_s, current_A, voltage_V = (samples[c].to_numpy() for c in ("t_s", "current_A", "voltage_V"))
    starts = np.flatnonzero(np.r_[True, cycle[1:] != cycle[:-1]])
    if np.any(np.diff(cycle[starts]) <= 0):
        raise ValueError("file cycle index is not increasing")
    ends = np.r_[starts[1:], len(cycle)]  # exclusive
    rows, curves = [], []
    for start, end in zip(starts, ends):
        # Throughput up to the next cycle's first sample (or the file's last sample).
        after = end if end < len(cycle) else end - 1
        rows_in = slice(start, end)
        v, i, t = voltage_V[rows_in], current_A[rows_in], t_s[rows_in]
        # Per-sample sign as well as segment kind: the txt logs the first discharging sample inside the charge step.
        is_charge = (kind[rows_in] == "charge") & (i > config.CS2_REST_CURRENT_A)
        is_discharge = (kind[rows_in] == "discharge") & (i < -config.CS2_REST_CURRENT_A)
        reached = np.flatnonzero(is_charge & (v >= config.CS2_CV_REACHED_V))
        # CC: charge samples at the setpoint current up to and including the first one at the CV voltage.
        before_cv = np.arange(end - start) <= (reached[0] if reached.size else end - start)
        is_cc = (
            is_charge & before_cv & (np.abs(i - cc_current_A) <= config.CS2_CURRENT_TOLERANCE_FRACTION * cc_current_A)
        )
        cc_t = t[is_cc]
        row = {
            "file_cycle_index": int(cycle[start]),
            "n_samples": int(end - start),
            "has_charge": bool(is_charge.any()),
            "has_discharge": bool(is_discharge.any()),
            "charge_capacity_Ah": float(
                samples["charge_counter_Ah"].iat[after] - samples["charge_counter_Ah"].iat[start]
            ),
            "discharge_capacity_Ah": float(
                samples["discharge_counter_Ah"].iat[after] - samples["discharge_counter_Ah"].iat[start]
            ),
            "discharge_current_A": float(-np.median(i[is_discharge])) if is_discharge.any() else np.nan,
            "discharge_end_V": float(v[is_discharge][-1]) if is_discharge.any() else np.nan,
            "charge_reached_cv": bool(reached.size),
            "n_cc_samples": int(is_cc.sum()),
            "cc_start_V": float(v[is_cc][0]) if is_cc.any() else np.nan,
            "cc_end_V": float(v[is_cc][-1]) if is_cc.any() else np.nan,
            "cc_sample_interval_s": float(np.median(np.diff(cc_t))) if cc_t.size > 1 else np.nan,
            "cv_end_current_A": float(i[is_charge][-1]) if is_charge.any() else np.nan,
            # The CV phase is logged on current change (gaps of ~10 min are normal there), so gaps are
            # checked only where the logging is periodic: the CC charge and the discharge.
            "cc_max_gap_s": float(np.max(np.diff(cc_t))) if cc_t.size > 1 else np.nan,
            "discharge_max_gap_s": float(np.max(np.diff(t[is_discharge]))) if is_discharge.sum() > 1 else np.nan,
            "temperature_mean_degC": float(np.mean(samples["temperature_degC"].to_numpy()[rows_in])),
        }
        rows.append(row)
        if is_charge.any():
            charge_rows = np.flatnonzero(is_charge)
            phase = np.where(
                is_cc,
                "CC",
                np.where(np.arange(end - start) > (reached[0] if reached.size else end - start), "CV", "other"),
            )
            curves.append(
                pd.DataFrame(
                    {
                        "file_cycle_index": int(cycle[start]),
                        "t_s": t[charge_rows] - t[charge_rows[0]],
                        "voltage_V": v[charge_rows],
                        "current_A": i[charge_rows],
                        "charge_Ah": samples["charge_counter_Ah"].to_numpy()[rows_in][charge_rows]
                        - samples["charge_counter_Ah"].iat[start],
                        "phase": phase[charge_rows],
                        "temperature_degC": samples["temperature_degC"].to_numpy()[rows_in][charge_rows],
                    }
                )
            )
    curve_frame = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    return pd.DataFrame(rows), curve_frame


def _is_prefix(short: pd.DataFrame, long: pd.DataFrame) -> bool:
    return len(short) <= len(long) and long.iloc[: len(short)].reset_index(drop=True).equals(
        short.reset_index(drop=True)
    )


def drop_redundant_files(loaded: list[tuple[dict, pd.DataFrame]]) -> tuple[list[tuple[dict, pd.DataFrame]], list[dict]]:
    """Remove files whose samples are an exact copy or an exact prefix of another file of the same cell.

    The txt cells ship several exports of one running test (each later export repeats the earlier one
    and continues it), and CS2_35 and CS2_38 each ship one xlsx twice. Keeping them would count the same
    cycles twice. Of two identical files the first in the given order is kept.
    """
    redundant = {}
    for i, (meta_a, a) in enumerate(loaded):
        for j, (meta_b, b) in enumerate(loaded):
            if i == j or j in redundant or len(a) > len(b) or (len(a) == len(b) and i < j):
                continue
            if _is_prefix(a, b):
                redundant[i] = {"file": meta_a["file"], "duplicate_of": meta_b["file"]}
                break
    kept = [item for k, item in enumerate(loaded) if k not in redundant]
    return kept, list(redundant.values())


def ingest_cell(cell: str, paths: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(cycles, charge curves, file table) for one cell with a global cycle number.

    Files are ordered by the Info-sheet start time (xlsx) or the file-name date (txt, which has no
    timestamp). The global cycle number of a cycle is its file cycle index plus the sum of the last
    cycle index of every earlier file, so it starts at 1 and counts every cycle the tester started,
    including partial ones and cycles lost in a logging gap.
    """
    reader = read_arbin_xlsx if paths[0].suffix == ".xlsx" else read_tester_txt
    loaded = [reader(p) for p in paths]
    if reader is read_arbin_xlsx:
        loaded.sort(key=lambda item: item[0]["start_datetime"])
    else:
        loaded.sort(key=lambda item: filename_date(Path(item[0]["file"])))
    loaded, duplicates = drop_redundant_files(loaded)
    cycles, curves, files, offset = [], [], [], 0
    for order, (meta, samples) in enumerate(loaded):
        if samples["file_cycle_index"].iat[0] != 1:
            raise ValueError(f"{meta['file']}: first cycle index is {samples['file_cycle_index'].iat[0]}, not 1")
        file_cycles, file_curves = cycles_and_curves(samples, config.CS2_CC_CHARGE_CURRENT_A)
        last_index = int(file_cycles["file_cycle_index"].max())
        for frame in (file_cycles, file_curves):
            if len(frame):
                frame.insert(0, "cycle_number", offset + frame["file_cycle_index"])
                frame.insert(0, "cell", cell)
        file_cycles.insert(2, "file", meta["file"])
        cycles.append(file_cycles)
        curves.append(file_curves)
        files.append(
            {
                **meta,
                "cell": cell,
                "order": order,
                "cycle_offset": offset,
                "last_file_cycle_index": last_index,
                "n_cycles_logged": len(file_cycles),
                "duration_s": float(samples["t_s"].iat[-1] - samples["t_s"].iat[0]),
                "duplicate_of": "",
            }
        )
        offset += last_index
    files += [{"cell": cell, "file": d["file"], "duplicate_of": d["duplicate_of"], "order": -1} for d in duplicates]
    files = pd.DataFrame(files)
    if reader is read_arbin_xlsx:
        kept = files[files["order"] >= 0]
        previous_end = kept["start_datetime"] + pd.to_timedelta(kept["duration_s"], unit="s")
        files.loc[kept.index, "rest_before_file_h"] = (
            kept["start_datetime"] - previous_end.shift()
        ).dt.total_seconds() / 3600
        if (files["rest_before_file_h"] < 0).any():
            raise ValueError(f"{cell}: files overlap in time")
    return pd.concat(cycles, ignore_index=True), pd.concat(curves, ignore_index=True), files


def cell_paths(raw_dir: Path, cell: str) -> list[Path]:
    paths = sorted((raw_dir / cell).glob("*.xlsx")) or sorted((raw_dir / cell).glob("*.txt"))
    if not paths:
        raise FileNotFoundError(f"no xlsx or txt files for {cell} in {raw_dir / cell}")
    return paths


CS2_CELLS = tuple(config.CS2_DISCHARGE_CURRENT_A)
DROP_RULES = (
    "no_discharge",
    "off_protocol_discharge_rate",
    "discharge_not_to_cutoff",
    "charge_not_to_cv",
    "charge_not_to_cv_end_current",
    "logging_gap",
    "capacity_outlier",
)


def flag_cycles(cycles: pd.DataFrame) -> pd.DataFrame:
    """Copy of cycles with 'drop_reason' (first rule that applies, '' if none) and 'keep'.

    Rules, fixed from the data checks before any model is fitted (docs/cs2_data_report.md):
    1. no_discharge: the cycle has no discharging sample (a charge cut off by the end of a file or a gap).
    2. off_protocol_discharge_rate: median discharge current more than 2 % from the cell's protocol current
       (the CS2_8 rate test at 0.11-1.1 A).
    3. discharge_not_to_cutoff: last discharge sample above CS2_DISCHARGE_COMPLETE_V. 60 s before the 2.7 V
       cut-off, the 0.5C discharges of CS2_33/34 (30 s logging) are at most 3.15 V, so a 60 s logger can
       legitimately stop there; a higher last sample means the discharge was interrupted.
    4. charge_not_to_cv: the charge never reached 4.19 V, so the cell was not fully charged.
    5. charge_not_to_cv_end_current: the charge ended above CS2_CV_END_CURRENT_MAX_A, i.e. the CV phase was
       skipped or cut (these cycles discharge 100-200 mAh less than their neighbours).
    6. logging_gap: a gap longer than 3 logging intervals inside the CC charge or the discharge.
    7. capacity_outlier: discharge capacity more than CS2_OUTLIER_mAh from the centred rolling median of the
       21 nearest cycles that pass rules 1-6.
    """
    flagged = cycles.copy()
    expected_A = flagged["cell"].map(config.CS2_DISCHARGE_CURRENT_A)
    interval_s = flagged.groupby("cell")["cc_sample_interval_s"].transform("median")
    structural = [
        ("no_discharge", ~flagged["has_discharge"]),
        ("off_protocol_discharge_rate", (flagged["discharge_current_A"] - expected_A).abs() > 0.02 * expected_A),
        ("discharge_not_to_cutoff", flagged["discharge_end_V"] > config.CS2_DISCHARGE_COMPLETE_V),
        ("charge_not_to_cv", ~flagged["charge_reached_cv"]),
        ("charge_not_to_cv_end_current", flagged["cv_end_current_A"] > config.CS2_CV_END_CURRENT_MAX_A),
        ("logging_gap", (flagged["cc_max_gap_s"] > 3 * interval_s) | (flagged["discharge_max_gap_s"] > 3 * interval_s)),
    ]
    reason = pd.Series("", index=flagged.index)
    for name, mask in structural:
        reason[(reason == "") & mask.fillna(False)] = name
    passed = flagged[reason == ""].sort_values(["cell", "cycle_number"])
    rolling_Ah = passed.groupby("cell")["discharge_capacity_Ah"].transform(
        lambda q: q.rolling(21, center=True, min_periods=5).median()
    )
    outlier = (passed["discharge_capacity_Ah"] - rolling_Ah).abs() * 1000 > config.CS2_OUTLIER_mAh
    reason[outlier[outlier].index] = "capacity_outlier"
    flagged["capacity_rolling_median_Ah"] = rolling_Ah.reindex(flagged.index)
    flagged["drop_reason"] = reason
    flagged["keep"] = reason == ""
    return flagged


def run_ingest_cs2(
    raw_dir: Path = config.CS2_RAW_DIR, out_dir: Path = config.CS2_PROCESSED_DIR, cells: tuple[str, ...] = CS2_CELLS
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Ingest every cell, flag cycles, and write cycles.parquet, charge_curves.parquet and files.csv."""
    parts = [ingest_cell(cell, cell_paths(raw_dir, cell)) for cell in cells]
    cycles = flag_cycles(pd.concat([p[0] for p in parts], ignore_index=True))
    curves = pd.concat([p[1] for p in parts], ignore_index=True)
    files = pd.concat([p[2] for p in parts], ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    cycles.to_parquet(out_dir / "cycles.parquet", index=False)
    curves.to_parquet(out_dir / "charge_curves.parquet", index=False)
    files.to_csv(out_dir / "files.csv", index=False)
    return cycles, curves, files
