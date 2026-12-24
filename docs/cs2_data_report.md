# CALCE CS2 data report (phase 1: ingest and data checks)

Written 2026-12-23. No model was fitted or scored on CS2. Every number below comes from
`scripts/cs2_data_checks.py` (run with `.venv/Scripts/python.exe -I scripts/cs2_data_checks.py`). Its generated
tables are in `docs/cs2_data_tables.md` and its figures are `figures/cs2_capacity_fade.png` and
`figures/cs2_cc_charge_dqdv.png`. Code: `src/battery/ingest_calce.py`; thresholds in `src/battery/config.py`
(CS2 section); tests in `tests/test_ingest_calce.py`. Tidy outputs (gitignored) are in `data/processed/calce_cs2/`:
`cycles.parquet` (one row per cycle, with `drop_reason` and `keep`), `charge_curves.parquet` (every charge sample:
`t_s`, `voltage_V`, `current_A`, `charge_Ah`, `phase` CC/CV, `temperature_degC`), `files.csv` and `cs2_data_summary.json`.

## 1. Readers

### Arbin xlsx (CS2_33 to CS2_38)

- Each workbook has an `Info` sheet, one `Channel_1-0xx` sheet and, in 86 of 152 files, a `Statistics_1-0xx`
  sheet. Only `Info` and the channel sheet are read. The reader raises an error if there is not exactly one channel sheet.
- From `Info`: `Start_DateTime` (used to order files) and `Schedule_File_Name`. That is `CS2_point5C.sdu` for
  CS2_33/34 and `CS2_1C.sdu` for CS2_35 to 38, which matches the discharge rates on the source page.
- Units are as labelled: Test_Time(s), Current(A), Voltage(V), Charge/Discharge_Capacity(Ah). The current sign is
  positive on charge: +0.55 A while voltage rises to 4.2 V, and -0.55 A or -1.1 A while it falls to 2.7 V.
- **The capacity columns are cumulative over a whole file, not reset per cycle.** For example, in
  CS2_33_9_17_10, cycle 10, Charge_Capacity rises from 9.59 to 10.56 Ah. Per-cycle charge and discharge
  capacity are therefore differences of the counters, from the cycle's first sample to the next cycle's first sample.
- One row has a blank Test_Time (the first row of CS2_33_11_10_10, a rest sample). It is dropped. Time must
  otherwise be strictly increasing, or the reader raises an error (tested).
- No temperature is recorded. The channel sheets have no temperature column, and `Info` maps 0 auxiliary temperature channels.

### Tab-separated txt (CS2_8, CS2_21)

The columns are Time, Status code/category/colour, Pgm code/step/para/cycle, mV, mA, Temperature, Duration,
Charge count, Discharge count, Capacity, and unused analog/digital channels (all 0). Units and sign, worked out from the data:

| Quantity | Reading | Evidence |
|---|---|---|
| Time | minutes | `Duration` (seconds) advances 60 per unit of Time: in CS2_8_3_5_10, Time 313.17 sits at Duration 18791 s, and 313.17 x 60 = 18790. Also, 550 mA held for about 120 Time units gives about 1100 mAh, the rating. In seconds it would be 18 mAh. |
| mV, mA | as labelled | mV spans 2669-4205 (the 2.7-4.2 V limits). mA is +549-552 and -548-557, which is 0.5C of 1100 mAh. |
| Sign | positive = charge | mA is positive in Pgm step 1 (status category 3) while mV rises to 4204-4210 and holds there. It is negative in Pgm step 2 (category 6) while mV falls to about 2.7 V. |
| Temperature | degC (assumed) | Unlabelled integers, 19-30 as cycle means: room temperature, no chamber. The one -20 reading is on a tester status line (Pgm step 0) and is dropped with those lines. |
| Capacity | not used | Integer. It resets to 0 at each discharge and holds its value through the charge. One count is about 11.1-11.5 mAh of integrated current. Its definition was NOT FOUND. |
| Discharge count | cycle counter | Per file, it increments at the first discharging sample. That sample is sometimes logged as the last row of the charge step, with negative current. |

- Charge and discharge are integrated from mA and Time, with each current held until the next sample (zero-order
  hold). The tester writes a row at the start of each step: a row 0.02 min before the next periodic sample, with a
  different status category. So the hold runs to the end of each step. If that reading is wrong, the error is at
  most one logging interval at 0.55 A: 9.2 mAh, or 0.8 % of rating.
- Cycle within a file: a sample with negative current belongs to cycle `Discharge count`, and any other sample to
  cycle `Discharge count + 1`. Cycles the tester counted but did not log show up as skipped numbers. For example,
  in CS2_21_6_8_10 a 1176-minute gap takes the count from 93 to 97.
- Pgm step 0 rows are tester status lines between programs, with no program step. They are dropped (1 to 2 per file).

### Redundant files and file order

- **26 of the 57 txt files are exact prefixes of a later export of the same run.** That is 16 of 35 for CS2_8
  and 10 of 22 for CS2_21. Each later export repeats the earlier one sample for sample and then continues.
  CS2_35_2_4_11 and CS2_38_2_4_11 are exact copies of the matching 2_10_11 files (same Start_DateTime and rows).
- Rule: a file whose samples equal the first rows of another file of the same cell is dropped (tested). Counting
  these files would have nearly doubled the txt cycle counts. The list is in `docs/cs2_data_tables.md`.
- One prefix pair has its file-name dates reversed: CS2_8_1_20_10 is a prefix of CS2_8_1_19_10. So the name date
  is not a reliable export date.
- Order of the remaining files:
  - xlsx are ordered by `Start_DateTime`. The reader checks that no file starts before the previous one ends.
    Rests between files are up to 262-321 h (the December holiday).
  - txt files have no timestamp, so they are ordered by the date in the name (`M_D[b]_YY`; `b` is the second
    file of a day). As a check, kept capacity changes by -6.7 to +39.9 mAh across all 29 txt file boundaries,
    with no drop beyond -7 mAh. The positive steps are rest recovery. Misordered runs would show a fall of tens
    of mAh followed by a rise.
- **Global cycle number** = the file's own cycle index plus the sum of the last cycle index of every earlier kept
  file. It starts at 1, and every cycle the tester started gets a number: partial cycles at file ends and cycles
  lost in a logging gap included. Dropping a cycle later never renumbers the others (tested). The Arbin cells have
  no lost numbers. CS2_8 and CS2_21 each have 12 numbers with no logged data.

## 2. Cycles, capacity and end of life

| Cell | Format | Discharge | Cycle numbers | Logged | Kept | Initial capacity (mAh) | vs 1100 mAh | Kept capacity range (mAh) | 80 % of initial reached? | 80 % of 1100 mAh reached? |
|---|---|---|---|---|---|---|---|---|---|---|
| CS2_8 | txt | 0.55 A | 748 | 736 | 690 | 1119 | 101.7 % | 882-1124 | yes, cycle 725 (ends at 79.2 %) | **no** (ends at 80.6 %) |
| CS2_21 | txt | 0.55 A | 517 | 505 | 467 | 1075 | 97.8 % | 840-1104 | yes, cycle 503 (ends at 78.4 %) | yes, cycle 490 |
| CS2_33 | xlsx | 0.55 A | 868 | 868 | 833 | 1159 | 105.4 % | 71-1162 | yes, cycle 494 | yes, cycle 552 |
| CS2_34 | xlsx | 0.55 A | 781 | 781 | 759 | 1152 | 104.7 % | 516-1154 | yes, cycle 490 | yes, cycle 530 |
| CS2_35 | xlsx | 1.1 A | 886 | 886 | 854 | 1137 | 103.4 % | 304-1138 | yes, cycle 545 | yes, cycle 594 |
| CS2_36 | xlsx | 1.1 A | 976 | 976 | 944 | 1143 | 103.9 % | 163-1145 | yes, cycle 504 | yes, cycle 541 |
| CS2_37 | xlsx | 1.1 A | 1043 | 1043 | 1009 | 1134 | 103.1 % | 182-1135 | yes, cycle 598 | yes, cycle 613 |
| CS2_38 | xlsx | 1.1 A | 1032 | 1032 | 994 | 1138 | 103.4 % | 290-1140 | yes, cycle 607 | yes, cycle 673 |

- Initial capacity is the median discharge capacity of the first 5 kept cycles. The EOL cycle is the 80 %
  crossing of 10-cycle block medians, interpolated linearly, as in `rul.eol_crossing_cycle`. The first single kept
  cycle below 80 % falls 0-27 cycles before it (table in `docs/cs2_data_tables.md`).
- **Discharge capacity vs the rating:** the Arbin cells start 3.1-5.4 % above 1100 mAh, the txt cells at -2.2 to
  +1.7 %. The 1C cells start 0.6-2.3 % below the 0.5C Arbin cells.
- **Fade:** the Arbin cells keep fading far past EOL, down to 6-47 % of initial capacity, with an accelerating knee
  after about 600 cycles (`figures/cs2_capacity_fade.png`). The txt cells stop just past 80 %.
- **EOL definition.** `docs/decisions.md` has no EOL definition. In the code, Oxford SOH is capacity / 740 mAh
  rated (`ingest.py`), and the 80 % and 75 % thresholds apply to that (`config.EOL_THRESHOLDS_PERCENT`). **So Oxford's
  EOL is 80 % of rated capacity, not of initial capacity.** For Oxford the two differ by only 0.1-1.7 pp, because
  its cells start at 727-739 mAh (98.3-99.9 % of rated). For CS2 they differ by up to 5.4 pp. Both are reported above. The design doc
  uses 80 % of initial, as the request asked, with the rated-capacity version as a sensitivity. Under it, CS2_8
  is censored.

## 3. Outliers, broken cycles and the drop rule

Rules, applied in this order; a cycle gets the first that applies (`ingest_calce.flag_cycles`):

| # | Rule | Threshold and evidence | Cycles dropped (8 cells) |
|---|---|---|---|
| 1 | `no_discharge` | No discharging sample: a charge cut off by a file end or gap, a 48-row charge-only file | 41 |
| 2 | `off_protocol_discharge_rate` | Median discharge current more than 2 % from the cell's protocol current. It catches the CS2_8_8_19_10 rate test (0.11, 0.22, 0.24, 0.88, 1.1 A) | 5 |
| 3 | `discharge_not_to_cutoff` | Last discharge sample above 3.15 V. That is the highest voltage 60 s before the 2.7 V cut-off over 1541 complete 0.5C discharges of CS2_33/34, so a 60 s logger can legitimately stop there. Kept txt discharges end at 2.67-3.15 V (99th percentile 3.06-3.09 V) | 19 |
| 4 | `charge_not_to_cv` | Charge never reached 4.19 V | 5 |
| 5 | `charge_not_to_cv_end_current` | Charge ended above 0.1 A (the page's CV end current is 0.05 A). These are cycles whose CV phase was skipped: 152 of the 153 Arbin cycles ended their charge at 0.55 A, and one (CS2_36 cycle 927) at 0.40 A; the 2 CS2_21 cycles ended at 0.53 and 0.10 A. Against the centred rolling median of the 21 nearest kept cycles (the rule 7 reference, interpolated to the cycle), the Arbin cycles discharge 8-256 mAh less (median per cell 118-127 mAh, except CS2_34 at 197 mAh), so their capacity does not measure SOH. 14-31 per Arbin cell | 155 |
| 6 | `logging_gap` | A gap of more than 3 logging intervals inside the CC charge or the discharge. txt only: CC gaps of 4-15 min | 50 |
| 7 | `capacity_outlier` | More than 60 mAh from the centred rolling median of the 21 nearest cycles that pass rules 1-6 | 2 |

- After rules 1-6, the residuals from the rolling median stay within -33 to +55 mAh in every cell except CS2_8.
  The positive tail is rest recovery: the first 1-5 cycles after a break between files are 15-55 mAh above trend.
  The largest is +54.5 mAh at CS2_33 cycle 619, after a 262 h rest. That is a real effect, so those cycles are kept.
- **The 60 mAh threshold was set after seeing this distribution**, just above the largest rest-recovery step. It
  removes exactly 2 cycles. CS2_8 cycle 234 discharged 1213 mAh after a 1042 mAh charge, which is impossible. CS2_8
  cycle 22 is 65 mAh below trend.
- Zero-length cycles never reach the kept set: they are caught by rules 1-4.
- In all, 6550 of 6827 logged cycles are kept (95.9 %). Counts per cell are in `docs/cs2_data_tables.md`.

## 4. Charge protocol actually seen (kept cycles)

Source page: CC 0.5C to 4.2 V, then CV at 4.2 V until the current falls below 0.05 A; discharge cut-off 2.7 V.

- **Arbin (all six cells, 9 steps per cycle):**
  1. rest 2 min;
  2. CC 0.550 A to 4.200 V;
  3. **rest 2 min, during which the voltage relaxes to about 4.10 V;**
  4. CV at 4.200 V down to 0.050 A. **Because it starts from the relaxed 4.10 V, the first CV sample draws
     0.95-1.19 A** (the per-cell maximum), roughly 1C, above the 0.5C setpoint;
  5. rest 1 min;
  6. a short step of about 0 A;
  7. CC discharge at 0.550 or 1.100 A to 2.700 V;
  8. rest 1 min;
  9. a short step of about 0 A.

  The setpoints match the page. The rest between CC and CV, and the CV inrush, are not on the page.
- **txt (CS2_8, CS2_21):** CC at 0.549 A. The current starts to taper from about 4.12 V, and the CC part ends at
  a median 4.14 V. CV is held at 4.204 V (CS2_8) or 4.210 V (CS2_21), down to 0.056 A (median) at the last logged sample.
  There is **no rest** between charge and discharge, or between discharge and the next charge. Discharge is 0.550 A
  to 2.7 V; the last logged sample is at a median 2.86-2.89 V, because of 60 s logging at the knee. So CC 0.5C plus
  CV matches the page, with a soft CC-to-CV hand-over that the page does not describe.
- In 2.7 % of Arbin cycles (153 of 5586, rule 5) the CV phase was skipped altogether.
- **Rests between files** are up to 262-321 h. They cause the rest-recovery steps above.

## 5. Sampling rate in the CC charge

- Arbin: 30.0 s (median). Only the first file of each cell (`*_8_17_10.xlsx`, cycle 1) is at 10.0 s. At 0.55 A
  that is 4.6 mAh per sample, and about 2.3-2.8 mV per sample near the main dQ/dV peak. Cycle 1 is at 1.5 mAh
  and 0.6 mV per sample, so its dQ/dV peak is sharper than that of the 30 s cycles.
- txt: 60.3 s. That is 9.2 mAh and 4-5 mV per sample, about twice as coarse as the Arbin cells.
- Oxford pseudo-OCV, for comparison: 40 mA, with voltage quantised at 0.04 mV.

## 6. Temperature

- Arbin cells: none recorded (section 1).
- txt cells: ambient, unlabelled, cycle means 19-30 degC, uncontrolled. Per-file medians are 20-24 degC up to
  early July 2010 and 25-27 degC from then on.

## 7. Charge-curve consistency: a step change in the txt cells

The CC-charge dQ/dV main peak and the charge gained in 3.80-4.10 V, by file, are in `docs/cs2_data_tables.md`
(table "by file") and in `figures/cs2_cc_charge_dqdv.png`.

- **Arbin cells** drift smoothly. CS2_33's peak moves from 3.89-3.92 V to 4.01 V as SOH falls to about 60 %,
  and its window charge falls steadily from 0.76 to 0.33 of rated capacity.
- **Both txt cells change abruptly in July 2010, between consecutive files, with no matching change in discharge
  capacity:**

| Cell | File before | Peak (V) | Window charge (of rated) | Discharge (mAh) | File after | Peak (V) | Window charge | Discharge (mAh) |
|---|---|---|---|---|---|---|---|---|
| CS2_8 | CS2_8_7_9_10 | 4.052 | 0.421 | 1028 | CS2_8_7_27_10 | 3.896 | 0.603 | 1024 |
| CS2_21 | CS2_21_7_9b_10 | 4.100 (search edge) | 0.124 | 943 | CS2_21_7_12_10 | 3.903 | 0.560 | 958 |

- Before the change, the txt charge curves sit about 150 mV higher than after it, and higher than every Arbin cell
  at the same SOH. CS2_8's window charge also swings between files early on: 0.448, 0.175, 0.486, 0.172, 0.205 over
  its first five files.
- Both cells change together and their capacity does not, so this is a change in the test setup, for example
  lead or contact resistance or voltage sensing, not ageing. The cause is NOT FOUND.
- **Consequence:** the txt charge curves cannot be used for charge-curve SOH features. Their discharge capacities
  stay usable for capacity-only analyses (RUL). The design doc applies this.

## 8. Other observations

- The xlsx current reads 0.5497-0.5504 A in CC and discharge; the txt reads 548-552 mA.
- The CC start voltage rises as cells age, because the rest after a 2.7 V discharge relaxes higher. For Arbin
  kept cycles the 5th to 95th percentile is 3.37-4.12 V. A charge window must start above it to be measurable.
  Within the SOH range used by the design (before the first 10-cycle block below 60 % of initial), the CC spans
  3.80-4.15 V in 98.4-99.3 % of Arbin kept cycles. The txt CC spans 3.80-4.15 V in only 25-37 %, because of the taper.
- No model was fitted. The only CS2 quantities computed are those in this report and in `docs/cs2_data_tables.md`.
