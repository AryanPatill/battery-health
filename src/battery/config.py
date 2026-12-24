"""Fixed settings for the pipeline. Each value has the reason it was chosen."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_MAT_PATH = PROJECT_ROOT / "data" / "raw" / "oxford" / "Oxford_Battery_Degradation_Dataset_1.mat"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Kokam SLPB533459H4 rated capacity, from the ORA dataset page.
NOMINAL_CAPACITY_mAh = 740.0

# Physical sanity limits for schema checks. The cell is rated 2.7-4.2 V; 2.5-4.3 V leaves
# room for measurement overshoot while still catching unit or scaling errors.
CAPACITY_RANGE_mAh = (0.0, 800.0)
VOLTAGE_RANGE_V = (2.5, 4.3)

# M1 fixed window, kept as the reference result. It was chosen by inspecting all 8 cells, so its
# leave-one-cell-out error is optimistic; the nested evaluation picks the window per fold instead.
# 3.6-3.9 V holds the main incremental-capacity peak (3.70-3.81 V at all 519 checkpoints) and
# covers roughly 10-18 % to 62-70 % of the pseudo-OCV charge.
WINDOW_V = (3.6, 3.9)

# Candidate windows for nested selection and the robustness study: starts every 50 mV and four
# widths, all inside the 2.7-4.2 V span of every pseudo-OCV charge curve. 0.1 V is the narrowest
# width that still holds 51 grid points, well above the 11-point smoothing window.
WINDOW_STARTS_V = (3.50, 3.55, 3.60, 3.65, 3.70, 3.75, 3.80, 3.85)
WINDOW_WIDTHS_V = (0.10, 0.15, 0.20, 0.30)
CANDIDATE_WINDOWS_V = tuple((start, round(start + width, 3)) for start in WINDOW_STARTS_V for width in WINDOW_WIDTHS_V)

# Raw voltage is quantised in 0.04 mV steps, so a raw dQ/dV is mostly spikes. Charge is
# interpolated onto a uniform 2 mV grid, then Savitzky-Golay over 11 points (20 mV) gives the
# derivative from a local quadratic fit. The fresh-cell main peak is only ~15-22 mV wide
# (Cell1, cycle 0): 11 points leaves noise near 1 % of the peak, while 21 points cut its
# height by about a third and 41 points shifted the aged-cell peak by ~20 mV.
GRID_STEP_V = 0.002
SAVGOL_WINDOW_POINTS = 11
SAVGOL_POLYORDER = 2
# Nested choices for the smoothing width: 20, 40, 80, 120 and 160 mV. 11/21/41 are the widths compared
# by hand in M1 (Cell1); 61 and 81 were added after M3 chose 41 (the largest) in 7 of 8 folds, to
# see whether the choice moves off the edge. A width is only built for windows with at least that
# many grid points (61 needs >= 0.15 V, 81 needs >= 0.20 V).
SAVGOL_CANDIDATE_POINTS = (11, 21, 41, 61, 81)

# M1 fixed alpha. The nested evaluation picks alpha per fold from RIDGE_ALPHAS (log-spaced,
# from almost no shrinkage to strong shrinkage of the standardised features).
RIDGE_ALPHA = 1.0
RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
# M3 nested grid: 0.001 added after 3 of 8 M3 folds chose 0.01 (the smallest). The M2 nested
# comparison keeps RIDGE_ALPHAS so its recorded result stays reproducible.
RIDGE_ALPHAS_M3 = (0.001, *RIDGE_ALPHAS)

# Data-quality rules, decided before the M2 temperature model was fitted.
# A reading outside 10-60 C cannot occur in a 40 C chamber test, so it is a sensor fault.
TEMPERATURE_VALID_RANGE_degC = (10.0, 60.0)
# The chamber setpoint is 40 C; a valid reading more than 5 C away means the test ran off setpoint.
CHAMBER_SETPOINT_degC = 40.0
SETPOINT_TOLERANCE_degC = 5.0
# 1C capacity is normally ~7 mAh below pseudo-OCV discharge capacity (polarisation). A gap more
# than 20 mAh beyond the median is flagged for information only. The threshold was set after the
# M1 inspection, so it is not used to remove or weight any data.
CAPACITY_GAP_EXCESS_mAh = 20.0

# End of life: 80 % capacity is the end-of-life definition in Severson et al. 2019 and the XJTU
# dataset; EV warranties use similar floors (70 % for the Tesla Model 3 at launch). Sources in
# docs/research_notes.md. 75 % is reported as well.
EOL_THRESHOLDS_PERCENT = (80.0, 75.0)
# Characterisation interval of the dataset; a larger gap between checkpoints means missing ones.
CHECKPOINT_SPACING_CYCLES = 100
# Forecast origins: only checkpoints up to these cycle numbers are used for the held-out cell.
FORECAST_HORIZONS_CYCLES = (1000, 2000, 3000)
# Monte Carlo draws for the power-law forecast; 2000 gives stable 5th/95th percentiles.
RUL_N_DRAWS = 2000
RUL_INTERVAL_PERCENTILES = (5.0, 95.0)
RUL_INNER_INTERVAL_PERCENTILES = (25.0, 75.0)
# Forecast curves are evaluated on a 25-cycle grid up to 30000 cycles (3.6x the longest test);
# a draw that does not cross by then counts as never reaching EOL.
RUL_GRID_STEP_CYCLES = 25
RUL_GRID_MAX_CYCLES = 30000
RANDOM_SEED = 20261223

# ---- Second dataset: CALCE CS2 (docs/decisions.md, docs/cs2_data_report.md). Oxford settings above are untouched.
CS2_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "calce_cs2" / "extracted"
CS2_PROCESSED_DIR = PROCESSED_DIR / "calce_cs2"
# CS2 rated capacity and charge protocol, from the CALCE source page (docs/decisions.md).
CS2_NOMINAL_CAPACITY_mAh = 1100.0
CS2_CC_CHARGE_CURRENT_A = 0.55  # 0.5C
CS2_CV_VOLTAGE_V = 4.2
CS2_DISCHARGE_CUTOFF_V = 2.7
# Discharge current per cell, from the source page (decisions.md table); a cycle at another rate is not a label.
CS2_DISCHARGE_CURRENT_A = {
    "CS2_8": 0.55,
    "CS2_21": 0.55,
    "CS2_33": 0.55,
    "CS2_34": 0.55,
    "CS2_35": 1.1,
    "CS2_36": 1.1,
    "CS2_37": 1.1,
    "CS2_38": 1.1,
}
# A segment whose median |current| is below 10 mA is a rest: the testers log 0-2 mA during rests.
CS2_REST_CURRENT_A = 0.01
# CC samples are those within 2 % of the CC setpoint: both testers hold 549-552 mA in CC.
CS2_CURRENT_TOLERANCE_FRACTION = 0.02
# A charge sample at or above this voltage has reached the 4.2 V CV setpoint (testers read 4.200-4.205 V there).
CS2_CV_REACHED_V = 4.19
# Drop-rule thresholds (rules in ingest_calce.flag_cycles; evidence in docs/cs2_data_report.md).
# 3.15 V: the highest voltage 60 s before the 2.7 V cut-off over 1541 complete 0.5C discharges of CS2_33/34.
CS2_DISCHARGE_COMPLETE_V = 3.15
# 0.1 A: twice the 0.05 A CV end current of the source page; the txt logs the last CV sample at 50-60 mA.
CS2_CV_END_CURRENT_MAX_A = 0.1
CS2_OUTLIER_mAh = 60.0

# ---- CS2 transfer tests (phase 2). Every value below is fixed by docs/cs2_transfer_design.md.
CS2_ARBIN_CELLS = ("CS2_33", "CS2_34", "CS2_35", "CS2_36", "CS2_37", "CS2_38")
CS2_REFERENCE_CYCLES = 5  # Q_init = median of the first 5 kept cycles (a)
CS2_BLOCK_CYCLES = 10  # 10-cycle blocks for the SOH range and the RUL histories (a, c)
CS2_BLOCK_MIN_CYCLES = 3  # a block median needs at least 3 kept cycles (c)
CS2_SOH_FLOOR_PERCENT = 60.0  # range ends at the first block below 60 % of initial (a)
CS2_EVAL_SPAN_V = (3.80, 4.15)  # test 1 evaluation cycles: CC spans this (b)
CS2_WINDOW_STARTS_V = (3.80, 3.85, 3.90, 3.95, 4.00)
CS2_WINDOW_WIDTHS_V = (0.10, 0.15, 0.20, 0.30)
CS2_CANDIDATE_WINDOWS_V = tuple(
    (start, round(start + width, 3))
    for start in CS2_WINDOW_STARTS_V
    for width in CS2_WINDOW_WIDTHS_V
    if start + width <= CS2_EVAL_SPAN_V[1] + 1e-9
)
CS2_PEAK_SEARCH_V = (3.85, 4.10)  # CS2 start-of-life main peak (b)
OXFORD_PEAK_SEARCH_V = (3.60, 3.90)  # Oxford cycle-0 pseudo-OCV main peak (b)
PEAK_REFERENCE_SMOOTHING_POINTS = 21  # the smoothing behind the phase-1 peak positions the design quotes
ZERO_SHOT_D_LO_V = (0.05, 0.10)
ZERO_SHOT_D_HI_V = (0.05, 0.10, 0.15)
ZERO_SHOT_MIN_COVERAGE = 0.95  # a (d_lo, d_hi) pair is used only if covered on >= 95 % of in-range Arbin CC charges
CS2_RUL_ORIGINS_CYCLES = (100, 200, 300)
CS2_EOL_THRESHOLDS_PERCENT = (80.0, 75.0)
CS2_RUL_GRID_STEP_CYCLES = 5
CS2_RUL_GRID_MAX_CYCLES = 6000
TRANSFER_FACTOR_F = 1.5  # test 2: transfers if RMSE ratio <= F (g)
RUL_PRIOR_RATIO_MAX = 1.25  # test 3: transfers if MAE ratio <= 1.25 at all origins (g)
WITHIN_MIN_CELLS_BETTER = 5  # test 1: beat the baseline in at least 5 of 6 held-out cells (g)
BOOTSTRAP_RESAMPLES = 2000
EXCESS_ERROR_SHARE_MAX = 0.5  # charge-rate follow-up: "explains part" (docs/cs2_charge_rate_design.md)

# ---- Third dataset: XJTU (docs/xjtu_design.md). LISHEN 18650, LiNi0.5Co0.2Mn0.3O2, 2000 mAh.
XJTU_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "xjtu" / "extracted" / "Battery Dataset"
XJTU_PROCESSED_DIR = PROCESSED_DIR / "xjtu"
XJTU_NOMINAL_CAPACITY_mAh = 2000.0
XJTU_REST_CURRENT_A = 0.02  # the smallest programmed current is 0.04 A (end of the 0.02C hold)
XJTU_CURRENT_TOLERANCE_FRACTION = 0.02
XJTU_CV_REACHED_V = 4.19
XJTU_COUNTER_TOLERANCE_mAh = 20.0  # 1 % of rated: tester counter against our own integration

# XJTU tests. Every value below is fixed by docs/xjtu_design.md.
XJTU_EVAL_SPAN_V = (3.70, 4.15)
XJTU_WINDOW_STARTS_V = (3.70, 3.75, 3.80, 3.85, 3.90, 3.95)
XJTU_CANDIDATE_WINDOWS_V = tuple(
    (start, round(start + width, 3))
    for start in XJTU_WINDOW_STARTS_V
    for width in CS2_WINDOW_WIDTHS_V
    if start + width <= XJTU_EVAL_SPAN_V[1] + 1e-9
)
XJTU_PEAK_SEARCH_V = (3.74, 3.95)
XJTU_MIN_CELLS_BETTER = {1: 7, 2: 12, 3: 7, 4: 7}
