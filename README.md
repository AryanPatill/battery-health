# battery-health

How worn is a lithium-ion battery? This project estimates it from part of one charge, without a full
discharge test, and forecasts when the battery reaches the end of its life. The methods were tested on
three public datasets.

![Estimated and measured battery health for the 8 Oxford cells](figures/soh_estimate_loco.png)

*Battery health (capacity as a share of the rated 740 mAh) for 8 Oxford cells. Black: measured. Blue: estimated from
part of a charge, by a model trained on the other 7 cells. Orange: a guess from the number of charge cycles only.*

| Question | Answer |
|---|---|
| Can part of a charge show how worn a cell is? | Yes. The error is 0.93 percentage points (RMSE), against 2.17 for counting cycles (8 Oxford cells). |
| Does the method work on other batteries? | Yes, when it is trained again: 1.74 against 3.45 points on CALCE CS2 (6 cells), and 0.74 to 1.90 against 2.19 to 2.87 on XJTU (39 cells). |
| Can a trained model be reused on another battery type? | Mostly not. The Oxford model has 4.6 times the error of a retrained model on CS2, and 6.3 to 20.7 times on XJTU. |
| Can it be reused on the same battery type used in another way? | Mostly not. Trained on simple use, it partly works for 1 of 3 other uses. Adjusting it to each cell helps in some cases. |
| Can it forecast the end of life? | Partly. On the Oxford cells it is off by about 400 to 460 cycles on average when health is measured, and 500 to 560 when it is estimated, for lives of 4,400 to 7,300 cycles. On CS2 it did not work. |

Two limits matter most: the datasets are small (8, 8 and 39 cells), and all of them are laboratory tests, not vehicle data.
The main Oxford result uses a very slow charge of about 18 hours, and its settings were chosen from options drawn up after
looking at all 8 cells. More in [Limitations](#limitations).

## Try the demo

Download this repository and open `demo/index.html` in a browser. Nothing needs to be installed. Age one of the
8 Oxford cells, compare the estimate with the measured health, or play against the model: read a charge curve and guess
how much capacity is left. The page also shows where the method fails.

![The demo: a drawn cell that loses capacity as it ages, with the model's estimate](figures/demo.png)

## Why this matters

EV battery warranties promise a minimum remaining capacity, for example 70 % retention over 8 years
or 100,000-120,000 miles for the Tesla Model 3 at launch (electrek.co, 2017). The IEA reports 1.2 TWh
of EV batteries deployed in 2025, and projects that retired EV batteries will be about 20 % of
recycling feedstock by 2030 (as reported). Warranty claims, second-life reuse and recycling all need
an estimate of how worn a pack is, ideally from the partial charges a vehicle actually does rather
than a full lab discharge. Sources and caveats are in `docs/research_notes.md`.

## How to run

Windows, Python 3.13, from the project root:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.run_pipeline
.venv\Scripts\python -m pytest
```

The pipeline expects `data/raw/oxford/Oxford_Battery_Degradation_Dataset_1.mat` from
https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac (253.8 MB, ODC-ODbL 1.0).
It takes about 13 minutes (most of it the M3 nested selection) and writes:

- `data/processed/`: `checkpoints.parquet`, `curves.parquet`, `loco_predictions.parquet`,
  `data_quality.csv`, `results.json` (not in git).
- `docs/results_tables.md`: every result table, rendered from `results.json`.
- `figures/soh_estimate_loco.png`, `figures/window_robustness.png`, `figures/rul_fan_chart.png`.

## Method

The main study uses the Oxford Battery Degradation Dataset 1: 8 Kokam 740 mAh pouch cells, characterised every 100
cycles. SOH is the state of health, EOL the end of life and RUL the remaining useful life.

1. Ingest (`src/battery/ingest.py`): capacity is the largest |q| of the 1C discharge. Checks before
   writing: cycle numbers strictly increasing per cell, capacity in (0, 800] mAh, every voltage sample
   in 2.5-4.3 V, no missing values. Any failure raises.
2. Features (`src/battery/features.py`) from a voltage window of the pseudo-OCV charge curve: charge
   gained across the window (mAh), height (mAh/V) and voltage of the largest dQ/dV peak, and mean
   temperature in the window. Charge is interpolated onto a 2 mV grid and differentiated with a
   quadratic Savitzky-Golay filter: 11 points (20 mV) in the fixed-window models, and 11, 21, 41, 61
   or 81 points (20-160 mV) as a nested choice in M3. A width is used only on windows with at least
   that many grid points (61 needs a window of 0.15 V or more, 81 needs 0.20 V or more).
3. SOH models (`src/battery/models.py`), all leave-one-cell-out (fit on 7 cells, predict the 8th):
   - cycle-number baseline: SOH linear in cycle number, pooled over the training cells;
   - ridge on the window features, fixed 3.6-3.9 V window and alpha = 1 (the M1 setup);
   - the same plus window temperature;
   - M2 nested ridge: for each held-out cell, window (32 candidates, 3.50-4.15 V) and alpha
     (0.01-100) are chosen by an inner leave-one-cell-out over the 7 training cells only;
   - M3 nested ridge (headline): the same, but the inner loop also chooses the smoothing width
     (11-81 points) and whether to add window temperature, with alpha from 0.001-100: 136 window and
     smoothing pairs x 2 feature sets x 6 alphas = 1632 configurations per fold.
4. Data quality (`src/battery/quality.py`): rules in `src/battery/config.py`, flags in
   `docs/results_tables.md`. No checkpoint is removed. A temperature reading outside 10-60 C is a
   sensor fault; the temperature feature is then set to missing and imputed with the training-cell median.
5. RUL (`src/battery/rul.py`): EOL is the first cycle where SOH falls below 80 % (the end-of-life
   definition in Severson et al. 2019 and the XJTU dataset, see `docs/research_notes.md`), and 75 % is
   also reported. For each held-out cell, only its checkpoints up to cycle N = 1000, 2000, 3000 are used.
   - Linear extrapolation of the cell's own SOH history (point forecast only).
   - (a) Power law with a population prior: fade relative to the cell's initial SOH is `a * n**b`. `b`
     is fitted on each of the 7 training cells, giving a normal prior (mean about 0.78, standard
     deviation 0.05-0.08). 2000 Monte Carlo draws: `b` from the prior, then `a` refitted on a case
     bootstrap of the held-out cell's early checkpoints after cycle 0.
   - (b) Square root plus linear term: fade = `a * sqrt(n) + c * n`. `c` is fitted on each training
     cell (all 8 cells give c > 0) to form a normal prior; per draw, `c` comes from the prior and `a` is
     refitted on the bootstrap. The exponent is fixed at 0.5 because a free-exponent version, with
     the linear term bounded at c >= 0, fitted c = 0 in 6 of 8 cells and would duplicate (a).
   - (c) The draws of (a) plus a Gaussian process on each draw's residuals at the held-out cell's
     early checkpoints. Kernel: constant x RBF (signal) + white noise. Its hyperparameters are fitted
     per fold and per N on residuals of the same kind: for each of the 7 training cells, b is the mean
     exponent of the other 6, a is refitted on that cell's checkpoints up to N, and the residuals at
     those checkpoints are used. The hyperparameters maximise the summed log marginal likelihood (one
     independent GP per training cell), are then fixed, and the GP is conditioned only on the held-out
     cell's checkpoints up to N. The forecast adds the GP posterior mean and a posterior sample (signal
     part only) to each draw.
   - For every model: the forecast is the median EOL of the draws, the 90 % and 50 % intervals are
     the 5th-95th and 25th-75th percentiles, and EOL per draw is the first crossing at or after N on a
     25-cycle grid. The cycle-0 SOH is the fixed reference for fade and is not resampled, so no
     interval includes noise in the initial SOH.
   - Estimated-SOH history: the same forecasters, fed the held-out cell's M3 nested SOH estimates
     instead of its measured 1C SOH. Each estimate comes from the fold that held that cell out. Priors
     still come from the training cells' measured SOH, and the true EOL from measured SOH.
   - True EOL is interpolated linearly between the last checkpoint above the threshold and the first
     below it. Checkpoints at cycles 1500, 1700, 3400, 4700 and 4900 are missing for every cell (plus
     200 for Cell8 and 3300 for Cell3); they are listed in the data-quality table. Where the bracket
     spans a gap of more than 100 cycles, the tables mark the truth as interpolated across a gap.
   - Cells that never fall below the threshold in the data are censored. No EOL is invented for them;
     they are only checked for whether the forecast lies beyond the last observed cycle.

## Results

All numbers below come from `docs/results_tables.md`, which the pipeline renders from `results.json`.

### SOH estimation

SOH is the measured 1C discharge capacity divided by the 740 mAh nominal capacity. The chart at the
top of this page shows the headline model (M3) for each cell. Pooled held-out error over 519 checkpoints, SOH
percentage points:

| Model | RMSE | MAE |
|---|---|---|
| Cycle-number linear baseline | 2.175 | 1.533 |
| Ridge, fixed 3.6-3.9 V window, alpha 1 (window chosen with all cells in view) | 0.876 | 0.483 |
| Ridge, fixed window + window temperature | 0.860 | 0.458 |
| M2 nested ridge (window and alpha chosen per fold) | 0.978 | 0.525 |
| **M3 nested ridge (window, smoothing, feature set and alpha chosen per fold): headline** | **0.929** | **0.490** |

The headline SOH result is the M3 nested ridge: 0.929 pp RMSE and 0.490 pp MAE. That is 0.049 pp
RMSE better than M2 nested and 0.053 pp worse than the M1 fixed window. Like M2, it is less optimistic
than the fixed window but not leak-free. The candidate grid (32 windows with starts 3.50-3.85 V and
widths 0.10-0.30 V, 5 smoothing widths, 2 feature sets, 6 alphas) was designed after looking at all
8 cells; only the choice within the grid is made per fold.

Choices per fold (`docs/results_tables.md`):
- 6 folds chose 3.50-3.80 V with 41-point (80 mV) smoothing plus temperature, alpha 0.01-0.1.
- Cell5 chose 3.65-3.95 V, 41 points, temperature, alpha 10.
- Cell7 chose 3.65-3.85 V, 21 points, window features only, alpha 1.

After the first M3 run chose 41 points (then the largest smoothing width) in 7 of 8 folds and alpha
0.01 (then the smallest) in 3, the grid was extended to 61 and 81 points and alpha 0.001. No fold
chose them, every fold's choice was unchanged, and the pooled result is the same, so no smoothing or
alpha choice is now on the edge of the grid. The window start is: 6 folds chose 3.50 V, the lowest
start in the grid. Starts below 3.50 V were not tried.

Why 3.50-3.80 V works in M3, when the 11-point windows ending at 3.80 V in the robustness study do
not: the temperature feature, not the wider smoothing. At 11 points and alpha 1, adding temperature
takes 3.50-3.80 V from 1.331 to 0.867 pp RMSE (robustness table in `docs/results_tables.md`). A
one-off check outside the pipeline gave 0.814 pp at 41 points with temperature and alpha 0.01, and
1.374 pp at 41 points without temperature. The same check found the 41-point dQ/dV peak within
4 mV of the 3.80 V upper edge in 99 % of checkpoints (48 % at 11 points), so 80 mV smoothing does not
bring the peak inside the window. Why temperature helps these windows so much was not tested.

Against M2 nested, M3 is better on 6 cells and worse on Cell3 (0.464 vs 0.375 pp) and Cell8 (0.563 vs 0.427 pp).

Two checkpoints carry most of the ridge RMSE for Cell2 and Cell5. At Cell5 cycle 5000, SOH drops from
81.8 % to 61.6 %; the pseudo-OCV discharge capacity drops as well, so the drop appears real. At Cell2
cycle 7400, SOH dips to 67.8 % between 75.3 % and 76.0 %, and the 1C capacity is 52 mAh below the
pseudo-OCV capacity, so the 1C measurement is the likely outlier. Both are flagged in the data-quality
table and kept.

### Window robustness

![Window robustness](figures/window_robustness.png)

This study is exploratory: each of the 32 windows is evaluated leave-one-cell-out at alpha 1, so each
error is held out for that window, but reading off the best window uses all 8 cells. Windows that hold
the whole main dQ/dV peak (3.70-3.81 V), i.e. start at or below 3.70 V and end at or above 3.85 V, give
0.85-0.95 pp RMSE. Windows ending at or below 3.80 V cut the peak and give 1.32-5.63 pp. For 3.55-3.75
and 3.60-3.75 V (checked by hand) the "peak" sits on the upper edge in 99 % of checkpoints. Windows starting at or above
3.80 V give 2.60-4.41 pp. Windows starting at 3.75 V cut the low-voltage side of the peak and give
1.04-1.12 pp. That is between the two groups and still well below the 2.175 pp cycle-number baseline.
At 11-point smoothing without temperature, the method holds up only if the window holds most of the
main peak. With temperature added (last column of the robustness table), windows ending at 3.80 V
improve from 1.32-1.62 to 0.87-1.24 pp, while windows that hold the whole peak stay at 0.85-0.89 pp.
The heatmap shows the 11-point, no-temperature case only; it is not the configuration M3 chooses.

### Temperature

At cycles 3500 and 3700 the pseudo-OCV tests of all 8 cells ran at 23.3-26.3 C instead of 40 C
(16 checkpoints). On these, adding window temperature as a feature reduces the ridge error from
1.014 to 0.412 pp RMSE, and the mean error from +0.940 to -0.007 pp. Pooled over all 519 checkpoints
it goes from 0.876 to 0.860 pp. Cell1 cycle 1600 reads 0.5 C on every curve; it is flagged as a
sensor fault and its temperature imputed. (The M1 note counted 17 cold checkpoints because it included
this sensor fault.)

### RUL

![RUL fan chart](figures/rul_fan_chart.png)

Cell4 and Cell7 are shown because they are the fastest- and slowest-fading cells. They were chosen
before the forecasts were computed.

The fan chart shows model (a). EOL 80 %, measured SOH history (all 8 cells reach it, between cycles
4395 and 7337). Coverage is given with its exact binomial lower and upper bounds (each one-sided
95 %):

| Method | Forecast from cycle | MAE (cycles) | Mean abs error (% of true remaining life) | 90 % interval covers (bounds) | Median 90 % width (cycles) | 50 % interval covers (bounds) | Median 50 % width (cycles) |
|---|---|---|---|---|---|---|---|
| Linear extrapolation | 1000 | 1423 | 31.2 | - | - | - | - |
| Linear extrapolation | 2000 | 804 | 23.0 | - | - | - | - |
| Linear extrapolation | 3000 | 591 | 23.9 | - | - | - | - |
| (a) Power law with prior | 1000 | 445 | 9.6 | 8 / 8 (69-100 %) | 3821 | 5 / 8 (29-89 %) | 1429 |
| (a) Power law with prior | 2000 | 456 | 13.6 | 8 / 8 (69-100 %) | 2499 | 3 / 8 (11-71 %) | 984 |
| (a) Power law with prior | 3000 | 406 | 18.3 | 7 / 8 (53-99 %) | 1614 | 2 / 8 (5-60 %) | 632 |
| (b) Square root + linear with prior | 1000 | 645 | 15.1 | 8 / 8 (69-100 %) | 3813 | 3 / 8 (11-71 %) | 1376 |
| (b) Square root + linear with prior | 2000 | 540 | 16.3 | 8 / 8 (69-100 %) | 2772 | 4 / 8 (19-81 %) | 1059 |
| (b) Square root + linear with prior | 3000 | 452 | 18.6 | 8 / 8 (69-100 %) | 1954 | 3 / 8 (11-71 %) | 732 |
| (c) Power law + GP on residuals | 1000 | 446 | 9.6 | 8 / 8 (69-100 %) | 3856 | 6 / 8 (40-95 %) | 1435 |
| (c) Power law + GP on residuals | 2000 | 459 | 13.8 | 8 / 8 (69-100 %) | 2490 | 3 / 8 (11-71 %) | 1001 |
| (c) Power law + GP on residuals | 3000 | 407 | 18.3 | 7 / 8 (53-99 %) | 1628 | 2 / 8 (5-60 %) | 641 |

This comparison is descriptive. With 8 test cells and no inner selection, no model is named best.

- (a) and (c) are within 4 cycles of each other in MAE at every horizon, and within 19 cycles for
  every cell and horizon at 80 %.
- (b) has a larger MAE than (a) at N = 1000 (645 vs 445 cycles); the difference narrows to 452 vs 406
  by N = 3000. With 8 cells and a truth uncertain by roughly 150-200 cycles for Cell2 and Cell5, this
  difference is not evidence that one model is better. (a) and (c) barely improve with more data.
- As a share of the remaining life, the error of (a), (b) and (c) grows with horizon.
- The 90 % intervals cover 7-8 of 8, which with 8 cells is consistent with a true coverage anywhere
  from 53 % to 100 %.
- The 50 % intervals cover 2-6 of 8. Even 2 of 8 is consistent with a true coverage of 50 %
  (bounds 5-60 %). No conclusion about calibration is possible at either level.
- The three horizons reuse the same 8 cells, so their counts are not independent and are not pooled.

What the GP in (c) learns: its kernel is fitted per fold and per forecast origin on the training
cells' residuals around prior-b power-law fits to their own checkpoints up to N, the same kind of
residual (c) then conditions on for the held-out cell. Those residuals are small and smooth: the
fitted amplitude is 0.17-0.25 pp, the length scale 481-763 cycles and the white-noise variance
0.003-0.005 pp² in every fold (kernels in `docs/results_tables.md`). Cell5's drop at cycle 5000 lies
after every forecast origin, so it no longer enters the kernel. The GP correction is therefore small:
the median EOL of (c) differs from that of (a) by 3 cycles on average over the 48 forecasts, and is
earlier in 40 % of them.

An earlier version fitted the kernel on residuals around each training cell's
full-history least-squares fit, which is not the kind of residual (c) conditions on. That kernel was
dominated by Cell5's drop (length scale 140-210 cycles, amplitude 1.2-1.8 pp in the folds that
trained on Cell5) and gave 80 % MAE of 439 / 436 / 419 cycles with 90 % coverage 8 / 8 / 8. The
matched kernel gives 446 / 459 / 407 and 8 / 8 / 7.

**RUL from estimated SOH.** A vehicle would not have measured 1C capacity. Feeding the forecasters the
held-out cell's own M3 nested SOH estimates raises the 80 % MAE of (a) from 445 / 456 / 406 to
499 / 558 / 528 cycles at N = 1000 / 2000 / 3000 (+12 %, +22 %, +30 %). Its 90 % coverage falls from
8 / 8 / 7 to 8 / 7 / 7 of 8. (c) rises by +11 %, +22 % and +29 %, (b) by +5 %, +14 % and +23 %, and
linear extrapolation by +11 %, +21 % and +22 % (table in `docs/results_tables.md`). For every model
the penalty grows with horizon. The reason was not tested.

For Cell2 and Cell5 the true 80 % EOL lies between checkpoints 4800 and 5000, because 4900 is missing.
Cell5 falls from 81.8 % to 61.6 % across that 200-cycle gap, so its interpolated EOL (cycle 4818) could
be anywhere from 4800 to 5000. That is roughly 150 cycles of uncertainty in the truth, comparable to
the forecast errors being measured.

At 80 %, linear extrapolation forecasts EOL too early for every cell and horizon, because early fade
is faster than later fade. For (a) at N = 3000, the forecast is too late for Cell2, Cell5, Cell6 and
Cell8 by 351-819 cycles, and for Cell3 by 12. Its one miss of the 90 % interval is Cell5 from
cycle 3000.

EOL 75 % reaches only 2 cells: Cell2 at about cycle 7304 (by the cycle-7400 dip, the likely 1C outlier)
and Cell5 at about cycle 4867 (by the sudden drop). The other 6 are censored, so results at 75 % are
weak:

- With measured history, MAE is 1212-1266 cycles for (a), 1267-1358 for (b), 1207-1269 for (c), and
  1179-1271 for linear.
- (a), (b) and (c) miss Cell5 by 2203-2649 cycles at every horizon, and their intervals cover 1 of 2.
- For the censored cells, a forecast before the last observed cycle is known to be too early. (a) put
  the forecast beyond the last observed cycle for 4, 5 and 4 of 6 cells (N = 1000, 2000, 3000). (b)
  did so for 2, 2 and 2, (c) for 4, 5 and 4, and linear for 0, 1 and 1.

Per-cell forecasts, intervals and errors are in `docs/results_tables.md`.

### Second dataset: CALCE CS2

The same methods were run on 8 CALCE CS2 cells (1100 mAh LiCoO2, 0.5C charge, 0.5C or 1C discharge).
The tests and their pass limits were fixed in `docs/cs2_transfer_design.md` and committed before any
model saw this data. SOH here is relative to each cell's own initial capacity, not rated capacity.
Intervals are 95 % bootstraps over cells.

| Test | Verdict | Numbers |
|---|---|---|
| SOH, trained and tested within CS2 (6 cells) | Works | RMSE 1.736 pp vs 3.448 pp for the cycle-number baseline; better on 6 of 6 cells |
| RUL within CS2 (8 cells), power law with prior | Does not work | MAE 318 / 196 / 114 cycles from cycle 100 / 200 / 300, vs 221 / 110 / 132 for linear extrapolation |
| SOH, trained on Oxford, applied to CS2 | Does not transfer | RMSE 4.64x the within-CS2 RMSE (3.23-8.14); limit 1.5x |
| RUL with the Oxford prior on CS2 | Partly transfers, unresolved | MAE 1.40 / 1.18 / 1.97x that of the CS2 prior; limit 1.25x; worse than linear extrapolation at all 3 origins |
| Temperature | NOT RUN | The 6 Arbin cells record no temperature |

The Oxford-to-CS2 SOH test changes cell type and charge rate (about C/18 to 0.5C) together, so it cannot
say which one causes the failure. A follow-up, also fixed in advance, trained on Oxford's 1C charges instead:

- Main verdict: the failure is not explained by charge rate. RMSE on CS2 is 8.06 pp after slow-charge training and
  9.85 pp after 1C training, against 1.74 pp for the within-CS2 model. The increase comes from the model
  configuration chosen on the 1C data; with the slow-charge configuration, 1C training gives 7.45 pp.
- Control on the same Oxford cells: a rate change alone does break the model. Trained on slow charges and
  applied to 1C charges, it has 2.71 pp RMSE, against 0.85 pp when trained on 1C. The rate step there is about
  twice the one between Oxford and CS2, so this does not measure the rate effect on CS2.
- Secondary variant, reported without a verdict: when each feature is measured from its start-of-life value, 1C
  training cuts the RMSE on CS2 from 10.75 to 3.55 pp, or 2.04x the within-CS2 error (1.37-3.91; limit 1.5x).
  This points towards a rate effect, but whether that variant transfers is open.

The reading fixed in the design for these two verdicts: a rate change can break the model, but matching it more
closely does not repair this transfer. The cause of the failure is still not known. Details: `docs/cs2_charge_rate_results.md`.

CS2_8 and CS2_21 are left out of the SOH tests because their charge
curves jump between two files in July 2010 with no matching change in capacity; the cause was not found.
Details: `docs/cs2_transfer_results.md` and `docs/cs2_data_report.md`.

To reproduce, extract the 8 CS2 zips listed in `docs/decisions.md` into `data/raw/calce_cs2/extracted/`,
then run `scripts/cs2_data_checks.py` (about 2 minutes), `scripts/run_cs2_transfer.py` (about 7 minutes) and
`scripts/run_cs2_charge_rate.py` (about 2 minutes).
Data: CALCE Battery Data Archive, https://web.calce.umd.edu/batteries/data/. CALCE asks publications to
cite the database and at least 3 of its articles. This project cites:

1. N. Williard, W. He, M. Osterman, M. Pecht, "Comparative Analysis of Features for Determining State of Health in
   Lithium-Ion Batteries", International Journal of Prognostics and Health Management, 4(1), 2013.
   https://doi.org/10.36001/ijphm.2013.v4i1.1437
2. W. He, N. Williard, M. Osterman, M. Pecht, "Prognostics of lithium-ion batteries based on Dempster-Shafer theory and
   the Bayesian Monte Carlo method", Journal of Power Sources, 196(23), 10314-10321, 2011.
   https://doi.org/10.1016/j.jpowsour.2011.08.040
3. Y. Xing, E. W. M. Ma, K.-L. Tsui, M. Pecht, "An ensemble model for predicting the remaining useful performance of
   lithium-ion batteries", Microelectronics Reliability, 53(6), 811-820, 2013.
   https://doi.org/10.1016/j.microrel.2012.12.003

What was and was not checked about these articles is in `docs/calce_citations.md`.

### Third dataset: XJTU

39 LISHEN 18650 cells (2000 mAh, LiNi0.5Co0.2Mn0.3O2) in four groups. All cells are the same type; only the way they are
used differs. This takes the cell type out of the question, which the first two datasets could not. The groups also
differ in how the scored charge was measured (3C in one group; warmer and not fully empty in another), so use and measurement stay mixed.
Design and limits were committed before any result (`docs/xjtu_design.md`).

| Test | Verdict | Numbers |
|---|---|---|
| Trained and tested within one kind of use | Works in all 4 groups | RMSE 0.74 to 1.90 pp vs 2.19 to 2.87 pp for counting cycles; better on 38 of 39 cells |
| Fixed windows: trained on simple use (2C charge, 1C discharge), applied to three other uses | 1 partly transfers, 2 do not | 2.39x, 3.99x and 8.44x the error of the model trained there; limit 1.5x |
| Trained on Oxford, applied to XJTU | Does not transfer | 6.3 to 20.7x in the four groups |
| Trained on CS2, applied to XJTU | Partly transfers to 1 of 4 groups, unresolved | only when each cell is compared with its own start: 1.04x (0.61-1.92) |
| Follow-up, fixed windows: trained on three uses, applied to the fourth | Does not transfer | 2.1 to 14.2x; worse than the best single-use model in all 4 groups |
| Follow-up, fixed windows: rated capacity as the label | The start reference is not the cause | no headline pair transfers |
| Follow-up after the review: windows that move with each cell's first peak | A part of the cause | pairs that do not transfer: 10 of 12 with fixed windows; 5 and 4 (initial label) and 8 and 7 (rated label) with moving windows; 3 to 7 of the 12 verdicts are unresolved |

The method can be trained again for a new use. A model with fixed voltage windows mostly cannot be carried over to the same cell type used
in another way. In the group charged at 3C the main peak sits higher, so it leaves the window or is misread as ageing. Moving the windows with the
peak lowers the median error (from 5.98 to 2.31 or 1.62 pp with the initial label, from 3.93 to 3.77 or 2.49 pp with the rated label), but up to 3 of
the 12 pairs get worse, and no model from elsewhere reaches the limit on the 3C group. An earlier version of this text
said that a model can never be carried over; a review showed that this went too far. Details: `docs/xjtu_results.md`.

To reproduce, extract `Battery_Dataset.zip` (2.4 GB) into `data/raw/xjtu/extracted/`, then run `scripts/ingest_xjtu.py`
(1 minute), `scripts/run_xjtu_tests.py` (20 minutes), `scripts/run_xjtu_followup.py` (12 minutes), `scripts/run_xjtu_relative.py` (15 minutes) and `scripts/report_xjtu.py`.
Data: F. Wang et al., "Physics-informed neural network for lithium-ion battery degradation stable modeling and prognosis",
Nature Communications 15, 4332, 2024, https://doi.org/10.1038/s41467-024-48779-z; dataset
https://doi.org/10.5281/zenodo.10963339 (CC BY 4.0).

### Rebuilding the demo

After all the scripts above, `.venv\Scripts\python -m scripts.build_demo` writes `demo/data.js`. It stops with an error if a
sentence on the page no longer matches the results.

## Limitations

- The headline results use 8 Oxford cells, one manufacturer and chemistry (Kokam pouch), one chamber temperature (40 C), one lab
  protocol (CC-CV charge, Artemis urban drive-cycle discharge). On CALCE CS2 the SOH method works
  when retrained, but the Oxford-trained model does not transfer. Other temperatures and field data
  are untested.
- Features come from a 40 mA pseudo-OCV charge (about 18 h for a full charge), not a vehicle charge
  at higher current; dQ/dV peaks broaden and shift at higher current.
- The candidate grid (windows, smoothing widths, feature sets, alphas) and the temperature-fault rule
  were designed after looking at all cells. Only the choice within the grid is made inside each fold,
  so the M3 headline is less optimistic than the fixed window but not leak-free. The fixed-window
  numbers are kept only for comparison.
- SOH labels have measurement outliers (Cell2 cycle 7400, Cell2 from cycle 5000, Cell5 cycle 5000).
  These also set the true EOL at 75 % for both uncensored cells.
- RUL uses 8 cells, so each prior (`b`, `c`, GP kernel) comes from 7 cells. The intervals reflect
  prior spread and a bootstrap of the early checkpoints after cycle 0. They exclude noise in the
  cycle-0 SOH and model-form error such as the sudden drop of Cell5.
- The GP kernel in (c) is fitted on the 7 training cells' early residuals (9-28 checkpoints each
  after cycle 0), and it sees no sudden drops, because none happens before cycle 3000. It cannot anticipate an event
  like Cell5's drop.
- The estimated-SOH RUL uses estimates from the M3 nested SOH model. Its priors still come from the
  training cells' measured 1C SOH, which a fleet operator would have only from lab tests of similar cells.
- True EOL is interpolated between checkpoints. Across the missing cycle-4900 checkpoint (Cell2 and
  Cell5 at 80 %, Cell5 at 75 %) the truth is uncertain by up to about 150-200 cycles.
- The dQ/dV peak of aged cells is flat (about 90 mV wide), so the peak-voltage feature is noisy.
- Temperature correction is tested only on the 16 cold checkpoints of this dataset (all at 23-26 C).

## About this project

- `demo/data.js` holds curves derived from the Oxford data and is available under the same licence,
  [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). The fonts in `demo/fonts/` are under the SIL Open Font License.
- "Committed before the results" refers to the development history. It is not part of this repository, so the commit
  numbers quoted in the documents cannot be looked up here.
- Built together with an AI coding assistant. The reviews mentioned in the documents were done by a separate AI
  reviewer; no outside expert has reviewed this work.

Author: Aryan Patil
