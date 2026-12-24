# CALCE CS2 transfer tests: design (fixed before any CS2 model result)

Written 2026-12-23, at the end of phase 1. When this was written, no model had been fitted to, or scored on,
CS2 data. The choices below rest on four things only:
- the data checks in `docs/cs2_data_report.md`;
- label-free looks at the CS2 charge curves (CC coverage, dQ/dV peak positions);
- the CS2 capacity histories (cycles per cell, EOL cycles);
- existing Oxford results.

Any later change to this design must be logged in `docs/decisions.md` with its date and reason, and both
the original and the changed result must be reported.

Cells:
- **Arbin** = CS2_33 and CS2_34 (0.5C discharge), CS2_35 to CS2_38 (1C discharge).
- **txt** = CS2_8 and CS2_21 (0.5C discharge).
- All eight cells charge at the same CC 0.55 A (0.5C) to 4.2 V, then CV to 0.05 A.

## (a) SOH label

- **Primary: SOH = 100 x Q_d / Q_init.** Q_d is the cycle's discharge capacity at the cell's own rate. Q_init
  is the median Q_d of the cell's first 5 kept cycles.
  - Why: initial capacity is 97.8-105.4 % of the 1100 mAh rating and depends on the discharge rate (the 1C
    cells start 0.6-2.3 % lower). A rated-capacity label would mix those offsets into SOH.
  - This label also makes EOL "80 % of initial", as requested.
- **Secondary: SOH_rated = 100 x Q_d / 1100 mAh.** This is the Oxford code's actual definition: capacity / 740 mAh,
  with the 80 % EOL applied to it (see `docs/cs2_data_report.md`, section 2). Its headline numbers are reported too.
- **EOL (confirmed by the project owner on 2026-12-23, before any CS2 model result):** 80 % of initial is the primary EOL, and 75 % is also reported. Under 80 % of rated capacity, CS2_8
  is censored. Under 75 % of initial, CS2_8 and CS2_21 are censored.
- **Range for SOH estimation:** kept cycles before the cell's first 10-cycle block (cycles 10b+1 to 10b+10)
  whose median SOH falls below 60 % of initial.
  - Why: Oxford's labels span about 100 % down to 61.6 % of rated, so this range matches the Oxford range.
  - It also stops before the Arbin cells' late knee, where the CC charge stops covering the windows
    (cycle counts in `docs/cs2_data_tables.md`, coverage table).
  - In-range kept cycles: CS2_33 651, CS2_34 692, CS2_35 714, CS2_36 705, CS2_37 782, CS2_38 827,
    CS2_8 690, CS2_21 467.
- Every kept cycle carries a label. There are no 100-cycle checkpoints as in Oxford.

## (b) Window features and normalisation

**Curve.** Features use only the CC-phase samples of the charge (`charge_curves.parquet`, `phase == "CC"`):
0.55 A, up to and including the first sample at or above 4.19 V. The existing functions in
`src/battery/features.py` are reused unchanged on (voltage_V, 1000 x charge_Ah): a monotonic curve, a 2 mV grid
and Savitzky-Golay dQ/dV. The features are:
- `window_charge_mAh`;
- `ic_peak_height_mAh_per_V`;
- `ic_peak_voltage_V` (largest dQ/dV peak inside the window).

There is no temperature feature (section f).

**The txt cells are excluded from every charge-curve test (tests 1 and 2).** Both txt cells show a step
change of about -150 mV in their charge curves in July 2010, with no change in capacity
(`docs/cs2_data_report.md`, section 7). Window features from those curves measure the test setup, not
ageing. SOH estimation on CS2_8 and CS2_21 is therefore NOT RUN. They stay in the capacity-only RUL tests.

**Test 1 grid (CS2 voltages).**
- Absolute windows with starts at 3.80, 3.85, 3.90, 3.95 and 4.00 V, widths 0.10, 0.15, 0.20 and 0.30 V, and an
  end at or below 4.15 V: 16 windows.
- Smoothing of 11, 21, 41, 61 or 81 points; ridge alpha from `config.RIDGE_ALPHAS_M3`.
- That gives 480 configurations, the same grid shape as the Oxford M3 nested model without its temperature option.
- Why this span: at 0.5C, the CS2 main dQ/dV peak sits at 3.88-4.06 V over the in-range Arbin cycles (median
  3.91 V). The CC charge covers 3.80-4.15 V in 98.4-99.3 % of the in-range Arbin kept cycles. Below 3.80 V,
  coverage falls, because the CC start voltage rises with age.
- **Evaluation set:** in-range kept Arbin cycles whose CC charge spans 3.80-4.15 V, the same set for every
  configuration. That is about 4300 cycles; the exact count is reported.

**Zero-shot normalisation (test 2), fixed now:**
- Window charge and dQ/dV peak height are divided by the rated capacity (740 mAh Oxford, 1100 mAh CS2). This
  gives a fraction of rated capacity, and a fraction of rated capacity per volt.
- Windows are placed relative to each cell's own start-of-life main peak, V_ref:
  - CS2: the median main-peak voltage over the first 5 kept cycles, with the peak searched in 3.85-4.10 V.
  - Oxford: the main peak of the cycle-0 pseudo-OCV charge, searched in 3.60-3.90 V.
  - The window is [V_ref - d_lo, V_ref + d_hi], with d_lo in {0.05, 0.10} V and d_hi in {0.05, 0.10, 0.15} V.
  - The window stays fixed over each cell's life, so the peak's ageing shift stays visible. The peak-voltage
    feature becomes `ic_peak_voltage_V - V_ref`.
- A (d_lo, d_hi) pair is used only if its window is covered on at least 95 % of the in-range Arbin CC
  charges. This is checked from curves alone, before any model is fitted.
- **Assumption, NOT verified:** that Oxford's main pseudo-OCV peak and CS2's main 0.5C peak are the same
  electrode transition. Both cells are cobalt-oxide cathodes on graphite, but this was not checked against a
  source.
- **Known mismatch that this normalisation cannot remove:** Oxford features come from a 40 mA (about C/18)
  pseudo-OCV charge. CS2 features come from a 0.5C charge, so polarisation shifts the CS2 curve upward and
  broadens and lowers its peaks. That is the main reason zero-shot transfer may fail, and it is one thing
  test 2 measures.

## (c) Test 1: within CS2

**SOH: nested leave-one-cell-out over the 6 Arbin cells.**
- For each held-out cell, the configuration (window, smoothing, alpha) is chosen by inner leave-one-cell-out
  RMSE over the other 5 cells (`models.evaluate_nested_loco`), then refitted on all 5 and scored on the
  held-out cell.
- Baseline: `predict_cycle_number_linear` in the same folds.
- The chosen configuration of each fold is reported.

**The 0.5C vs 1C discharge confounder.** Only 2 Arbin cells discharge at 0.5C and 4 at 1C, and the rate
changes both the capacity label and the ageing. The charge (the feature source) is the same 0.5C CC in every
cell. Three measures:
1. The label is relative to each cell's own initial capacity, so the start-of-life rate offset in capacity is
   removed by construction.
2. Errors are reported per rate group as well as pooled. In a fold that holds out a 0.5C cell, only one
   0.5C cell is left in training, so a group gap here is a finding, not noise to be averaged away.
3. **Leave-one-rate-group-out check:** train on the 4 1C cells and predict the 2 0.5C cells, then the reverse.
   - It uses one fixed configuration: the one chosen most often by the 6 outer folds, with ties broken by
     the lower mean inner RMSE.
   - It is a check, not a headline, because that choice used the outer folds' selections.

**RUL: leave-one-cell-out over all 8 cells**, with capacity only, so the txt cells take part.
- History:
  - 10-cycle block medians of kept-cycle SOH (median of at least 3 kept cycles).
  - Block b covers global cycles 10b+1 to 10b+10 and sits at cycle coordinate 10b, so block 0 is the "cycle 0"
    reference that `rul.fade_fraction` requires.
  - True EOL is the crossing on the same blocks (`rul.eol_crossing_cycle`). It is 5.5 cycles earlier than the
    midpoint convention in the data report, and the offset is the same for predictions and truth.
- Forecasters, unchanged from `src/battery/rul.py`:
  - linear extrapolation;
  - (a) power law with a population prior on b;
  - (b) sqrt-linear with a prior;
  - (c) power law plus a residual GP.
- Forecast origins at 100, 200 and 300 cycles. Oxford uses 1000-3000 cycles against 80 % EOL at 4395-7337 cycles; CS2
  80 % EOL is at 490-725 cycles (484-719 in the block coordinate below), and 300 cycles is before every CS2 EOL.
- Priors and GP kernel come from the 7 training cells (`rul.fit_fold_prior`), on their histories up to the
  last block before their first block below 60 % of initial.
  - Why: the Arbin cells fade on to 6-47 % through an accelerating knee that no power law fits, and Oxford
    priors come from histories that end at 61.6-78.8 % of rated.
- Forecast grid: every 5 cycles up to 6000. Oxford's grid is every 25 to 30000. These are new CS2 config
  constants; the Oxford constants are not changed.
- 2000 draws, `config.RANDOM_SEED`, and the same per-cell, per-origin seeding as `rul.evaluate_rul`.
- Thresholds: 80 % and 75 % of initial (primary), and 80 % of rated (secondary).
- Rate confounder: MAE is reported per rate group: 0.5C (CS2_8, 21, 33, 34) and 1C (CS2_35 to 38).
- Secondary: RUL from estimated SOH, using test 1's nested SOH estimates as the history, on the 6 Arbin cells
  only, as in Oxford M3.

## (d) Test 2: zero-shot Oxford to CS2 (SOH)

- Train a ridge on all 8 Oxford cells, using the normalised, peak-relative features of section (b), with no
  temperature feature.
  - The Oxford label is relabelled to SOH relative to each Oxford cell's cycle-0 capacity, so that it matches
    CS2's label.
  - The configuration (d_lo, d_hi, smoothing, alpha) is chosen by leave-one-cell-out on Oxford only.
- Predict the 6 Arbin cells with no refit and no CS2 label.
- Score on exactly test 1's evaluation cycles, keeping only those where the peak-relative window is also
  covered. The count is reported, and test 1 is re-scored on this same set for the ratio.
- **2a (zero-shot):** as above.
- **2b (start-of-life referenced):** each feature minus its value at the cell's start of life (Oxford: cycle 0;
  CS2: median of the first 5 kept cycles), with the model trained on those differences.
  - This uses no CS2 label; it only knows which cycles are the cell's first.
  - It removes cell-level offsets, such as polarisation shifts and capacity-to-rating ratios, but not
    differences in sensitivity.
- This test could also reveal a bias: polarisation can make the transferred model predict SOH consistently
  too high or too low. So mean error (bias) is reported next to RMSE for every cell.

## (e) Test 3: RUL prior transfer

- Forecaster (a), the power law, with b drawn from either of two priors:
  - **Oxford prior:** mean and sd of b over all 8 Oxford cells' full measured histories
    (`rul.population_prior_b` on the Oxford checkpoints). In the Oxford leave-one-cell-out folds, the fold
    means were 0.756-0.791 and the sds 0.047-0.079. The all-8 value is computed in phase 2.
  - **CS2 prior:** from the 7 CS2 training cells, the same as test 1.
- Everything else is held equal: the held-out cell's history and origins (100, 200, 300), a refitted from the
  same bootstrap of the same early data, the same seeds and the same grid.
- Why b can transfer across a 10x difference in cycle life: for fade = a x n^b, rescaling the cycle axis
  changes a only, and a is refitted on each held-out cell. So the test measures whether CS2 cells fade with
  the same curvature as Oxford cells.
- Thresholds: 80 % and 75 % of initial, measured history, all 8 cells.

## (f) Test 4: temperature, NOT RUN

Reasons:
1. The 6 Arbin cells record no temperature: no column, and 0 auxiliary temperature channels in `Info`.
2. The 2 txt cells log an uncontrolled room temperature (19-30 degC cycle means), with no setpoint, no
   temperature groups and only 2 cells, so there is nothing to leave out.
3. The txt charge curves are excluded anyway because of the setup step change (section b).

The Oxford window-temperature feature therefore cannot be tested on CS2.

## (g) Metrics, uncertainty and verdicts

**Metrics:**
- SOH, in percentage points of initial capacity: per-cell and pooled RMSE, MAE and mean error (bias).
- RUL: MAE in cycles and as a percentage of true EOL, mean error, and empirical coverage of the 90 % and
  50 % intervals with exact (Clopper-Pearson) 95 % bounds (`rul.coverage_lower_bound`, `coverage_upper_bound`).
  Censored cells are reported separately, as in Oxford.

**Uncertainty:**
- 95 % intervals come from a cell-level bootstrap: 2000 resamples of the held-out cells with replacement,
  `config.RANDOM_SEED`.
- Pooled metrics and paired ratios are recomputed within each resample, with the same cells for numerator and
  denominator.
- With 6 (SOH) or 8 (RUL) cells these intervals are coarse. They are reported as they come.

**Test 1 "the method works within CS2":**
- Nested RMSE must be below the cycle-number baseline pooled, and also in at least 5 of the 6 held-out cells.
- The exact one-sided sign-test p is reported: 6/6 gives p = 0.016, 5/6 gives p = 0.109.
- Otherwise "does not work". For RUL, (a) must beat linear extrapolation in MAE at 80 % at all 3 origins.

**Test 2 verdict.** R = RMSE(zero-shot) / RMSE(test 1 nested), pooled on the same cycles; F = 1.5.

| Verdict | Condition |
|---|---|
| transfers | 2a has R <= F |
| partly transfers | 2a has R > F, but 2b has R <= F, **or** 2a's RMSE is below the within-CS2 cycle-number baseline (it carries usable information without any CS2 label) |
| does not transfer | otherwise |

If the bootstrap 95 % interval of the deciding R contains F, the verdict is tagged "unresolved at this sample
size". It is not upgraded.

**Why F = 1.5.** It comes from the Oxford window-robustness table (`docs/results_tables.md`), measured against
the best fixed window (0.851 pp):
- Windows that contain the main peak cost 1.00-1.11x (the top 7 windows, 0.851-0.948 pp).
- Windows that keep only part of it cost 1.22-1.32x (3.75-x V windows, 1.039-1.120 pp).
- Windows that cut the peak cost 1.55-1.80x (3.60-3.80, 3.50-3.80 and 3.50-3.70 V; 1.321-1.533 pp).
- Windows that miss it cost 3-6.6x.
- The Oxford nested headline itself is 1.09x the best window (0.929 pp).

So R <= 1.5 means that moving to a new cell type costs no more than a partly suboptimal window choice on the
home dataset. R > 1.5 costs as much as cutting the informative part of the curve. This is a judgement, fixed
here before any CS2 result.

**Test 3 verdict.** R_RUL = MAE(a, Oxford prior) / MAE(a, CS2 prior), at 80 % of initial, measured history, at
each origin.

| Verdict | Condition |
|---|---|
| transfers | R_RUL <= 1.25 at all 3 origins |
| partly | R_RUL <= 1.25 at 1 or 2 origins, **or** (a) with the Oxford prior beats linear extrapolation at all 3 origins |
| does not transfer | otherwise |

The 1.25 comes from the Oxford spread between two reasonable forecasters: (b)/(a) MAE at 80 % on measured
history is 645/445 = 1.45, 540/456 = 1.18 and 452/406 = 1.11 (median 1.18). A prior that costs at most 1.25x is
within the cost of picking the second-best forecaster at home. The "unresolved" tag applies as for test 2.

## (h) Reported whatever the outcome

- Every table above: per cell, pooled and per rate group, with bootstrap intervals.
- Both SOH labels (initial and rated) and all EOL thresholds.
- The configuration chosen per fold, for test 1 and test 2, and the evaluation-set sizes.
- Every exclusion with its count: dropped cycles by rule, out-of-range cycles, uncovered windows, peak-relative
  window pairs failing the 95 % rule, and the txt cells.
- Negative results stated as plainly as positive ones: if a test gives "does not transfer" or "does not work",
  that is the headline for that test.
- Censored RUL cells, and forecasts that predict no crossing.
- Anything in this design that could not be run is reported as NOT RUN with its reason.
- Any deviation from this design, with its date and the result under both the original and changed design.
- The Oxford results stay unchanged. Their SHA-256 values are in `docs/cs2_baseline_sha256.txt`, and are
  checked at the end of every phase.

## (i) Citations

The CALCE source page asks publications to cite the CALCE battery database and at least 3 articles referenced
by CALCE (`docs/decisions.md`).

- **Database:** the CALCE Battery Data Archive, Center for Advanced Life Cycle Engineering, University of
  Maryland, https://web.calce.umd.edu/batteries/data/ (accessed 2026-12-23). This is only the page the data came from.
- **Articles: NOT YET CHOSEN.** `docs/research_notes.md` lists no CALCE article, and no CALCE articles page
  or paper is available offline in this repository. None is named here, so that none is invented.
  - They must be chosen from CALCE's own list before any CS2 result is published, and recorded in
    `docs/research_notes.md` with their source.
