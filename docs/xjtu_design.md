# XJTU tests: design (fixed before any XJTU model result)

Written 2026-12-24. When this was written, no model had been fitted to, or scored on, XJTU data. The choices rest on:
- the structure and quality checks in section 1;
- label-free looks at the charge curves (coverage, start voltage, main dQ/dV peak position);
- the capacity of the first, second, last and best cycle of each cell, which I saw while checking the reader;
- the existing Oxford and CS2 results.

Any later change must be logged in `docs/decisions.md`, and both the original and the changed result reported.

## 1. Data

- **Source:** Wang et al. 2024, Nature Communications 15, 4332, https://doi.org/10.1038/s41467-024-48779-z.
  Dataset https://doi.org/10.5281/zenodo.10963339, licence CC BY 4.0. Downloaded 2026-12-24 with the project owner's
  approval: `Battery_Dataset.zip`, 2,438,769,934 bytes, MD5 as published by Zenodo, SHA-256
  `009deeda5ca935bf7b6230497aa492db12af120b6fc5211a9af05352affe55b1`.
- **Cells:** LISHEN 18650, LiNi0.5Co0.2Mn0.3O2, rated 2000 mAh, 2.5 to 4.2 V, room temperature.
- **Used:** batches 1 to 4 (39 cells, 17,255 cycles). The usable cycles are those with a 1C discharge to 2.5 V, so that every
  capacity label is measured in the same way.

| Batch | Cells | Charge | Discharge | Usable cycles |
|---|---|---|---|---|
| 1 | 8 | 2C | 1C every cycle | 3210 |
| 2 | 15 | 3C | 1C every cycle | 3727 |
| 3 | 8 | 2C | 0.5, 1, 2, 3, 5C in turn, to 2.5 V | 920 (the 1C cycles) |
| 4 | 8 | 2C | the same rates in turn, to 3.0 V, then a capacity test | 945 (the capacity tests) |

- **Batches 5 and 6 (random use, satellite use): NOT RUN.** Batch 5 has a capacity test only about every 11 cycles and batch 6
  tests capacity at 0.5C, so their labels are not comparable with the others without extra assumptions.
- **Checks passed:** 17,255 of 17,255 cycles read; the tester's capacity equals the authors' summary in every cycle; our own
  integration of the current agrees with it within 0.65 mAh.
- **Dropped:** cycle 1 of each cell (0.2C discharge) and one cycle (batch 1, cell 1, cycle 390) whose discharge ends with a
  4.64 V reading.
- **Capacity range:** the tests stop when a cell falls below 1600 mAh, 80 % of rated. That is only about 82 to 89 % of the
  cell's own first 1C capacity. The range to be estimated is therefore narrower than for Oxford (100 to 62 %) and CS2
  (100 to 60 %), so RMSE values must not be compared between datasets. Only ratios on the same cycles are.

## 2. Label and features

- **Label:** SOH = 100 x capacity / median capacity of the cell's first 5 usable cycles, as for CS2. Secondary label: percent
  of rated capacity.
- **Curve:** the constant-current part of the charge just before that discharge, up to the first sample at 4.19 V.
- **Features, unchanged:** charge in a voltage window, dQ/dV peak height, dQ/dV peak voltage. No temperature feature.
- **Windows:** starts 3.70, 3.75, 3.80, 3.85, 3.90, 3.95 V; widths 0.10, 0.15, 0.20, 0.30 V; end at or below 4.15 V (22 windows).
  Smoothing 11 to 81 points and ridge alpha as before.
- **Evaluation set:** usable cycles whose curve covers 3.70 to 4.15 V. That is 100 % of batches 1, 3, 4 and 99.8 % of batch 2.

## 3. Test A: does the method work within one usage pattern?

Nested leave-one-cell-out inside each batch, against the cycle-number baseline in the same folds.

- **Works:** pooled RMSE below the baseline, **and** better in at least 7 of 8 cells (12 of 15 for batch 2). By chance alone that
  has a probability of 0.035 (0.018).
- Otherwise it does not work.

## 4. Test B: same cell type, another way of using it

Choose the configuration and train on one batch only, then predict every cell of another batch. All 12 ordered pairs are
run. **The headline pairs are the three that start from batch 1**, the simplest use: to 2 (faster charge), to 3 (changing
discharge rates) and to 4 (changing rates, partial discharge).

R = RMSE(trained on X, scored on Y) / RMSE(test A inside Y), on the same cycles. F = 1.5, the limit already used for CS2.

| Verdict | Condition |
|---|---|
| transfers | R <= 1.5 |
| partly transfers | R > 1.5, but RMSE is below batch Y's own cycle-number baseline |
| does not transfer | otherwise |

## 5. Test C: another cell type

Exactly the CS2 procedure (`docs/cs2_transfer_design.md`, sections b, d, g): features divided by rated capacity, windows placed
relative to each cell's own main peak at the start of life, no XJTU label used. Two sources: Oxford (8 cells) and CS2 (the 6 Arbin
cells). Headline target: batch 1. The other batches are reported.
- XJTU peak search: 3.74 to 3.95 V (label-free: the peak sits at 3.77 to 3.80 V in batches 1, 3, 4 and 3.81 to 3.89 V in batch 2).
- A window is used only if it is covered in at least 95 % of the target's cycles (and, for CS2 as source, of the CS2 cycles).
- Variants 2a (as is) and 2b (minus the start-of-life value), with the same verdict table and F = 1.5.
- **Assumption, NOT verified:** that the main peaks of the three cell types are comparable. The cathodes differ.

## 6. What the results would mean (written down first)

- If the headline pairs of B transfer and C does not: the earlier failure follows the **cell type or laboratory**, not the way
  the cell is used.
- If B also fails: a model must be trained on the same use as well as the same cell.
- If C transfers: the CS2 failure was special to CS2.
- Test B cannot separate cell type from laboratory or tester, because every batch comes from the same laboratory.

## 7. Uncertainty and reporting

- 95 % intervals: 2000 resamples of the target's cells, same seed as before. If the interval of a deciding ratio contains its
  limit, the verdict is tagged "unresolved at this sample size".
- Reported whatever the outcome: every pair, every batch, both labels for test A, per-cell errors, bias, the chosen
  configurations and the evaluation counts.
- **Life prediction: NOT RUN.** No cell reaches the 80 % of initial capacity agreed as end of life for CS2, and the tests stop
  at another limit.
- The Oxford baseline files must stay unchanged (`docs/cs2_baseline_sha256.txt`).

## 8. Addendum, 2026-12-24: tests D and E (written after tests A, B and C were known)

Tests A to C stay as reported. These two are follow-ups and are labelled as such everywhere.

**Test D: train on three kinds of use, predict the fourth.** Test B showed that a model trained on one kind of use mostly fails
on another. The practical question is whether variety in the training data repairs that.
- Train on all cells of three batches and predict every cell of the fourth, four times. No label of the fourth batch is used.
- The configuration is chosen by leaving out one whole training batch at a time, so the choice itself rewards carrying over.
- Same evaluation cycles, features, limits (R <= 1.5) and verdict table as test B. Main label: percent of initial.
- **Reading, fixed now:** "variety repairs it" if all four transfer; "variety helps" if D has a lower RMSE than the best of the
  three single-batch models in at least 3 of 4 batches; otherwise "variety does not help".
- The best single-batch model is chosen with knowledge of the answer, so it is a hard opponent.

**Test E: is the start-of-life reference the cause?** Test A is much better with the rated label than with the initial label in
batch 1 (0.70 against 1.90 points), which points at noise in the first five capacities. Test B is therefore repeated with
the rated label, with the same limits.
- **Reading:** if at least 2 of the 3 headline pairs change to "transfers", the reference explains the failure. Otherwise it does not.

## 9. Addendum, 2026-12-24: test F (written after the independent review)

Tests A to E stay as reported. The review found that they do not support the sentence "a trained model cannot be carried over, not even
to the same cell type". The windows of test B are fixed voltages. The main peak of batch 2 sits about 0.04 V higher (it is charged at
3C), so a window chosen on batch 1 cuts it off: the "peak" is then the edge of the window. Test C places the windows relative to each
cell's own first peak. Test B never did.

**Test F: test B with the features of test C.** Same cells, cycles, models to compare with, limits (R <= 1.5) and verdict table as test B.
Windows placed relative to each cell's own peak in its first five cycles; variant 2a as is, variant 2b minus the start-of-life value.
No label of the target batch is used. All 12 pairs, both labels, and training on three uses (as in test D).

**What was already known when this was written:** the reviewer had run the 12 pairs with the initial label. "Does not transfer" fell from
10 pairs to 5 (2a) and 4 (2b). The reviewer had also seen that the rated label helps less for 1->2. So the initial-label pairs are a
repeat, not a blind test. The other rated-label pairs and the training on three uses had not been run.
(Correction, after the run: the reviewer had run all 12 rated-label pairs too, but had reported only 1->2. So the rule below was written
without those numbers. Only the training on three uses was new to both.)

**Reading, fixed now:**
- "The placement of the windows is a main cause" if "does not transfer" falls to 6 pairs or fewer in both variants with both labels.
  "A part of the cause, depending on the choices" if that holds in some of the four cases. Otherwise "not the cause".
- Training on three uses is read with the rule of test D, against the best single-use model of the same variant and label.
- Whatever the outcome: comparing this many cases will show some good ones by chance, so no single pair is quoted as proof.

**Also named by the review:** the measurement itself differs between batches. Batch 2 is charged at 3C, the others at 2C. In batch 4 the
scored charge starts about 7 to 9 C warmer and with about 100 mAh still in the cell. Tests B, D, E and F therefore mix how a cell was used
with how it was measured, and cannot separate the two.
