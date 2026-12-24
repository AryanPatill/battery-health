# Does charge rate explain the failed Oxford-to-CS2 SOH transfer? Design

Written 2026-12-23 and committed before any model was fitted on Oxford 1C charge features. It follows test 2 of
`docs/cs2_transfer_design.md`, which changed cell type and charge rate together (Oxford about C/18, CS2 0.5C).

## What had been seen when this was written

- All results of test 2: the slow-charge Oxford model (variant 2a) has a pooled RMSE of 8.06 pp on CS2 and a bias
  of +7.06 pp. The within-CS2 RMSE is 1.74 pp, so the ratio is 4.64 against a limit of 1.5.
- The Oxford 1C charge curves, without any model:
  - constant current of 739-743 mA, 1 s sampling, 2.77-4.1996 V covered at all 519 checkpoints, about 40 degC;
  - the main dQ/dV peak is at 3.816-3.818 V at cycle 0 in the checked cells, against 3.786-3.788 V in the slow charge;
  - with age the 1C peak moves up (to 3.85-3.87 V), while the slow-charge peak stays level or moves down.

## Arms

Everything is as in test 2 (features, normalisation by rated capacity, windows relative to each cell's own
start-of-life peak, configuration grid, label, CS2 evaluation cycles, bootstrap) except the Oxford training curve.

| Arm | Trained on | Applied to |
|---|---|---|
| W | CS2 0.5C charge (test 1 nested leave-one-cell-out) | CS2, held-out cell |
| P | Oxford pseudo-OCV charge, about C/18 (test 2) | CS2 0.5C charge |
| C | Oxford 1C charge | CS2 0.5C charge |

- Arm C chooses its configuration by leave-one-cell-out on the Oxford 1C data only. No CS2 label is used.
- The Oxford 1C peak is searched in 3.60-3.90 V, the same range as for the slow charge.
- Arms W and P must reproduce the recorded RMSE values; the script stops if they do not.

**Control: the same cells at two rates.** Leave-one-cell-out over the 8 Oxford cells:
- K_cross: train on the slow charges of 7 cells, predict the 8th cell from its 1C charges. The configuration is
  chosen by inner leave-one-cell-out on the slow charges of the 7 training cells.
- K_same: train on the 1C charges of 7 cells, predict the 8th cell from its 1C charges, chosen the same way on 1C.
- K = RMSE(K_cross) / RMSE(K_same). Cell type and temperature are held constant, so K shows what the change of
  rate does by itself.

## Metrics and verdicts

RMSE is pooled over cycles. Variant 2a and the label relative to initial capacity decide. Variant 2b (features minus
their start-of-life value) and the rated-capacity label are reported without a verdict.

- R_C = RMSE(C) / RMSE(W).
- E = (RMSE(C) - RMSE(W)) / (RMSE(P) - RMSE(W)): the share of the excess error that remains with 1C training.

**Main verdict:**
- "charge rate explains the failure" if R_C <= 1.5, the limit of test 2.
- "charge rate explains part of the failure" if R_C > 1.5 and E <= 0.5. At least half of the excess error is then
  gone. One half is a convention, not a derived value.
- "not explained by charge rate" otherwise.

**Control verdict:** "a rate change alone breaks the model" if K > 1.5, otherwise "a rate change alone does not".

**Intervals:** 95 % cell bootstrap, 2000 resamples, `config.RANDOM_SEED`, paired across arms. A verdict is
"unresolved" when a deciding interval contains its limit and moving that criterion alone changes the verdict.

## Reading the two verdicts together

| Main | Control: breaks | Control: does not break |
|---|---|---|
| Explains | Rate is the likely cause | The two disagree; no cause is named |
| Explains part | Rate matters, and something else does too | The two disagree; no cause is named |
| Not explained | A rate change can break the model, but matching it more closely does not repair this transfer | Cell type or another difference is more likely than rate |

## Reported whatever the outcome

- RMSE and bias per cell and per discharge-rate group for all arms, and the configuration each arm chose.
- Whether the bias changes sign between P and C. The CS2 rate lies between the two Oxford rates, so a sign change
  would be consistent with an effect of rate. This is a description and decides nothing.
- Arm C at arm P's configuration, to show whether a difference comes from the curves or from the configuration.

## What this test cannot show

- The rates still differ: 1C against 0.5C, a factor of 2 in the other direction (before: about 9).
- Equal C-rate does not mean equal polarisation. That also depends on resistance and temperature. Oxford ran at
  40 degC; the CS2 Arbin files record no temperature.
- It is still not verified that the main peaks of the two cell types are the same electrode transition.
- There are 6 CS2 test cells, so the intervals are wide.
