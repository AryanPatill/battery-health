# battery-health

How worn is a lithium-ion battery? This project estimates it from part of one charge, without a full discharge test, and
forecasts when the battery reaches the end of its life. It was tested on three public datasets.

[![The demo: a drawn cell that loses capacity as it ages, with the model's estimate](figures/demo.png)](https://aryanpatill.github.io/battery-health/demo/)

**[Try the demo](https://aryanpatill.github.io/battery-health/demo/)**: age a real cell, then try to beat the model at guessing how much
capacity is left. It also works offline: download this repository and open `demo/index.html`.

## Results

| Question | Answer |
|---|---|
| Can part of a charge show how worn a cell is? | **Yes.** It is off by 0.93 percentage points; counting cycles is off by 2.17. |
| Does the method work on other batteries? | **Yes, when it is trained again.** It beats counting cycles on both other datasets. |
| Can a trained model be reused on another battery type? | **Mostly not.** The Oxford model's error is 4.6 to 20.7 times that of a model trained there. |
| Or on the same type, used in another way? | **Mostly not.** Trained on simple use, it partly works for 1 of 3 other uses. |
| Can it forecast the end of life? | **Roughly.** It is off by about 500 to 560 cycles, for lives of 4,400 to 7,300. On the second dataset it did not work. |

The first and last answers are for the 8 Oxford cells; errors are RMSE for health and mean absolute error for the forecast.

![Estimated and measured battery health for the 8 Oxford cells](figures/soh_estimate_loco.png)

*Health of the 8 Oxford cells, as a share of the rated 740 mAh. Black: measured. Blue: estimated by a model trained on the
other 7 cells. Orange: a guess from the number of cycles only.*

## What limits these results

- The datasets are small (8, 8 and 39 cells) and come from laboratories, not vehicles.
- The main result uses a very slow charge of about 18 hours. A normal charge is faster and blurs the signal.
- The model's settings were chosen from options drawn up after looking at all 8 Oxford cells, so 0.93 is slightly
  optimistic.

## Read more

- [Full report](docs/full_report.md): method, all results, limitations and references
- [All result tables](docs/results_tables.md)
- [Design decisions](docs/decisions.md)
- Test plans fixed before the results: [CALCE CS2](docs/cs2_transfer_design.md),
  [charging speed](docs/cs2_charge_rate_design.md) and [XJTU](docs/xjtu_design.md)

## Run it yourself

Windows, Python 3.13. Put the [Oxford dataset](https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac)
(254 MB) at `data/raw/oxford/Oxford_Battery_Degradation_Dataset_1.mat`, then run this from the project root:

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m scripts.run_pipeline
.venv\Scripts\python -m pytest
```

The pipeline takes about 13 minutes. Steps for the other two datasets are in the [full report](docs/full_report.md).

## Data and credits

- Oxford Battery Degradation Dataset 1, University of Oxford ([ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/)).
  `demo/data.js` is derived from it and is under the same licence.
- [CALCE Battery Data Archive](https://web.calce.umd.edu/batteries/data/), University of Maryland. The cited articles are
  in the [full report](docs/full_report.md#second-dataset-calce-cs2).
- [XJTU battery dataset](https://doi.org/10.5281/zenodo.10963339), Xi'an Jiaotong University (CC BY 4.0).
- The font in `demo/fonts/` is under the SIL Open Font License.
- Built together with an AI coding assistant. The reviews mentioned in the documents were done by a separate AI reviewer;
  no outside expert has reviewed this work.
- "Committed before the results" refers to the development history, which is not part of this repository.

Author: Aryan Patil
