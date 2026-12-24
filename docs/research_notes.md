# Research notes: battery state of health and remaining useful life

Collected on 2026-12-23. Every number has its source. "As reported" means it was read through a page summary, not a direct page read. NOT FOUND means it was looked for and not found.

## Datasets

| Dataset | Access | Size | Licence | Cells | Protocol | End of life |
|---|---|---|---|---|---|---|
| Oxford Battery Degradation Dataset 1 (Birkl and Howey, 2017) | https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac. No login, and the file link answered a ranged request. | 253.8 MB (ORA page) | ODC-ODbL 1.0 | 8 Kokam SLPB533459H4 pouch cells, 740 mAh | 40 C chamber. CC-CV charge, then Artemis urban drive-cycle discharge. Characterisation every 100 cycles: 1C cycle and pseudo-OCV at 40 mA. Variables t, v, q, T. | NOT FOUND; the project defines its own threshold. |
| NASA PCoE Li-ion Battery Aging | https://data.nasa.gov/dataset/li-ion-battery-aging-datasets. The S3 zip returned 403 on 2026-12-23, and the catalogue API lists no files. | NOT FOUND | "License not specified" (data.nasa.gov) | 18650 cells. B0005, B0006, B0007 and B0018 are the ones commonly used. | Charge, discharge and EIS at several temperatures | 30 % fade, 2.0 to 1.4 Ah (data.nasa.gov) |
| Severson et al. 2019, MIT/Stanford/TRI | https://data.matr.io/1/ (JavaScript page; could not be read). Loader code: https://github.com/rdbraatz/data-driven-prediction-of-battery-cycle-life-before-capacity-degradation | NOT FOUND, probably over 1 GB | NOT FOUND | 124 A123 APR18650M1A LFP cells, 1.1 Ah | 30 C chamber. 72 fast-charge policies, 4C discharge. | 80 % of nominal capacity |
| CALCE CS2 / CX2 (University of Maryland) | https://web.calce.umd.edu/batteries/data/. No login. | Zipped xlsx files, sizes NOT FOUND | Users must cite the database and three of its articles | Prismatic LCO, 1100 mAh (CS2) and 1350 mAh (CX2) | CC 0.5C to 4.2 V, CV to 0.05 A, discharge to 2.7 V | NOT FOUND |
| XJTU, Wang et al. 2024 | https://zenodo.org/records/10963339 | 2.4 GB | CC BY 4.0 | 55 NMC 18650 cells, 2000 mAh | 6 strategies, 1 Hz | 80 % of initial capacity |

Decision: Oxford is used first, because it is the only candidate with a confirmed size, a confirmed licence and a working link. NASA follows if a working link is found.

## Published baselines

Severson et al. 2019, Nature Energy 4, 383-391, doi:10.1038/s41560-019-0356-8:
- 9.1 % test error predicting cycle life from the first 100 cycles. As reported in the abstract via secondary sources.
- 4.9 % classification error from the first 5 cycles. Same source.
- Preprint (https://escholarship.org/content/qt9532z8t0/qt9532z8t0.pdf), Table 2, test RMSE (primary / secondary test set):

| Model | RMSE (cycles) | Mean error |
|---|---|---|
| Variance model | 138 / 196 | 14.7 % / 11.4 % |
| Full model | 118 / 214 | 14.1 % / 10.7 % |

No reliable headline baseline was found for NASA cells. One commonly cited table (arXiv 2407.16036) lists an RMSE below its MAE, which is impossible, so it is not used.

## Features used in the literature

| Feature | Definition | Source |
|---|---|---|
| Capacity fade | Discharge capacity per cycle; SOH = Q / Q_nominal | Severson preprint; data.nasa.gov |
| Delta Q(V) | Discharge capacity at cycle 100 minus cycle 10, as a function of voltage. Its variance predicts cycle life. | Severson preprint |
| Incremental capacity dQ/dV | Voltage plateaus show up as peaks. Peak height and position track degradation. Needs low-rate, finely resolved voltage data. | Dubarry and Ansean 2022, https://www.frontiersin.org/journals/energy-research/articles/10.3389/fenrg.2022.1023555/pdf (as reported) |
| Internal resistance | Grows with ageing | Severson README; NASA PCoE |

## Why it matters

- **Warranties:** EV battery warranties commonly promise a minimum capacity, for example 70 % retention over 8 years or 100,000 to 120,000 miles for the Tesla Model 3 at launch (https://electrek.co/2017/12/20/tesla-model-3-warranty-new-battery-capacity-retention-guarantee/). These terms are dated; check the current ones.
- **Battery supply:** the IEA reports 1.2 TWh of EV battery deployment in 2025 (https://iea.org/reports/global-ev-outlook-2026/electric-vehicle-batteries). It projects that retired EV batteries will be about 20 % of recycling feedstock by 2030 (Global EV Outlook 2024, as reported).
- **Recalls:** the Chevy Bolt recall cost GM about $1.8 billion. It was caused by manufacturing defects, not ageing (https://www.cnbc.com/2021/08/20/gm-to-spend-1-billion-to-expand-chevy-bolt-ev-recall-due-to-fires.html). That is a limit on what an ageing model can catch.

## Python tools

- scipy 1.18 `scipy.io.loadmat` for MATLAB v5 files.
- h5py 3.16 for v7.3 (HDF5) files.
- PyBaMM 26.12 for physics models.
- BEEP 2026.2 (TRI).

Versions are from PyPI as of 2026-12-23.
