# CALCE articles to cite

Status: the project owner chose the three articles below on 2026-12-23. They are cited in `docs/full_report.md`.

The CALCE data page asks publications to cite the CALCE database and "at least 3 articles referenced by CALCE and/or
other contributors to this data collective". The data page links to CALCE's own list of battery publications,
https://web.calce.umd.edu/batteries/articles.htm. Every article below is on that list, and its DOI, title, authors,
volume and pages were checked against the Crossref record.

## Chosen

1. N. Williard, W. He, M. Osterman, M. Pecht, "Comparative Analysis of Features for Determining State of Health in
   Lithium-Ion Batteries", International Journal of Prognostics and Health Management, 4(1), 2013.
   https://doi.org/10.36001/ijphm.2013.v4i1.1437 (open access)
   - Why: SOH from charge-phase features, the same question as this project.
   - Cells: three prismatic 1.1 Ah LiCoO2 cells. Its three discharge profiles match the CS2 test descriptions on the
     data page (0.55 A constant; 0.11 to 2.2 A alternating; random cut-off). It does not name CS2 in the parts read.
2. W. He, N. Williard, M. Osterman, M. Pecht, "Prognostics of lithium-ion batteries based on Dempster-Shafer theory and
   the Bayesian Monte Carlo method", Journal of Power Sources, 196(23), 10314-10321, 2011.
   https://doi.org/10.1016/j.jpowsour.2011.08.040
   - Why: RUL from capacity history with priors from other cells, as in the RUL part here.
3. Y. Xing, E. W. M. Ma, K.-L. Tsui, M. Pecht, "An ensemble model for predicting the remaining useful performance of
   lithium-ion batteries", Microelectronics Reliability, 53(6), 811-820, 2013.
   https://doi.org/10.1016/j.microrel.2012.12.003
   - Why: empirical capacity-fade models (exponential and polynomial) for the same forecasting task.

## Considered, not cited

- Y. Zhou, M. Huang, M. Pecht, "An Online State of Health Estimation Method for Lithium-ion Batteries Based on Integrated
  Voltage", IEEE ICPHM, 2018. https://doi.org/10.1109/icphm.2018.8448947. SOH from the 3.85-4.2 V part of the charge,
  close to the windows used here.
- J. Guo, Z. Li, M. Pecht, "A Bayesian approach for Li-Ion battery capacity fade modeling and cycles to failure
  prognostics", Journal of Power Sources, 281, 173-184, 2015. https://doi.org/10.1016/j.jpowsour.2015.01.164.
- S. Saxena, C. Hendricks, M. Pecht, "Cycle life testing and modeling of graphite/LiCoO2 cells under different state of
  charge ranges", Journal of Power Sources, 327, 394-400, 2016. https://doi.org/10.1016/j.jpowsour.2016.07.057. Same
  chemistry, but pouch cells, not CS2.

## Not verified

- Only the abstracts of articles 2, 3 and the alternatives were read; the full texts are behind a paywall. Their
  abstracts do not say which cells were used, so do not write that they used the CS2 data.
- Article 1: the experimental section was read in full, the rest was only searched.
- The Crossref record of article 1 gives 2020 as its date. The article itself is from 2013 (volume 4), as on CALCE's list.
