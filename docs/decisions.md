# Decisions

Each line: the decision, then the reason.

- Goal: estimate lithium-ion battery state of health (SOH) and remaining useful life (RUL) from public lab cycling data. Why it is useful: EV warranties, second-life reuse and recycling decisions all depend on knowing how worn a battery is.
- Dataset: Oxford Battery Degradation Dataset 1. It is the only candidate with a confirmed size (253.8 MB), a confirmed licence (ODC-ODbL 1.0) and a working no-login link. The NASA PCoE link returned 403 on 2026-12-23.
  - Source: https://ora.ox.ac.uk/objects/uuid:03ba4b01-cfed-46d3-9b1a-7d4a7bdf6fac
  - SHA-256: A8F0B928F4EA77D7BA98B97194B78CC77336F2338FEE8B57573D043F0CF26781. Saved to data/raw/oxford/ (not in git).
- Contents, checked by loading the file:
  - 8 cells, 46-78 characterisation checkpoints each, one every 100 cycles.
  - Each checkpoint has a 1C charge and discharge (C1ch, C1dc) and a pseudo-OCV charge and discharge (OCVch, OCVdc), with fields t, v, q and T.
  - 1C discharge capacity falls from about 728-739 mAh to 456-583 mAh.
- Headline task: estimate SOH from a partial charge curve (a voltage window), not a full discharge. Reason: real vehicles rarely charge from empty to full, so a method that needs a full cycle is of little practical use.
- Evaluation: leave one cell out. Train on 7 cells and test on the eighth, repeated for all 8. Reason: with 8 cells, any split by checkpoint would leak a cell's own history into its test.
- Separate git repo and .venv: keeps the two projects independent.

## Second dataset: CALCE CS2 (downloaded 2026-12-23)

- Source: https://web.calce.umd.edu/batteries/data/ (CALCE Battery Data Archive, University of Maryland). No login. Files fetched as https://web.calce.umd.edu/batteries/data/<cell>.zip.
- Cells: CS2, 1100 mAh, LiCoO2 cathode (prismatic). Charge for every test, from the source page: CC 0.5C to 4.2 V, then CV at 4.2 V until the current is below 0.05 A. Discharge cut-off 2.7 V unless stated.
- Usage terms, from the source page itself: publications using the data "should include references to the CALCE battery data base and at least 3 articles referenced by CALCE". No other licence is stated on the page. Three articles were chosen: Williard 2013, He 2011 and Xing 2013 (full references in docs/calce_citations.md).
- Downloaded 8 of the 15 CS2 cells, 255.5 MB in total, saved to data/raw/calce_cs2/ (not in git) and extracted to data/raw/calce_cs2/extracted/:

  | Cell | MB | SHA-256 | Protocol (source page) | Format |
  |---|---|---|---|---|
  | CS2_8 | 4.4 | 3ABF380169CD4AFC46C944DC6496F2784465333E710161701515DA3D3033E9AE | 0.5C constant-current discharge | txt (35 files) |
  | CS2_21 | 2.7 | 28F998FFAEE0DE92D5B7554DFE5DCCF51EF33AE1C3AE526F8B32F1D891C4DEB4 | 0.5C constant-current discharge | txt (22 files) |
  | CS2_33 | 45.3 | CE375E3826E840FF0986CEADE0D324BA6515F0446697C947353ACA097F232505 | 0.5C constant-current discharge | xlsx (23 files) |
  | CS2_34 | 43.8 | 229DCDC836F140F746C26316569C357B346994FDDD3BE1223B1E457805C484B4 | 0.5C constant-current discharge | xlsx (23 files) |
  | CS2_35 | 37.1 | 84D88CB98A43C02049F16C78806A78EC19084776EA5DF8A4B7C2F8F7BA4589E5 | 1C constant-current discharge | xlsx (25 files) |
  | CS2_36 | 37.9 | 2E674F58BB6DC005C73BEF10E87EDBBD97AFD041DDE77A1D461A3C4ECAC1B027 | 1C constant-current discharge | xlsx (26 files) |
  | CS2_37 | 41.5 | 8ED8AECBCBEA2BCB17F455923A974BE01EA21D7389210E1912D177DE5B6AF4A5 | 1C constant-current discharge | xlsx (27 files) |
  | CS2_38 | 42.8 | 98787427C10478425EFD4F54D823805724DAFF1D2FCBD822B3A2D7006A1051D8 | 1C constant-current discharge | xlsx (28 files) |

- Not downloaded, and why: CS2_3 and CS2_9 (discharge current alternates every cycle), CS2_7 (random cut-off voltage), CS2_5, CS2_6, CS2_24 and CS2_25 (partial cycles in a voltage band). These 7 files total about 1.0 GB. Their protocols vary within a cell, which the current SOH and RUL pipeline does not handle. They can be fetched later; sizes were checked with HEAD requests on 2026-12-23.
- Formats: CS2_33 to CS2_38 are Arbin xlsx workbooks (an "Info" sheet and a channel sheet with Test_Time(s), Cycle_Index, Current(A), Voltage(V), Charge_Capacity(Ah), Discharge_Capacity(Ah), Internal_Resistance(Ohm) and others). CS2_8 and CS2_21 are tab-separated text from a different tester (mV, mA, Temperature, Capacity and status codes), so they need a separate reader.
- Difference from Oxford that matters for the method: there is no pseudo-OCV charge. The window features would come from the 0.5C CC charge, so dQ/dV peaks will be broader and shifted.
- Package added for this: openpyxl==3.1.5 (reads xlsx), pinned in requirements.txt.

## CS2 transfer tests: changes to the pre-registered design (docs/cs2_transfer_design.md, commit 70fe7c5)

- 2026-12-23, test 1 grid: 390 configurations instead of the 480 stated in design section (b). Reason: a Savitzky-Golay filter cannot be longer than the window's 2 mV grid (0.10 V windows have 51 points, 0.15 V windows 76), so the 61- and 81-point widths cannot be computed on the narrower windows. As in the Oxford pipeline (`build_features`), those pairs are not built: 16 windows give 65 window x smoothing tables x 6 alphas = 390. The 480-configuration grid cannot be computed, so there is no result under it to report alongside. Found when phase 2 ran, before the results were read; reported under "Deviations" in docs/cs2_transfer_results.md.

## Third dataset: XJTU (downloaded 2026-12-24)

- Source: https://doi.org/10.5281/zenodo.10963339, `Battery_Dataset.zip`, 2,438,769,934 bytes, CC BY 4.0, no login. MD5 equals the value on
  Zenodo (a635cef9678e0de21f9d5c1f78a4342c). SHA-256 in docs/xjtu_design.md. Kept in data/raw/xjtu/ (not in git).
- Batches 1 to 4 only, and only cycles with a 1C discharge to 2.5 V, so every capacity is measured in the same way.
- Windows of 3.70 to 4.15 V instead of the CS2 span, because the charge starts lower here. Chosen from curve coverage alone.
- 2026-12-24, addendum to the design: tests D and E, added after A to C were known. A to C are reported unchanged.
- 2026-12-24, test F: added after the review, which had already run the initial-label pairs. The reviewer had also run the rated-label pairs but reported only one of them. The design and the results file state this.
