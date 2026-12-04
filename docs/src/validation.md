# Validation

ACCESS-OEm is judged against ACCESS-OM2 itself: it should reproduce ACCESS-OM2's hindcast where it can, stay in
ACCESS-OM2's range where there is no truth, and vary as much as ACCESS-OM2 does.

## Tests in every notebook

**Skill test, 2005–2018, coupled.** From ACCESS-OM2's state in early 2005, free-running to December 2018 under the
real atmosphere and sea ice with the emulator's own fluxes (never seen in training: training ends in 2000, validation
is 2001). Scored by the area-weighted RMSE of the (ensemble-mean) anomaly against **persistence** (the start
anomaly held) and **climatology**; for the ensemble, the spread against the error (1 = reliable).

**Stability control, 20 years.** The 1990–91 repeat-year forcing of ACCESS-OM2's RYF runs, repeated, coupled.
There is no truth; the state must stay in the range ACCESS-OM2 visits: the largest |z| over the ocean, the ocean
totals and the global-mean coupled flux.

## Monthly emulator: current results

- **Deterministic**: no drift; stays within ACCESS-OM2's range over the 20-year control.
- **CRPS ensemble**: underdispersive (spread/error 0.04–0.2), and its worst cells leave ACCESS-OM2's range
  (|z| > 20) after 4–7 years of the control.

## Variability benchmark

A 49-year coupled free run (1970-03 to 2018-12) compared cell by cell with ACCESS-OM2's anomalies over the same
months (`research/variability.py`). Std of the emulator's anomalies ÷ ACCESS-OM2's, area-weighted:

| | OHC | Freshwater content | SST | SSS | Currents |
|---|---|---|---|---|---|
| std ratio | 0.65–0.70 | 0.44–0.55 | 0.87 | 0.8–1.1 | ~0.8 |
| interannual correlation with ACCESS-OM2 | 0.5 | 0.3 | 0.87 | | |

The CRPS ensemble's spread is only 3–6% of ACCESS-OM2's std.

**Intrinsic vs forced.** ACCESS-OM3 repeat cycles under identical forcing give the part of ACCESS-OM2-like
variability that is intrinsic (not set by the atmosphere): ~12% of the OHC variance globally (7–8% south of 35°S,
25% at 35–20°S), ~20% for freshwater content, 2–3% for SST. So most of the missing variability is a **forced
response that is too weak**, and the ensemble spread should be ~5× larger (OHC ~35% of the std); scaling the
ensemble's noise by these intrinsic-variability maps is the planned fix for the latter.

## Daily emulator

In training (December 2026). Checks so far: the coupled-flux lag bias falls to −0.62 W m⁻² and −5.6 kg m⁻² yr⁻¹,
the ocean-total budgets close to ~10⁻⁷ over multi-month free runs, and a persistence start stays finite over a
coupled year.
