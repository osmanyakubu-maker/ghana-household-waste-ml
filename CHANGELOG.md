# Version history

## v1.2.0 — geographic benchmarks and spatial residual validation

- Preserves the original 261-district modelling, all 12 district-held-out folds and prior reproduction scripts.
- Adds paired geographic baseline comparisons, district bootstrap, regional recalibration and district-level error diagnostics.
- Reconciles 261 census districts to 260 mapped areas; Hohoe and Guan are combined only for mapping and spatial diagnostics using survey-weight sums.
- Adds residual maps, rook and queen neighbourhoods, 9,999-permutation Moran's I statistics and region-cluster MAE sensitivity analysis, plus verification scripts and aggregate outputs.
- Excludes raw household microdata, household predictions, and the original boundary archive.
- Supersedes the v1.1.0 release candidate; retains v1.0.1 as a separate historical version.
