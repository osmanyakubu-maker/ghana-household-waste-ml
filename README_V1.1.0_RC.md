# Ghana household waste ML — extended reproducibility package

Version 1.1.0 release candidate for author review. The preceding public archive is Version 1.0.1, DOI https://doi.org/10.5281/zenodo.23440212. This package has not been deposited and has no independent DOI.

The revised manuscript evaluates reported collection-based household waste disposal in the Ghana 2021 Population and Housing Census public-use sample (835,697 occupied households, 261 districts, 16 regions). It evaluates repeated geographic holdouts, transparent geography-based comparators, district prevalence error, local calibration and retrospective audit allocation. The code does not establish actual collection-service access, causal effects or prospective operational utility.

## Contents
- Original analysis scripts, configuration, original aggregate outputs, figures, and README_V1.0.1.md.
- `scripts/extended_validation.py`: 12 refitted district-group HGB folds, benchmark comparisons, 12 random-household HGB folds, audit allocation and paired district bootstrap (500 draws with a shared district multiplicity across models and repeats).
- `scripts/transfer_experiments.py`: the local-recalibration experiment across held-out regions.
- `scripts/region_diagnostics.py`: region-grouped residual diagnostics and paired 16-region bootstrap (5,000 draws).
- `aggregate_results/extended/`: aggregate outputs corresponding to the revised main and supplementary tables. No household-level records or prediction outputs.
- `figures/`: 600-dpi TIFF publication assets. The original Figure 1–3 TIFFs remain main manuscript Figures 1–3. Original Figure 4–6 TIFFs are supplementary Figures S1–S3; Figure_4_district_prevalence_error.tiff is the new main Figure 4.
- `logs/`: execution and verification logs.
- `SHA256SUMS.txt`: file-integrity manifest (excludes itself).

## Data access
Obtain the original Ghana Statistical Service 2021 Population and Housing Census housing and sanitation 10% public-use ZIP from its National Data Archive, catalogue 110 (subject to its access terms). The original source ZIP must match SHA-256:
`3f44bf22caaef3b9809b10c104fc7b68f051e1cef43a125ca3445681e77f880f`.
The source microdata are intentionally excluded. No boundary geometries are distributed; the district diagnostic graphic is grouped by region, not an adjacency-based analysis or choropleth.

## Reproduction
Run from the extracted package root, with Python 3.12 and dependencies from requirements-lock.txt.

```sh
pip install -r requirements-lock.txt
python scripts/verify_results.py --primary-dir aggregate_results/primary --secondary-dir aggregate_results/secondary
python scripts/verify_extended_results.py
sha256sum -c SHA256SUMS.txt
```

To regenerate models and results (requires source microdata; use a separate working copy because input/result manifests will change):

```sh
python scripts/run_all.py --data-zip /path/to/housingandsanitation_10%_20221011d.zip
python scripts/extended_validation.py --data-zip /path/to/housingandsanitation_10%_20221011d.zip --original-package . --output aggregate_results/extended --bootstrap 500
python scripts/transfer_experiments.py --data-zip /path/to/housingandsanitation_10%_20221011d.zip --original-package . --output intermediate_regional
python scripts/region_diagnostics.py --results aggregate_results/extended --recalibration intermediate_regional/regional_recalibration.csv --figures figures
cp intermediate_regional/regional_recalibration.csv aggregate_results/extended/
python scripts/verify_extended_results.py
```

The run_all.py and transfer_experiments.py runners may create household-level intermediate files. Keep those local and exclude from any public deposit. The supplied aggregate verifier validates 15 extended headline quantities and structural invariants, including exact reproduction of the 12 original fold AUCs, 261 districts and 16 regions; the original verifier tests 35 previously published quantities. This is a reproducibility release candidate awaiting author inspection and licensing approval, not a public repository update.

## Statistical interpretation
The paired district bootstrap uses fixed out-of-fold predictions with the same districts resampled across methods and all three repeats. It quantifies conditional uncertainty rather than full complex-survey variance, retraining variability or future performance. The 16-region bootstrap is descriptive and conditional on cross-fitted regional recalibration. Geographic holdouts are internal; validation with later or independently collected data remains required. Allocation performance is based on reported disposal routes and simulated budgets, not verified service coverage.
