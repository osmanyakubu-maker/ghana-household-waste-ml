# Ghana household waste machine-learning reproducibility package
**Version 1.2.0** — geographic benchmarks and spatial residual validation.

Version history and persistent archive: https://doi.org/10.5281/zenodo.23440211 (concept DOI); the previous version remains available at https://doi.org/10.5281/zenodo.23440212. For exact reproducibility cite the version-specific DOI associated with this release.

This builds on the public Version 1.0.1 archive (https://doi.org/10.5281/zenodo.23440212) and the extended Version 1.1.0 release candidate. The original household modelling retains 835,697 occupied households, 261 census districts, 16 regions and three repeated district-held-out partitions. The current revision adds boundary reconciliation, residual maps, permutation tests of spatial autocorrelation and a region-cluster sensitivity analysis. Prior experiments and their reproduction instructions are preserved in README_V1.0.1.md and README_V1.1.0_RC.md. The old statement that boundary-based diagnostics were unavailable has been superseded.

## Spatial source and reconciliation
The exact author-supplied Ghana administrative boundary archive is named `gha_admin_boundaries.shp.zip` (ADM2 260 polygons, WGS84; SHA-256 `bd4e8d85702a67b3d6adfffec6d3367acac489af5900aa2ad091549f941927f4`). The catalogue describes a 260-area Ghana COD-AB dataset, GSS / OCHA / HDX: https://data.humdata.org/dataset/cod-ab-gha (catalogue mirror: https://gmutantt.gmu.edu/catalog/hdx-dc4c17cf-59d9-478c-b2b7-acd889241194). The exact archive was supplied by an author, and its hash, not just the catalogue filename, identifies the reproduced input. Source layers contain historical labels and identifiers. The crosswalk records normalized names, explicit aliases, source IDs and available capital-layer corroboration. The northern Sekyere Afram Plains polygon has source ID GH0238 and area consistent with the GSS district report (https://www2.statsghana.gov.gh/docfiles/2010_District_Report/Ashanti/SEKYERE%20AFRAM%20PLAINS.pdf); the Sekyere Kumawu polygon is named Sekyere Afram Plains in the boundary file but has source ID GH0241 and the capital layer names it Sekyere Kumawu. The Hohoe–Guan crosswalk is consistent with the Hohoe Municipal Assembly 2024 composite budget (https://www.mofep.gov.gh/sites/default/files/composite-budget/2024/VR/Hohoe.pdf, p. 4).

For maps and spatial diagnostics only, Hohoe Municipal (Volta) and Guan (Oti) are represented by the combined historic Hohoe polygon, GHA.016.009. Within each repeat, combine observed and predicted district prevalences using district sums of the household survey weights. For all other experiments, 261 census districts remain separate. The crosswalk has 259 one-to-one links and one two-to-one link. No fabricated Guan geometry is supplied. The actual source boundary archive and intermediate projected polygons are intentionally not included; obtain the exact boundary archive via its source and verify the hash. Raw household microdata are also excluded. Consult DATA_SOURCES.md for attribution and external data-use conditions.

## Reproduce and verify
From the extracted package root, install requirements-lock.txt in the original Python 3.12 environment. The spatial geometry stage additionally requires Python GDAL bindings with GEOS (tested GDAL 3.10.3, GEOS 3.13.1). In the tested environment the GDAL stage used a separate system Python with osgeo, while the statistical stage used the original Python analysis environment.

```sh
sha256sum -c SHA256SUMS.txt
python scripts/verify_results.py --primary-dir aggregate_results/primary --secondary-dir aggregate_results/secondary
python scripts/verify_extended_results.py
python scripts/verify_spatial_results.py
```

To regenerate the spatial statistics and Figure 5 from the aggregate district outputs, without raw household data, in a separate working copy:

```sh
# Use Python with GDAL/GEOS for this first command.
python scripts/spatial_geometries.py --boundary-zip /path/to/gha_admin_boundaries.shp.zip --district-results aggregate_results/extended/district_error_comparison.csv --output spatial_work
# Use Python with the analysis environment requirements for the second command.
python scripts/spatial_validation.py --district-results aggregate_results/extended/district_prevalence_comparison.csv --topology spatial_work --output spatial_work --figures spatial_figures --permutations 9999
python scripts/verify_spatial_results.py --spatial spatial_work --extended aggregate_results/extended
```

Outputs in aggregate_results/spatial are all derived aggregates and the crosswalk. The adjacency CSV contains unordered links and shared-border lengths in projected metres. Rook: shared line length at least 1 metre; queen: any common boundary point. The projection is EPSG:32630. The geometry QA JSON documents source identity, validity, overlaps, software versions and link counts. The figures directory contains 600-dpi LZW TIFFs; the new Figure_5_spatial_residual_maps.tiff is main Figure 5 (the older Figure_5_multiclass_route_performance.tiff is Supplementary Figure S2). The verification script independently recalculates 32 Moran's I values using archived adjacency and mapped residuals; validates all 1,560 mapped area predictions, and checks the paired region-cluster MAE sensitivity.

## Interpretation
HGB and the geography baseline have positive residual spatial autocorrelation (primary Moran I 0.308506 and 0.367659, both two-sided permutation p=0.0001 with 9999 draws). Lower Moran I for HGB is descriptive; the permutation tests are not a paired test comparing models. The diagnostics condition on fixed predictions and area definitions and test a location-exchangeability null. Results are similar under queen weights and omitted combined area. Broader region-cluster resampling (16 original census regions, 5000 paired draws) supports the district MAE improvement, but residual correlation across region borders can remain. Neither the mapping nor the bootstrap constitutes independent spatially buffered or temporal validation. The outcome is reported collection-route use, not verified service access. The census dataset is not included.
