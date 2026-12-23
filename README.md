# Surface water mapping with a lightweight U-Net on Sentinel-2 composites: 2022 floods in Sindh, Pakistan

Code, trained models and result tables for the manuscript

> M.Z. Ansari and M. Iftikhar. *Convolutional Neural Network Mapping of Surface Water from Sentinel-2 Composites:
> The 2022 Floods around Manchar and Keenjhar–Haleji Lakes, Sindh, Pakistan.* Proceedings of the Pakistan Academy
> of Sciences (under review, manuscript PS-730).

## What the code does

| Step | Script | Output |
|---|---|---|
| 1 | `code/rev2/build_cubes.py` | Sentinel-2 L2A median composites (20 m, 10 bands, SCL cloud mask) for the two study areas: 2021 reference composites with ESA WorldCover 2021 labels, and pre-flood / peak / post-flood composites for 2021 and 2022 |
| 2 | `code/rev2/train_eval.py` | U-Net-lite (CNN-RGB, CNN-MS, CNN-MS+Idx) trained with 5 seeds and a spatial-block validation split on Keenjhar–Haleji; tested on Manchar Lake against MNDWI > 0, MNDWI > Otsu (training-region threshold) and a random forest; McNemar tests and block bootstrap |
| 3 | `code/rev2/flood_analysis.py` | Water maps of the 12 seasonal composites (majority of the 5 seeds), areas, change between windows, CNN vs MNDWI agreement, GeoTIFFs |
| 4 | `code/rev2/validate_unosat.py` | Comparison of the 2022 peak maps with the UNOSAT Sentinel-1 flood extent of 27 August 2022 |

| 5 | `paper/make_figures_rev3.py` | Figures 1–6 of the manuscript (written to `paper/figures_rev3/`) |

`code/rev2/common.py` holds all settings (study areas, windows, grid, hyper-parameters). `code/rev2/run_all.ps1` runs the
steps in order from the repository root (Windows PowerShell); on other systems run the scripts in the same order
with Python from the repository root. Composites are cached in `cache_rev2/` (about 2 GB, not included).
Figure 1(a) needs the Natural Earth 10m admin-0 and admin-1 boundaries and rivers, saved as
`external/naturalearth/admin0.zip`, `admin1.zip` and `rivers.zip`
([naturalearthdata.com](https://www.naturalearthdata.com), public domain).

## Data

* Sentinel-2 Level-2A and ESA WorldCover 2021 v200 are read on the fly from the
  [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com) STAC API (no account needed).
* UNOSAT flood extent (event FL20220808PAK): download `FL20220808PAK_SHP.zip` from the
  [Humanitarian Data Exchange](https://data.humdata.org/dataset/satellite-detected-water-extents-between-01-and-07-september-2022-over-pakistan)
  and unzip it to `external/unosat_FL20220808PAK_3372/shp/` (only step 4 needs it).

Some December 2021 scenes exist twice in the catalogue (original product and a 2023 reprocessing with baseline
04.00, which has a +1000 offset). `build_cubes.py` keeps one product per day and tile and removes the offset
according to each scene's processing baseline.

## Results in this repository

`results_rev2/` contains every table used in the manuscript (`table_*.csv`, `stats.json`, `history.json`) and
`results_rev2/models/` the 15 trained networks (`<variant>_s<seed>.pt`) with the normalization statistics
(`norm.npz`). `results_rev2/geotiff/` holds the CNN and MNDWI > 0 water maps of all 12 seasonal composites
(EPSG:32642, 20 m), and the `.npz` files hold the test-region predictions, flood maps and UNOSAT masks used for
the figures.

## Environment

Python 3.13 with the packages in `requirements.txt`. Steps 1–3 run on a CPU (one training run takes about
10 minutes on a laptop). Step 4 also needs `geopandas`.

## License

Code: MIT License. Sentinel-2 data: Copernicus data licence. WorldCover: CC BY 4.0. UNOSAT data: see the provider's terms.
