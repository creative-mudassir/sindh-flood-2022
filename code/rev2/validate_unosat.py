"""Step 4 of the revision: independent validation of the 2022 flood-peak maps with UNOSAT.

Reference: UNOSAT FL20220808PAK, Sentinel-1 flood extent of 27 August 2022 (Sindh & Balochistan),
downloaded from HDX (https://unosat.org/static/unosat_filesystem/3372/FL20220808PAK_SHP.zip).
The layer contains only FLOOD water (normal water bodies are excluded by UNOSAT), so two comparisons:
  (a) flood water: our water outside WorldCover permanent water  vs  UNOSAT flood water outside it
  (b) total water: our water  vs  UNOSAT flood water + WorldCover permanent water
Caveat for the paper: UNOSAT is a single radar date (27 Aug); our peak map is a median composite of
8 optical dates between 25 Aug and 30 Sep 2022.
Run in the env with geopandas (edc):  python code/rev2/validate_unosat.py
Output: results_rev2/table_unosat_validation.csv, unosat_masks.npz
"""
import os, sys, glob
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, OUT, CACHE, AOIS, PX_KM2, binmet

SHP = glob.glob(os.path.join(ROOT, "external", "unosat_FL20220808PAK_3372", "shp", "S1_20220827_FloodExtent_*.shp"))[0]
rows, masks = [], {}
for aoi, a in AOIS.items():
    perm = np.load(os.path.join(CACHE, f"{aoi}_ref2021.npz"))["worldcover"] == 80
    with rasterio.open(os.path.join(OUT, "geotiff", f"{aoi}_2022_peak_cnn.tif")) as src:
        cnn = src.read(1); tr, crs, shape = src.transform, src.crs, src.shape
    with rasterio.open(os.path.join(OUT, "geotiff", f"{aoi}_2022_peak_mndwi.tif")) as src:
        mnd = src.read(1)
    g = gpd.read_file(SHP, bbox=tuple(a["bbox"]))
    classes = sorted(g["Water_Clas"].dropna().unique().tolist())
    g = g.to_crs(crs)
    flood = rasterize(((geom, 1) for geom in g.geometry if geom is not None), out_shape=shape, transform=tr,
                      fill=0, dtype="uint8").astype(bool)
    valid = cnn != 255
    masks[f"{aoi}_unosat_flood"] = flood.astype("uint8")
    for name, pred in (("CNN", cnn == 1), ("MNDWI > 0", mnd == 1)):
        for comp, ref, p in (("flood water (outside permanent water)", flood & ~perm, pred & ~perm),
                             ("total water (UNOSAT flood + permanent water)", flood | perm, pred)):
            y = np.where(valid, ref.astype("uint8"), 255)
            m = binmet(y, p.astype("uint8"))
            rows.append(dict(aoi=aoi, method=name, comparison=comp, unosat_classes="|".join(classes),
                             ref_km2=round(ref[valid].sum() * PX_KM2, 1), map_km2=round(p[valid].sum() * PX_KM2, 1),
                             precision=round(m["precision"], 4), recall=round(m["recall"], 4),
                             F1=round(m["F1"], 4), IoU=round(m["IoU"], 4), OA=round(m["OA"], 4)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "table_unosat_validation.csv"), index=False)
np.savez_compressed(os.path.join(OUT, "unosat_masks.npz"), **masks)
print("UNOSAT VALIDATION DONE")
