"""Step 3 of the revision: apply the chosen CNN (5 seeds) to all seasonal cubes of 2021 and 2022.

For every AOI x year x period: acquisition dates, valid observations per pixel, CNN water area
(mean ± SD over 5 seeds and majority vote), MNDWI > 0 area, CNN vs MNDWI IoU / F1 / agreement,
water outside WorldCover permanent water. For every AOI x year: newly inundated, lost and persistent
water between pre-flood and peak, and water remaining after the peak.
Outputs: results_rev2/table_flood_periods.csv, table_flood_change.csv, flood_maps.npz,
         geotiff/<aoi>_<year>_<period>_{cnn,mndwi}.tif
"""
import os, sys, json
import numpy as np
import pandas as pd
import torch
import rasterio
from affine import Affine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, CACHE, SEEDS, VARIANTS, BASE_CH, PX_KM2, build_features, load_cube, UNetLite, predict_full, binmet

stats = json.load(open(os.path.join(OUT, "stats.json")))
best = stats["best_variant_by_validation"]
ch = VARIANTS[best]
nz = np.load(os.path.join(OUT, "models", "norm.npz")); MU, SD = nz["mu"], nz["sd"]
models = []
for s in SEEDS:
    m = UNetLite(len(ch), 2, BASE_CH); m.load_state_dict(torch.load(os.path.join(OUT, "models", f"{best}_s{s}.pt")))
    models.append(m.eval())
os.makedirs(os.path.join(OUT, "geotiff"), exist_ok=True)


def write_tif(path, arr, meta):
    a = meta["affine"]
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1, dtype="uint8",
                       crs=meta["crs"], transform=Affine(*a), nodata=255, compress="deflate") as dst:
        dst.write(arr, 1)


ROWS, CHG, MAPS = [], [], {}
for aoi in ("test", "train"):
    perm = np.load(os.path.join(CACHE, f"{aoi}_ref2021.npz"))["worldcover"] == 80
    for year in (2021, 2022):
        W = {}
        for per in ("pre", "peak", "post"):
            key = f"{aoi}_{year}_{per}"
            comp, nval, meta = load_cube(key)
            valid = np.isfinite(comp).all(0)
            X = build_features(comp)
            preds = np.stack([predict_full(m, X, ch, MU, SD) for m in models])      # (5, H, W)
            preds[:, ~valid] = 0
            seed_km2 = preds.sum((1, 2)) * PX_KM2
            maj = (preds.mean(0) > 0.5) & valid
            mnd = (X[11] > 0) & valid
            y = np.where(valid, mnd.astype("uint8"), 255)                           # MNDWI as reference
            cm = binmet(y, maj.astype("uint8"))
            W[per] = maj
            MAPS[f"{key}_cnn"] = maj.astype("uint8"); MAPS[f"{key}_mndwi"] = mnd.astype("uint8")
            MAPS[f"{key}_nvalid"] = nval
            out = np.where(valid, maj, 255).astype("uint8"); write_tif(os.path.join(OUT, "geotiff", f"{key}_cnn.tif"), out, meta)
            out = np.where(valid, mnd, 255).astype("uint8"); write_tif(os.path.join(OUT, "geotiff", f"{key}_mndwi.tif"), out, meta)
            ROWS.append(dict(aoi=aoi, year=year, period=per, window=" to ".join(meta["window"]),
                             n_dates=len(meta["dates"]), dates=";".join(d["date"] for d in meta["dates"]),
                             scenes_available=meta["n_dates_available"],
                             valid_obs_mean=round(meta["valid_obs"]["mean"], 2), valid_obs_min=meta["valid_obs"]["min"],
                             pct_px_ge3_obs=round(meta["valid_obs"]["pct_ge3"], 1),
                             pct_px_valid=round(100 * valid.mean(), 2),
                             cnn_km2_mean=round(float(seed_km2.mean()), 1), cnn_km2_sd=round(float(seed_km2.std(ddof=1)), 1),
                             cnn_km2_majority=round(maj.sum() * PX_KM2, 1), mndwi_km2=round(mnd.sum() * PX_KM2, 1),
                             cnn_vs_mndwi_IoU=round(cm["IoU"], 4), cnn_vs_mndwi_F1=round(cm["F1"], 4),
                             agreement_pct=round(100 * cm["OA"], 2),
                             cnn_only_km2=round(cm["FP"] * PX_KM2, 1), mndwi_only_km2=round(cm["FN"] * PX_KM2, 1),
                             outside_perm_km2=round((maj & ~perm).sum() * PX_KM2, 1)))
            print(ROWS[-1], flush=True)
        pre, peak, post = W["pre"], W["peak"], W["post"]
        CHG.append(dict(aoi=aoi, year=year,
                        pre_km2=round(pre.sum() * PX_KM2, 1), peak_km2=round(peak.sum() * PX_KM2, 1),
                        post_km2=round(post.sum() * PX_KM2, 1),
                        peak_over_pre=round(peak.sum() / max(pre.sum(), 1), 2),
                        new_at_peak_km2=round((peak & ~pre).sum() * PX_KM2, 1),
                        lost_at_peak_km2=round((pre & ~peak).sum() * PX_KM2, 1),
                        persistent_pre_peak_km2=round((pre & peak).sum() * PX_KM2, 1),
                        peak_still_water_post_km2=round((peak & post).sum() * PX_KM2, 1),
                        post_over_pre=round(post.sum() / max(pre.sum(), 1), 2)))
        print(CHG[-1], flush=True)

pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "table_flood_periods.csv"), index=False)
pd.DataFrame(CHG).to_csv(os.path.join(OUT, "table_flood_change.csv"), index=False)
np.savez_compressed(os.path.join(OUT, "flood_maps.npz"), **MAPS)
print("model used:", best, "| FLOOD DONE")
