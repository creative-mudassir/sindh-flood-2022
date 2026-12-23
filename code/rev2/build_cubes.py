"""Step 1 of the revision: build and cache all Sentinel-2 median composites.

For each cube: STAC search (Planetary Computer) -> keep the n clearest dates -> lazy data cube
(time, band, y, x) -> SCL mask -> baseline-04.00 offset removed (per day, from its baseline; duplicate
reprocessed items dropped) -> per-pixel median over time.
The median is computed in strips of 512 rows so that memory stays small.

Cubes (key = <aoi>_<period>):
  train_ref2021, test_ref2021              reference composites (2021, <10 % cloud, 10 dates), + WorldCover labels
  <aoi>_<year>_<pre|peak|post>, year 2021 and 2022, both AOIs, on the grid of the reference cube.

Run:  python code/rev2/build_cubes.py            (skips cubes already in cache_rev2/)
"""
import os, sys, json, time
import numpy as np
import dask
import pystac_client, planetary_computer, odc.stac
from odc.geo.geobox import GeoBox
from affine import Affine

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, CRS, RES, BANDS, BAD_SCL, AOIS, REF, SEASON, season_windows

dask.config.set(scheduler="threads", num_workers=4)
odc.stac.configure_rio(cloud_defaults=True)
CATALOG = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",
                                    modifier=planetary_computer.sign_inplace)
STRIP = 512


def search(bbox, start, end, max_cloud, n_dates):
    items = CATALOG.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{start}/{end}",
                           query={"eo:cloud_cover": {"lt": max_cloud}}).item_collection()
    # Some 2021 scenes exist twice: the original product and a 2023 reprocessing (baseline 04.00, which has the
    # +1000 offset). Keep ONE item per day and tile (the lowest baseline, i.e. the original product), so every
    # day has a single baseline and the offset can be removed per day from the baseline itself.
    one = {}
    for it in items:
        k = (it.datetime.date(), it.properties.get("s2:mgrs_tile"))
        if k not in one or it.properties.get("s2:processing_baseline", "") < one[k].properties.get("s2:processing_baseline", ""):
            one[k] = it
    by_day = {}
    for (d, _), it in sorted(one.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        by_day.setdefault(d, []).append(it)
    ranked = sorted(by_day, key=lambda d: np.mean([i.properties.get("eo:cloud_cover", 100) for i in by_day[d]]))
    keep = sorted(ranked[:n_dates])
    sel = [i for d in keep for i in by_day[d]]
    info = [dict(date=str(d), items=[i.id for i in by_day[d]],
                 cloud=[i.properties.get("eo:cloud_cover") for i in by_day[d]],
                 baseline=[i.properties.get("s2:processing_baseline") for i in by_day[d]]) for d in keep]
    return sel, info, len(by_day)


def composite(items, geobox, info):
    ds = odc.stac.load(items, bands=BANDS + ["SCL"], geobox=geobox, groupby="solar_day",
                       chunks={"y": STRIP, "x": 4096})
    # +1000 offset of baseline >= 04.00, decided per day from the baseline of that day's items
    offs = [min(b >= "04.00" for b in d["baseline"]) for d in info]
    assert all(min(b >= "04.00" for b in d["baseline"]) == max(b >= "04.00" for b in d["baseline"]) for d in info)
    assert len(offs) == ds.sizes["time"], (len(offs), ds.sizes["time"])
    new = np.array(offs)[:, None, None]
    H, W = ds.sizes["y"], ds.sizes["x"]
    comp = np.full((len(BANDS), H, W), np.nan, "float32")
    nval = np.zeros((H, W), "uint8")
    for r in range(0, H, STRIP):
        sub = ds.isel(y=slice(r, r + STRIP)).compute()
        valid = ~np.isin(sub["SCL"].values, BAD_SCL)
        nval[r:r + STRIP] = valid.sum(0)
        for b, name in enumerate(BANDS):
            v = sub[name].values.astype("float32")
            v[v <= 0] = np.nan
            v = np.where(new, np.clip(v, 1000, None) - 1000, v) / 10000.0
            v[~valid] = np.nan
            with np.errstate(all="ignore"):
                comp[b, r:r + STRIP] = np.nanmedian(v, axis=0)
        del sub
    return comp, nval, ds.sizes["time"]


def worldcover(geobox, bbox):
    items = CATALOG.search(collections=["esa-worldcover"], bbox=bbox,
                           datetime="2021-01-01/2021-12-31").item_collection()
    items = [i for i in items if str(i.properties.get("esa_worldcover:product_version", "2")).startswith("2")]
    wc = odc.stac.load(items, bands=["map"], geobox=geobox, resampling="mode", chunks={"x": 2048, "y": 2048})
    return wc["map"].max("time").compute().values.astype("uint8")


def save(key, comp, nval, meta, wc=None):
    arrays = dict(comp=comp, n_valid=nval, meta=np.array(json.dumps(meta)))
    if wc is not None:
        arrays["worldcover"] = wc
    np.savez_compressed(os.path.join(CACHE, f"{key}.npz"), **arrays)


def geobox_of(key):
    z = np.load(os.path.join(CACHE, f"{key}.npz"))
    m = json.loads(str(z["meta"]))
    return GeoBox(tuple(m["shape"]), Affine(*m["affine"]), m["crs"])


def build(key, bbox, start, end, max_cloud, n_dates, geobox=None, labels=False):
    path = os.path.join(CACHE, f"{key}.npz")
    if os.path.exists(path):
        print(f"[skip] {key} (cached)"); return
    t0 = time.time()
    items, info, n_avail = search(bbox, start, end, max_cloud, n_dates)
    if not items:
        raise RuntimeError(f"No scenes for {key}")
    if geobox is None:
        geobox = odc.stac.load(items[:1], bands=["B02"], bbox=bbox, crs=CRS, resolution=RES).odc.geobox
    comp, nval, nt = composite(items, geobox, info)
    wc = worldcover(geobox, bbox) if labels else None
    a = geobox.affine
    meta = dict(key=key, bbox=bbox, window=[start, end], max_cloud=max_cloud, n_dates_requested=n_dates,
                n_dates_available=n_avail, n_time_steps=int(nt), dates=info,
                shape=list(geobox.shape), affine=[a.a, a.b, a.c, a.d, a.e, a.f], crs=str(geobox.crs),
                valid_obs=dict(mean=float(nval.mean()), min=int(nval.min()), max=int(nval.max()),
                               pct_ge1=float(100 * (nval >= 1).mean()), pct_ge3=float(100 * (nval >= 3).mean())),
                build_s=round(time.time() - t0, 1))
    save(key, comp, nval, meta, wc)
    print(f"[done] {key}: {len(info)} dates, grid {geobox.shape}, mean valid obs {meta['valid_obs']['mean']:.2f}, "
          f"{meta['build_s']} s", flush=True)


if __name__ == "__main__":
    for aoi, a in AOIS.items():
        gb = geobox_of(f"{aoi}_ref2021_grid") if os.path.exists(os.path.join(CACHE, f"{aoi}_ref2021_grid.npz")) else None
        build(f"{aoi}_ref2021", a["bbox"], REF["start"], REF["end"], REF["max_cloud"], REF["n_dates"], geobox=gb, labels=True)
    for year in (2022, 2021):
        for aoi in ("test", "train"):
            gb = geobox_of(f"{aoi}_ref2021")
            for per, (s, e) in season_windows(year).items():
                build(f"{aoi}_{year}_{per}", AOIS[aoi]["bbox"], s, e, SEASON["max_cloud"], SEASON["n_dates"], geobox=gb)
    print("ALL CUBES DONE")
