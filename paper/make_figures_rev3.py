"""Figures for revision 3 (PS-730), drawn only from cache_rev2/ and results_rev2/ (no numbers are typed in).

Print size: page width 16.5 cm, lettering >= 9 pt, maps 450 dpi, charts 600 dpi.
Every map has geographic coordinates (°E / °N ticks), a 10 km scale bar and a north arrow (requests R1-R5, R2).
Run in the env with geopandas (edc), from the project root:  python paper/make_figures_rev3.py
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle, FancyBboxPatch
import geopandas as gpd
from pyproj import Transformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE, RES = os.path.join(ROOT, "cache_rev2"), os.path.join(ROOT, "results_rev2")
OUT = os.path.join(ROOT, "paper", "figures_rev3")
NE = os.path.join(ROOT, "external", "naturalearth")
os.makedirs(OUT, exist_ok=True)
PAGE_W, COL_W = 16.5 / 2.54, 8.0 / 2.54
plt.rcParams.update({"font.family": "Arial", "font.size": 9.5, "font.weight": "bold", "axes.titlesize": 9.5,
                     "axes.titleweight": "bold", "axes.labelsize": 9.5, "axes.labelweight": "bold",
                     "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 9, "axes.linewidth": 0.8})
BAND = {b: i for i, b in enumerate(["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"])}
C_WATER, C_LAND, C_NODATA = "#1f5fa8", "#ece6d6", "#bdbdbd"
_sp = os.path.join(RES, "stats.json")
BEST = json.load(open(_sp))["best_variant_by_validation"] if os.path.exists(_sp) else None
AOI_NAME = {"train": "Keenjhar–Haleji", "test": "Manchar Lake"}


def cube(key):
    z = np.load(os.path.join(CACHE, f"{key}.npz"))
    return z, json.loads(str(z["meta"]))


def rgb(comp):
    r = np.stack([comp[BAND["B04"]], comp[BAND["B03"]], comp[BAND["B02"]]], -1)
    lo, hi = np.nanpercentile(r, 2), np.nanpercentile(r, 98)
    return np.clip((np.nan_to_num(r, nan=lo) - lo) / (hi - lo), 0, 1) ** 0.8


def show(ax, img, meta, letter, text, cmap=None, vmin=None, vmax=None, scalebar=True):
    """Map panel in UTM metres with °E/°N tick labels, 10 km scale bar and north arrow."""
    a = meta["affine"]; H, W = meta["shape"]
    x0, y1 = a[2], a[5]; x1, y0 = x0 + W * a[0], y1 + H * a[4]
    ax.imshow(img, extent=(x0, x1, y0, y1), cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    tf = Transformer.from_crs(meta["crs"], "EPSG:4326", always_xy=True)
    inv = Transformer.from_crs("EPSG:4326", meta["crs"], always_xy=True)
    lon0, lat0 = tf.transform(x0, y0); lon1, lat1 = tf.transform(x1, y1)
    ym = (y0 + y1) / 2; xm = (x0 + x1) / 2
    lons = [v for v in np.arange(np.ceil(lon0 * 5) / 5, lon1, 0.2) if lon0 + 0.04 < v < lon1 - 0.04]
    lats = [v for v in np.arange(np.ceil(lat0 * 5) / 5, lat1, 0.2) if lat0 + 0.04 < v < lat1 - 0.04]
    ax.set_xticks([inv.transform(v, tf.transform(xm, y0)[1])[0] for v in lons], [f"{v:.1f}°E" for v in lons])
    ax.set_yticks([inv.transform(tf.transform(x0, ym)[0], v)[1] for v in lats], [f"{v:.1f}°N" for v in lats],
                  rotation=90, va="center")
    ax.tick_params(length=2, pad=1)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_title(f"({letter}) {text}", loc="left", pad=3)
    if scalebar:
        w, h = x1 - x0, y1 - y0
        sx, sy = x0 + 0.05 * w, y0 + 0.05 * h
        ax.add_patch(Rectangle((sx - 0.015 * w, sy - 0.03 * h), 10000 + 0.03 * w, 0.115 * h, fc="white", ec="none", alpha=0.85))
        ax.plot([sx, sx + 10000], [sy, sy], color="black", lw=2.2, solid_capstyle="butt")
        ax.text(sx + 5000, sy + 0.015 * h, "10 km", ha="center", va="bottom", fontsize=8.5)
        nx, ny = x1 - 0.07 * w, y1 - 0.2 * h
        ax.annotate("N", xy=(nx, ny + 0.13 * h), xytext=(nx, ny), ha="center", va="center", fontsize=9,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4),
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))


def cat(arr, valid, cols):
    """Categorical map to RGB; arr values index into cols; invalid -> grey."""
    out = np.array([matplotlib.colors.to_rgb(c) for c in cols])[arr]
    out[~valid] = matplotlib.colors.to_rgb(C_NODATA)
    return out


def save(fig, name, dpi=450):
    fig.savefig(os.path.join(OUT, name), dpi=dpi); plt.close(fig); print("saved", name)


def legend(fig, items, ncol, y=0.0):
    fig.legend(handles=[Patch(facecolor=c, edgecolor="black", lw=0.5, label=l) for c, l in items], loc="lower center",
               ncol=ncol, frameon=False, bbox_to_anchor=(0.5, y), handlelength=1.4, columnspacing=1.2)


# ------------------------------------------------------------------ Fig 1: location map + labels
def fig1():
    adm1 = gpd.read_file(f"zip://{NE}/admin1.zip")
    adm0 = gpd.read_file(f"zip://{NE}/admin0.zip")
    riv = gpd.read_file(f"zip://{NE}/rivers.zip")
    pak = adm1[adm1["adm0_a3"] == "PAK"]; sindh = pak[pak["name"].str.contains("Sind")]
    tr, mtr = cube("train_ref2021"); te, mte = cube("test_ref2021")
    fig, ax = plt.subplots(2, 2, figsize=(PAGE_W, 6.9))
    a = ax[0, 0]
    adm0[adm0["ADM0_A3"].isin(["IND", "AFG", "IRN", "CHN"])].plot(ax=a, fc="#f4f4f4", ec="#9e9e9e", lw=0.4)
    pak.plot(ax=a, fc="#fbfbf5", ec="#7a7a7a", lw=0.5)
    sindh.plot(ax=a, fc="#f2dcb3", ec="black", lw=0.9)
    riv[riv["name"].fillna("").str.contains("Indus")].plot(ax=a, color=C_WATER, lw=0.9)
    for k, m in (("train", mtr), ("test", mte)):
        b = m["bbox"]
        a.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fc="none", ec="#c0392b", lw=1.6))
        a.text(b[2] + 0.25, (b[1] + b[3]) / 2, {"train": "Keenjhar–Haleji\n(training)", "test": "Manchar Lake\n(test, 2022 flood)"}[k],
               fontsize=8.5, va="center")
    a.text(69.6, 25.7, "SINDH", fontsize=9, ha="center"); a.text(71.5, 30.6, "PAKISTAN", fontsize=9, ha="center")
    a.set_xlim(66.0, 73.5); a.set_ylim(23.4, 31.5); a.set_aspect("equal"); a.set_xlabel(""); a.set_ylabel("")
    a.set_xticks([66, 68, 70, 72], ["66°E", "68°E", "70°E", "72°E"]); a.set_yticks([24, 26, 28, 30], ["24°N", "26°N", "28°N", "30°N"], rotation=90, va="center")
    a.tick_params(length=2, pad=1); a.set_title("(a) Location of the study areas", loc="left", pad=3)
    a.annotate("N", xy=(72.9, 25.3), xytext=(72.9, 24.3), ha="center", fontsize=9,
               arrowprops=dict(arrowstyle="-|>", color="black", lw=1.4))
    a.plot([71.6, 72.6], [23.8, 23.8], color="black", lw=2.2, solid_capstyle="butt")   # 1° of longitude ≈ 101 km at 24.5°N
    a.text(72.1, 23.9, "≈100 km", ha="center", va="bottom", fontsize=8.5)
    show(ax[0, 1], rgb(tr["comp"]), mtr, "b", "Keenjhar–Haleji, Sentinel-2 2021")
    for axx, z, m, l, t in ((ax[1, 0], tr, mtr, "c", "Keenjhar–Haleji, reference labels"),
                            (ax[1, 1], te, mte, "d", "Manchar Lake, reference labels")):
        wc = z["worldcover"]; valid = (wc != 0) & np.isfinite(z["comp"]).all(0)
        show(axx, cat((wc == 80).astype(int), valid, [C_LAND, C_WATER]), m, l, t)
    legend(fig, [(C_WATER, "Water (WorldCover class 80)"), (C_LAND, "Non-water"), (C_NODATA, "No data")], 3)
    fig.tight_layout(rect=[0, 0.04, 1, 1], h_pad=0.9, w_pad=0.9)
    save(fig, "fig1_study_area.png")


# ------------------------------------------------------------------ Fig 2: workflow (no text under the image)
def fig2():
    fig, ax = plt.subplots(figsize=(PAGE_W, 2.65)); ax.set_xlim(0, 100); ax.set_ylim(7.6, 45.4); ax.axis("off")
    def box(x, y, w, h, t, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="black", lw=1.0))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8.8, linespacing=1.2)
    def arr(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3))
    A, B_, C, D = "#dbe7f3", "#e4f1e8", "#fbe9d0", "#f3dfe3"
    box(0.5, 29, 21, 15, "Sentinel-2 L2A\n(Planetary\nComputer STAC)", A)
    box(26, 29, 22, 15, "Data cubes\ntime × band × y × x\n(20 m, UTM 42N)", A)
    box(52.5, 29, 21, 15, "SCL cloud mask,\noffset correction,\nmedian composite", A)
    box(78, 29, 21.5, 15, "Features: RGB,\n10 bands, or\n10 bands + indices", B_)
    box(0.5, 9, 21, 15, "ESA WorldCover\n2021 labels\n(water / non-water)", A)
    box(26, 9, 22, 15, "64 × 64 tiles,\nspatial blocks\n(80% / 20%)", B_)
    box(52.5, 9, 21, 15, "U-Net-lite CNN\n(30 epochs,\n5 seeds)", C)
    box(78, 9, 21.5, 15, "Manchar Lake test;\n2021 vs 2022 maps;\nUNOSAT check", D)
    for y in (36.5, 16.5):
        arr(22.2, y, 25.3, y); arr(48.7, y, 51.8, y); arr(74.2, y, 77.3, y)
    arr(88.7, 28.3, 66, 24.6)
    fig.subplots_adjust(0.005, 0.005, 0.995, 0.995)
    save(fig, "fig2_workflow.png", 600)


# ------------------------------------------------------------------ Fig 3: training curves (mean ± SD of 5 seeds)
def fig3():
    H = json.load(open(os.path.join(RES, "history.json")))
    colors = {"CNN-RGB": "#c0392b", "CNN-MS": "#d68910", "CNN-MS+Idx": "#00708a"}
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_W, 2.8))
    for name, c in colors.items():
        runs = [v for k, v in H.items() if k.split("|")[0] == name]
        ep = np.array([r["epoch"] for r in runs[0]])
        for key, ls, a in (("train_loss", "-", ax[0]), ("val_loss", "--", ax[0]), ("val_water_IoU", "-", ax[1])):
            v = np.array([[r[key] for r in run] for run in runs]); m, s = v.mean(0), v.std(0, ddof=1)
            a.plot(ep, m, color=c, ls=ls, lw=1.6, label=name if key == "val_water_IoU" else None)
            a.fill_between(ep, m - s, m + s, color=c, alpha=0.18, lw=0)
    ax[0].set(xlabel="Epoch", ylabel="Weighted CE loss"); ax[0].set_title("(a) Loss (solid: train; dashed: val.)", loc="left")
    ax[1].set(xlabel="Epoch", ylabel="Validation water IoU"); ax[1].set_title("(b) Validation water IoU", loc="left")
    ax[1].legend(frameon=False, loc="lower right")
    for a in ax:
        a.spines["top"].set_visible(False); a.spines["right"].set_visible(False); a.set_xlim(0, 31)
    fig.tight_layout(w_pad=2)
    save(fig, "fig3_training_curves.png", 600)


# ------------------------------------------------------------------ Fig 4: test maps (Manchar 2021)
def fig4():
    te, m = cube("test_ref2021"); P = np.load(os.path.join(RES, "test_predictions.npz"))
    lab = P["label"]; valid = lab != 255
    fig, ax = plt.subplots(2, 3, figsize=(PAGE_W, 5.6))
    show(ax[0, 0], rgb(te["comp"]), m, "a", "Sentinel-2, 2021")
    panels = [(lab, "b", "WorldCover reference"), (P["maj_CNN-RGB"], "c", "CNN-RGB"), (P[f"maj_{BEST}"], "d", BEST),
              (P["rf_s0"], "e", "Random Forest"), (P["mndwi0"], "f", "MNDWI > 0")]
    for (arr, l, t), a in zip(panels, list(ax[0, 1:]) + list(ax[1])):
        show(a, cat(np.where(valid, arr, 0).astype(int), valid, [C_LAND, C_WATER]), m, l, t, scalebar=(l == "b"))
    legend(fig, [(C_WATER, "Water"), (C_LAND, "Non-water"), (C_NODATA, "No data")], 3)
    fig.tight_layout(rect=[0, 0.045, 1, 1], h_pad=0.8, w_pad=0.6)
    save(fig, "fig4_test_maps_manchar.png")


# ------------------------------------------------------------------ Fig 5: 2022 flood around Manchar Lake
def fig5():
    F = np.load(os.path.join(RES, "flood_maps.npz")); U = np.load(os.path.join(RES, "unosat_masks.npz"))
    perm = cube("test_ref2021")[0]["worldcover"] == 80
    fig, ax = plt.subplots(2, 3, figsize=(PAGE_W, 5.9))
    names = {"pre": "Pre-flood, May–Jun", "peak": "Peak, 25 Aug–30 Sep", "post": "Post-flood, Dec–Jan"}
    for a, (per, t), l in zip(ax[0], names.items(), "abc"):
        z, m = cube(f"test_2022_{per}"); show(a, rgb(z["comp"]), m, l, t, scalebar=(l == "a"))
    m = cube("test_2022_peak")[1]
    pre, peak = F["test_2022_pre_cnn"] == 1, F["test_2022_peak_cnn"] == 1
    valid = np.isfinite(cube("test_2022_peak")[0]["comp"]).all(0)
    chg = np.zeros(pre.shape, int); chg[pre & peak] = 1; chg[peak & ~pre] = 2; chg[pre & ~peak] = 3
    show(ax[1, 0], cat(chg, valid, [C_LAND, C_WATER, "#d1495b", "#f2a541"]), m, "d", "Change, pre-flood to peak")
    mnd = F["test_2022_peak_mndwi"] == 1
    dis = np.zeros(pre.shape, int); dis[peak & mnd] = 1; dis[peak & ~mnd] = 2; dis[~peak & mnd] = 3
    show(ax[1, 1], cat(dis, valid, [C_LAND, C_WATER, "#7b3294", "#f2a541"]), m, "e", "CNN vs MNDWI > 0 (peak)", scalebar=False)
    un = U["test_unosat_flood"] == 1
    flood_cnn = peak & ~perm
    v = np.zeros(pre.shape, int); v[flood_cnn & un] = 1; v[flood_cnn & ~un] = 2; v[~flood_cnn & un & ~perm] = 3
    show(ax[1, 2], cat(v, valid, [C_LAND, C_WATER, "#7b3294", "#f2a541"]), m, "f", "CNN flood vs UNOSAT", scalebar=False)
    fig.tight_layout(rect=[0, 0.13, 1, 1], h_pad=0.8, w_pad=0.6)
    legend(fig, [(C_WATER, "(d) Water pre & peak; (e, f) both"), ("#d1495b", "(d) Newly inundated"),
                 ("#f2a541", "(d) Lost; (e) MNDWI only; (f) UNOSAT only"), ("#7b3294", "(e, f) CNN only"),
                 (C_LAND, "Non-water / not flood"), (C_NODATA, "No data")], 2)
    save(fig, "fig5_flood_2022_manchar.png")


# ------------------------------------------------------------------ Fig 6: 2021 vs 2022 at the peak, both lakes
def fig6():
    F = np.load(os.path.join(RES, "flood_maps.npz"))
    fig, ax = plt.subplots(1, 2, figsize=(PAGE_W, 3.6))
    for a, aoi, l in ((ax[0], "test", "a"), (ax[1], "train", "b")):
        z, m = cube(f"{aoi}_2022_peak")
        valid = np.isfinite(z["comp"]).all(0) & np.isfinite(cube(f"{aoi}_2021_peak")[0]["comp"]).all(0)
        w21, w22 = F[f"{aoi}_2021_peak_cnn"] == 1, F[f"{aoi}_2022_peak_cnn"] == 1
        c = np.zeros(w21.shape, int); c[w21 & w22] = 1; c[w22 & ~w21] = 2; c[w21 & ~w22] = 3
        show(a, cat(c, valid, [C_LAND, C_WATER, "#d1495b", "#f2a541"]), m, l, f"{AOI_NAME[aoi]}, peak 2021 vs 2022")
    legend(fig, [(C_WATER, "Water in both years"), ("#d1495b", "Water only in 2022"), ("#f2a541", "Water only in 2021"),
                 (C_LAND, "Non-water"), (C_NODATA, "No data")], 3)
    fig.tight_layout(rect=[0, 0.12, 1, 0.97], w_pad=0.8)
    save(fig, "fig6_peak_2021_vs_2022.png")


if __name__ == "__main__":
    import sys
    todo = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "fig5", "fig6"]
    for f in todo:
        globals()[f]()
