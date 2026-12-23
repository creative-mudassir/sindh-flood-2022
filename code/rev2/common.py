"""Shared settings and functions for the PS-730 revision (round 3) experiments.

Same method as code/sindh_water_cnn.py (bands, grid, SCL mask, baseline offset, median composite,
U-Net-lite, features), with the changes asked for by the reviewers:
  * binary task: water (WorldCover 80) vs non-water (everything else)
  * spatial-block train/validation split instead of random tiles
  * 5 seeds per model, Otsu threshold from the TRAINING region
  * 2021 cubes for the same seasonal windows as 2022, for both regions
Composites are built strip by strip (low memory) and cached in cache_rev2/.
"""
import os, math, random, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, "cache_rev2")
OUT = os.path.join(ROOT, "results_rev2")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

CRS = "EPSG:32642"
RES = 20
BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
BAD_SCL = [0, 1, 8, 9, 10]
AOIS = {
    "train": dict(name="Keenjhar–Haleji (Thatta)", bbox=[67.70, 24.65, 68.25, 25.10]),
    "test": dict(name="Manchar Lake (Jamshoro–Dadu)", bbox=[67.45, 26.20, 67.95, 26.65]),
}
REF = dict(start="2021-01-01", end="2021-12-31", max_cloud=10, n_dates=10)
SEASON = dict(max_cloud=60, n_dates=8)


def season_windows(year):
    """Pre-flood, peak and post-flood windows of a given year (same calendar windows as the 2022 analysis)."""
    return {
        "pre": (f"{year}-05-01", f"{year}-06-30"),
        "peak": (f"{year}-08-25", f"{year}-09-30"),
        "post": (f"{year}-12-01", f"{year + 1}-01-31"),
    }


TILE, EPOCHS, BATCH, LR, BASE_CH = 64, 30, 32, 1e-3, 16
SEEDS = [0, 1, 2, 3, 4]
VAL_FRAC = 0.2
BLOCK_TILES = 4          # spatial block = 4 x 4 tiles = 256 x 256 px = 5.12 km
SPLIT_SEED = 42
RF_PER_CLASS = 50_000
IGNORE = 255
PX_KM2 = RES * RES / 1e6
DEVICE = "cpu"

# Quick code check (REV2_QUICK=1): 1 epoch, 2 seeds, separate output folder. Numbers are NOT for the paper.
if os.environ.get("REV2_QUICK") == "1":
    EPOCHS, SEEDS = 1, [0, 1]
    OUT = os.path.join(ROOT, "results_rev2_QUICKTEST_not_for_paper")
    os.makedirs(OUT, exist_ok=True)

B = {b: i for i, b in enumerate(BANDS)}
VARIANTS = {
    "CNN-RGB": [B["B04"], B["B03"], B["B02"]],
    "CNN-MS": list(range(10)),
    "CNN-MS+Idx": list(range(13)),
}


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def nd(a, b):
    return (a - b) / (a + b + 1e-6)


def build_features(comp):
    c = np.nan_to_num(comp, nan=np.nanmedian(comp))
    ndwi = nd(c[B["B03"]], c[B["B08"]])
    mndwi = nd(c[B["B03"]], c[B["B11"]])
    ndvi = nd(c[B["B08"]], c[B["B04"]])
    return np.concatenate([c, np.stack([ndwi, mndwi, ndvi])], 0).astype("float32")


def binary_labels(wc, comp):
    lab = (wc == 80).astype("uint8")
    lab[wc == 0] = IGNORE
    lab[~np.isfinite(comp).all(0)] = IGNORE
    return lab


def load_cube(key):
    """Load a cached composite: comp (10,H,W) float32, n_valid (H,W), dates, meta."""
    z = np.load(os.path.join(CACHE, f"{key}.npz"), allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return z["comp"], z["n_valid"], meta


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNetLite(nn.Module):
    def __init__(self, cin, ncls=2, b=16):
        super().__init__()
        self.e1, self.e2, self.e3 = block(cin, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.bott = block(4 * b, 8 * b)
        self.u3, self.d3 = nn.ConvTranspose2d(8 * b, 4 * b, 2, 2), block(8 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose2d(4 * b, 2 * b, 2, 2), block(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose2d(2 * b, b, 2, 2), block(2 * b, b)
        self.head = nn.Conv2d(b, ncls, 1)

    def forward(self, x):
        e1 = self.e1(x); e2 = self.e2(F.max_pool2d(e1, 2)); e3 = self.e3(F.max_pool2d(e2, 2))
        z = self.bott(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(z), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)


@torch.no_grad()
def predict_full(model, X, ch, mu, sd, tile=256):
    """Fully convolutional prediction of a whole scene in 256 x 256 windows (reflect padding)."""
    model.eval()
    Xn = (X[ch] - mu[ch, None, None]) / sd[ch, None, None]
    C, H, W = Xn.shape
    Hp, Wp = math.ceil(H / tile) * tile, math.ceil(W / tile) * tile
    Xp = np.pad(Xn, ((0, 0), (0, Hp - H), (0, Wp - W)), mode="reflect")
    pred = np.zeros((Hp, Wp), "uint8")
    for i in range(0, Hp, tile):
        for j in range(0, Wp, tile):
            xb = torch.from_numpy(np.ascontiguousarray(Xp[None, :, i:i + tile, j:j + tile]))
            pred[i:i + tile, j:j + tile] = model(xb).argmax(1)[0].numpy()
    return pred[:H, :W]


def binmet(y, p):
    """Binary water metrics. y: 0/1/IGNORE, p: 0/1."""
    m = y != IGNORE
    t, q = y[m] == 1, p[m] == 1
    tp, fp, fn = int((t & q).sum()), int((~t & q).sum()), int((t & ~q).sum())
    tn = int(m.sum()) - tp - fp - fn
    n = tp + fp + fn + tn
    P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
    oa = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return dict(precision=P, recall=R, F1=2 * P * R / max(P + R, 1e-12), IoU=tp / max(tp + fp + fn, 1),
                OA=oa, kappa=(oa - pe) / (1 - pe), TP=tp, FP=fp, FN=fn, TN=tn)
