"""Step 2 of the revision: binary water / non-water models, 5 seeds, spatial-block validation, statistics.

Inputs : cache_rev2/train_ref2021.npz, cache_rev2/test_ref2021.npz  (from build_cubes.py)
Outputs: results_rev2/  table_binary_test.csv (mean ± SD over seeds), table_runs.csv (every run),
         stats.json (McNemar tests, block-bootstrap confidence intervals, Otsu thresholds, split info),
         table_rf_importance.csv, models/<variant>_s<seed>.pt, test_predictions.npz, history.json

Statistics (in simple words):
  * mean ± SD over 5 seeds shows how much the result depends on random initialisation.
  * McNemar test: on the same test pixels, counts pixels that only the CNN gets right (b) and pixels that only
    MNDWI > 0 gets right (c); chi2 = (|b - c| - 1)^2 / (b + c). Pixels are spatially autocorrelated, so the
    p-value is optimistic; that is why we also give
  * a block bootstrap: the test region is cut into 128 x 128-pixel blocks (2.56 km); blocks are resampled
    with replacement 2,000 times and the IoU difference is recomputed -> 95 % confidence interval.
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import chi2
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (OUT, IGNORE, TILE, EPOCHS, BATCH, LR, BASE_CH, SEEDS, VAL_FRAC, BLOCK_TILES, SPLIT_SEED,
                    RF_PER_CLASS, VARIANTS, BANDS, set_seed, build_features, binary_labels, load_cube,
                    UNetLite, predict_full, binmet, CACHE)

FEAT_NAMES = BANDS + ["NDWI", "MNDWI", "NDVI"]
os.makedirs(os.path.join(OUT, "models"), exist_ok=True)


def load_aoi(aoi):
    z = np.load(os.path.join(CACHE, f"{aoi}_ref2021.npz"))
    comp, wc = z["comp"], z["worldcover"]
    return build_features(comp), binary_labels(wc, comp)


def otsu(v, bins=256):
    v = v[np.isfinite(v)]; h, e = np.histogram(v, bins); c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0; m0 = np.cumsum(h * c) / np.maximum(w0, 1)
    m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return float(c[np.argmax(w0 * w1 * (m0 - m1) ** 2)])


# ---------------- data, tiles, spatial-block split ----------------
X_tr, y_tr = load_aoi("train")
X_te, y_te = load_aoi("test")
xs, ys, pos = [], [], []
for i in range(0, X_tr.shape[1] - TILE + 1, TILE):
    for j in range(0, X_tr.shape[2] - TILE + 1, TILE):
        yt = y_tr[i:i + TILE, j:j + TILE]
        if (yt == IGNORE).mean() > 0.5:
            continue
        xs.append(X_tr[:, i:i + TILE, j:j + TILE]); ys.append(yt); pos.append((i // TILE, j // TILE))
Xt, yt = np.stack(xs), np.stack(ys)
blk = np.array([(a // BLOCK_TILES) * 1000 + (b // BLOCK_TILES) for a, b in pos])
ublk = np.unique(blk)
rng = np.random.default_rng(SPLIT_SEED)
val_blocks = rng.choice(ublk, int(round(len(ublk) * VAL_FRAC)), replace=False)
is_val = np.isin(blk, val_blocks)
tr_idx, val_idx = np.where(~is_val)[0], np.where(is_val)[0]
split = dict(tiles=len(Xt), train_tiles=len(tr_idx), val_tiles=len(val_idx), blocks=len(ublk),
             val_blocks=len(val_blocks), block_km=BLOCK_TILES * TILE * 20 / 1000,
             water_frac_train=float((yt[tr_idx] == 1).sum() / (yt[tr_idx] != IGNORE).sum()),
             water_frac_val=float((yt[val_idx] == 1).sum() / (yt[val_idx] != IGNORE).sum()))
print("Split:", split, flush=True)

MU = Xt[tr_idx].mean((0, 2, 3)); SD = Xt[tr_idx].std((0, 2, 3)) + 1e-6
freq = np.array([(yt[tr_idx] == c).sum() for c in range(2)], float)
CW = torch.tensor((freq.sum() / freq) ** 0.5, dtype=torch.float32); CW = CW / CW.mean()
np.savez(os.path.join(OUT, "models", "norm.npz"), mu=MU, sd=SD)


def augment(x, y):
    k = np.random.randint(4)
    x, y = torch.rot90(x, k, (2, 3)), torch.rot90(y, k, (1, 2))
    if np.random.rand() < 0.5:
        x, y = x.flip(3), y.flip(2)
    return x, y


def water_iou(y, p):
    m = y != IGNORE; t, q = y[m] == 1, p[m] == 1
    return (t & q).sum() / max((t | q).sum(), 1)


def train(ch, seed):
    set_seed(seed)
    model = UNetLite(len(ch), 2, BASE_CH)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    lossf = nn.CrossEntropyLoss(weight=CW, ignore_index=IGNORE)
    norm = lambda X: (X[:, ch] - MU[ch][None, :, None, None]) / SD[ch][None, :, None, None]
    Xtr = torch.from_numpy(norm(Xt[tr_idx])); ytr = torch.from_numpy(yt[tr_idx].astype("int64"))
    Xva = torch.from_numpy(norm(Xt[val_idx])); yva = yt[val_idx]
    hist, best, best_state, t0 = [], -1, None, time.time()
    for ep in range(EPOCHS):
        model.train(); order = torch.randperm(len(Xtr)); tot = 0.0
        for k in range(0, len(order), BATCH):
            idx = order[k:k + BATCH]
            xb, yb = augment(Xtr[idx], ytr[idx])
            loss = lossf(model(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        sched.step()
        model.eval(); preds, vloss = [], 0.0
        with torch.no_grad():
            for k in range(0, len(Xva), 64):
                out = model(Xva[k:k + 64])
                vloss += lossf(out, torch.from_numpy(yva[k:k + 64].astype("int64"))).item() * len(out)
                preds.append(out.argmax(1).numpy())
        viou = float(water_iou(yva, np.concatenate(preds)))
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(Xtr), val_loss=vloss / len(Xva), val_water_IoU=viou))
        if viou > best:
            best, best_ep = viou, ep + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist, time.time() - t0, best, best_ep, sum(p.numel() for p in model.parameters())


# ---------------- CNN variants x seeds ----------------
RUNS, HIST, PRED = [], {}, {}
for name, ch in VARIANTS.items():
    for s in SEEDS:
        model, hist, ttrain, bval, bep, npar = train(ch, s)
        torch.save(model.state_dict(), os.path.join(OUT, "models", f"{name}_s{s}.pt"))
        t1 = time.time(); pred = predict_full(model, X_te, ch, MU, SD); tinf = time.time() - t1
        m = binmet(y_te, pred)
        RUNS.append(dict(model=name, seed=s, params=npar, train_s=round(ttrain, 1), infer_s=round(tinf, 1),
                         best_val_water_IoU=bval, best_epoch=bep, **m))
        HIST[f"{name}|{s}"] = hist; PRED[f"{name}|{s}"] = pred
        print(f"{name:11s} seed {s}: val IoU {bval:.4f} (ep {bep}) | test IoU {m['IoU']:.4f} F1 {m['F1']:.4f} "
              f"P {m['precision']:.4f} R {m['recall']:.4f} | {ttrain:.0f}s", flush=True)
        pd.DataFrame(RUNS).to_csv(os.path.join(OUT, "table_runs.csv"), index=False)

# ---------------- baselines ----------------
t_train = otsu(X_tr[11][y_tr != IGNORE]); t_test_old = otsu(X_te[11])
BASE = {"MNDWI > 0": (X_te[11] > 0).astype("uint8"),
        f"MNDWI > Otsu_train ({t_train:.2f})": (X_te[11] > t_train).astype("uint8")}
for k, p in BASE.items():
    RUNS.append(dict(model=k, seed=None, params=0, **binmet(y_te, p))); PRED[k] = p

Xpix = Xt[tr_idx].transpose(0, 2, 3, 1).reshape(-1, 13); ypix = yt[tr_idx].reshape(-1)
flat = X_te.reshape(13, -1).T
imps = []
for s in SEEDS:
    r = np.random.default_rng(s)
    sel = np.concatenate([r.choice(np.where(ypix == c)[0], min(RF_PER_CLASS, (ypix == c).sum()), replace=False)
                          for c in range(2)])
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=s, class_weight="balanced_subsample")
    t1 = time.time(); rf.fit(Xpix[sel], ypix[sel]); ttr = time.time() - t1
    p = np.concatenate([rf.predict(flat[k:k + 500_000]) for k in range(0, len(flat), 500_000)]).reshape(y_te.shape)
    p = p.astype("uint8"); m = binmet(y_te, p)
    RUNS.append(dict(model="Random Forest", seed=s, params=None, train_s=round(ttr, 1), **m))
    PRED[f"Random Forest|{s}"] = p; imps.append(rf.feature_importances_)
    print(f"RF seed {s}: test IoU {m['IoU']:.4f}", flush=True)
imp = pd.DataFrame(np.array(imps), columns=FEAT_NAMES)
pd.DataFrame({"mean": imp.mean(), "sd": imp.std(ddof=1)}).sort_values("mean", ascending=False) \
    .to_csv(os.path.join(OUT, "table_rf_importance.csv"))

runs = pd.DataFrame(RUNS)
runs.to_csv(os.path.join(OUT, "table_runs.csv"), index=False)
cols = ["precision", "recall", "F1", "IoU", "OA", "kappa"]
agg = runs.groupby("model", sort=False)[cols + ["best_val_water_IoU", "train_s"]].agg(["mean", "std", "count"])
agg.to_csv(os.path.join(OUT, "table_binary_test.csv"))
print(agg.round(4).to_string(), flush=True)

# ---------------- statistics ----------------
valid = y_te != IGNORE
truth = y_te[valid] == 1
def correct(p): return (p[valid] == 1) == truth

stats = dict(split=split, otsu_train=t_train, otsu_test_previous_method=t_test_old, mcnemar=[], bootstrap={})
ref_ok = correct(BASE["MNDWI > 0"])
for name in VARIANTS:
    for s in SEEDS:
        ok = correct(PRED[f"{name}|{s}"])
        b = int((ok & ~ref_ok).sum()); c = int((~ok & ref_ok).sum())
        x2 = (abs(b - c) - 1) ** 2 / max(b + c, 1)
        stats["mcnemar"].append(dict(model=name, seed=s, vs="MNDWI > 0", b_only_model_correct=b,
                                     c_only_mndwi_correct=c, chi2=x2, p=float(chi2.sf(x2, 1)),
                                     acc_diff_pp=100 * (b - c) / int(valid.sum())))

# block bootstrap of IoU (128 x 128 px blocks)
BS = 128
H, W = y_te.shape
bid = (np.arange(H)[:, None] // BS) * ((W + BS - 1) // BS) + (np.arange(W)[None, :] // BS)
nb = int(bid.max()) + 1
def block_counts(p):
    t = (y_te == 1) & valid; q = (p == 1) & valid
    tp = np.bincount(bid[t & q], minlength=nb); fp = np.bincount(bid[~t & q & valid], minlength=nb)
    fn = np.bincount(bid[t & ~q], minlength=nb)
    return tp, tp + fp + fn
keys = {name: [f"{name}|{s}" for s in SEEDS] for name in VARIANTS}
keys["Random Forest"] = [f"Random Forest|{s}" for s in SEEDS]
for k in BASE:
    keys[k] = [k]
counts = {k: [block_counts(PRED[x]) for x in v] for k, v in keys.items()}
r = np.random.default_rng(0)
W_ = r.multinomial(nb, np.ones(nb) / nb, size=2000)       # 2000 bootstrap samples of blocks
def boot_iou(k):
    return np.mean([(W_ @ tp) / np.maximum(W_ @ u, 1) for tp, u in counts[k]], axis=0)
boot = {k: boot_iou(k) for k in keys}
for k, v in boot.items():
    stats["bootstrap"][k] = dict(iou_ci95=[float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))])
for k in list(VARIANTS) + ["Random Forest"]:
    d = boot[k] - boot["MNDWI > 0"]
    stats["bootstrap"][f"{k} minus MNDWI > 0"] = dict(diff_ci95=[float(np.percentile(d, 2.5)),
                                                                 float(np.percentile(d, 97.5))],
                                                      share_positive=float((d > 0).mean()))
d = boot["CNN-MS+Idx"] - boot["CNN-MS"]
stats["bootstrap"]["CNN-MS+Idx minus CNN-MS"] = dict(diff_ci95=[float(np.percentile(d, 2.5)),
                                                                float(np.percentile(d, 97.5))],
                                                     share_positive=float((d > 0).mean()))
stats["bootstrap"]["blocks"] = dict(size_px=BS, size_km=BS * 20 / 1000, n_blocks=nb, n_resamples=2000)

# best variant chosen on VALIDATION (not test) water IoU
cnn = runs[runs.model.isin(list(VARIANTS))]
best = cnn.groupby("model")["best_val_water_IoU"].mean().idxmax()
stats["best_variant_by_validation"] = best
with open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8") as f:
    json.dump(stats, f, indent=1)
with open(os.path.join(OUT, "history.json"), "w", encoding="utf-8") as f:
    json.dump(HIST, f)
maj = {name: (np.mean([PRED[f"{name}|{s}"] for s in SEEDS], 0) > 0.5).astype("uint8") for name in VARIANTS}
np.savez_compressed(os.path.join(OUT, "test_predictions.npz"), label=y_te, mndwi0=BASE["MNDWI > 0"],
                    rf_s0=PRED["Random Forest|0"], **{f"maj_{k}": v for k, v in maj.items()})
print("Best variant (validation):", best)
print(json.dumps(stats["mcnemar"][:3], indent=1))
print(json.dumps(stats["bootstrap"], indent=1))
print("TRAIN_EVAL DONE")
