"""Which baseline V-JEPA layer best predicts each OM1 area's rates? A hierarchy-correspondence test that needs no
probe or agent.

For each dataset, every one of the 24 V-JEPA ViT-L layers (token mean per window, emb_layers from
extract_features.py --all-layers) is mapped to each OM1 area's predicted rates (rates_mean_<AREA>, the mean over the
same 16-frame window) and to all areas together:
  - ridge regression layer -> rates, fit on probe-part windows of the frozen train-10000 (train_ladder's split by
    source), the ridge penalty picked on held-out probe-part sources, scored on the ladder's eval split
    (variance-weighted R^2 over units: 1 - total SSE / total SS);
  - linear CKA between the layer and the area on the eval windows (no fitting).
Per area: the best layer by R^2 and by CKA, with 95% intervals from a cluster bootstrap over eval source videos.
Across areas: Spearman rho between the area's approximate hierarchy level (LEVEL) and its best layer.

Usage: EVACC_DATASET=diving48 python layer_area_map.py [--n-fit 20000] [--n-val 5000]
Output: EVACC_ROOT/comparison/layer_area/<dataset>/{map.csv, best_layer.csv, summary.json}
"""
import argparse
import json

import numpy as np
import pandas as pd

import config
from train_ladder import AREAS, EVAL_SPLITS, TRAIN_SPLIT, load_videos, split_by_source

# Approximate hierarchy level (Felleman & Van Essen 1991 style; LGN below V1). Used only for the rank correlation.
LEVEL = {"LGNp": 0, "V1": 1, "V2": 2, "V3v": 3, "V3A": 4, "V4": 5, "V4v": 5, "MT": 5, "MST": 6, "FST": 6, "TEO": 7}
LAMBDAS = np.logspace(-3, 4, 15)  # ridge penalty, times the number of fit windows (features are standardized)
OUT = config.ROOT / "comparison" / "layer_area" / config.DATASET


def windows(split, n_layers=24):
    """Per-window layer features [N, L, D] float32 and rates per area, aligned by (video_id, t), with video ids."""
    ids, XL, _ = load_videos(f"vitl16layers_{config.DATASET}", split, f"layers:0-{n_layers - 1}")
    XL = [x.reshape(len(x), n_layers, -1) for x in XL]  # read_key concatenates layers (layer-major): back to [T, L, D]
    rates = {}
    for a in AREAS:
        ids_r, R, _ = load_videos(f"om1ratesray_{config.DATASET}", split, f"rates_mean_{a}")
        assert np.array_equal(ids_r, ids) and all(len(x) == len(r) for x, r in zip(XL, R)), f"{split} {a}: windows differ"
        rates[a] = R
    return ids, XL, rates


def flat(lst, vids):
    return np.concatenate([lst[i] for i in vids])


def ridge_fit(Xf, Yf, Xv, Yv, eig):
    """Ridge with the penalty picked by variance-weighted R^2 on (Xv, Yv). Inputs centered / standardized on fit.
    eig = np.linalg.eigh(Xf.T @ Xf), computed once per layer and shared by every target:
    B = V diag(1 / (s + lam)) V^T Xf^T Yf."""
    s, V = eig
    VtXtY = V.T @ (Xf.T @ Yf)
    best = (-np.inf, None, None)
    for lam in LAMBDAS * len(Xf):
        B = V @ (VtXtY / (np.maximum(s, 0) + lam)[:, None])
        r2 = 1 - ((Yv - Xv @ B) ** 2).sum() / ((Yv - Yv.mean(0)) ** 2).sum()
        if r2 > best[0]:
            best = (r2, lam / len(Xf), B)
    return best


def spearman(a, b):
    """Spearman rho (average ranks for ties); nan if either side is constant. (No scipy in this environment.)"""
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1]) if np.ptp(ra) and np.ptp(rb) else np.nan


def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-fit", type=int, default=20000, help="probe-part windows to fit the ridge on (subsample)")
    p.add_argument("--n-val", type=int, default=5000, help="held-out probe-part windows to pick the penalty on")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    # fit / val windows: the ladder's probe part, held-out sources for the penalty (as train_ladder.train_probe)
    ids, XL, rates = windows(TRAIN_SPLIT)
    assert len(ids) == 10000, f"{TRAIN_SPLIT}: {len(ids)} videos"
    pr = np.flatnonzero(~split_by_source(ids, 0.2, seed=0))
    held = split_by_source(ids[pr], 0.1, seed=0)
    def pick(vids, n):  # a seeded subsample of the windows of vids (indices into their concatenation)
        tot = sum(len(XL[i]) for i in vids)
        return np.sort(rng.choice(tot, min(n, tot), replace=False))
    fit_v, val_v = pr[~held], pr[held]
    fi, vi = pick(fit_v, args.n_fit), pick(val_v, args.n_val)
    XLf, XLv = flat(XL, fit_v)[fi], flat(XL, val_v)[vi]
    Yf = {a: flat(rates[a], fit_v)[fi].astype(np.float64) for a in AREAS}
    Yv = {a: flat(rates[a], val_v)[vi].astype(np.float64) for a in AREAS}
    del XL, rates

    ids_e, XLe_l, rates_e = windows(EVAL_SPLITS[config.DATASET])
    XLe = np.concatenate(XLe_l)
    Ye = {a: np.concatenate(rates_e[a]).astype(np.float64) for a in AREAS}
    src = np.repeat([config.source_video(v) for v in ids_e], [len(x) for x in XLe_l])
    _, g = np.unique(src, return_inverse=True)
    boot = rng.integers(0, g.max() + 1, (args.n_boot, g.max() + 1))  # resampled sources, shared by every cell
    counts = np.array([np.bincount(b, minlength=g.max() + 1) for b in boot])  # [n_boot, n_src] multiplicities
    targets = AREAS + ["all"]
    Yf["all"], Yv["all"], Ye["all"] = (np.concatenate([d[a] for a in AREAS], 1) for d in (Yf, Yv, Ye))
    print(f"{config.DATASET}: fit {len(fi)} / val {len(vi)} probe-part windows, eval {len(XLe)} windows "
          f"from {g.max() + 1} sources; {XLf.shape[1]} layers x {XLf.shape[2]} dims", flush=True)

    rows, r2_boot = [], {a: np.zeros((args.n_boot, XLf.shape[1])) for a in targets}
    for layer in range(XLf.shape[1]):
        Xf, Xv, Xe = (x[:, layer].astype(np.float64) for x in (XLf, XLv, XLe))
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        Xf, Xv, Xe = ((x - mu) / sd for x in (Xf, Xv, Xe))
        eig = np.linalg.eigh(Xf.T @ Xf)
        for a in targets:
            ym = Yf[a].mean(0)
            r2_val, lam, B = ridge_fit(Xf, Yf[a] - ym, Xv, Yv[a] - ym, eig)
            pred = Xe @ B + ym
            sse_w = ((Ye[a] - pred) ** 2).sum(1)                   # per eval window
            ss_w = ((Ye[a] - Ye[a].mean(0)) ** 2).sum(1)
            r2 = 1 - sse_w.sum() / ss_w.sum()
            sse_s, ss_s = np.bincount(g, sse_w), np.bincount(g, ss_w)
            r2_boot[a][:, layer] = 1 - (counts @ sse_s) / (counts @ ss_s)
            rows.append(dict(dataset=config.DATASET, layer=layer, area=a, n_units=Ye[a].shape[1], r2=r2,
                             r2_val=r2_val, lam=lam, cka=cka(Xe, Ye[a])))
        print(f"layer {layer:2d}: " + "  ".join(f"{r['area']} {r['r2']:.3f}" for r in rows[-len(targets):]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "map.csv", index=False)

    best = []
    for a in targets:
        d = df[df.area == a].sort_values("layer")
        bl = r2_boot[a].argmax(1)
        best.append(dict(area=a, level=LEVEL.get(a), n_units=int(d.n_units.iloc[0]),
                         best_layer_r2=int(d.layer.iloc[d.r2.argmax()]), best_r2=float(d.r2.max()),
                         best_layer_r2_lo=float(np.percentile(bl, 2.5)), best_layer_r2_hi=float(np.percentile(bl, 97.5)),
                         best_layer_cka=int(d.layer.iloc[d.cka.argmax()]), best_cka=float(d.cka.max())))
    best = pd.DataFrame(best)
    best.to_csv(OUT / "best_layer.csv", index=False)
    ar = best[best.area != "all"]
    rho_r2 = spearman(ar.level, ar.best_layer_r2)
    rho_cka = spearman(ar.level, ar.best_layer_cka)
    # bootstrap rho: the best layer per area in each bootstrap replicate (same resampled sources for all areas)
    bl = np.stack([r2_boot[a].argmax(1) for a in AREAS], 1)
    lv = np.array([LEVEL[a] for a in AREAS])
    rho_b = np.array([spearman(lv, b) for b in bl])
    summary = dict(dataset=config.DATASET, rho_level_vs_best_layer_r2=float(rho_r2), rho_level_vs_best_layer_cka=float(rho_cka),
                   rho_r2_boot_ci=[float(x) for x in np.nanpercentile(rho_b, [2.5, 97.5])],
                   rho_r2_boot_n_constant=int(np.isnan(rho_b).sum()), n_fit=len(fi), n_val=len(vi), n_eval=len(XLe))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
    with pd.option_context("display.width", 200):
        print(best.round(3).to_string(index=False))
        print(df.pivot(index="layer", columns="area", values="r2")[targets].round(3).to_string())
    print(json.dumps(summary, indent=1))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
