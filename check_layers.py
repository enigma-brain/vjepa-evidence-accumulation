"""Check an all-layer extraction (extract_features.py --all-layers, tag vitl16layers_<dataset>) against the frozen
baseline (vitl16_<dataset>) before any ladder / mapping run uses it. For each split, exit 1 unless:
  - the (video_id, t) rows are identical, with the same model, windows and feature layers;
  - every feature is finite;
  - the file's own emb_ml equals emb_layers[:, feature_layers] exactly (same expression in run_model), and its
    emb_mean equals emb_layers[:, -1] (the last layer's token mean), so the first and last layers are in place;
  - emb_layers[:, feature_layers] matches the frozen emb_ml: cosine >= --min-cos for every window (a separate GPU
    run in bf16, so last-bit differences are expected; a different model / preprocessing would be far off).

Usage: EVACC_DATASET=diving48 python check_layers.py [--splits train-10000,test-1970]
"""
import argparse
import glob
import sys

import h5py
import numpy as np

import config

EVAL = {"diving48": "test-1970", "ssv2": "validation-2000"}
ATTRS = ["model_id", "feature_layers", "window", "fps", "k", "stride", "end_align", "crop_size"]


def files(tag, split):
    fs = sorted(f for f in glob.glob(str(config.FEATURES_DIR / f"features_{tag}_{split}_{config.WINDOW}_shard*.h5"))
                if not f.endswith(".tmp.h5"))
    assert fs, f"no features for {tag} {split}"
    return fs


def rows(fs):
    """(video_id, t) per row over all shards, in file order, plus (file, row) locations."""
    keys, loc = [], []
    for fn in fs:
        with h5py.File(fn) as f:
            vid = f["video_id"][:][f["video_idx"][:]].astype(str)
            keys += list(zip(vid.tolist(), f["t"][:].tolist()))
            loc += [(fn, i) for i in range(len(vid))]
    return keys, loc


def check_split(split, min_cos):
    ok = True
    new_fs, ref_fs = files(f"vitl16layers_{config.DATASET}", split), files(f"vitl16_{config.DATASET}", split)
    with h5py.File(ref_fs[0]) as g:
        ref_attrs = {a: str(g.attrs.get(a)) for a in ATTRS}
    for fn in new_fs:  # every shard: a shard made with another model / protocol fails here
        with h5py.File(fn) as f:
            for a in ATTRS:
                if str(f.attrs.get(a)) != ref_attrs[a]:
                    print(f"  FAIL {fn} attr {a}: {f.attrs.get(a)} vs baseline {ref_attrs[a]}")
                    ok = False
            layers = [int(x) for x in str(f.attrs["feature_layers"]).strip("[]").split(",")]
    for fn in new_fs:
        with h5py.File(fn) as f:
            if int(f.attrs.get("all_layers", 0)) != 1 or "emb_layers" not in f:
                print(f"  FAIL {fn}: not an --all-layers file")
                return False
    k_new, loc_new = rows(new_fs)
    k_ref, loc_ref = rows(ref_fs)
    if len(set(k_new)) != len(k_new) or set(k_new) != set(k_ref) or len(k_new) != len(k_ref):
        print(f"  FAIL rows: {len(k_new)} new vs {len(k_ref)} baseline, "
              f"{len(set(k_new) ^ set(k_ref))} differ, {len(k_new) - len(set(k_new))} duplicated")
        return False
    ref_at = dict(zip(k_ref, loc_ref))

    ref_ml = {}  # the frozen emb_ml in memory (float16: ~0.7 GB for Diving48 train-10000)
    for fn in ref_fs:
        with h5py.File(fn) as g:
            ref_ml[fn] = g["emb_ml"][:]
    cos_min, n_bad, self_err, n, start = np.inf, 0, 0.0, 0, 0
    for fn in new_fs:
        with h5py.File(fn) as f:
            N, L = f["emb_layers"].shape[:2]
            for i in range(0, N, 4096):
                el = f["emb_layers"][i : i + 4096].astype(np.float32)        # [n, L, D]
                ml = f["emb_ml"][i : i + 4096].astype(np.float32)
                if not (np.isfinite(el).all() and np.isfinite(ml).all()):
                    print(f"  FAIL {fn}: non-finite features near row {i}")
                    return False
                sub = el[:, layers].reshape(len(el), -1)
                last = np.abs(el[:, -1] - f["emb_mean"][i : i + 4096].astype(np.float32)).max()
                self_err = max(self_err, float(np.abs(sub - ml).max()), float(last))
                ref = np.stack([ref_ml[rfn][r] for rfn, r in (ref_at[kk] for kk in k_new[start + i : start + i + len(el)])])
                ref = ref.astype(np.float32)
                cos = (sub * ref).sum(1) / (np.linalg.norm(sub, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
                cos_min, n_bad, n = min(cos_min, float(cos.min())), n_bad + int((cos < min_cos).sum()), n + len(cos)
        start += N
    print(f"  {n} windows, {L} layers; own emb_ml / emb_mean vs emb_layers[{layers}] / [-1] max |diff| {self_err:.2e}; "
          f"vs frozen emb_ml: min cosine {cos_min:.5f}, {n_bad} windows below {min_cos}")
    if self_err != 0.0:
        print("  FAIL: the file's emb_ml / emb_mean are not exactly emb_layers[:, feature_layers] / [:, -1]")
        ok = False
    if n_bad:
        print("  FAIL: emb_layers does not reproduce the frozen emb_ml")
        ok = False
    return ok


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", default=None, help="default: train-10000 and the ladder's eval split")
    p.add_argument("--min-cos", type=float, default=0.999)
    args = p.parse_args()
    splits = args.splits.split(",") if args.splits else ["train-10000", EVAL[config.DATASET]]
    ok = True
    for split in splits:
        print(f"{config.DATASET} {split}:")
        res = check_split(split, args.min_cos)
        print(f"  -> {'OK' if res else 'FAILED'}")
        ok &= res
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
