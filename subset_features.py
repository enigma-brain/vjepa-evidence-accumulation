"""Restrict an encoder's features to the videos of another features file (no recompute): pilots and subsets.

E.g. the OM1 Ray pilot covers 200 test / 1000 train videos; to compare the baseline on exactly those videos and
windows, write the baseline's rows for them under the pilot's split name:

    EVACC_DATASET=diving48 python subset_features.py --tag vitl16_diving48 --split test \
        --like features_vitl16neuralray_diving48_test-200_30hz_k16s16_shard0of1.h5
    -> features_vitl16_diving48_test-200_30hz_k16s16_shard0of1.h5

Then train_probe.py --train-split train-1000 --eval-split test-200, export_comparison.py --split test-200 etc.
run unchanged. Video order follows the --like file; the windows must be identical (checked).
"""
import argparse
import glob

import h5py
import numpy as np

import config

PER_VIDEO = ("video_id", "label", "n_frames", "n_frames_resampled", "native_fps", "full_logits")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True, help="features to subset, e.g. vitl16_diving48")
    p.add_argument("--split", required=True, help="their split, e.g. test")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--like", help="features file (name in FEATURES_DIR, or path) whose videos and windows to keep")
    g.add_argument("--max-videos", type=int, help="the seed-0 subset extract_features.py / extract_om1.py take")
    p.add_argument("--source-split", default=None,
                   help="with --max-videos: read rows from this split's files (e.g. train-50000, which nests the "
                        "seed-0 first-N of train); default --split")
    p.add_argument("--window", default=config.WINDOW)
    args = p.parse_args()

    if args.like:
        like = args.like if "/" in args.like else str(config.FEATURES_DIR / args.like)
        with h5py.File(like) as f:
            want = f["video_id"][:]
            want_rows = np.stack([f["video_idx"][:], f["t"][:]], 1)
        sub_split = like.split(f"_{args.window}_")[0].rsplit("_", 1)[1]  # e.g. test-200
    else:  # same subset as extract_*.py --max-videos (needs the split's videos on disk, as they did)
        from extract_features import load_split
        videos = load_split(args.split)
        keep = np.sort(np.random.default_rng(0).permutation(len(videos))[: args.max_videos])
        want = np.array([str(videos[i][0]) for i in keep], dtype="S")
        want_rows, like, sub_split = None, f"--max-videos {args.max_videos}", f"{args.split}-{args.max_videos}"
    out = config.FEATURES_DIR / f"features_{args.tag}_{sub_split}_{args.window}_shard0of1.h5"

    src = args.source_split or args.split
    files = sorted(glob.glob(str(config.FEATURES_DIR / f"features_{args.tag}_{src}_{args.window}_shard*.h5")))
    assert files, f"no features_{args.tag}_{src}_{args.window}_shard*.h5"
    pos = {v: i for i, v in enumerate(want)}
    per_window, per_video, attrs = {}, {k: [None] * len(want) for k in PER_VIDEO}, None
    for fn in files:
        with h5py.File(fn) as f:
            attrs = attrs or dict(f.attrs)
            ids = f["video_id"][:]
            keep_v = np.array([v in pos for v in ids])
            for k in PER_VIDEO:
                if k in f:
                    for j in np.flatnonzero(keep_v):
                        per_video[k][pos[ids[j]]] = f[k][j]
            vi = f["video_idx"][:]
            rows = keep_v[vi]
            new_vi = np.array([pos[ids[j]] for j in vi[rows]], dtype=np.int64)
            for k in f:
                if k in PER_VIDEO or k == "video_idx" or f[k].shape[:1] != vi.shape:
                    continue
                per_window.setdefault(k, []).append(f[k][:][rows])
            per_window.setdefault("video_idx", []).append(new_vi)
    missing = [want[i] for i, x in enumerate(per_video["video_id"]) if x is None]
    assert not missing, f"{len(missing)} videos not in {args.tag} {args.split}, e.g. {missing[:3]}"
    W = {k: np.concatenate(v) for k, v in per_window.items()}
    order = np.lexsort((W["t"], W["video_idx"]))
    W = {k: v[order] for k, v in W.items()}
    got = np.stack([W["video_idx"], W["t"]], 1)
    if want_rows is not None:
        ref = want_rows[np.lexsort((want_rows[:, 1], want_rows[:, 0]))]
        assert np.array_equal(got, ref), "windows differ from the --like file"

    tmp = out.with_suffix(".tmp.h5")
    with h5py.File(tmp, "w") as g:
        for k, v in W.items():
            g[k] = v
        for k, v in per_video.items():
            if v[0] is not None:
                g[k] = np.array(v)
        g.attrs.update(attrs | {"subset_of": f"{args.tag}_{args.split}", "subset_like": like.rsplit("/", 1)[-1]})
    tmp.rename(out)
    print(f"{len(want)} videos, {len(got)} windows ({'identical to ' if want_rows is not None else ''}{like.rsplit('/', 1)[-1]}) -> {out}")


if __name__ == "__main__":
    main()
