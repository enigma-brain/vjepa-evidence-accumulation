"""OmniMonkey (OM1) on the comparison's observation windows: baseline-identical encoder features + predicted rates.

Same videos, subset, shards, 30 Hz resampling, windows and resize/crop as extract_features.py (its functions are
reused), so every row lines up with the baseline's features. Each window becomes one OM1 block (om1.py: uint8 crop
pasted at OM1's gaze-centred crop box, gaze held at the centre, task video_behavior, pupil 0.5). One pass per batch
gives, per window:

  features_<enc-tag>_<split>_<window>_shard<i>of<n>.h5     (default tag vitl16neural_<dataset>)
      emb_mean [N,1024], emb_std [N,1024], emb_ml [N,4096] f16: defined exactly as the baseline's
      (extract_features.run_model: tokens of layers 17/19/21/23 through the final LayerNorm), + the per-video keys
  features_<rates-tag>_<split>_<window>_shard<i>of<n>.h5   (default tag om1rates_<dataset>)
      rates_mean [N,U] f16       predicted spike counts per 33 ms bin, mean over the window's 16 bins, all areas
      rates_mean_<AREA> [N,n]    the same, one area (columns of rates_mean)
      rates_4bin [N,4*U] f16     the 16 bins pooled to 4 (133 ms each), flattened bin-major (4 x all units)
      rates_<AREA> [N,16,n] f16  time-resolved (eval split only by default; --time-resolved)
      unit_area [U], unit_id [U], unit_scale [U]; + video_idx, t and the per-video keys, as in a features file

Both files have the layout train_probe.py / export_comparison.py / representation_analysis.py read, so:
    EVACC_MODEL_TAG=vitl16neural_diving48 python train_probe.py --key emb_ml
    EVACC_MODEL_TAG=om1rates_diving48     python train_probe.py --key rates_mean

Backends:
    --backend local --ckpt DIR   the checkpoint on our GPU (omnimonkey-analysis env; sky/om1.yaml). The full runs.
    --backend ray                the shared Ray service (one GPU for everyone): pilots only. The final LayerNorm
                                 is the pretrained one there (the API refuses norms); tags get a `ray` suffix.

Usage:
    EVACC_DATASET=diving48 python extract_om1.py --backend ray --split test --max-videos 200
    EVACC_DATASET=ssv2 python extract_om1.py --backend local --ckpt $CKPT --split validation --shard 0 --num-shards 4
"""
import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch

import config
import om1
from extract_features import VideoDataset, load_split, preprocess_on_device, resample_index, split_name, window_indices


class CropDataset(VideoDataset):
    """Decode + preprocess in the worker: (i, uint8 crops [T,256,256,3] exactly as the encoder sees them, fps)."""

    def __getitem__(self, i):
        i, frames, fps = super().__getitem__(i)
        if len(frames) == 0:
            return i, torch.zeros(0, om1.CROP, om1.CROP, 3, dtype=torch.uint8), fps
        torch.set_num_threads(1)
        return i, om1.to_uint8(preprocess_on_device(frames, "cpu", torch.float32, om1.CROP)), fps


class Appender:
    """Per-window datasets grown batch by batch (a full SSv2 shard of time-resolved rates does not fit in RAM)."""

    def __init__(self, f):
        self.f = f

    def add(self, key, x):
        x = np.asarray(x)
        if key not in self.f:
            self.f.create_dataset(key, data=x, maxshape=(None, *x.shape[1:]), chunks=(min(256, max(1, len(x))), *x.shape[1:]))
        else:
            d = self.f[key]
            d.resize(len(d) + len(x), axis=0)
            d[-len(x):] = x


def protocol_attrs():
    return dict(dataset=config.DATASET, k=config.K, fps=config.FPS or 0, window=config.WINDOW,
                frame_step=config.FRAME_STEP, stride=config.STRIDE, end_align=config.END_ALIGN,
                full_segments=config.FULL_SEGMENTS, crop_size=om1.CROP)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["local", "ray"], required=True)
    p.add_argument("--ckpt", default=None, help="local: checkpoint directory (rank_0.ckpt + units.parquet)")
    p.add_argument("--split", default=config.EVAL_SPLIT)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-videos", type=int, default=None, help="same seed-0 subset as extract_features.py")
    p.add_argument("--skip-videos", type=int, default=0,
                   help="leave out the seed-0 first N (an already-extracted nested subset): grow train-1000 into "
                        "train-2000 by extracting only the new 1000; files get a 'from<N>' suffix")
    p.add_argument("--limit", type=int, default=None, help="only the first N videos of the shard (smoke test)")
    p.add_argument("--areas", nargs="*", default=None, help="default: all 11")
    p.add_argument("--batch-size", type=int, default=None, help="blocks per pass (local: 16, ray: 8)")
    p.add_argument("--num-workers", type=int, default=7)
    p.add_argument("--device", default="cuda")
    p.add_argument("--time-resolved", choices=["auto", "yes", "no"], default="auto",
                   help="store rates_<AREA> [N,16,n]; auto: eval split only")
    p.add_argument("--no-encoder", action="store_true", help="rates only")
    p.add_argument("--enc-tag", default=None)
    p.add_argument("--rates-tag", default=None)
    p.add_argument("--check-every", type=int, default=200, help="ray: re-fingerprint the service every N batches")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    sfx = "ray" if args.backend == "ray" else ""
    enc_tag = args.enc_tag or f"vitl16neural{sfx}_{config.DATASET}"
    rates_tag = args.rates_tag or f"om1rates{sfx}_{config.DATASET}"
    assert not args.skip_videos or (args.max_videos and args.skip_videos < args.max_videos)
    sfx_skip = f"from{args.skip_videos}" if args.skip_videos else ""
    name = f"{split_name(args)}_{config.WINDOW}_shard{args.shard}of{args.num_shards}{sfx_skip}.h5"
    outs = {"rates": config.FEATURES_DIR / f"features_{rates_tag}_{name}"}
    if not args.no_encoder:
        outs["enc"] = config.FEATURES_DIR / f"features_{enc_tag}_{name}"
    if all(o.exists() for o in outs.values()) and not args.overwrite:
        print(f"{list(outs.values())} exist, skipping.")
        return
    time_resolved = args.time_resolved == "yes" or (args.time_resolved == "auto" and args.split == config.EVAL_SPLIT)

    videos = load_split(args.split)
    if args.max_videos:
        perm = np.random.default_rng(0).permutation(len(videos))
        keep = np.sort(perm[args.skip_videos : args.max_videos])  # seed-0 subsets nest: first-N of the same permutation
        videos = [videos[i] for i in keep]
    videos = videos[args.shard :: args.num_shards][: args.limit]
    print(f"{len(videos)} videos -> {[str(o) for o in outs.values()]}", flush=True)

    if args.backend == "local":
        assert args.ckpt, "--backend local needs --ckpt"
        backend = om1.LocalBackend(args.ckpt, args.areas, args.device, args.batch_size or 16)
    else:
        backend = om1.RayBackend(args.areas, encoder=not args.no_encoder)
        backend.max_blocks = args.batch_size or backend.max_blocks
    fp0 = backend.fingerprint()
    print(f"OM1 {backend.name}: areas {backend.areas}, {sum(len(s) for s in backend.scale.values())} units; "
          f"fingerprint {json.dumps(om1.public(fp0))[:300]}", flush=True)
    areas, bs = backend.areas, backend.max_blocks

    config.FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    tmps = {k: o.with_suffix(".tmp.h5") for k, o in outs.items()}
    files = {k: h5py.File(t, "w") for k, t in tmps.items()}
    app = {k: Appender(f) for k, f in files.items()}

    loader = torch.utils.data.DataLoader(CropDataset(videos), batch_size=None, num_workers=args.num_workers,
                                         prefetch_factor=4 if args.num_workers > 0 else None)
    V = len(videos)
    n_frames, n_frames_rs = np.zeros(V, np.int32), np.zeros(V, np.int32)
    native_fps = np.zeros(V, np.float32)
    buf, tags = [], []
    stats = {"windows": 0, "batches": 0}

    def flush(n):
        blocks, tg = np.concatenate(buf), np.concatenate(tags)
        frames, eye = om1.to_canvas(blocks[:n]), om1.centred_eye(n)
        enc, rates = backend.run(frames, eye)
        for k, f in app.items():
            f.add("video_idx", tg[:n, 0])
            f.add("t", tg[:n, 1])
        if enc is not None and "enc" in app:
            for k, v in enc.items():
                app["enc"].add(k, v.half().cpu().numpy())
        app["rates"].add("rates_mean", np.concatenate([rates[a].mean(1) for a in areas], 1).astype(np.float16))
        # 4 bins of 4 frames (133 ms), flattened bin-major: a 2-D key train_probe.py can read, keeping coarse timing
        app["rates"].add("rates_4bin", np.concatenate([rates[a].reshape(n, 4, 4, -1).mean(2) for a in areas], -1)
                         .reshape(n, -1).astype(np.float16))
        for a in areas:
            app["rates"].add(f"rates_mean_{a}", rates[a].mean(1).astype(np.float16))
            if time_resolved:
                app["rates"].add(f"rates_{a}", rates[a].astype(np.float16))
        buf[:], tags[:] = ([blocks[n:]], [tg[n:]]) if n < len(tg) else ([], [])
        stats["windows"] += n
        stats["batches"] += 1
        if args.backend == "ray" and stats["batches"] % args.check_every == 0:
            assert om1.same_model(fp0, backend.fingerprint()), "the service changed model mid-run: aborting"

    t0 = time.time()
    try:
        for i, crops, fps in loader:
            n_frames[i], native_fps[i] = len(crops), fps
            if len(crops) == 0:
                continue
            rs = resample_index(len(crops), fps)  # windows live on the 30 Hz timeline
            n_frames_rs[i] = len(rs)
            idx = rs[window_indices(len(rs), config.K, config.FRAME_STEP, config.STRIDE, config.END_ALIGN)]
            buf.append(crops.numpy()[idx])  # [n_win,16,256,256,3] uint8
            tags.append(np.stack([np.full(len(idx), i), np.arange(len(idx))], 1))
            while sum(len(t) for t in tags) >= bs:
                flush(bs)
                if stats["batches"] % 25 == 0:
                    el = time.time() - t0
                    print(f"video {i + 1}/{V}  {stats['windows']} windows  {stats['windows'] / el:.2f} windows/s", flush=True)
        while tags:
            flush(min(bs, sum(len(t) for t in tags)))
        fp1 = backend.fingerprint()
        assert om1.same_model(fp0, fp1), f"model changed during the run: {om1.public(fp0)} vs {om1.public(fp1)}"
    except BaseException:
        for f, t in zip(files.values(), tmps.values()):
            f.close()
            t.unlink(missing_ok=True)
        raise
    el = time.time() - t0
    print(f"done: {stats['windows']} windows in {el:.0f}s ({stats['windows'] / el:.2f} windows/s)", flush=True)

    om1_attrs = dict(om1_backend=backend.name, om1_task=om1.TASK, om1_pupil=om1.PUPIL, om1_gaze="centre (0, 0)",
                     om1_input=f"uint8 crop (extract_features.preprocess_on_device) at rows {om1.TOP}:{om1.TOP + om1.CROP},"
                               f" cols {om1.LEFT}:{om1.LEFT + om1.CROP} of a black {om1.FRAME[0]}x{om1.FRAME[1]} frame",
                     om1_fingerprint=json.dumps(om1.public(fp0)), om1_areas=json.dumps(areas))
    for k, f in files.items():
        f["video_id"] = np.array([str(v) for v, _ in videos], dtype="S")
        f["label"] = np.array([l for _, l in videos])
        f["n_frames"] = n_frames
        f["n_frames_resampled"] = n_frames_rs
        f["native_fps"] = native_fps
        f.attrs.update(protocol_attrs() | om1_attrs)
    if "enc" in files:
        files["enc"].attrs.update(model_id=f"omnimonkey:{backend.name}", probe_out_layers="None",
                                  feature_layers=str(om1.FEATURE_LAYERS), om1_layernorm=backend.layernorm_source)
    r = files["rates"]
    r["unit_area"] = np.concatenate([[a] * len(backend.scale[a]) for a in areas]).astype("S")
    r["unit_id"] = np.concatenate([backend.units[a]["unit_id"] for a in areas])
    r["unit_scale"] = np.concatenate([backend.scale[a] for a in areas])
    r.attrs.update(model_id=f"omnimonkey:{backend.name}", rates="predicted spike counts per 33 ms bin (x unit_scale)",
                   time_resolved=time_resolved)
    for k, f in files.items():
        f.close()
        tmps[k].rename(outs[k])  # a shard file only exists once it is complete
        print(f"-> {outs[k]}")


if __name__ == "__main__":
    main()
