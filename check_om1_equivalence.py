"""Equivalence checks for the OM1 arm (HANDOFF §3 step 3), on a few clips of the eval split. GPU, omnimonkey env.

1. layernorm   OM1's final LayerNorm == the pretrained fpc64-256 one (OM1's readout reads block 23 raw, so
               fine-tuning should not have touched it; the Ray pilot relies on this).
2. protocol    OM1's own pass (uint8 canvas, its normalisation + gaze crop, hooked blocks; extract_om1.py) vs the
               exported trunk through the unchanged baseline path (extract_features.preprocess_on_device +
               run_model, bf16): emb_mean / emb_std / emb_ml cosine >= 0.999 per window. The residual is uint8
               rounding and autocast-vs-bf16-weights.
3. background  canvas outside the crop box black vs grey gives the same rates and features (OM1 sees only the crop).
4. service     local vs the Ray service on the same blocks: r ~ 1 iff the service runs the same checkpoint
               (reported, not enforced).

Usage: python check_om1_equivalence.py --ckpt DIR --trunk $EVACC_ROOT/models/om1-vitl [--videos 4] [--no-service]
"""
import argparse
import sys

import numpy as np
import torch

import config
import om1
from extract_features import VideoDataset, load_split, preprocess_on_device, resample_index, run_model, window_indices


def cosine(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--trunk", default=str(config.ROOT / "models" / "om1-vitl"))
    p.add_argument("--videos", type=int, default=4)
    p.add_argument("--no-service", action="store_true")
    args = p.parse_args()
    from transformers import VJEPA2Model

    be = om1.LocalBackend(args.ckpt, device="cuda", batch_size=16)
    ok = True

    # 1. final LayerNorm untouched by fine-tuning
    ref = om1.pretrained_layernorm()
    d = max((be.ln.weight.float().cpu() - ref.weight).abs().max().item(), (be.ln.bias.float().cpu() - ref.bias).abs().max().item())
    print(f"[layernorm] max |OM1 - pretrained| = {d:.3g}  -> {'IDENTICAL' if d == 0 else 'DIFFERENT'}")
    ok &= d == 0

    # inputs: windows of the first few eval videos, exactly as extract_features cuts them
    videos = load_split(config.EVAL_SPLIT)[: args.videos]
    floats, crops = [], []
    for k in range(len(videos)):
        _, frames, fps = VideoDataset(videos)[k]
        x = preprocess_on_device(frames, "cuda", torch.bfloat16, om1.CROP)          # the baseline's input
        rs = resample_index(len(frames), fps)
        idx = torch.from_numpy(rs[window_indices(len(rs), config.K, config.FRAME_STEP, config.STRIDE, config.END_ALIGN)])
        floats.append(x[idx.cuda()])
        crops.append(om1.to_uint8(preprocess_on_device(frames, "cpu", torch.float32, om1.CROP)).numpy()[idx])
    floats, crops = torch.cat(floats)[:16], np.concatenate(crops)[:16]
    n = len(crops)
    eye = om1.centred_eye(n)

    # 2. OM1's own pass vs the baseline path with the exported trunk
    enc, rates = be.run(om1.to_canvas(crops), eye)
    trunk = VJEPA2Model.from_pretrained(args.trunk, attn_implementation="sdpa", torch_dtype=torch.bfloat16).cuda().eval()
    base, _ = run_model(trunk, floats, None, om1.FEATURE_LAYERS)
    for k in ("emb_mean", "emb_std", "emb_ml"):
        c = cosine(enc[k].cpu().numpy(), base[k].float().cpu().numpy())
        good = c.min() >= 0.999
        ok &= good
        print(f"[protocol] {k}: cosine OM1 pass vs exported trunk  min {c.min():.5f}  mean {c.mean():.5f}  -> {'OK' if good else 'FAIL'}")

    # 3. nothing outside the crop box matters
    enc_g, rates_g = be.run(om1.to_canvas(crops, background=128), eye)
    dr = max(np.abs(rates[a] - rates_g[a]).max() for a in be.areas)
    de = max((enc[k] - enc_g[k]).abs().max().item() for k in enc)
    print(f"[background] black vs grey: max |d rates| {dr:.3g}, max |d features| {de:.3g}  -> {'OK' if dr == de == 0 else 'FAIL'}")
    ok &= dr == de == 0

    # 4. the service (same checkpoint?)
    if not args.no_service:
        ray = om1.RayBackend(be.areas, encoder=True)
        enc_r, rates_r = ray.run(om1.to_canvas(crops[:8]), eye[:8])
        r = np.corrcoef(np.concatenate([rates[a][:8].ravel() for a in be.areas]),
                        np.concatenate([rates_r[a].ravel() for a in be.areas]))[0, 1]
        c = cosine(enc["emb_ml"][:8].cpu().numpy(), enc_r["emb_ml"].cpu().numpy())
        print(f"[service] rates r = {r:.5f}, emb_ml cosine min {c.min():.5f} -> "
              f"{'same checkpoint' if r > 0.999 else 'the service runs a DIFFERENT checkpoint'}")
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
