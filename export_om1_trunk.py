"""Export OM1's fine-tuned video trunk as a plain HF VJEPA2Model directory (config.json + model.safetensors).

Run in the omnimonkey-analysis environment (sky/om1.yaml), on CPU is fine. The result serves two checks:
    python check_encoder_weights.py facebook/vjepa2-vitl-fpc64-256 $EVACC_ROOT/models/om1-vitl/model.safetensors
        expect DIFFERENT encoder blocks (fine-tuned) and no key mismatch (HANDOFF §3 step 4)
    python check_om1_equivalence.py ...   (the exported trunk through extract_features.encode vs OM1's own pass)

Usage: python export_om1_trunk.py --ckpt DIR [--out $EVACC_ROOT/models/om1-vitl]
"""
import argparse
import hashlib
import json
from pathlib import Path

import config


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="checkpoint directory (rank_0.ckpt + units.parquet)")
    p.add_argument("--out", default=str(config.ROOT / "models" / "om1-vitl"))
    args = p.parse_args()

    from omnimonkey_analysis.model import load_model

    model = load_model(args.ckpt, "cpu")
    enc = model.video_encoder
    trunk = enc.model  # transformers VJEPA2Model, built from facebook/vjepa2-vitl-fpc64-256's config
    print(f"trunk {type(trunk).__name__}: {sum(p.numel() for p in trunk.parameters()) / 1e6:.1f}M params, "
          f"OM1 reads layer {enc.output_layers} (final norm {'on' if enc.final_norm is not None else 'off'})")
    out = Path(args.out)
    trunk.save_pretrained(out, safe_serialization=True)
    shas = {}
    for fn in sorted(Path(args.ckpt).iterdir()):
        if fn.suffix in (".ckpt", ".parquet"):
            with open(fn, "rb") as f:
                shas[fn.name] = hashlib.file_digest(f, "sha256").hexdigest()
    (out / "om1_source.json").write_text(json.dumps({"ckpt_dir": str(args.ckpt), "sha256": shas,
                                                     "output_layers": enc.output_layers}, indent=1))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
