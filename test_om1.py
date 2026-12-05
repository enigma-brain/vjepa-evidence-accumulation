"""OM1 input contract and feature definition (CPU, no network, no checkpoint)."""
import numpy as np
import torch
from transformers import VJEPA2Config, VJEPA2Model

import om1
from extract_features import MEAN, STD, preprocess_on_device, run_model


def test_canvas_is_where_the_gaze_centred_crop_reads():
    # omnimonkey simple_video_crop at offset 0: crop pixel (r, c) reads frame pixel (r - 128 + H//2, c - 128 + W//2)
    rows = np.arange(om1.CROP) - om1.CROP // 2 + om1.FRAME[0] // 2
    cols = np.arange(om1.CROP) - om1.CROP // 2 + om1.FRAME[1] // 2
    assert (rows[0], rows[-1], cols[0], cols[-1]) == (7, 262, 112, 367)
    crops = np.random.default_rng(0).integers(0, 256, (2, 3, om1.CROP, om1.CROP, 3), dtype=np.uint8)
    canvas = om1.to_canvas(crops, background=77)
    assert canvas.shape == (2, 3, 270, 480, 3)
    assert np.array_equal(canvas[:, :, rows][:, :, :, cols], crops)
    outside = canvas.copy()
    outside[:, :, rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1] = 77
    assert (outside == 77).all()


def test_uint8_roundtrip_matches_the_baseline_input():
    frames = torch.from_numpy(np.random.default_rng(1).integers(0, 256, (3, 240, 320, 3), dtype=np.uint8))
    x = preprocess_on_device(frames, "cpu", torch.float32, 256)        # what the baseline encoder sees
    u = om1.to_uint8(x)
    assert u.shape == (3, 256, 256, 3) and u.dtype == torch.uint8
    err = (u.permute(0, 3, 1, 2).float() / 255 - (x * STD + MEAN)).abs().max()
    assert err <= 0.5 / 255 + 1e-6


def tiny_vjepa2():
    torch.manual_seed(0)
    cfg = VJEPA2Config(hidden_size=32, num_attention_heads=2, num_hidden_layers=om1.NUM_LAYERS, mlp_ratio=2.0,
                       crop_size=32, patch_size=16, tubelet_size=2, frames_per_clip=4, pred_hidden_size=32,
                       pred_num_attention_heads=2, pred_num_hidden_layers=1, pred_num_mask_tokens=2)
    return VJEPA2Model(cfg).eval()


def test_hooked_blocks_through_final_layernorm_equal_the_baseline_features():
    # OM1 path: the model's own forward, blocks hooked raw, then om1.baseline_features with the final LayerNorm.
    model = tiny_vjepa2()
    clips = torch.randn(2, 4, 3, 32, 32)
    ref, _ = run_model(model, clips, None, om1.FEATURE_LAYERS)          # the baseline's definition
    raw = {}
    hooks = [model.encoder.layer[i].register_forward_hook(
        lambda _m, _i, out, i=i: raw.__setitem__(i, om1.first_tensor(out))) for i in om1.FEATURE_LAYERS]
    with torch.inference_mode():
        model(pixel_values_videos=clips, skip_predictor=True)
    for h in hooks:
        h.remove()
    got = om1.baseline_features(raw, model.encoder.layernorm)
    assert set(got) == set(ref) == {"emb_mean", "emb_std", "emb_ml"}
    for k in ref:
        assert got[k].shape == ref[k].shape, k
        torch.testing.assert_close(got[k], ref[k].float(), rtol=1e-5, atol=1e-5)


def test_centred_eye():
    eye = om1.centred_eye(3)
    assert eye.shape == (3, 16, 3) and (eye[..., :2] == 0).all() and (eye[..., 2] == om1.PUPIL).all()
