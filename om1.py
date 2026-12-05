"""OmniMonkey (OM1) as one more encoder in the comparison: input contract, feature definition, backends.

OM1 (enigma-brain/omnimonkey, served by omnimonkey-analysis) predicts spikes of 11 recorded probes (one brain area
each) from 16-frame, 30 Hz video blocks. Its video trunk is HF `VJEPA2Model` fine-tuned from
facebook/vjepa2-vitl-fpc64-256 (the encoder of our baseline), read raw at block 23 by the rest of the model.

Input contract (omnimonkey-analysis docs/model_inputs.md, metadata/model_config.yaml):
    frames  uint8 RGB (B, 16, 270, 480, 3): one block = 16 frames at 30 Hz = one of our windows
    eye     (B, 16, 3) gaze x, y in frame px from the frame centre, pupil size; we hold gaze at the centre
    inside: ImageNet normalisation (0-255 scale), then a 256 x 256 bilinear crop around gaze (black outside the
            frame), no resize. Gaze (0, 0) crops frame rows 7..262, cols 112..367 exactly.
So we run our own preprocessing (resize short side to 292, 256 centre crop: extract_features.preprocess_on_device),
round it to uint8 and paste it at that box: OM1's encoder sees the baseline's pixels, up to the uint8 rounding.

Encoder features are defined exactly as extract_features.run_model defines them for the baseline: tokens of
feature layers [17, 19, 21, 23], each through the encoder's final LayerNorm; emb_mean / emb_std over the last
layer's tokens, emb_ml the concatenated per-layer token means.
"""
import io
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import torch

from extract_features import MEAN, STD

FRAME = (270, 480)      # OM1 screen frame (H, W)
CROP = 256              # OM1 gaze crop == our crop_size
TOP, LEFT = FRAME[0] // 2 - CROP // 2, FRAME[1] // 2 - CROP // 2   # 7, 112: the crop box at gaze (0, 0)
BLOCK = 16              # frames per OM1 block == config.K
FEATURE_LAYERS = [17, 19, 21, 23]   # extract_features.feature_layers(24): the baseline's emb_ml layers
NUM_LAYERS = 24
TASK, PUPIL = "video_behavior", 0.5  # video + (centred) eye traces -> spikes; the service's default pupil
LAYER_NAME = "video_encoder.model.encoder.layer.{}"   # the trunk's blocks inside the OM1 model
URL = "http://omnimonkey-serve-svc.omnimonkey-serve.svc.cluster.local:8000"


# ---------------------------------------------------------------- input
def to_uint8(x):
    """Normalised [T,3,H,W] float (extract_features.preprocess_on_device) -> uint8 [T,H,W,3] on the 0-255 scale."""
    x = x.float().cpu() * STD + MEAN
    return (x * 255).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).contiguous()


def to_canvas(crops, background=0):
    """uint8 [..., 256, 256, 3] -> [..., 270, 480, 3] with the crop where OM1's gaze-(0,0) crop reads it."""
    crops = np.asarray(crops)
    assert crops.shape[-3:] == (CROP, CROP, 3) and crops.dtype == np.uint8, crops.shape
    canvas = np.full((*crops.shape[:-3], *FRAME, 3), background, np.uint8)
    canvas[..., TOP : TOP + CROP, LEFT : LEFT + CROP, :] = crops
    return canvas


def centred_eye(n, pupil=PUPIL):
    """(n, 16, 3) eye traces: gaze at the frame centre, constant pupil."""
    eye = np.zeros((n, BLOCK, 3), np.float32)
    eye[..., 2] = pupil
    return eye


# ---------------------------------------------------------------- encoder features
def first_tensor(out):
    """The tensor a module returned (itself, or the first of a tuple), as omnimonkey_analysis.service does."""
    if isinstance(out, torch.Tensor):
        return out
    return next(o for o in out if isinstance(o, torch.Tensor))


@torch.inference_mode()
def baseline_features(raw, ln, layers=FEATURE_LAYERS):
    """{layer: raw block output [B,N,D]} + the encoder's final LayerNorm -> emb_mean, emb_std, emb_ml [B,*] f32,
    as extract_features.run_model computes them (encode() puts every returned layer through the final LayerNorm;
    the last layer, NUM_LAYERS - 1, is the one emb_mean / emb_std are taken over)."""
    assert max(layers) == NUM_LAYERS - 1 and set(layers) <= set(raw), (layers, list(raw))
    ln = ln.float()
    hs = {i: ln(torch.as_tensor(raw[i]).float()) for i in layers}
    last = hs[NUM_LAYERS - 1]
    return {"emb_mean": last.mean(1), "emb_std": last.std(1), "emb_ml": torch.cat([hs[i].mean(1) for i in layers], -1)}


def pretrained_layernorm(model_id="facebook/vjepa2-vitl-fpc64-256"):
    """The final LayerNorm of the pretrained trunk OM1 started from. OM1's readout reads block 23 raw
    (use_norm: false), so fine-tuning never touched this module; check_om1_equivalence.py checks that on the
    checkpoint. Used by the Ray backend, whose API returns whole blocks but refuses norms."""
    import config  # noqa: F401  (sets HF_HOME)
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open

    ln = torch.nn.LayerNorm(1024, eps=1e-6)
    with safe_open(hf_hub_download(model_id, "model.safetensors"), "pt") as f:
        keys = [k for k in f.keys() if k.endswith("encoder.layernorm.weight") and "predictor" not in k]
        assert len(keys) == 1, keys
        prefix = keys[0][: -len("weight")]
        ln.weight.data, ln.bias.data = f.get_tensor(prefix + "weight").float(), f.get_tensor(prefix + "bias").float()
    from transformers import AutoConfig

    ln.eps = AutoConfig.from_pretrained(model_id).layer_norm_eps
    return ln


# ---------------------------------------------------------------- Ray service
def _npz(arrays):
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **arrays)
    return buf.getvalue()


def _unnpz(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


class Service:
    """Minimal client of the OM1 Ray service (mirrors ediop.workshop.ray_client, plus /activations)."""

    def __init__(self, url=None, timeout=900.0):
        self.url = (url or os.environ.get("OMNIMONKEY_URL") or URL).rstrip("/")
        self.timeout = timeout

    def _call(self, path, arrays=None, params=None):
        query = {k: v for k, v in (params or {}).items() if v is not None}
        url = self.url + path + ("?" + urllib.parse.urlencode(query) if query else "")
        body = _npz(arrays) if arrays is not None else None
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-npz"} if body else {})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{e.code} from {path}: {e.read().decode(errors='replace')}") from e

    def health(self):
        return json.loads(self._call("/healthz"))

    def sessions(self):
        return json.loads(self._call("/sessions"))

    def units(self, session):
        return {k: np.asarray(v) for k, v in json.loads(self._call(f"/sessions/{session}/units")).items()}

    def predict(self, session, frames, eye, task=TASK):
        """Normalised predicted spikes (B, 16, N); multiply by units()['scale'] for counts per 33 ms bin."""
        return _unnpz(self._call(f"/sessions/{session}/predict", {"frames": frames, "eye": eye}, {"task": task}))["spikes"]

    def activations(self, session, layers, frames, eye, task=TASK):
        out = _unnpz(self._call(f"/sessions/{session}/activations", {"frames": frames, "eye": eye},
                                {"layers": ",".join(layers), "task": task}))
        return {k: v for k, v in out.items() if k != "info"}


def probe_block(seed=0):
    """A fixed synthetic block (smooth random colour fields) to fingerprint the model a run talks to."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, (1, BLOCK, 9, 9, 3)).astype(np.float32)
    up = torch.nn.functional.interpolate(torch.from_numpy(small[0]).permute(0, 3, 1, 2), size=(CROP, CROP),
                                         mode="bilinear", align_corners=False)
    return to_canvas(up.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()[None])


class RayBackend:
    """Rates of every area via /predict (one call per area), encoder blocks via /activations (+ the pretrained
    final LayerNorm). For pilots: the service is one shared GPU."""

    name = "ray"

    def __init__(self, areas=None, encoder=True, url=None):
        self.svc = Service(url)
        self.sessions = sorted(self.svc.sessions(), key=lambda s: s["region"])
        self.areas = [s["region"] for s in self.sessions if areas is None or s["region"] in areas]
        self.units = {a: self.svc.units(a) for a in self.areas}
        self.scale = {a: self.units[a]["scale"].astype(np.float32) for a in self.areas}
        self.ln = pretrained_layernorm() if encoder else None
        self.layernorm_source = "facebook/vjepa2-vitl-fpc64-256 (pretrained; the API refuses norms)"
        self.max_blocks = 8   # 4 layers x 4 MB x 8 blocks = 128 MB per /activations response (limit 256 MB)

    def run(self, frames, eye):
        rates = {a: self.svc.predict(a, frames, eye) * self.scale[a] for a in self.areas}
        enc = None
        if self.ln is not None:
            names = [LAYER_NAME.format(i) for i in FEATURE_LAYERS]
            acts = self.svc.activations(self.areas[0], names, frames, eye)
            enc = baseline_features({i: acts[n] for i, n in zip(FEATURE_LAYERS, names)}, self.ln)
        return enc, rates

    def fingerprint(self):
        h = self.svc.health()
        probe = self.svc.predict("V4", probe_block(), centred_eye(1))
        # the service is not bit-reproducible (~0.2% between identical calls), so keep the whole output to compare
        return {"backend": "ray", "url": self.svc.url, "health": h,
                "sessions": [[s["region"], s["session_key"], s["n_units"]] for s in self.sessions],
                "probe_V4": [float(probe.mean()), float(probe.std())], "_probe": probe.ravel()}


class LocalBackend:
    """The OM1 checkpoint on our own GPU, through omnimonkey_analysis.service.Predictor (the code the Ray service
    runs; omnimonkey-analysis@eb6c5ce, branch brian/ray-serve). Per batch of blocks, the video trunk runs once:
    its output does not depend on the session (add_meta_to_video_feats: false; same frames, same gaze, same crop),
    so `forward_trunk` is cached across the 11 per-area passes, and the feature layers are hooked in that pass."""

    name = "local"

    def __init__(self, ckpt_dir, areas=None, device="cuda", batch_size=16):
        from omnimonkey_analysis import service
        from omnimonkey_analysis.predict import forward, spikes_of

        self.service, self.forward, self.spikes_of = service, forward, spikes_of
        self.P = service.Predictor(ckpt_dir, device, batch_size)
        self.ckpt_dir, self.max_blocks = str(ckpt_dir), batch_size
        self.sessions = sorted(self.P.sessions(), key=lambda s: s["region"])
        self.areas = [s["region"] for s in self.sessions if areas is None or s["region"] in areas]
        self.keys = {a: self.P.session_key(a) for a in self.areas}
        self.units = {a: self.P.units(a) for a in self.areas}
        self.scale = {a: self.units[a]["scale"].astype(np.float32) for a in self.areas}

        enc = self.P.model.video_encoder
        assert enc.output_layers == NUM_LAYERS - 1 and enc.final_norm is None, "OM1 reads block 23 raw"
        assert not self.P.model.c.add_meta_to_video_feats, "video features must be session-independent"
        self.trunk = enc.model                    # HF VJEPA2Model
        self.ln = self.trunk.encoder.layernorm    # the checkpoint's own final LayerNorm
        self.layernorm_source = "checkpoint video_encoder.model.encoder.layernorm"
        self._cache, self._raw, orig = {}, {}, enc.forward_trunk

        def cached_trunk(screen):
            if "out" not in self._cache:
                self._cache["out"] = orig(screen)
            return self._cache["out"]

        enc.forward_trunk = cached_trunk
        for i in FEATURE_LAYERS:
            self.trunk.encoder.layer[i].register_forward_hook(
                lambda _m, _i, out, i=i: self._raw.setdefault(i, first_tensor(out).detach()))

    @torch.no_grad()
    def run(self, frames, eye):
        n, bs = len(frames), self.max_blocks
        self._cache.clear()
        self._raw.clear()
        rates = {}
        for a in self.areas:
            u = len(self.units[a]["scale"])
            batch = self.service.make_batch(self.keys[a], u, frames, eye).padded(bs)
            out = self.forward(self.P.model, batch, TASK)
            rates[a] = self.spikes_of(out, u)[:n].cpu().numpy() * self.scale[a]
        enc = baseline_features({i: h[:n] for i, h in self._raw.items()}, self.ln)
        return enc, rates

    def fingerprint(self):
        import hashlib

        shas = {}
        for fn in sorted(os.listdir(self.ckpt_dir)):
            path = os.path.join(self.ckpt_dir, fn)
            if os.path.isfile(path) and (fn.endswith(".ckpt") or fn.endswith(".parquet")):
                with open(path, "rb") as f:
                    shas[fn] = hashlib.file_digest(f, "sha256").hexdigest()
        return {"backend": "local", "ckpt_dir": self.ckpt_dir, "sha256": shas,
                "sessions": [[s["region"], s["session_key"], s["n_units"]] for s in self.sessions]}


def same_model(a, b):
    """Do two fingerprints describe the same model? Local: same files. Ray: same sessions, and the probe block's
    predicted rates agree (r > 0.999, mean within 1%; the service's own run-to-run noise is ~0.2%)."""
    if a["backend"] == "local" or b["backend"] == "local":
        return a == b
    pa, pb = a["_probe"], b["_probe"]
    r = np.corrcoef(pa, pb)[0, 1]
    return a["sessions"] == b["sessions"] and r > 0.999 and abs(pa.mean() - pb.mean()) < 0.01 * abs(pa.mean())


def public(fp):
    """A fingerprint without its private arrays, for json / h5 attrs."""
    return {k: v for k, v in fp.items() if not k.startswith("_")}
