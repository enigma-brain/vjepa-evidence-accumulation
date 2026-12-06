"""Agent ladder: the same per-window linear probe, then increasingly powerful ways to combine windows and stop.

    L0  FixedBudget        naive Bayes belief, watch a fixed n windows (non-adaptive floor)
    L1  NB + Threshold     naive Bayes belief (alpha), stop at max b_t >= theta; two-stage (probe by CE, then tune)
    L2  NB end-to-end      probe + alpha + stop head h_t = sigmoid(w . phi(b_t)) trained on the expected reward
    L3  GRU end-to-end     as L2, but log b_t = naive-Bayes logits + Linear(GRU(alpha (log q_t - log p)));
                           the correction starts at 0, so L3 starts exactly at L2's model and can only add to it
    L3-2stage (control)    the L3 aggregator trained by belief cross-entropy only (probe frozen), then Threshold

Data (HANDOFF.md section 6): the frozen seed-0 first 10,000 train videos, split by source video
(Diving48: competition broadcast; SSv2: each clip is its own source) into
    probe part  (~80%): the linear probe, cross-entropy, train_probe.py's recipe (held-out rule differs, see train_probe)
    reward part (~20%): everything tuned on reward; L1 uses all of it; L2/L3 train on 80% of it ("reward-fit")
                        and pick the epoch / theta on the other 20% ("reward-val"), split by source as well
Eval split: scoring only. Every eval video is scored once; nothing is fit on it.
The split depends only on the video ids, so every encoder gets exactly the same videos at every stage.

Usage:
    python train_ladder.py --encoder ENC [--eval-split test-1970] [--seeds 0,1,2] [--overwrite] [--out DIR]
        ENC: vjepa | om1enc (OM1 encoder emb_ml) | om1rates_late (all OM1 rates, last half of each window, 4 bins)
             | area_<AREA> (one area's rates, same readout; AREA in AREAS) | om1rates (16-frame mean; reference only)
             | areamean_<AREA> (one area's 16-frame mean, the per-area counterpart of om1rates)
             | om1rates_latemean / arealatemean_<AREA> (last half averaged into one bin: n units per area)
             | vjband_<a>_<b> (baseline V-JEPA layers a..b, token means concatenated; needs the vitl16layers
               extraction, extract_features.py --all-layers) | vjband_<a>_<b>_pca400 (the same, PCA to 400 dims fit on
               the probe part: width-matched to the areas) | vjlayers_ml (layers 17/19/21/23 from that extraction:
               must reproduce vjepa)
    python train_ladder.py --encoder ENC --no-e2e            # L0 / L1 only (skips L2, L3, L3-2stage)
    python train_ladder.py --compare                         # paired (each encoder - V-JEPA) table from finished runs
Output: EVACC_ROOT/comparison/ladder/<dataset>/<encoder>/{per_video.csv.gz, summary.csv, params.json, probe.pt}
"""
import argparse
from pathlib import Path
import glob
import json

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config
import pomdp
from train_e2e import E2E, Videos, loss_fn, quick_reward

ENCODERS = {  # name -> (features tag prefix, key). OM1 emb_ml = the same ViT-L layers as the baseline's.
    "vjepa": ("vitl16", "emb_ml"),
    "om1enc": ("vitl16neuralray", "emb_ml"),
    "om1rates": ("om1ratesray", "rates_mean"),
}
AREAS = ["LGNp", "V1", "V2", "V3v", "V3A", "V4", "V4v", "MT", "MST", "FST", "TEO"]  # OM1 areas, roughly early -> late
# OM1 rates read out from the last half of each window only ("late4:", see read_key): the model was trained on ~500 ms
# clips, so its first-half responses lack context. One area each, and all 11 areas together.
ENCODERS.update({f"area_{a}": ("om1ratesray", f"late4:rates_{a}") for a in AREAS})
ENCODERS["om1rates_late"] = ("om1ratesray", "+".join(f"late4:rates_{a}" for a in AREAS))
# the same last half, averaged into one bin ("late1:"): n units per area (partial run, Dec 5: not every area)
ENCODERS.update({f"arealatemean_{a}": ("om1ratesray", f"late1:rates_{a}") for a in AREAS})
ENCODERS["om1rates_latemean"] = ("om1ratesray", "+".join(f"late1:rates_{a}" for a in AREAS))
# each area's mean over all 16 frames (rates_mean_<AREA>): the per-area counterpart of om1rates
ENCODERS.update({f"areamean_{a}": ("om1ratesray", f"rates_mean_{a}") for a in AREAS})
# baseline V-JEPA depth bands (Dec 6): token means of 4 consecutive layers (emb_layers, extract_features --all-layers);
# 10-13 is the middle 4 of 24. "|pca400": PCA to 400 dims fit on the probe part (width of an OM1 area: 178-678 units).
BANDS = [(0, 3), (4, 7), (8, 11), (10, 13), (12, 15), (16, 19), (20, 23)]
for a, b in BANDS:
    ENCODERS[f"vjband_{a}_{b}"] = ("vitl16layers", f"layers:{a}-{b}")
    ENCODERS[f"vjband_{a}_{b}_pca400"] = ("vitl16layers", f"layers:{a}-{b}|pca400")
ENCODERS["vjlayers_ml"] = ("vitl16layers", "layers:17,19,21,23")  # = emb_ml; sanity row, must match vjepa
TRAIN_SPLIT = "train-10000"
EVAL_SPLITS = {"diving48": "test-1970", "ssv2": "validation-2000"}
N_EVAL = {"test-1970": 1970, "validation-2000": 2000, "test-400": 400, "validation-400": 400}  # guards half-written splits
COSTS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]
OUT = config.ROOT / "comparison" / "ladder" / config.DATASET
PROTOCOL = "30hz_k16s16"  # every ladder run uses the comparison protocol's windows (CLAUDE.md)
SETTINGS = ["epochs", "batch", "probe_lr", "lam", "sharpness"]  # training settings that must match across compared runs


# ---------------------------------------------------------------- data
READOUTS = {"late4": 4, "late1": 1}  # time-resolved readout prefix -> bins over frames 8..15


def parse_layers(spec):
    """'0-3' -> [0, 1, 2, 3]; '17,19,21,23' -> [17, 19, 21, 23] (strictly increasing)."""
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    assert out and all(a < b for a, b in zip(out, out[1:])), f"layers {spec!r}: must be increasing"
    return out


def dataset_of(k):
    """The h5 dataset a key reads ('layers:0-3' -> emb_layers, 'late4:rates_V1' -> rates_V1)."""
    pre, sep, name = k.partition(":")
    return k if not sep else "emb_layers" if pre == "layers" else name


def read_key(f, k):
    """One feature block per window as float32 [N, D]. 'late<B>:<ds>' (B = 4 or 1) reads a time-resolved [N, K, n]
    rates dataset and keeps the last half of the 16-frame window (frames 8..15), averaged into B equal bins
    (late4: pairs of frames, 4 bins x n units, bin-major; late1: one mean over the 8 frames, n units).
    Defined for K = 16 only. 'layers:<spec>' reads emb_layers [N, L, D] and concatenates the layers in spec
    (parse_layers), layer-major: 'layers:17,19,21,23' is emb_ml."""
    pre, sep, name = k.partition(":")
    if not sep:
        return f[k][:].astype(np.float32)
    if pre == "layers":
        ds, idx = f["emb_layers"], parse_layers(name)
        assert ds.ndim == 3 and idx[-1] < ds.shape[1], f"{k}: emb_layers shape {ds.shape}"
        return np.concatenate([ds[i : i + 4096, idx].astype(np.float32).reshape(-1, len(idx) * ds.shape[2])
                               for i in range(0, ds.shape[0], 4096)])
    assert pre in READOUTS, f"{k}: unknown readout {pre!r} (known: {sorted(READOUTS)})"
    nbins = READOUTS[pre]
    ds = f[name]
    assert config.K == 16 and ds.ndim == 3 and ds.shape[1] == 16, f"{k}: shape {ds.shape}, K={config.K}"
    out = []
    for i in range(0, ds.shape[0], 1024):  # reduce in row chunks: the float32 late half is 8x a late1 result
        late = ds[i : i + 1024, 8:].astype(np.float32)  # [n_rows, 8, n]
        out.append(late.reshape(len(late), nbins, 8 // nbins, -1).mean(2).reshape(len(late), -1))
    return np.concatenate(out)


def load_videos(tag, split, key):
    """All windows of a split, grouped per video and sorted by t: (video ids [N], X list of [T_v, D], labels [N])."""
    files = sorted(f for f in glob.glob(str(config.FEATURES_DIR / f"features_{tag}_{split}_{config.WINDOW}_shard*.h5"))
                   if not f.endswith(".tmp.h5"))  # extract_om1 writes .tmp.h5 and renames when a shard is complete
    assert files, f"no features for {tag} {split}"
    need = [dataset_of(k) for k in key.split("+")]
    for fn in files:  # every shard: a mixed extraction (some without --time-resolved) fails here with a clear message
        with h5py.File(fn) as f:
            missing = [k for k in need if k not in f]
        assert not missing, f"{fn} lacks {missing} (time-resolved rates need extract_om1.py --time-resolved yes)"
    E, vid, t, lab = [], [], [], []
    for fn in files:
        with h5py.File(fn) as f:
            vi = f["video_idx"][:]
            E.append(np.concatenate([read_key(f, k) for k in key.split("+")], 1))
            vid.append(f["video_id"][:][vi].astype(str))
            t.append(f["t"][:])
            lab.append(f["label"][:][vi])
    E, vid, t, lab = np.concatenate(E), np.concatenate(vid), np.concatenate(t), np.concatenate(lab)
    order = np.lexsort((t, vid))
    E, vid, t, lab = E[order], vid[order], t[order], lab[order]
    ids, start, counts = np.unique(vid, return_index=True, return_counts=True)
    X = [E[s : s + n] for s, n in zip(start, counts)]
    for s, n in zip(start, counts):  # each video once, windows 0..T-1 with no gaps or duplicates
        assert (t[s : s + n] == np.arange(n)).all(), f"windows of {vid[s]} are not 0..{n - 1}"
    return ids, X, lab[start]


def split_by_source(ids, frac, seed):
    """Boolean mask over ids: whole source videos, in a seeded random order, until >= frac of the videos."""
    src = np.array([config.source_video(v) for v in ids])
    srcs, n_per = np.unique(src, return_counts=True)
    order = np.random.default_rng(seed).permutation(len(srcs))
    take = order[: int(np.searchsorted(np.cumsum(n_per[order]), frac * len(ids))) + 1]
    return np.isin(src, srcs[take])


def pca_project(X, X_e, fit_mask, n_pc):
    """Standardize with the fit videos' window statistics, PCA to n_pc dims fit on those windows only (no labels;
    the caller passes the probe's training videos, so the probe's held-out videos stay out of it too),
    and project every video (train and eval). Deterministic: eigh of the float64 covariance, signs fixed so each
    component's largest-magnitude loading is positive."""
    Xf = np.concatenate([X[i] for i in np.flatnonzero(fit_mask)]).astype(np.float64)
    assert n_pc < Xf.shape[1], f"pca{n_pc} of {Xf.shape[1]}-dim features"
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Xf -= mu
    Xf /= sd
    w, V = np.linalg.eigh(Xf.T @ Xf / (len(Xf) - 1))
    w, V = w[::-1], V[:, ::-1][:, :n_pc]
    V *= np.sign(V[np.abs(V).argmax(0), np.arange(n_pc)])
    proj = lambda x: (((x - mu) / sd) @ V).astype(np.float32)
    info = dict(n_pc=n_pc, n_fit_windows=len(Xf), explained=float(w[:n_pc].sum() / w.sum()))
    print(f"pca{n_pc}: fit on {len(Xf)} probe-training windows, {info['explained']:.3f} of the variance", flush=True)
    return [proj(x) for x in X], [proj(x) for x in X_e], info


# ---------------------------------------------------------------- stage 1: the shared linear probe
def train_probe(X, y, ids, epochs=30, lr=1e-3, weight_decay=1e-2):
    """train_probe.py's recipe (standardize, Linear, AdamW, keep the best-NLL epoch on held-out source videos), except
    the held-out set: whole sources until >= 10% of the videos (split_by_source), not len(sources)//10 sources."""
    torch.manual_seed(0)
    held_v = split_by_source(ids, 0.1, seed=0)
    Xw, yw = np.concatenate(X), np.repeat(y, [len(x) for x in X])
    held = np.repeat(held_v, [len(x) for x in X])
    mu, sd = Xw[~held].mean(0), Xw[~held].std(0) + 1e-6
    Xt, yt = torch.tensor((Xw - mu) / sd), torch.tensor(yw)
    tr, ho = torch.tensor(~held), torch.tensor(held)
    lin = torch.nn.Linear(Xw.shape[1], config.NUM_CLASSES)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=weight_decay)
    best = (np.inf, None, -1, np.nan)
    Xtr, ytr = Xt[tr], yt[tr]
    for ep in range(epochs):
        perm = torch.randperm(len(ytr))
        for i in range(0, len(perm), 1024):
            b = perm[i : i + 1024]
            loss = F.cross_entropy(lin(Xtr[b]), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            out = lin(Xt[ho])
            nll, acc = F.cross_entropy(out, yt[ho]).item(), (out.argmax(1) == yt[ho]).float().mean().item()
        if nll < best[0]:
            best = (nll, {k: v.clone() for k, v in lin.state_dict().items()}, ep + 1, acc)
    assert best[1] is not None, "probe: held-out NLL was never finite (NaN features?)"
    print(f"probe: kept epoch {best[2]} (held-out nll {best[0]:.3f}, acc {best[3]:.3f}), "
          f"{int(held_v.sum())} held-out / {len(ids)} videos", flush=True)
    return dict(state_dict=best[1], mu=mu, sd=sd, epoch=best[2], heldout_nll=best[0], heldout_acc=best[3])


# ---------------------------------------------------------------- L3: naive Bayes + learned GRU correction
class GRUAgg(E2E):
    def __init__(self, probe_state, log_prior, alpha0, hidden=64):
        super().__init__(probe_state, log_prior, alpha0)
        C = len(log_prior)
        self.gru = torch.nn.GRU(C, hidden, batch_first=True)
        self.corr = torch.nn.Linear(hidden, C)
        torch.nn.init.zeros_(self.corr.weight)
        torch.nn.init.zeros_(self.corr.bias)  # zero correction: starts as the naive-Bayes model

    def log_belief(self, x, mask):
        inc = self.alpha * (F.log_softmax(self.probe(x), -1) - self.lp) * mask[..., None]
        g, _ = self.gru(inc)  # causal: b_t depends on windows <= t only
        return F.log_softmax(self.lp + torch.cumsum(inc, 1) + self.corr(g), -1)

    def forward(self, x, mask, T, detach_belief=False):
        logb = self.log_belief(x, mask)
        b = logb.detach().exp() if detach_belief else logb.exp()
        h = torch.sigmoid(self.stop(self.phi(b, T))[..., 0])
        last = torch.arange(x.shape[1])[None] >= (T[:, None] - 1)
        return logb, torch.where(last, torch.ones_like(h), h)


def nb_log_belief(model, x, mask):
    inc = model.alpha * (F.log_softmax(model.probe(x), -1) - model.lp) * mask[..., None]
    return F.log_softmax(model.lp + torch.cumsum(inc, 1), -1)


def log_beliefs(model, data, vids):
    """Per-video numpy log beliefs [T_v, C] from a torch model (NB or GRU)."""
    out = []
    with torch.no_grad():
        for i in range(0, len(vids), 512):
            v = torch.as_tensor(vids[i : i + 512])
            x, mask, T, _ = data.batch(v)
            lb = model.log_belief(x, mask) if isinstance(model, GRUAgg) else nb_log_belief(model, x, mask)
            out += [lb[j, : T[j]].numpy().astype(np.float64) for j in range(len(v))]
    return out


@torch.no_grad()
def rollout_torch(model, data, vids, cost):
    """Per-video (correct, windows, reward) with the deterministic stop at the first h_t >= 0.5.
    In chunks of 512 videos (each video is independent; masked padding), so wide features fit in memory."""
    out = []
    for i in range(0, len(vids), 512):
        v = torch.as_tensor(vids[i : i + 512])
        x, mask, T, y = data.batch(v)
        logb, h = model(x, mask, T)
        t_stop = (h >= 0.5).float().argmax(1)
        correct = (logb[torch.arange(len(v)), t_stop].argmax(-1) == y).float()
        out.append(np.stack([correct.numpy(), t_stop.numpy() + 1, (correct - cost * t_stop).numpy()], 1))
    return np.concatenate(out)


def init_stop_as_threshold(model, theta, sharp=20.0):
    """h_t = sigmoid(sharp * (max b_t - theta)): h_t >= 0.5 exactly when L1's Threshold(theta) stops."""
    with torch.no_grad():
        model.stop.weight.zero_()
        model.stop.weight[0, 0] = sharp  # phi[0] = top-1 belief
        model.stop.bias.fill_(-sharp * theta)
    return model


def check_start(model, data, fit_vids, val_vids, B_fit, y, theta, cost, level):
    """Epoch 0 of L2 / L3 must be L1's rule: the same naive-Bayes beliefs L1's theta was tuned on (B_fit), and the
    same stopping decisions as Threshold(theta) on reward-val."""
    lb_fit = log_beliefs(model, data, fit_vids)
    err = max(np.abs(np.exp(a) - b).max() for a, b in zip(lb_fit, B_fit))
    assert err < 1e-6, f"{level} c={cost}: epoch-0 beliefs differ from B_fit by {err:.2e}"
    r_t = rollout_torch(model, data, val_vids, cost)
    B_val = [np.exp(lb) for lb in log_beliefs(model, data, val_vids)]
    r_np = pomdp.rollouts(pomdp.Threshold(theta), B_val, y[val_vids], cost)
    # torch (sigmoid of sharp * (top1 - theta)) and numpy (top1 >= theta) may round differently when top1 is within
    # ~1 ulp of theta (e.g. theta = 1.0 and saturated beliefs); only those videos may differ
    tie = np.array([bool((np.abs(b.max(1)[:-1] - theta) < 1e-9).any()) for b in B_val])
    diff = r_t[:, 1] != r_np[:, 1]
    assert not (diff & ~tie).any(), f"{level} c={cost}: epoch-0 stops differ from Threshold({theta}) on {(diff & ~tie).sum()} videos"


def belief_ll(model, data, vids):
    """Mean log belief of the true class over all windows of vids (higher is better)."""
    x, mask, _, y = data.batch(torch.as_tensor(vids))
    lb = model.log_belief(x, mask)
    return (lb.gather(-1, y[:, None, None].expand(-1, lb.shape[1], 1))[..., 0] * mask).sum() / mask.sum()


def train_model(model, data, fit_vids, val_vids, cost, args, seed, objective):
    """objective 'reward': train_e2e's full loss (expected reward + lam * CE); the epoch is picked by the real reward
       (argmax, deterministic stop) on reward-val. objective 'ce': belief cross-entropy only, probe frozen; the epoch
       is picked by reward-val belief log-likelihood. Epoch 0 (the initial model) is a candidate too, so a model
       that starts at a lower level's solution only moves away from it if that helps on held-out videos."""
    if objective == "ce":
        model.probe.requires_grad_(False)
    groups = [{"params": [p for p in model.probe.parameters() if p.requires_grad], "lr": args.probe_lr, "weight_decay": 1e-2},
              {"params": [model.alpha_raw, *model.stop.parameters()], "lr": 3e-2, "weight_decay": 0.0}]
    if isinstance(model, GRUAgg):
        groups.append({"params": [*model.gru.parameters(), *model.corr.parameters()], "lr": 3e-3, "weight_decay": 1e-2})
    opt = torch.optim.AdamW([g for g in groups if g["params"]])
    rng = np.random.default_rng(seed)

    def score():
        model.eval()
        with torch.no_grad():
            return quick_reward(model, data, val_vids, cost) if objective == "reward" else belief_ll(model, data, val_vids).item()

    best = (score(), {kk: v.clone() for kk, v in model.state_dict().items()}, 0)
    for ep in range(args.epochs):
        model.train()
        perm = rng.permutation(fit_vids)
        for i in range(0, len(perm), args.batch):
            vids = torch.as_tensor(perm[i : i + args.batch])
            if objective == "reward":
                loss, _ = loss_fn(model, data, vids, cost, args.lam, "full", args.sharpness)
            else:
                loss = -belief_ll(model, data, vids)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sc = score()
        if sc > best[0]:
            best = (sc, {kk: v.clone() for kk, v in model.state_dict().items()}, ep + 1)
    model.load_state_dict(best[1])
    return model, best[2]


def score_numpy_agent(agent, logb_list, y, cost):
    return pomdp.rollouts(agent, [np.exp(lb) for lb in logb_list], y, cost)


# ---------------------------------------------------------------- one encoder, all levels
def run(args):
    assert config.WINDOW == PROTOCOL, f"window protocol {config.WINDOW} != {PROTOCOL} (CLAUDE.md invariant)"
    tag_prefix, full_key = ENCODERS[args.encoder]
    key, _, post = full_key.partition("|")  # post: an optional transform after reading, e.g. pca400
    assert not post or (post.startswith("pca") and post[3:].isdigit()), f"{full_key}: unknown transform {post!r}"
    tag = f"{tag_prefix}_{config.DATASET}"
    eval_split = args.eval_split or EVAL_SPLITS[config.DATASET]
    out = args.out / args.encoder
    assert args.overwrite or not (out / "per_video.csv.gz").exists(), f"{out} has results; pass --overwrite to replace"
    assert len(set(args.costs)) == len(args.costs) and all(0 <= c < 1 for c in args.costs), "costs must be distinct, in [0, 1)"
    assert len({int(round(c * 1e4)) for c in args.costs}) == len(args.costs), "costs must differ at 1e-4 (run seeds)"
    out.mkdir(parents=True, exist_ok=True)

    ids, X, y = load_videos(tag, TRAIN_SPLIT, key)
    assert len(ids) == 10000, f"{tag} {TRAIN_SPLIT}: {len(ids)} videos"
    ids_e, X_e, y_e = load_videos(tag, eval_split, key)
    if eval_split in N_EVAL:
        assert len(ids_e) == N_EVAL[eval_split], f"{tag} {eval_split}: {len(ids_e)} videos, expected {N_EVAL[eval_split]}"
    reward = split_by_source(ids, 0.2, seed=0)
    pr = ~reward
    rw_idx = np.flatnonzero(reward)
    val_in_rw = split_by_source(ids[rw_idx], 0.2, seed=1)
    fit_vids, val_vids = rw_idx[~val_in_rw], rw_idx[val_in_rw]
    n_src = lambda m: len({config.source_video(v) for v in ids[m]})
    print(f"{config.DATASET} {args.encoder} ({tag}:{full_key}): probe {pr.sum()} videos / {n_src(pr)} sources, "
          f"reward {reward.sum()} / {n_src(reward)} (fit {len(fit_vids)}, val {len(val_vids)}); "
          f"eval {eval_split} {len(ids_e)} videos", flush=True)

    pca = None
    if post:
        probe_fit = pr.copy()  # train_probe's training videos: the probe part minus its held-out sources
        probe_fit[np.flatnonzero(pr)[split_by_source(ids[pr], 0.1, seed=0)]] = False
        X, X_e, pca = pca_project(X, X_e, probe_fit, int(post[3:]))
    probe = train_probe([X[i] for i in np.flatnonzero(pr)], y[pr], ids[pr])
    lp = np.log(pomdp.class_prior(y[pr], config.NUM_CLASSES))  # the class distribution the probe was trained on

    # one tensor store indexed like ids (train) then the eval videos, standardized like the probe. Only the reward
    # part and the eval videos are ever read, so probe-part videos are stored with 0 windows (keeps memory bounded).
    std = lambda x: ((x - probe["mu"]) / probe["sd"]).astype(np.float64)  # float64: torch beliefs == pomdp.beliefs
    n_tr, D = len(ids), X[0].shape[1]
    data = Videos([std(x) if reward[i] else np.empty((0, D)) for i, x in enumerate(X)] + [std(x) for x in X_e],
                  np.concatenate([y, y_e]))
    ev_vids = np.arange(n_tr, n_tr + len(ids_e))
    del X, X_e

    torch.set_default_dtype(torch.float64)  # L2 / L3 models (and their epoch-0 = L1 equivalence) in float64
    def build(cls, alpha0=0.2):
        m = cls(probe["state_dict"], lp, alpha0)
        m.lp = torch.tensor(lp)  # E2E stores the prior as float32; keep it float64 like pomdp.beliefs
        return m

    base = build(E2E)  # probe only; used for the CE-probe log q
    with torch.no_grad():
        logq = {}
        for v in np.concatenate([rw_idx, ev_vids]):
            xv = data.flat[data.start[v] : data.start[v] + data.T[v]]
            logq[int(v)] = F.log_softmax(base.probe(xv), -1).numpy().astype(np.float64)
        win_acc = np.mean(np.concatenate([logq[int(v)].argmax(1) == data.y[v].item() for v in ev_vids]))
    alpha, _ = pomdp.fit_alpha([logq[int(v)] for v in rw_idx], y[rw_idx], lp)
    print(f"eval per-window acc of the CE probe {win_acc:.4f}; alpha {alpha:.3f} (fit on the reward part)", flush=True)
    params = dict(dataset=config.DATASET, encoder=args.encoder, tag=tag, key=full_key, pca=pca, e2e=not args.no_e2e,
                  eval_split=eval_split, window=config.WINDOW,
                  n_probe=int(pr.sum()), n_reward=int(reward.sum()), n_reward_fit=len(fit_vids), n_reward_val=len(val_vids),
                  n_eval=len(ids_e), probe_epoch=probe["epoch"], probe_heldout_acc=probe["heldout_acc"],
                  eval_window_acc=float(win_acc), alpha_nb=alpha,
                  settings={k: getattr(args, k) for k in SETTINGS}, runs=[])

    # L2 / L3 start from naive Bayes + Threshold tuned on reward-FIT only, so reward-val stays clean for picking
    # their epoch (epoch 0 = this starting point). The reported L1 row uses the whole reward part.
    alpha_fit, _ = pomdp.fit_alpha([logq[int(v)] for v in fit_vids], y[fit_vids], lp)
    B_fit = [pomdp.beliefs(logq[int(v)], lp, alpha_fit) for v in fit_vids]
    B_rw = [pomdp.beliefs(logq[int(v)], lp, alpha) for v in rw_idx]
    B_ev = [pomdp.beliefs(logq[int(v)], lp, alpha) for v in ev_vids]
    rows = []

    def add(level, cost, seed, r, **info):
        rows.append(pd.DataFrame(dict(video_id=ids_e, y=y_e, level=level, cost=cost, seed=seed,
                                      correct=r[:, 0], steps=r[:, 1], reward=r[:, 2])))
        params["runs"].append(dict(level=level, cost=cost, seed=seed, **info))
        print(f"c={cost:<6} {level:<10} seed {seed}  acc {r[:, 0].mean():.4f}  windows {r[:, 1].mean():.2f}  "
              f"reward {r[:, 2].mean():.4f}  {info}", flush=True)

    # L0 / L1: deterministic, fit on the whole reward part
    theta_init = {}
    for cost in args.costs:
        for level, agent in [("L0-Fixed", pomdp.FixedBudget()), ("L1-NB-Thr", pomdp.Threshold())]:
            agent.fit(B_rw, None, y[rw_idx], cost)
            add(level, cost, -1, pomdp.rollouts(agent, B_ev, y_e, cost), params=repr(agent))
        theta_init[cost] = pomdp.Threshold().fit(B_fit, None, y[fit_vids], cost).theta  # L2 / L3 starting rule
    params["alpha_init"] = alpha_fit
    params["theta_init"] = {str(c): t for c, t in theta_init.items()}

    for seed in ([] if args.no_e2e else args.seeds):
        # L3-2stage control: aggregator by CE (once per seed), theta per cost on reward-val
        torch.manual_seed(100_000 * seed + 99_999)
        agg, ep = train_model(build(GRUAgg, alpha_fit), data, fit_vids, val_vids, 0.0, args,
                              100_000 * seed + 99_999,
                              objective="ce")
        lb_val, lb_ev = log_beliefs(agg, data, val_vids), log_beliefs(agg, data, ev_vids)
        for cost in args.costs:
            thr = pomdp.Threshold().fit([np.exp(lb) for lb in lb_val], None, data.y[val_vids].numpy(), cost)
            add("L3-2stage", cost, seed, score_numpy_agent(thr, lb_ev, y_e, cost), epoch=ep, params=repr(thr))
        # L2 / L3 end-to-end, one model per cost
        for cost in args.costs:
            for j, (level, cls) in enumerate([("L2-NB-e2e", E2E), ("L3-GRU-e2e", GRUAgg)]):
                run_seed = 100_000 * seed + 10 * int(round(cost * 1e4)) + j + 1  # same for any --costs list
                torch.manual_seed(run_seed)
                model = init_stop_as_threshold(build(cls, alpha_fit), theta_init[cost])
                check_start(model.eval(), data, fit_vids, val_vids, B_fit, y, theta_init[cost], cost, level)
                model, ep = train_model(model, data, fit_vids, val_vids, cost, args, run_seed, objective="reward")
                add(level, cost, seed, rollout_torch(model, data, ev_vids, cost), epoch=ep, alpha=round(model.alpha.item(), 4))

    per_video = pd.concat(rows)
    per_video.to_csv(out / "per_video.csv.gz", index=False)
    summarize(per_video).to_csv(out / "summary.csv", index=False)
    with open(out / "params.json", "w") as fh:
        json.dump(params, fh, indent=1)
    torch.save(probe, out / "probe.pt")  # written with the results, so a crashed run leaves no mixed directory
    print(f"-> {out}")


# ---------------------------------------------------------------- summaries
def video_means(per_video):
    """Average over seeds first, so each video counts once: [level, cost, video_id] -> correct, steps, reward."""
    return per_video.groupby(["level", "cost", "video_id"])[["correct", "steps", "reward"]].mean().reset_index()


def boot_ci(v, video_ids, n=2000, seed=0):
    """95% CI of the mean, resampling whole source videos (Diving48: ~75 test clips per broadcast; SSv2: clips)."""
    v = np.asarray(v, float)
    src = np.array([config.source_video(str(i)) for i in video_ids])
    _, g = np.unique(src, return_inverse=True)
    sums, counts = np.bincount(g, weights=v), np.bincount(g)
    m = np.random.default_rng(seed).integers(0, len(sums), (n, len(sums)))
    return np.percentile(sums[m].sum(1) / counts[m].sum(1), [2.5, 97.5])


def summarize(per_video):
    rows = []
    for (level, cost), g in video_means(per_video).groupby(["level", "cost"]):
        lo, hi = boot_ci(g.reward, g.video_id)
        rows.append(dict(level=level, cost=cost, n_videos=len(g), seeds=per_video[(per_video.level == level) & (per_video.cost == cost)].seed.nunique(),
                         acc=g.correct.mean(), windows=g.steps.mean(), reward=g.reward.mean(), reward_lo=lo, reward_hi=hi))
    return pd.DataFrame(rows)


def check_params(enc, prm):
    """The saved run must be the readout ENCODERS names now (names can be re-pointed, e.g. area_* on Dec 5)."""
    tag_prefix, key = ENCODERS[enc]
    assert prm.get("window", PROTOCOL) == PROTOCOL, f"{enc}: run used windows {prm['window']}"  # pre-Dec 5 runs: 30hz_k16s16
    assert prm["key"] == key and prm["tag"] == f"{tag_prefix}_{config.DATASET}", \
        f"{enc}: results are for {prm['tag']}:{prm['key']}, ENCODERS says {tag_prefix}_{config.DATASET}:{key}"


def compare(OUT=OUT):
    """Paired (same eval videos) OM1 - V-JEPA reward difference per level and cost, with 95% bootstrap CIs.
    Covers every encoder in ENCODERS (incl. the per-area rates) that has results."""
    ref_raw = pd.read_csv(OUT / "vjepa" / "per_video.csv.gz", dtype={"video_id": str})
    ref_p = json.load(open(OUT / "vjepa" / "params.json"))
    ref, ref_split = video_means(ref_raw), ref_p["eval_split"]
    check_params("vjepa", ref_p)
    rows = []
    for enc in [e for e in ENCODERS if e != "vjepa"]:
        fn = OUT / enc / "per_video.csv.gz"
        if not fn.exists():
            continue
        raw = pd.read_csv(fn, dtype={"video_id": str})
        prm = json.load(open(OUT / enc / "params.json"))
        split = prm["eval_split"]
        check_params(enc, prm)
        if "settings" in prm and "settings" in ref_p:  # runs before Dec 5 did not record them (all used the defaults)
            assert prm["settings"] == ref_p["settings"], f"{enc} settings {prm['settings']} != vjepa {ref_p['settings']}"
        assert split == ref_split, f"{enc} was scored on {split}, vjepa on {ref_split}"
        assert set(raw.video_id) == set(ref_raw.video_id), f"{enc} and vjepa scored different eval videos"
        cfg = lambda df: set(map(tuple, df[["level", "cost", "seed"]].drop_duplicates().values.tolist()))
        if prm.get("e2e", True):
            assert cfg(raw) == cfg(ref_raw), f"{enc} and vjepa have different (level, cost, seed) runs"
        else:  # --no-e2e: L0 / L1 only, compared on those rows
            ref_l01 = {r for r in cfg(ref_raw) if r[0] in ("L0-Fixed", "L1-NB-Thr")}
            assert cfg(raw) == ref_l01, f"{enc} (--no-e2e) and vjepa's L0 / L1 have different (level, cost) runs"
        m = ref.merge(video_means(raw), on=["level", "cost", "video_id"], suffixes=("_ref", ""))
        for (level, cost), g in m.groupby(["level", "cost"]):
            d = g.reward - g.reward_ref
            lo, hi = boot_ci(d, g.video_id)
            rows.append(dict(encoder=enc, level=level, cost=cost, n_videos=len(g), reward_vjepa=g.reward_ref.mean(),
                             reward=g.reward.mean(), diff=d.mean(), diff_lo=lo, diff_hi=hi))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "paired_vs_vjepa.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(df.round(4).to_string(index=False))
    print(f"-> {OUT / 'paired_vs_vjepa.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--encoder", choices=list(ENCODERS))
    p.add_argument("--eval-split", default=None, help="default: test-1970 (Diving48) / validation-2000 (SSv2)")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=64, help="videos per step in L2 / L3 training")
    p.add_argument("--probe-lr", type=float, default=1e-4, help="learning rate of the probe inside L2 / L3 (train_e2e.py's)")
    p.add_argument("--lam", type=float, default=0.1, help="weight of the belief cross-entropy term in the e2e loss")
    p.add_argument("--sharpness", type=float, default=10.0, help="k in the soft-argmax reward (train_e2e.py)")
    p.add_argument("--costs", default=",".join(map(str, COSTS)))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--compare", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="replace this encoder's existing results")
    p.add_argument("--no-e2e", action="store_true", help="L0 / L1 only: skip L2, L3 and L3-2stage")
    p.add_argument("--out", type=Path, default=OUT, help="results root (default EVACC_ROOT/comparison/ladder/<dataset>)")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    if args.compare:
        return compare(args.out)
    assert args.encoder, "--encoder is required unless --compare"
    args.seeds = [int(s) for s in args.seeds.split(",")]
    args.costs = [float(c) for c in args.costs.split(",")]
    run(args)


if __name__ == "__main__":
    main()
