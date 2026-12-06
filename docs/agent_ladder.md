# The agent ladder: three ways to accumulate evidence and decide when to stop

`train_ladder.py` asks one question of every encoder: **given its per-window features, how well can an agent classify
a video while paying for each window it watches?** The encoders are V-JEPA, the OM1 encoder, and OM1's predicted
neural rates, in total or by area.

The encoder is the only thing that changes. The agent is a ladder of three approaches, each strictly more powerful
than the one below it:

1. **L1, naive Bayes + Threshold.** A fixed rule for combining windows and a fixed stopping rule, tuned in two
   separate stages.
2. **L2, naive Bayes end-to-end.** The same naive-Bayes structure, but the probe, the evidence weight and a learned
   stopping rule are trained together on the task reward.
3. **L3, GRU end-to-end.** L2 plus a learned recurrent correction to how the windows are combined, also trained on
   the task reward.

There are two reference rows. **L0** (a fixed budget) is the floor. **L3-2stage** is a control that separates "the
GRU" from "end-to-end training".

Where to find things:
- Results: `results/ladder/<dataset>/`, also summarised in `HANDOFF.md` §7.
- Frozen data definitions: `HANDOFF.md` §6.

---

## 1. The task (shared by every level)

A video is a sequence of windows `o_1 … o_T`. Each window is 16 frames at 30 Hz (533 ms) with stride 16 (the
`30hz_k16s16` protocol). At each window `t` the agent either **stops** and reports a class, or **continues** to the
next window. At the last window it must stop.

```
reward = 1[reported class == true class]  −  c · t_stop        (t_stop is 0-based: stopping at the first window is free)
```

- `c` is the cost per extra window: 0, 0.002, 0.005, 0.01, 0.02, 0.05 or 0.1.
- At `c = 0` the best policy watches everything.
- As `c` grows, the agent must trade accuracy against time. This is the stopping problem a POMDP formalises: the
  hidden state is the class, the observation at each step is a window, and the actions are *continue* or *stop and
  report*.

Every level is scored the same way on the eval split: Diving48 `test-1970`, all 1,970 videos; SSv2 `validation-2000`.
- Every video is scored exactly once. Nothing is fit on the eval split.
- Rewards are averaged over videos; for L2/L3, over 3 seeds first.
- 95% CIs come from a **cluster bootstrap** over source videos. A Diving48 broadcast contributes ~75 test clips, so
  the clips are not independent; each SSv2 clip is its own source.
- Encoder comparisons are **paired**: the same eval videos, a per-video difference, and the same bootstrap.

## 2. The shared first stage: one linear probe per encoder

Every level starts from the same **per-window linear probe**, trained once per encoder:

```
q_t = softmax(W · standardize(x_t) + b)        x_t = the encoder's features for window t
```

- It is trained by cross-entropy on single windows, with every window of a video given that video's label.
- The recipe is `train_probe.py`'s: AdamW at lr 1e-3, weight decay 1e-2, 30 epochs, batch 1,024. The best epoch is
  kept by NLL on held-out source videos.
- It uses only the **probe part** of the frozen train-10000: about 80% of the videos, split by source (see §5).

`q_t` is "what this window alone says about the class". The levels differ only in how they **combine** `q_1 … q_t`
into a belief `b_t` and how they **decide to stop**.

## 3. L1: naive Bayes + Threshold (two-stage)

### Combining windows: tempered naive Bayes

Naive Bayes treats the windows as conditionally independent given the class. Each window's evidence is how much its
probe output moves away from the class prior `p` (the class frequencies the probe was trained on):

```
log b_t(k) = log p(k) + α · Σ_{s ≤ t} [ log q_s(k) − log p(k) ]   + const      (then normalise over k)
```

- **α (the temperature) is the one free parameter.** With α = 1 this is textbook naive Bayes, which badly
  over-counts evidence: neighbouring windows of a video are strongly correlated, so they are *not* independent.
- α < 1 discounts each window. α is fit by maximum likelihood of the true class under `b_t`, over all windows of
  the reward part (`pomdp.fit_alpha`). Typical fitted values are 0.1–0.3.
- This is the only learned part of the belief, and it is fit *after* the probe and separately from the stopping rule.

### Stopping: a threshold on confidence

```
stop at the first t with  max_k b_t(k) ≥ θ        report argmax_k b_t(k)
```

- θ is chosen per cost `c` by grid search, to maximise the average reward on the reward part (`pomdp.Threshold`).
- High `c` gives a low θ: stop early and accept being less sure.
- `c = 0` gives θ near 1: keep watching.

### Why this is "two-stage"

There are three stages: the probe by cross-entropy, then α by likelihood, then θ by reward. None of them knows about
the others' objective.
- The probe is not trained to produce beliefs that are useful *for stopping*.
- The threshold cannot use anything except the top-1 probability.

L1 is the simple baseline: a calibrated Bayesian observer with a confidence criterion.

**L0 (the floor)** uses the same beliefs but ignores them for stopping: it always watches a fixed `n` windows, with
`n` tuned per cost. L1's gain over L0 is the value of *adaptive* stopping.

## 4. L2: naive Bayes trained end-to-end

L2 keeps L1's belief structure exactly, the tempered naive-Bayes sum, but makes everything differentiable and
trains it all together **on the task's reward**.

### The stop head

Instead of one threshold, the decision to stop is a learned **hazard** `h_t ∈ (0, 1)`, the probability of stopping at
`t` given that the agent has not stopped yet:

```
h_t = sigmoid( w · φ(b_t, t) + w_0 ),       φ = [top-5 of b_t, entropy(b_t), t/T, top1², top1 · t/T]
h_T = 1  (forced: the agent must stop at the last window)
```

The features are the same ones the model-free FittedQ agent uses (`pomdp.FittedQ`). The head can therefore use more
than top-1 confidence: how peaked the belief is, how far through the video the agent is, and how they interact.

### The objective: the exact expected reward

With hazards, the probability of stopping exactly at `t` is

```
P(stop at t) = h_t · Π_{s < t} (1 − h_s)
```

so the expected reward of one video is a closed-form, differentiable sum. No sampling or reinforcement-learning
estimator is needed:

```
E[reward] = Σ_t P(stop at t) · ( acc_t − c · t ),      acc_t = softmax(k · log b_t)[true class]
```

- `acc_t` is a **soft-argmax** surrogate for "argmax is correct". k = 10 makes it close to the hard 0/1 accuracy
  while keeping gradients.
- The training loss is `−E[reward] + λ · CE(b_t, y)`, with λ = 0.1 and the cross-entropy averaged over all windows.
- The small cross-entropy term keeps the beliefs anchored as calibrated class probabilities, so the reward term
  cannot turn them into an arbitrary code for the stop head.
- (`train_e2e.loss_fn`, variant `"full"`.)

### What is trained, and how

- **Trained:** the probe weights (lr 1e-4), α (lr 3e-2), and the stop head (lr 3e-2).
- **Optimiser and data:** AdamW, batches of 64 videos, 60 epochs, on **reward-fit**, which is 80% of the reward
  part, split by source.
- **Gradient flow:** gradients go from the reward through the stop decisions *and* through the beliefs into the
  probe. The probe can learn features that matter for when to stop, not just for classifying a single window.

### Starting exactly at L1, and choosing the epoch honestly

- L2 is **initialised at L1's solution**:
  - the probe is L1's probe;
  - α is fit on reward-fit;
  - the stop head is set to `h_t = sigmoid(20 · (top1 − θ))`, so `h_t ≥ 0.5` exactly when L1's threshold would stop.
- `check_start` asserts this before training. The epoch-0 beliefs must match naive Bayes to within 1e-6, and the
  epoch-0 stops must equal `Threshold(θ)`'s on reward-val.
- The final model is the epoch with the best **real** reward on **reward-val**, the held-out 20% of the reward part.
  "Real" means the hard argmax and a deterministic stop at the first `h_t ≥ 0.5`. **Epoch 0 is a candidate.**
- So L2 can only move away from L1 when that improves held-out reward. If it reports epoch 0, end-to-end training
  found nothing better.

## 5. L3: GRU end-to-end

L3 asks whether a **learned way of combining windows** beats the naive-Bayes sum. It adds a recurrent correction to
the L2 belief:

```
inc_t     = α · ( log q_t − log p )                       (the per-window naive-Bayes evidence, as in L1/L2)
g_t       = GRU(inc_1 … inc_t)                            (hidden size 64; causal: b_t sees only windows ≤ t)
log b_t   = log_softmax( log p + Σ_{s≤t} inc_s + Linear(g_t) )
```

- The GRU can learn interactions the naive-Bayes sum cannot:
  - discounting a run of redundant windows;
  - weighting late windows more than early ones;
  - recognising that a *sequence* of window-level guesses points to a class no single window favours.
- The output layer `Linear(g_t)` is **initialised to zero**. At epoch 0 the correction is exactly 0, so L3 starts
  as L2's starting model, which is L1. It can then only add to it.
- Training is the same as L2: the same loss, data, stop head and epoch selection, with the GRU and its output layer
  at lr 3e-3.
- The probe, α, stop head and GRU are all trained jointly on the expected reward.

### The control: L3-2stage

Does L3 gain from the GRU itself, or from training on the reward? L3-2stage uses the same GRU aggregator but trains
it in two stages, like L1:
1. The GRU is trained by belief cross-entropy only, with the probe frozen.
2. A Threshold is then tuned on reward-val.

If L3 beats L3-2stage, the gain comes from end-to-end training. On Diving48, L3-2stage is the *worst* level for
every encoder: a GRU trained only to classify becomes overconfident early and stops too soon. On SSv2 it is about
level with L1.

## 6. Data: who sees what

All fitting uses the frozen seed-0 **train-10000** of each dataset (`HANDOFF.md` §6). It is split by source video,
so no Diving48 broadcast is in two parts:

| part | share | used for |
|---|---|---|
| probe part | ~80% | the linear probe, by cross-entropy |
| reward part | ~20% | L0/L1: α and θ / n (all of it); L2/L3: training (reward-fit, 80%) and epoch / θ selection (reward-val, 20%) |
| eval split | separate | scoring only |

On Diving48 the probe part has 7,979 videos from 43 broadcasts. The reward part has 2,021 videos from 15 broadcasts
(1,590 fit, 431 val).

The split depends only on the video ids, so every encoder sees exactly the same videos at every stage.

## 7. Encoders and readouts

| name | features per window |
|---|---|
| `vjepa` | baseline V-JEPA ViT-L, `emb_ml`: LayerNorm'd token means of layers 17/19/21/23, 4,096-d |
| `om1enc` | the same `emb_ml` from OM1's encoder |
| `om1rates` | OM1 predicted rates, mean over all 16 frames, 4,078 units (reference only) |
| `om1rates_late` / `area_<AREA>` | rates of frames 8–15 only, averaged in pairs: 4 bins × units (all areas / one area) |
| `om1rates_latemean` / `arealatemean_<AREA>` | rates of frames 8–15 averaged into one bin: units (all areas / one area) |
| `areamean_<AREA>` | one area's rates, mean over all 16 frames |
| `vjband_<a>_<b>` | baseline V-JEPA layers a…b (4 consecutive layers), token means concatenated, 4,096-d (`HANDOFF.md` §8) |
| `vjband_<a>_<b>_pca400` | the same, PCA to 400 dims fit on the probe's training videos (width-matched to an area) |
| `vjlayers_ml` | layers 17/19/21/23 from the all-layer extraction: a sanity row that must reproduce `vjepa` |

Why the last half: OM1 was trained on ~500 ms clips, so its responses in the first half of a window have little
temporal context. Covering every frame with last-half readouts would need overlapping (stride-8) windows. That is a
known limitation and has not been done (`HANDOFF.md` §6).

## 8. Reading the results

- **A level above the one below it at the same cost** means the extra power helps with this encoder's beliefs.
- **The same level across encoders**, paired, compares representations with the agent held fixed. The ladder shows
  whether a gap is robust to the agent, or whether a stronger agent closes or widens it.
- **Windows watched** tells you the policy: at high `c` every agent stops at window 1. If a weak encoder also does so
  at low `c`, its beliefs never become confident enough to be worth waiting for.

## 9. Running it

```bash
export EVACC_ROOT=... EVACC_DATASET=diving48   # or ssv2
python train_ladder.py --encoder vjepa         # ~30 min on 16 CPU threads; all levels, 7 costs, 3 seeds
python train_ladder.py --encoder area_MST
python train_ladder.py --encoder vjband_0_3 --no-e2e   # L0 / L1 only (a few minutes); compared on those rows
python train_ladder.py --compare               # paired (encoder − vjepa) table -> paired_vs_vjepa.csv
```

- The script refuses to overwrite an existing result unless given `--overwrite`. `--out DIR` redirects outputs, for
  scratch tests.
- L2/L3 are not bit-reproducible run to run (CPU floating-point nondeterminism in the reward-objective training). The
  variation is within the seed-to-seed spread.
