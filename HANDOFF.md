# Handoff: baseline done, neural model next

Status as of 2026-11-25. The baseline side of the baseline-vs-neural comparison is finished. This file says what exists,
what must not change, and the exact steps to add the neural fine-tuned V-JEPA 2 on another cluster.
Background and design rationale: `README.md` → "Cross-model comparison".

## 1. Protocol invariants (do not change, or the paired comparison breaks)
- **Frames:** resample every video to **30 Hz** by timestamp (`extract_features.resample_index`).
- **Windows:** K=16 frames, stride 16, plus an end-aligned last window. 256 px center crop, HF V-JEPA 2 normalisation.
  The file-name tag is `30hz_k16s16` (`config.WINDOW`). Leave `EVACC_FPS` unset; `native` is the legacy protocol.
- **Features:** `emb_mean`, `emb_std`, `emb_ml` (token means of 4 upper layers: 17/19/21/23 for ViT-L).
  The neural model must be ViT-L, so it gets the same layers.
- **Readouts:** linear probes `emb_mean`, `emb_ml`, `emb_ml+emb_std`, trained by `train_probe.py` on the same train windows.
  - SSv2: `train-50000`, a fixed random 50k subset (`MAX_VIDEOS=50000`).
  - Diving48: `train`, 3 shards.
- **Folds:** `export_comparison.folds_by_id` depends only on (video_id, label), so any encoder gets the same folds.
- **Agents in the comparison:** FixedBudget, Threshold, Lookahead, FittedQ.
  - LSM (Longstaff–Schwartz) is implemented and tested but excluded. It stopped too early on both datasets:
    on SSv2 it was −0.046 to −0.063 reward vs FixedBudget at c=0.02.
  - `paired_comparison.py` drops the LSM rows still present in the old baseline exports.
- **Primary metrics:** A1 (per-window NLL/acc) and A2 (accumulation curves, mean NLL over t), plus the FixedBudget/Threshold frontier.
  FittedQ is secondary.

## 2. What exists (on the `at` volume `at-liubr-workspace`, under `~/persist/aa228` = `$EVACC_ROOT`)
| Path | Size | What |
|---|---|---|
| `comparison/baseline/{diving48,ssv2}/30hz_k16s16/<obs>/` | 76 MB | **The baseline results.** A1–A4 tables, `summary.csv`, `manifest.json`, `representation/` (B6–B8), code snapshot `.tgz` |
| `comparison/{vitl_third,vitg_third}/diving48/`, `comparison/paired/vitg_third_vs_vitl_third/` | 6 MB | ViT-g positive control (probes on 1/3 of Diving48 train) |
| `features/features_vitl16_diving48_{test,train}_30hz_k16s16_*.h5` | ~2 GB | baseline features, Diving48 (task ckpt `vjepa2-vitl-fpc32-256-diving48`, encoder = `vjepa2-vitl-fpc64-256`) |
| `features/features_vitl16_ssv2_{validation,train-50000}_30hz_k16s16_*.h5` | ~7 GB | baseline features, SSv2 (task ckpt `vjepa2-vitl-fpc16-256-ssv2`, same encoder) |
| `features/probe-linear*_30hz_k16s16*` | ~0.5 GB | baseline probe weights (`.pt`) and eval logits (`.h5`) |
| `features/features_vitg16_256_*` | ~1 GB | ViT-g features (Diving48 test + train shard 0) |
| `features/*_fs1_*`, `*_fs2_*` | — | legacy native-fps protocol; not needed |
| `data/diving48` (9.6 GB), `data/ssv2` (19 GB) | 28 GB | raw videos and annotations |

The obs names in the exports are:
- `linear`: the `emb_mean` probe;
- `linear-emb_ml`;
- `linear-emb_ml+emb_std`;
- `meta`: Meta's probe, baseline only and never paired.

### Baseline headline numbers (30 Hz; per-window accuracy / final accumulated accuracy)
| Readout | Diving48 test | SSv2 validation |
|---|---|---|
| emb_mean | 0.167 / 0.290 | (see `summary.csv`) |
| emb_ml | 0.222 / 0.380 | 0.243 / 0.305 |
| emb_ml+emb_std | 0.221 / 0.399 | (see `summary.csv`) |
| Meta's probe | 0.309 / 0.611 | 0.245 / 0.305 |

Other baseline results:
- Belief exponent γ ≈ 0.2–0.5.
- B6 R²: Diving48 0.53–0.57, SSv2 0.76–0.78.
- B7 curvature: 99–113°.
- B8 participation ratio: Diving48 13–17, SSv2 56–99.
- Positive control, ViT-g − ViT-L (third-data probes):
  - per-window accuracy +0.013 / +0.018;
  - mean NLL −0.13 / −0.033;
  - all significant, so the protocol can detect a better encoder.

## 3. Steps for the neural model
1. **Code:** `git clone` the repo and check out branch `comparison-30hz` (until it is merged).
   - Then set up the environment: `environment.yml`, or `sky/common_setup.sh` for a venv.
   - Set `EVACC_ROOT` to big scratch storage.
2. **Data and baseline** on the new cluster (see §4).
3. **Loader** (not written yet): add a branch in `extract_features.py`, around `model_cls.from_pretrained(config.MODEL_ID…)` at line ~216.
   - It must return a model whose `encode(model, clips, layers)` yields per-layer tokens like the HF `VJEPA2Model`.
     Simplest: load the neural checkpoint's encoder state dict into `VJEPA2Model.from_pretrained("facebook/vjepa2-vitl-fpc64-256")`, after mapping key names.
   - Things to find out from the neural repo:
     - checkpoint format and key names;
     - whether the readout head (predicted firing rates) is included;
     - its preprocessing. Must be 256 px RGB with the same normalisation; if it differs, that is a confound to record.
   - Give it no task head. `meta` is then absent, which is correct.
   - Equivalence test: on a few clips, our forward and the neural repo's forward must give the same tokens.
4. **Weights check:** `python check_encoder_weights.py facebook/vjepa2-vitl-fpc64-256 <neural .safetensors>`.
   - Expect "DIFFERENT" with a per-layer diff (fine-tuning changed the weights).
   - A key mismatch means the key mapping is wrong.
   - Also confirm it started from that checkpoint.
5. **Extract**, same protocol, `EVACC_MODEL_TAG=vitl16neural_<dataset>` (unique per dataset), four runs:
   - Diving48 `test`;
   - Diving48 `train`, 3 shards;
   - SSv2 `validation`, 4 shards;
   - SSv2 `train`, 4 shards, with `MAX_VIDEOS=50000`.
   - Check that window counts equal the baseline's: Diving48 test 17,020; SSv2 validation 197,820.
6. **Probes and export** per dataset, matching the `PROBE_KEYS` and `LABEL` of the baseline:
   ```bash
   export EVACC_DATASET=diving48 EVACC_MODEL_TAG=vitl16neural_diving48
   for k in emb_mean emb_ml emb_ml+emb_std; do python train_probe.py --key $k; done
   python export_comparison.py --label neural --obs linear linear-emb_ml linear-emb_ml+emb_std
   python representation_analysis.py --labels neural
   ```
   On `at` this is `sky/analysis.yaml` with these envs:
   - `--env DATASET=diving48 --env MODEL_TAG=vitl16neural_diving48 --env META=0`
   - `--env PROBE_KEYS="emb_mean emb_ml emb_ml+emb_std" --env LABEL=neural --env STEPS="probe export represent"`
7. **Paired comparison and CKA:**
   ```bash
   python paired_comparison.py baseline neural          # -> comparison/paired/neural_vs_baseline/<dataset>/30hz_k16s16/
   python representation_analysis.py --tags vitl16_diving48 vitl16neural_diving48 --labels baseline neural   # B9 CKA, paired B8
   ```
   - SSv2 baseline tag: `vitl16_ssv2`.
   - Sanity check: `paired_comparison.py baseline baseline` must give 0 everywhere.
8. **Neural-rate observation model** (not implemented):
   - Store the predicted firing rates per window (16 bins × neurons) as an extra h5 key in step 5.
   - Train a linear probe on them (`train_probe.py --key <that key>`).
   - Use it as one more obs for the neural model only. It has no baseline counterpart, so report it unpaired.
9. **Interpretation:** compare the size of any neural − baseline effect with the ViT-g − ViT-L control (§2).
   - There is no same-recipe fine-tuning control, so a difference means "fine-tuned on neural data from those stimuli".

## 4. Moving to the other cluster
- **Code: git.** The work is on branch `comparison-30hz`. `initial-pipeline` only accepts pull requests, and the repo moved to `enigma-brain/vjepa-evidence-accumulation`.
- **Results and features: copy only what the comparison needs.** About 2.5 GB without the train features, or about 10 GB with them:
  - `comparison/` (83 MB). This is all `paired_comparison.py` needs.
  - The baseline eval features, needed for B9 CKA and paired B8:
    - `features/features_vitl16_diving48_test_30hz_k16s16_shard0of1.h5`;
    - `features/features_vitl16_ssv2_validation_30hz_k16s16_shard*of4.h5`.
  - Optional:
    - the baseline train features, only to retrain baseline probes;
    - `features/probe-linear*_30hz_k16s16*`, to rerun the baseline export there.
- **Raw videos:** re-download on the new cluster with the prepare scripts (`sky/prepare_{ssv2,diving48}.yaml`; the URLs are inside) instead of copying 28 GB.
  The neural extraction needs the raw videos for both train and eval splits.
- **How to copy:**
  - Another SkyPilot cluster (morpho/DO): a small `at` job that tars the files above and uploads them to the lab's Ceph S3, then pull from the other side.
  - Outside SkyPilot: an `at` dev box with the volume mounted, then `rsync`/`scp` from it.
  - Nothing at `at` is deleted, so the originals stay as a backup.
- **Paths:** everything resolves under `$EVACC_ROOT`, so put the copied `comparison/` and `features/` under the new `$EVACC_ROOT` with the same structure.

## 5. The neural model is OmniMonkey (OM1): status and how to run it
OM1 (`enigma-brain/omnimonkey`; inference code `enigma-brain/omnimonkey-analysis`) predicts spikes of 11 recorded
probes, one area each, from 16-frame 30 Hz blocks. The areas are FST, LGNp, MST, MT, TEO, V1, V2, V3A, V3v, V4 and
V4v, 4,079 units in all. Its video trunk is HF `VJEPA2Model`, fine-tuned from `facebook/vjepa2-vitl-fpc64-256` (the
baseline's encoder). It was unfrozen after 2,000 steps at 0.1× the learning rate, and the rest of the model reads block 23 raw.

**Input contract** (`om1.py`; source `omnimonkey-analysis@eb6c5ce` `docs/model_inputs.md`, `metadata/model_config.yaml`):
- **Frames:** uint8 RGB `(B, 16, 270, 480, 3)`. One block is exactly one of our windows.
- **Inside the model:** ImageNet normalisation (the same as ours), then a 256×256 bilinear crop around gaze, with no resize.
- **Gaze:** held at the centre: eye `(0, 0)`, pupil 0.5, task `video_behavior`. The crop is then frame rows 7–262,
  cols 112–367, verified bit-exact on the service.
- **No downsampling.** We run our own resize to 292 and 256 centre crop (`preprocess_on_device`), round to uint8, and
  paste the result at that box. The encoder sees the baseline's pixels, up to the uint8 rounding.
- **Decision (2026-11-26): same pixels, not OM1's training regime.** In training, movies filled the screen and were
  stored as 270p JPEG captures; the gaze crop then read 256×256 at 270p. Fitting our clips to 480×270 instead would be
  ~8% more zoomed out and lower-resolution than the baseline's input, losing detail and mixing input regime with weights.
  So OM1 gets the baseline's 256 crop and its centred gaze crop is a no-op. Record the residual (slightly off OM1's
  training distribution) as a caveat; do not add a native-regime arm.
- **Encoder features** are defined exactly as the baseline's: layers 17/19/21/23 hooked in the same pass, each
  through the final LayerNorm, then `emb_mean`/`emb_std`/`emb_ml` (`om1.baseline_features`, tested against
  `run_model` in `test_om1.py`).
- **Rates** are expected spike counts per 33 ms bin (normalised output × `unit_scale`).

**Outputs** (`extract_om1.py`), on the same videos, shards and windows as `extract_features.py`:
- `features_vitl16neural_<ds>_*`: `emb_*` plus the per-video keys. Same layout as a baseline features file, without the head-only keys.
- `features_om1rates_<ds>_*` holds:
  - `rates_mean` `[N,4079]`;
  - `rates_mean_<AREA>`;
  - `rates_<AREA>` `[N,16,n]` (eval split only);
  - `unit_area`/`unit_id`/`unit_scale`.
- The `om1_*` attrs record the task, gaze, pupil, LayerNorm source and model fingerprint.

**Two backends:**
- **Ray service** (`--backend ray`, tags get a `ray` suffix). It needs no GPU or checkpoint and is reachable from dev
  boxes and SkyPilot pods. It is one shared GPU: 0.96 windows/s measured, about 9–10 days for all 717,545 windows,
  so **pilots only**. Other limits:
  - its API refuses norms, so the pretrained final LayerNorm is used;
  - it is not bit-reproducible (about 0.2% between identical calls);
  - runs are fingerprinted and abort if the served model changes.
- **Local** (`--backend local --ckpt DIR`, `sky/om1.yaml`). The full runs. The trunk runs once per batch for all 11
  areas (`forward_trunk` cached; the video features are session-independent). It needs:
  - a GPU job on `k8s/at-cluster`;
  - a `GH_TOKEN` secret for the private deps;
  - **the checkpoint**, which is the blocker. Either ask staff for Ceph read credentials for
    `omnimonkey-analysis-checkpoints` (release `omnimonkey-1sdsr38r-visual-mm1`), or use self-serve keys
    (https://s3-keys.enigmatic.stanford.edu) on `s3://wandb-artifacts/omnimonkey/c1zf7eca/epoch16-step299798/`
    plus `scripts/ablate_checkpoint.py`. Also ask which checkpoint the service runs.

**Once the checkpoint is on the volume:**
```bash
sky jobs launch sky/om1.yaml --secret GH_TOKEN --env STEPS="export check"   # trunk export, weights check, equivalence
sky jobs launch sky/om1.yaml --secret GH_TOKEN --env DATASET=diving48 --env SPLIT=test     # then train x3, SSv2 val x4, train x4
```
Then follow §3 steps 6–8 with `MODEL_TAG=vitl16neural_<ds>`. The rates observation is
`EVACC_MODEL_TAG=om1rates_<ds> train_probe.py --key rates_mean`, reported unpaired.

**Findings so far** (Ray pilot, Diving48, 200 test videos = 1,831 windows, identical to the baseline's):
- **The trunk is far from the pretrained one.** Per-token cosine OM1 vs pretrained on the same pixels is 0.63 at
  layer 0 and 0.10 at layer 23, and token norms are 8–25× smaller. This is not a pipeline error (window and pixel
  checks above). It is probably long fine-tuning with weight decay; check with `check_encoder_weights.py` on the checkpoint.
- **But the geometry is largely kept.** Linear CKA of OM1 vs baseline `emb_ml` layers is 0.86 (17) to 0.77 (23), and
  `emb_mean` 0.81. For scale, ViT-g vs ViT-L is 0.83–0.97.
- **Interpretation.** A neural − baseline difference means "a substantially re-trained trunk, trained on neural
  responses", not a small nudge. The missing same-recipe control (§3 step 9) matters more than assumed.
- **Tooling for pilots.** `subset_features.py` writes the baseline's rows for the pilot's videos (e.g. `test-200`),
  so probes, export and paired comparison run unchanged on the subset.
- **First paired signal** (Ray pilot, Diving48).
  - Setup: probes trained on `train-1000` (8,756 windows), evaluated on `test-200` (1,831 windows). The baseline
    is restricted to the same videos with `subset_features.py`.
  - Exports `comparison/{baseline,neuralray,om1ratesray}_pilot/`; paired `comparison/paired/neuralray_pilot_vs_baseline_pilot/`.
  - Sanity: `baseline_pilot` vs itself gives exactly 0.
  - OM1 − baseline, 95% CI (200 videos):

    | obs | A1 window acc | A1 calibrated NLL | A2 final acc | A2 final NLL |
    |---|---|---|---|---|
    | emb_mean | −0.030 [−0.052, −0.010] | +0.133 [+0.077, +0.183] | −0.035 [−0.085, +0.010] | +0.171 [+0.103, +0.238] |
    | emb_ml | −0.014 [−0.034, +0.004] | +0.086 [+0.041, +0.131] | −0.065 [−0.115, −0.020] | +0.114 [+0.054, +0.181] |
    | emb_ml+emb_std | −0.019 [−0.040, +0.002] | +0.115 [+0.067, +0.166] | −0.065 [−0.120, −0.015] | +0.166 [+0.097, +0.239] |

  - OM1 windows also accumulate less: its constant-α accumulation curve is nearly flat (`emb_mean` NLL 3.49 → 3.53
    over 9 windows, vs the baseline's 3.46 → 3.37), and it needs a higher per-window temperature (3.2–4.5 vs 2.8).
  - The OM1 probes overfit sooner: best epoch 4–6 vs 6–22.
  - The predicted-rates probe (`rates_mean`, 4,079-d, unpaired): per-window acc 0.053, final acc 0.085. Chance is
    0.021; for comparison, OM1 `emb_mean` gets 0.059 and the baseline 0.089.
  - Caveats:
    - weak probes (1,000 train videos; the full-train baseline `emb_ml` is 0.222);
    - only 200 eval videos;
    - the pretrained LayerNorm (the Ray API refuses norms);
    - the service's checkpoint is unconfirmed.

    The direction (OM1 below the baseline on Diving48) needs the full local run to be confirmed.
- **Second paired signal**: the same `train-1000` probes, evaluated on `test-400`, which is 3,544 windows and a
  superset of `test-200`.
  - The `train-2000` Ray run died at 73%, so this still trains on 1,000 videos.
  - Exports `comparison/*_pilot3/`; sanity `baseline_pilot3` vs itself is exactly 0.
  - OM1 − baseline, 95% CI (400 videos):

    | obs | A1 window acc | A1 calibrated NLL | A2 final acc | A2 final NLL |
    |---|---|---|---|---|
    | emb_mean | −0.023 [−0.040, −0.006] | +0.141 [+0.105, +0.180] | −0.050 [−0.083, −0.018] | +0.180 [+0.134, +0.230] |
    | emb_ml | −0.014 [−0.029, +0.000] | +0.103 [+0.072, +0.135] | −0.065 [−0.100, −0.030] | +0.135 [+0.094, +0.177] |
    | emb_ml+emb_std | −0.020 [−0.035, −0.005] | +0.131 [+0.095, +0.170] | −0.065 [−0.103, −0.030] | +0.170 [+0.125, +0.222] |

  - Same direction and size as on `test-200`; the intervals are about 30% narrower, and every final-accuracy gap now
    excludes 0.
  - The accumulation result also holds: baseline NLL drop first → final (const α) is +0.08 to +0.16, against OM1's
    −0.06 to +0.03.
  - `rates_mean` (unpaired): window acc 0.049, final acc 0.083, calibrated NLL 3.82, and NLL rises over windows
    (−0.07 drop).
- **The service changed checkpoint between Nov 27 and Dec 2. Both pilots above used the old one.**
  - It now serves 4,078 units: V4v lost unit 560, which is the workshop release's count.
  - Same 6 windows, new vs old: per-area rates r = 0.98–0.99. Encoder `emb_mean` cosine 0.70–0.77, `emb_ml`
    0.87–0.89.
  - The old outputs are in `features/old-ray-4079/`.
  - Pilot 4 redoes Diving48 test-400 and train-1000 (encoder + time-resolved rates) on the new model, then SSv2
    validation-400 and train-1000.
    - It is sharded so it can resume, and runs detached: `~/aa228/runs/om1_api_runner.sh`.
    - It stops if the model changes again.
    - Progress is in `~/aa228/logs/om1-api-progress.log`; analysis is `~/aa228/runs/pilot4_analysis.sh <ds> [N]`.
    - `~/aa228/runs/om1_api_grow.sh` then keeps growing train, alternating Diving48 and SSv2 1,000 videos at a time.
      - `extract_om1.py --skip-videos` computes only the new videos (seed-0 subsets nest).
      - Symlinks build the cumulative `train-N` view.
      - To stop it: `touch ~/aa228/runs/STOP_GROW`.
- **Pilot 4, Diving48, new checkpoint**: `train-1000` → `test-400`, rows identical to the baseline's (checked).
  - Exports `comparison/*_diving48_pilot4_n1000/`; the baseline-vs-itself paired run is exactly 0.
  - OM1 − baseline, 95% CI:

    | obs | A1 window acc | A1 calibrated NLL | A2 final acc | A2 final NLL |
    |---|---|---|---|---|
    | emb_mean | −0.020 [−0.035, −0.006] | +0.109 [+0.076, +0.143] | −0.053 [−0.085, −0.020] | +0.145 [+0.102, +0.191] |
    | emb_ml | −0.011 [−0.025, +0.003] | +0.135 [+0.102, +0.170] | −0.073 [−0.108, −0.038] | +0.179 [+0.138, +0.225] |
    | emb_ml+emb_std | −0.030 [−0.045, −0.016] | +0.170 [+0.132, +0.211] | −0.098 [−0.133, −0.063] | +0.221 [+0.173, +0.272] |

  - Accumulation: the baseline's NLL drop first → final (const α) is +0.08 to +0.16; OM1's is −0.03 to −0.02, so it
    does not improve with more windows.
  - Rates (unpaired):
    - `rates_mean`: window acc 0.061, final acc 0.083, NLL drop −0.07.
    - `rates_4bin`: window acc 0.059, final acc 0.103, NLL drop −0.08.
    - These are about equal to OM1 `emb_mean` per window (0.062).
  - Per area (window acc): best are FST 0.062 and TEO 0.059; worst are LGNp 0.037 and V1 0.044. Every area's NLL
    rises over windows.
- **Pilot 4 learning curve** (Dec 2, 19:30 UTC): per-window acc on the 400 eval videos, by number of train videos.
  - Each cell is baseline / OM1 encoder / OM1 `rates_mean`. In every run, train and eval rows are identical to the
    baseline's.

    | train | Diving48 emb_ml | Diving48 emb_ml+emb_std | SSv2 emb_ml | SSv2 emb_ml+emb_std |
    |---|---|---|---|---|
    | 1000 | 0.082 / 0.071 / 0.061 | 0.099 / 0.069 | 0.085 / 0.052 / 0.026 | 0.089 / 0.053 |
    | 2000 | 0.114 / 0.093 / 0.069 | 0.151 / 0.109 | 0.113 / 0.067 / 0.038 | 0.123 / 0.061 |
    | 3000 | 0.140 / 0.086 / 0.073 | 0.157 / 0.105 | 0.137 / 0.082 / 0.044 | 0.140 / 0.082 |
    | 4000 | 0.160 / 0.118 / 0.073 | 0.168 / 0.117 | 0.141 / 0.079 / 0.044 | 0.133 / 0.099 |
    | 5000 | 0.181 / 0.116 / 0.090 | 0.174 / 0.127 | 0.158 / 0.087 / 0.044 | 0.158 / 0.097 |
    | 6000 | 0.177 / 0.127 / 0.079 | 0.178 / 0.127 | 0.159 / 0.085 / 0.051 | 0.153 / 0.090 |
    | 7000 | 0.186 / 0.131 / 0.086 | 0.199 / 0.124 | 0.157 / 0.086 / 0.058 | 0.166 / 0.092 |
    | 8000 | 0.192 / 0.130 / 0.094 | 0.192 / 0.132 | 0.163 / 0.087 / 0.048 | 0.159 / 0.085 |
    | 9000 | 0.206 / 0.135 / 0.093 | 0.208 / 0.128 | 0.168 / 0.092 / 0.056 | 0.167 / 0.089 |
    | 10000 | 0.194 / 0.136 / 0.089 | 0.197 / 0.137 | 0.163 / 0.096 / 0.051 | 0.169 / 0.084 |

  - **The OM1 − baseline gap does not close with more data.**
    - Diving48 `emb_ml` window acc, n1000→n10000: −0.011, −0.021, −0.054, −0.042, −0.065, −0.050, −0.054, −0.062,
      −0.071, −0.058.
    - SSv2, n1000→n10000: −0.034, −0.046, −0.056, −0.062, −0.071, −0.074, −0.072, −0.077, −0.076, −0.068.
    - Past ~5,000 videos both curves flatten and the gap settles at about −0.06 (Diving48) and −0.075 (SSv2).
    - SSv2 `rates_mean` plateaus at 0.044 from n3000 on; Diving48 `rates_mean` is still rising (0.090 at n5000).
    - From n4000 on, OM1's NLL drop over windows is positive (e.g. Diving48 n5000 `emb_ml` +0.26 vs baseline
      +0.48; SSv2 +0.20 vs +0.67): OM1 does accumulate evidence once trained on enough data, but less than baseline.
    - The baseline gains more from extra training data than OM1 does.
  - Paired results are in `comparison/paired/neuralray_<ds>_pilot4_n<N>_vs_baseline_<ds>_pilot4_n<N>/`.
- **Area groups** (`~/aa228/runs/pilot4_groups.sh`, exports `*_pilot4_n<N>_groups`; the analysis now runs it after
  every chunk).
  - Groups are concatenated `rates_mean_<AREA>`: early LGNp+V1+V2, mid V3v+V3A+V4+V4v, dorsal V3A+MT+MST+FST,
    ventral V4+V4v+TEO.
  - Per-window acc:

    | run | early | mid | dorsal | ventral | all 11 |
    |---|---|---|---|---|---|
    | Diving48 n3000 | 0.060 | 0.072 | 0.063 | 0.061 | 0.073 |
    | Diving48 n4000 | 0.054 | 0.066 | 0.076 | 0.073 | 0.073 |
    | Diving48 n5000 | 0.063 | 0.077 | 0.078 | 0.074 | 0.090 |
    | Diving48 n10000 | 0.066 | 0.083 | 0.085 | 0.072 | 0.089 |
    | SSv2 n2000 | 0.023 | 0.029 | 0.034 | 0.030 | 0.038 |
    | SSv2 n3000 | 0.020 | 0.042 | 0.040 | 0.041 | 0.044 |
    | SSv2 n4000 | 0.024 | 0.041 | 0.049 | 0.039 | 0.044 |
    | SSv2 n5000 | 0.029 | 0.054 | 0.051 | 0.044 | 0.044 |
    | SSv2 n9000 | 0.044 | 0.050 | 0.057 | 0.048 | 0.056 |
    | SSv2 n10000 | 0.045 | 0.058 | 0.051 | 0.051 | 0.051 |

  - Early is worst on both datasets. On SSv2 the dorsal (motion) group is best, which fits SSv2's
    motion-defined classes.
  - With 1,000 train videos, groups can score below their best single area, because the probes overfit the wider
    input.
- **Ops: SSv2 videos must be on local disk.** `load_split` stats every video, and on CephFS that stalled shards for
  up to 1 h 40 m.
  - `~/aa228/videos-ssv2` is now a symlink to `/var/tmp/evacc-videos-ssv2`, which is ephemeral.
  - The original is in `videos-ssv2.ceph`.
  - After a pod restart, re-unpack (about 3 min) or point the symlink back at `videos-ssv2.ceph`.

## 6. Frozen data for the agent-ladder experiment (frozen Dec 4, 03:07 UTC)

**Protocol change, stated explicitly:** the ladder experiment does NOT fit agents on half of the eval split.
- All fitting uses the train split, divided 8,000 / 2,000 as below.
- The eval split is used only for scoring, with every video scored once and no cross-fitting.
- The existing exports, `export_comparison.py` with `folds_by_id`, are unchanged and stay as they are.

**Model.**
- OM1 service checkpoint `manifest_sha256` = `61a4ad708bc64125ca986ef5dc899c0964ef138ec8e8dabdbaca03945147d6e0`, with 4,078 units.
- Every frozen OM1 file was made against this hash, and `om1_preflight.py` passed before each shard.
- Code at commit `da82a9c` plus the uncommitted `om1-neural` working tree. That tree includes `extract_om1.py --skip-videos` and
  `subset_features.py --source-split`.

**Training sets: frozen at the seed-0 first 10,000 train videos, for each dataset.**
- The order is `np.random.default_rng(0).permutation(len(load_split("train")))`, the same one `--max-videos` uses.
  The subsets nest, so the first N videos of train-10000 are exactly train-N.
- **Split by source video, not by order** (`train_ladder.split_by_source`).
  - Whole source videos are taken in a seed-0 random order until they make up ≥ 20% of the 10,000 videos. Those form
    the **reward part**, used for everything tuned on reward or by agents. The rest is the **probe part**, used for
    cross-entropy probe training.
  - Within the reward part, the same rule with seed 1 holds out 20% as **reward-val**, used to pick the L2/L3 epoch
    and the L3-2stage θ. The rest is **reward-fit**.
  - Why by source: on Diving48 all 58 broadcasts appear in both halves of the seed-0 order. The test split uses 26
    other broadcasts. A reward part from familiar broadcasts would get overconfident beliefs that test videos never
    show. On SSv2 each clip is its own source, so this is just a random 20%.
  - Result on Diving48: probe 7,979 videos / 43 broadcasts; reward 2,021 / 15 (fit 1,590, val 431).
  - The split depends only on the video ids, so every encoder gets the same videos.
- (An earlier draft of this section said "first 8,000 / videos 8,000–9,999 in seed-0 order". That is superseded.
  The window counts below are for that order split and are kept only as a size check of `train-10000`.)
- Counts. The OM1 rows (video_id, t) are identical to the baseline subsets, checked by `check_same_windows.py`.

  | | probe part (8,000 videos) | reward part (2,000 videos) |
  |---|---|---|
  | Diving48 windows | 69,968 | 17,335 |
  | SSv2 windows | 59,575 | 14,901 |

- The OM1 `train-10000` view is 100 files, 10 shards × 10 chunks. Chunk [lo, lo+1000) is the file
  `train-<lo+1000>_..._shard<i>of10from<lo>.h5`, and the `train-10000_..._from<lo>` names are symlinks to those files.
  The `from0` files point at the train-1000 shards.
- Baseline subsets: `features_vitl16_diving48_train-{8000,10000}_*`, cut from the full Diving48 train, and
  `features_vitl16_ssv2_train-{8000,10000}_*`, cut from `train-50000` with `--source-split`.
- Extracted but **not used** by the ladder:
  - Diving48 train 10,000–12,000 (chunks `from10000`, `from11000`);
  - SSv2 train 10,000–11,000 (`from10000`).
  - They stay on disk for the learning curve.
  - The SSv2 11,000–12,000 shards 0–2 were killed mid-run; their tmp files are in `features/old-partial/`.
  - The growth runner is stopped: `runs/STOP_GROW` exists.

**Eval sets: being extended** (`~/aa228/runs/om1_api_eval.sh`, started Dec 4 03:08 UTC, 3 clients).
- **Diving48 `test-1970`** is the whole test split: 1,970 videos, 17,020 windows in the baseline file.
  - It is the existing `test-400` (4 shards, symlinked as `..._shard<i>of4from0.h5`) plus the new seed-0 videos
    400–1,969 (`..._shard<i>of10from400.h5`).
- **SSv2 `validation-2000`** is the seed-0 first 2,000 validation videos: `validation-400` plus 400–1,999, laid out the same way.
- The baseline eval files are the full `test` (Diving48) and `validation` (SSv2) files, subset to the same videos with
  `subset_features.py --max-videos`.
- Progress lines are tagged `[eval]` in `logs/om1-api-progress.log`. To stop, touch `runs/STOP_EVAL`.

**OM1 rates readout within a window, and its limitation (Dec 5, the user's decision).**
- The OM1 model was trained on ~500 ms clips, and for the first half of each 16-frame window it has little preceding
  context, so those responses are less coherent.
- The ladder's rates runs therefore read out the **last half only**: `train_ladder.read_key` `late4:`. That is frames
  8–15 of each window, averaged in pairs, giving 4 bins × units, bin-major.
  - This applies to the per-area runs `area_<AREA>` (`late4:rates_<AREA>`) and to the all-area row `om1rates_late`.
  - The older `om1rates` row (`rates_mean`, all 16 frames) is kept for reference only.
  - **`late1:`** (added Dec 5, after `late4` overfit): the same frames 8–15 averaged into one bin, so n units, as
    wide as `rates_mean`. Encoders `arealatemean_<AREA>` and `om1rates_latemean` (all areas). This separates "last
    half" from "4× the features". It was stopped part-way at the user's request: `om1rates_latemean` finished on both
    datasets, and `arealatemean_*` only for LGNp, V1, V2, V3v, V3A, V4.
- **Limitation:** with non-overlapping stride-16 windows, the responses to frames 0–7 of every window are never read
  out; those frames only serve as context. Covering every frame needs overlapping windows (stride 8), so a new OM1
  extraction and a change to the `config.py` windowing. That is not done.

## 7. Agent-ladder results (`train_ladder.py`; Dec 4–5)

**What it is.** One linear per-window probe per encoder, then agents of increasing power on its beliefs:
- L0 FixedBudget;
- L1 naive Bayes + Threshold (two-stage);
- L2 naive Bayes trained end-to-end on the expected reward (probe + α + stop head);
- L3 a GRU correction on the naive-Bayes logits, trained end-to-end;
- L3-2stage, a control: the GRU trained by cross-entropy, then a Threshold.

Reward = correct − c·t. The data is the frozen train-10000, split by source (§6). Scoring uses the whole eval split: Diving48
test-1970, SSv2 validation-2000. There are 3 seeds and 7 costs. CIs are 95% bootstraps that resample whole source
videos. Outputs are in `comparison/ladder/<ds>/<encoder>/`, with `paired_vs_vjepa.csv` (encoder − V-JEPA, paired) per dataset.
Encoders:
- `vjepa`, `om1enc`: `emb_ml`;
- `om1rates`: 16-frame mean, reference only;
- `om1rates_late`: all areas, last-half 4-bin readout (§6);
- `area_<AREA>`: one area, same readout.
- `om1rates_latemean` / `arealatemean_<AREA>`: the last half averaged into one bin (`late1:`); partial, see §6.
- `areamean_<AREA>`: one area's mean over all 16 frames (`rates_mean_<AREA>`), the per-area counterpart of
  `om1rates`. All 11 areas × 2 datasets, started Dec 5 11:34 UTC.
- L2/L3 are not bit-reproducible run to run (CPU float nondeterminism in the reward-objective training): repeat runs of
  vjepa seed 0, c=0.01 gave L2 reward 0.246–0.259. That is within the seed spread, and 3 seeds are averaged.
  L0/L1/L3-2stage reproduce exactly.

**Reward at c = 0 and c = 0.01** (L1 / L2 / L3), with the eval per-window probe accuracy:

| encoder | D48 win acc | D48 c=0 L1/L2/L3 | D48 c=0.01 L1/L2/L3 | SSv2 win acc | SSv2 c=0 L1/L2/L3 | SSv2 c=0.01 L1/L2/L3 |
|---|---|---|---|---|---|---|
| vjepa | 0.187 | .307/.306/.316 | .239/.258/.260 | 0.177 | .212/.208/.215 | .156/.170/.172 |
| om1enc | 0.129 | .211/.211/.195 | .156/.155/.130 | 0.105 | .129/.124/.127 | .086/.086/.084 |
| om1rates (16-frame mean) | 0.096 | .143/.147/.137 | .085/.095/.069 | 0.072 | .092/.091/.095 | .040/.048/.044 |
| om1rates_late | 0.071 | .109/.118/.109 | .087/.087/.087 | 0.058 | .094/.082/.082 | .055/.040/.042 |
| LGNp | 0.060 | .076/.073/.052 | .081/.064/.059 | 0.020 | .024/.023/.025 | .013/.020/.020 |
| V1 | 0.061 | .080/.074/.056 | .092/.078/.068 | 0.041 | .058/.055/.062 | .024/.024/.017 |
| V2 | 0.063 | .090/.084/.061 | .072/.066/.052 | 0.033 | .056/.050/.054 | .018/.000/.016 |
| V3v | 0.078 | .125/.122/.102 | .098/.057/.050 | 0.062 | .091/.088/.086 | .042/.032/.037 |
| V3A | 0.068 | .092/.092/.086 | .084/.084/.042 | 0.051 | .078/.066/.063 | .035/.033/.030 |
| V4 | 0.067 | .095/.095/.082 | .061/.061/.046 | 0.041 | .056/.059/.061 | .020/.015/.013 |
| V4v | 0.069 | .108/.108/.081 | .084/.084/.066 | 0.042 | .066/.064/.064 | .031/.027/.031 |
| MT | 0.064 | .091/.093/.080 | .058/.058/.033 | 0.049 | .072/.072/.072 | .043/.024/.022 |
| MST | 0.067 | .105/.105/.086 | .069/.069/.029 | 0.066 | .096/.095/.094 | .038/.048/.042 |
| FST | 0.069 | .112/.112/.102 | .078/.078/.033 | 0.051 | .090/.088/.089 | .021/.022/.026 |
| TEO | 0.077 | .101/.103/.095 | .085/.078/.061 | 0.057 | .088/.093/.091 | .028/.029/.036 |

**Findings.**
- **V-JEPA beats every OM1 readout, at every level and cost, on both datasets.**
  - Paired diff at c=0.01 for L1: om1enc −0.083 (D48) / −0.071 (SSv2). The single areas are −0.11 to −0.18, and all CIs exclude 0.
  - The gap widens at L3, e.g. om1enc −0.130 / −0.087.
- **Agent power helps only V-JEPA.**
  - V-JEPA gains about +0.02 from L1 to L2/L3 at c ≥ 0.01, significant on SSv2.
  - For every OM1 readout the end-to-end levels match or lose to L0/L1. The best OM1 level at c=0.01 is usually L0
    or L1: the beliefs are too weak for a learned stopping rule to exploit, and L3's GRU overfits the 1.6k reward-fit videos.
- **Area ordering (L1, c=0).**
  - Diving48: V3v > FST > V4v > MST > TEO > V4 ≈ V3A ≈ MT ≈ V2 > V1 > LGNp.
  - SSv2: MST > V3v ≈ FST ≈ TEO > V3A > MT > V4v > V1 ≈ V4 ≈ V2 > LGNp.
  - Early areas (LGNp, V1, V2) are worst on both. The dorsal and late areas (MST, FST, TEO) and V3v are best. SSv2
    favours MST, the motion area.
  - The spread between areas (about 0.03–0.07) is small next to the OM1-vs-V-JEPA gap.
- **The last-half readout did not help the all-area probe.**
  - `om1rates_late` has lower per-window accuracy than the 16-frame mean `om1rates`: 0.071 vs 0.096 on D48 and
    0.058 vs 0.072 on SSv2.
  - It has 4× the features (16,312) and half the frames, and its probe overfits; on SSv2 it kept epoch 1.
  - So this compares the readout *and* its dimensionality. A cleaner test is the last-half *mean* (frames 8–15
    averaged, 4,078 features), which has not been run.
  - The single-area results use the same 4-bin readout, so their ranking is internally consistent, but their absolute
    level may be held down by the same overfitting.

**Per-area, 16-frame mean (`areamean_<AREA>`, Dec 5 11:34–13:09 UTC), and readout comparison.**
- Each cell is per-window eval acc / L1 reward at c=0. The paired L1 diff vs V-JEPA at c=0.01 is −0.10 to −0.19 for
  every area, and all CIs exclude 0 (`results/ladder/<ds>/paired_vs_vjepa.csv`).

  | area | D48 full mean | D48 last-half 4-bin | SSv2 full mean | SSv2 last-half 4-bin |
  |---|---|---|---|---|
  | LGNp | 0.065 / 0.075 | 0.060 / 0.076 | 0.024 / 0.030 | 0.020 / 0.024 |
  | V1 | 0.065 / 0.084 | 0.061 / 0.080 | 0.044 / 0.061 | 0.041 / 0.058 |
  | V2 | 0.064 / 0.076 | 0.063 / 0.090 | 0.037 / 0.048 | 0.033 / 0.056 |
  | V3v | 0.085 / 0.138 | 0.078 / 0.125 | 0.066 / 0.094 | 0.062 / 0.091 |
  | V3A | 0.076 / 0.113 | 0.068 / 0.092 | 0.058 / 0.078 | 0.051 / 0.078 |
  | V4 | 0.077 / 0.111 | 0.067 / 0.095 | 0.048 / 0.065 | 0.041 / 0.056 |
  | V4v | 0.079 / 0.111 | 0.069 / 0.108 | 0.048 / 0.062 | 0.042 / 0.066 |
  | MT | 0.070 / 0.097 | 0.064 / 0.091 | 0.054 / 0.079 | 0.049 / 0.072 |
  | MST | 0.072 / 0.107 | 0.067 / 0.105 | 0.070 / 0.094 | 0.066 / 0.096 |
  | FST | 0.072 / 0.102 | 0.069 / 0.112 | 0.063 / 0.108 | 0.051 / 0.090 |
  | TEO | 0.081 / 0.095 | 0.077 / 0.101 | 0.068 / 0.104 | 0.057 / 0.088 |
  | all 11 | 0.096 / 0.143 (`om1rates`) | 0.071 / 0.109 | 0.072 / 0.092 | 0.058 / 0.094 |

- **The full 16-frame mean is the best readout.**
  - Its per-window acc is the highest in every area on both datasets, and for all areas together.
  - All areas, D48 / SSv2: full mean 0.096 / 0.072, last-half mean (`om1rates_latemean`) 0.085 / 0.066, last-half
    4-bin 0.071 / 0.058.
  - The partial `arealatemean_*` runs fall between the two, area by area.
  - So, on non-overlapping windows, dropping the first half costs more than its lack of context does.
- **Area ranking (full mean, per-window acc).**
  - D48: V3v > TEO > V4v ≈ V4 ≈ V3A > MST ≈ FST > MT > V1 ≈ LGNp ≈ V2.
  - SSv2: MST > TEO > V3v > FST > V3A > MT > V4 ≈ V4v > V1 > V2 > LGNp.
  - On both, the early areas are worst, and V3v and TEO are near the top. SSv2 adds the dorsal motion areas MST and
    FST at the top.
  - No single area reaches the all-area probe. The best are V3v at 0.085 vs 0.096 on D48, and MST at 0.070 vs 0.072
    on SSv2.
- The ladder findings are unchanged for areas: L2/L3 do not beat L1 for any area at c ≥ 0.01, and L3 is usually worst.

## 8. V-JEPA depth vs OM1 areas (planned Dec 6; needs one GPU extraction)

**Question.** Does the baseline V-JEPA's depth line up with OM1's predicted visual hierarchy? There are two parts, and
neither needs OM1 inference.
1. **Layer-to-area mapping (the main test).** For each OM1 area, find which of the 24 V-JEPA layers best predicts its
   rates (`rates_mean_<AREA>`) by cross-validated ridge regression, and also by linear CKA. Then check whether the
   best layer rises with the area's hierarchy level (Spearman ρ, with a cluster-bootstrap CI). `layer_area_map.py`
   does this.
   - Caveat: OM1 is a fine-tuned V-JEPA trunk, so some correspondence is expected from the shared architecture. A
     flat or scrambled mapping would be the surprising result.
2. **Depth-equivalent decodability.** Run the ladder on bands of 4 consecutive layers: `vjband_<a>_<b>` for 0–3,
   4–7, 8–11, 10–13 (the middle 4), 12–15, 16–19 and 20–23.
   - Each band is also run PCA'd to 400 dims (`vjband_<a>_<b>_pca400`), fit on the probe's training videos only.
     This is width-matched to the areas' 178–678 units.
   - The bands use L0/L1 only (`--no-e2e`): L2/L3 never beat L1 for weak encoders at c ≥ 0.01 (§7).
   - Readout: token means averaged over all spatial positions (the user's choice, Dec 6). We want the broad trend,
     not a matched 1-to-1 comparison, so no spatial grid.

**Features.** `extract_features.py --all-layers` adds `emb_layers` [N, 24, 1024] f16. That is every layer's token mean
through the final LayerNorm, exactly as `emb_ml` is built, under the tag `vitl16layers_<ds>`, with the same model,
windows and preprocessing as the frozen `vitl16_<ds>`.
- The splits are train-10000 and the eval splits (test-1970 / validation-2000): 194,729 windows, about 12.5 GB
  in all.
- The frozen files are never touched: `--all-layers` refuses any other tag.

**Running it.**
1. GPU: `run_layers_extract.sh`. It first refuses to start unless every video of every split is unpacked: a partly
   unpacked dataset silently changes the seed-0 `--max-videos` subset. The videos are only tarballs on the current
   box, so unpack them to node-local disk and point `VIDEOS_DIVING48` / `VIDEOS_SSV2` at them.
   - With several GPUs, run one copy per GPU: `CUDA_VISIBLE_DEVICES=i bash run_layers_extract.sh i n`.
   - Host RAM is about 2× a shard's `emb_layers`, about 11 GB for a single-shard Diving48 train.
2. `check_layers.py` (per dataset) must print OK. It checks that:
   - the rows are identical to the frozen baseline, and every shard's attributes match;
   - the file's own `emb_ml` and `emb_mean` are exactly `emb_layers[:, 17/19/21/23]` and `emb_layers[:, 23]`;
   - `emb_layers[:, 17/19/21/23]` matches the frozen `emb_ml` with cosine ≥ 0.999.
     A CPU fp32 smoke test against the GPU bf16 file gave ≥ 0.9999.
3. CPU: `train_ladder.py --encoder vjlayers_ml --no-e2e` must reproduce the `vjepa` L0/L1 rows (it did on a synthetic
   file: zero difference). Then the 14 band runs per dataset with `--no-e2e`, then `layer_area_map.py`.
