#!/bin/bash
# GPU: the all-layer baseline V-JEPA extraction for the depth-band / layer-to-area experiment (HANDOFF.md section 8).
# Writes features_vitl16layers_<ds>_<split>_30hz_k16s16_shard<i>of<n>.h5 (the frozen vitl16_* files are not touched),
# then checks them against the frozen baseline (check_layers.py).
#
# Usage (from the repo, with the evacc Python env active):
#   EVACC_ROOT=/path/to/aa228 [VIDEOS_DIVING48=/local/rgb] [VIDEOS_SSV2=/local/videos] bash run_layers_extract.sh [SHARD NUM_SHARDS]
# Videos must be fully unpacked: a partly unpacked dataset silently changes the seed-0 --max-videos subset, so this
# script refuses to start if any video of a split is missing. Default locations are $EVACC_ROOT/data/<ds>/videos.
#   Diving48: tar -xzf data/diving48/raw/Diving48_rgb.tar.gz -C <dir>    -> VIDEOS_DIVING48=<dir>/rgb
#   SSv2:     cat data/ssv2/raw/videos/20bn-something-something-v2-?? | tar -xz -C <dir>
#                                                                       -> VIDEOS_SSV2=<dir>/20bn-something-something-v2
# Several GPUs: run one copy per GPU with CUDA_VISIBLE_DEVICES=i and SHARD=i NUM_SHARDS=n; run check_layers.py
# (bottom of this script) once every shard has finished.
set -euo pipefail
cd "$(dirname "$0")"
SHARD=${1:-0}
NUM=${2:-1}
PY=${PYTHON:-python}
: "${EVACC_ROOT:?set EVACC_ROOT}"

JOBS=("diving48 train 10000" "diving48 test 1970" "ssv2 train 10000" "ssv2 validation 2000")

videos_for() {  # dataset -> EVACC_VIDEOS value (empty = config default)
  case $1 in diving48) echo "${VIDEOS_DIVING48:-}" ;; ssv2) echo "${VIDEOS_SSV2:-}" ;; esac
}

# preflight: every video of every split present (else the --max-videos subsets differ from the frozen ones)
for job in "${JOBS[@]}"; do
  read -r ds split n <<< "$job"
  v=$(videos_for "$ds")
  env EVACC_DATASET=$ds ${v:+EVACC_VIDEOS=$v} PYTHONPATH=. $PY - "$split" <<'EOF'
import json, sys
import config
split = sys.argv[1]
ids = [it["id"] if config.DATASET == "ssv2" else it["vid_name"] for it in json.load(open(config.DATA_DIR / f"{split}.json"))]
missing = sum(not (config.VIDEOS / f"{i}{config.VIDEO_EXT}").exists() for i in ids)
print(f"{config.DATASET} {split}: {len(ids) - missing}/{len(ids)} videos in {config.VIDEOS}")
sys.exit(1 if missing else 0)
EOF
done
$PY -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name(0))"

mkdir -p "$EVACC_ROOT/logs"
for job in "${JOBS[@]}"; do
  read -r ds split n <<< "$job"
  v=$(videos_for "$ds")
  log=$EVACC_ROOT/logs/vjlayers-$ds-$split-$n-${SHARD}of$NUM.log
  echo "$(date) $ds $split-$n shard $SHARD/$NUM -> $log"
  env EVACC_DATASET=$ds EVACC_MODEL_TAG=vitl16layers_$ds ${v:+EVACC_VIDEOS=$v} PYTHONPATH=. \
    $PY extract_features.py --split "$split" --max-videos "$n" --all-layers --shard "$SHARD" --num-shards "$NUM" \
    > "$log" 2>&1
  tail -n 3 "$log"
done

if [ "$NUM" = 1 ]; then
  for ds in diving48 ssv2; do EVACC_DATASET=$ds PYTHONPATH=. $PY check_layers.py; done
else
  echo "shard $SHARD done. Once all $NUM shards are done: EVACC_DATASET=<ds> python check_layers.py (for diving48 and ssv2)"
fi
