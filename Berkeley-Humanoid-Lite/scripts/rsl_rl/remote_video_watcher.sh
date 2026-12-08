#!/usr/bin/env bash
# Training runs on vserver without rendering (its RTX renderer crashes in rtx.scenedb).
# This watcher pulls checkpoints from vserver and records play videos locally.
#   usage: scripts/rsl_rl/remote_video_watcher.sh <run_dir_name> [every=500] [last=9999]
set -u
RUN=$1; EVERY=${2:-500}; LAST=${3:-9999}
REMOTE=compu@121.162.150.244
RDIR=kowook/bhl/logs/rsl_rl/humanoid_legs_delay/$RUN
cd "$(dirname "$0")/../.."
LDIR=logs/rsl_rl/humanoid_legs_delay/$RUN
OUT=$LDIR/videos/progress
PY=/home/wook/miniconda3/envs/isaacsim/bin/python
export OMNI_KIT_ACCEPT_EULA=YES
mkdir -p "$OUT"

while true; do
  rsync -az --include 'model_*.pt' --include 'params/***' --include '*.yaml' --exclude '*' \
    "$REMOTE:$RDIR/" "$LDIR/" 2>/dev/null
  for f in $(ls "$LDIR"/model_*.pt 2>/dev/null | sort -V); do
    n=$(basename "$f" .pt); n=${n#model_}
    if [ $((n % EVERY)) -ne 0 ] && [ "$n" -ne "$LAST" ]; then continue; fi
    [ -f "$OUT/model_$n.mp4" ] && continue
    echo "[$(date +%T)] recording model_$n"
    rm -rf "$LDIR/videos/play"
    $PY scripts/rsl_rl/play.py --task Velocity-Berkeley-Humanoid-Lite-Legs-Delay-v0 --num_envs 16 --headless \
      --video --video_length 250 --load_run "$RUN" --checkpoint "model_$n.pt" > "$OUT/play_$n.log" 2>&1
    v=$(ls "$LDIR"/videos/play/*.mp4 2>/dev/null | head -1)
    if [ -n "$v" ]; then mv "$v" "$OUT/model_$n.mp4"; rm -f "$OUT/play_$n.log"; else echo "  failed, see $OUT/play_$n.log"; fi
  done
  [ -f "$OUT/model_$LAST.mp4" ] && { echo "done"; exit 0; }
  sleep 600
done
