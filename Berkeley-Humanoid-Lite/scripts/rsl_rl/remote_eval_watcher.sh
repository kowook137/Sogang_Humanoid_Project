#!/usr/bin/env bash
# Runs on the training server: evaluates every N-th checkpoint with fixed commands (eval_fixed_cmd.py)
#   usage: scripts/rsl_rl/remote_eval_watcher.sh <run_dir> [every=500] [last=9999] [device=cuda:1]
RUN=$1; EVERY=${2:-500}; LAST=${3:-9999}; DEV=${4:-cuda:1}
cd "$(dirname "$0")/../.."
D=logs/rsl_rl/${EXP:-humanoid_legs_delay}/$RUN; OUT=$D/eval_fixed_cmd.txt
export OMNI_KIT_ACCEPT_EULA=YES
while true; do
  for f in $(ls $D/model_*.pt 2>/dev/null | sort -V); do
    n=$(basename $f .pt); n=${n#model_}
    { [ $((n % EVERY)) -eq 0 ] || [ $n -eq $LAST ]; } || continue
    grep -q "model_$n.pt" $OUT 2>/dev/null && continue
    sleep 20   # let the checkpoint finish writing
    python scripts/rsl_rl/eval_fixed_cmd.py --task ${TASK:-Velocity-Berkeley-Humanoid-Lite-Legs-Delay-v0} --checkpoint $f --device $DEV --no_disturbance 2>&1 | grep -aA4 "^===" >> $OUT
  done
  grep -q "model_$LAST.pt" $OUT 2>/dev/null && exit 0
  sleep 120
done
