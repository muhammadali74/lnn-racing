#!/usr/bin/env bash
# E2 racing go/no-go gate (PLAN_E2_racing.md §5): distill MLP / 10-frame MLP / GRU students from one teacher,
# in parallel, then evaluate them and the teacher on held-out tracks.
#   Usage: scripts/run_racing_gate.sh <teacher_checkpoint> [seed] [iters]
set -uo pipefail
TEACHER=$1; SEED=${2:-0}; ITERS=${3:-1000}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
source ~/miniforge3/etc/profile.d/conda.sh && conda activate lnn
VARIANTS="${VARIANTS:-mlp mlp_hist gru}"
EXP="${EXP:-racing_gate}"
mkdir -p logs/train
for v in $VARIANTS; do
  python scripts/train_racing.py student --variant "$v" --seed "$SEED" --iters "$ITERS" --teacher "$TEACHER" \
    --experiment "$EXP" > "logs/train/${EXP}_${v}_s${SEED}.log" 2>&1 &
  sleep 20
done
wait
echo "[gate] training done $(date +%T)"
python scripts/eval_racing.py --run "$(dirname "$TEACHER")" > "logs/train/${EXP}_eval_teacher.log" 2>&1
grep eval_racing "logs/train/${EXP}_eval_teacher.log"
for v in $VARIANTS; do
  R=$(ls -td logs/rsl_rl/"$EXP"/20??-??-??_??-??-??_"$v"/ 2>/dev/null | while read d; do
        grep -qx "seed: $SEED" "$d/params/agent.yaml" 2>/dev/null && echo "$d"; done | head -1)
  [ -z "$R" ] && { echo "[gate] no run for $v"; continue; }
  python scripts/eval_racing.py --run "$R" > "logs/train/${EXP}_eval_${v}_s${SEED}.log" 2>&1
  grep eval_racing "logs/train/${EXP}_eval_${v}_s${SEED}.log"
done
echo "[gate] done $(date +%T)"
