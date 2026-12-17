#!/bin/bash
# Submit RoomTrace jobs through bundle-sbatch (plain sbatch is rejected on kakao).
#   scripts/slurm/submit.sh [--premium] app [--share --auth user:password]   # 2 GPUs
#   scripts/slurm/submit.sh [--premium] exp [tests bbox pup qwen relight]   # 1 GPU (2 with relight)
# default partition debug (3 h, 4 GPUs/user); --premium: sjw_alinlab_premium (8 h here, limit 2 days)
# bundle-sbatch sets MODEL_OUTPUT_DIR itself (<bundle>/code-output) and rejects it if already set,
# forbids --output/--error (logs: <bundle>/logs/slurm.{out,err}) and wants short-free long options.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
partition=debug; time=03:00:00
if [ "${1:-}" = --premium ]; then partition=sjw_alinlab_premium; time=08:00:00; shift; fi
kind="${1:-}"; shift || true
case "$kind" in
  app) script=sbatch_app.sh; ngpu=2
       name=roomtrace_gradio_playground_flux3_klein_qwen35_two_gpu_demo ;;
  exp) script=sbatch_experiments.sh; ngpu=1
       name=roomtrace_feasibility_experiments_whole_region_profile_llm ;;
  *) sed -n 2,5p "$0"; exit 2 ;;
esac
[ "$kind" = exp ] && [[ " $* " == *" relight "* ]] && ngpu=2

# debug quota is 4 GPUs per user; warn if this job would have to wait.
[ "$partition" = debug ] && used=$(squeue -u "$USER" -h -p debug -t R,PD -O tres-alloc:200 2>/dev/null \
       | grep -oE 'gres/gpu=[0-9]+' | cut -d= -f2 | paste -sd+ | bc 2>/dev/null || true)
used=${used:-0}
if [ "$partition" = debug ] && [ $(( used + ngpu )) -gt 4 ]; then
  echo "[submit] warning: debug GPUs held/pending = $used, +$ngpu > 4 → this job will wait in queue"
fi

cd "$ROOT"
out=$(env -u MODEL_OUTPUT_DIR -u CODE_OUTPUT_DIR -u JOB_OUTPUT_BUNDLE_DIR -u OUTPUT_BUNDLE_ID \
      ROOMTRACE_ROOT="$ROOT" \
      bundle-sbatch --job-kind other --code-git-root "$ROOT" -- \
        --job-name="$name" --wckey=project-short-name:sub_wam \
        --partition="$partition" --time="$time" --gpus="$ngpu" -- \
        "./scripts/slurm/$script" "$@")
jid=$(printf '%s\n' "$out" | grep -oE '^[0-9]+' | tail -1)
[ -n "$jid" ] || { echo "[submit] could not read job id from: $out"; exit 1; }
log=$(scontrol show job "$jid" | grep -oE 'StdOut=[^ ]+' | cut -d= -f2)
echo "[submit] job $jid"
echo "[submit] log: $log"
squeue -j "$jid" -O JobID,WCKey,Partition,Name:70,State
