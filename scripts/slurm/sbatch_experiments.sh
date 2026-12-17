#!/bin/bash
# Feasibility experiments on 1 GPU, run in order (run_tests must precede profile_llm).
# Submit with:  scripts/slurm/submit.sh [--premium] exp [tests bbox pup qwen relight rooms]   (default: the first four)
# 'relight' (experiments/run_relight_shadow.py) loads the app's models on 2 GPUs; submit.sh then asks for 2.
# Results stay in repo outputs/ (later steps read them) and are copied to $MODEL_OUTPUT_DIR.
#SBATCH --nodes=1


. "$ROOMTRACE_ROOT/scripts/slurm/env.sh" || exit 1
STEPS=("$@"); [ ${#STEPS[@]} -eq 0 ] && STEPS=(tests bbox pup qwen)
copy_out() { [ -n "${MODEL_OUTPUT_DIR:-}" ] && [ -d outputs ] && cp -r outputs/. "$MODEL_OUTPUT_DIR/" && echo "[exp] copied outputs/ → $MODEL_OUTPUT_DIR"; }
for s in "${STEPS[@]}"; do
  case "$s" in
    tests) cmd=(experiments/run_tests.py) ;;
    bbox)  cmd=(experiments/run_bbox.py) ;;
    pup)   cmd=(experiments/run_profile_llm.py) ;;
    qwen)  cmd=(experiments/run_profile_llm.py Qwen/Qwen3.5-9B) ;;
    relight) cmd=(experiments/run_relight_shadow.py) ;;
    rooms) cmd=(tools/make_rooms.py) ;;
    *) echo "FATAL unknown step '$s' (tests|bbox|pup|qwen|relight|rooms)"; exit 2 ;;
  esac
  if [[ "$s" == pup || "$s" == qwen ]] && [ ! -d outputs/whole_image ]; then
    echo "FATAL step $s needs outputs/whole_image (run 'tests' first)"; exit 1
  fi
  echo "[exp] ===== $s: ${cmd[*]}  $(date +%T)"
  "$ROOMTRACE_PYTHON" "${cmd[@]}" || { rc=$?; echo "[exp] $s FAILED rc=$rc"; copy_out; exit "$rc"; }
done
copy_out
echo "[exp] done $(date +%T)"
