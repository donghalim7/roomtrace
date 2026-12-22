# Sourced by the sbatch scripts in this folder (inside the job, on the GPU node).
# Python env: conda env "roomtrace" (README Setup), or set ROOMTRACE_PYTHON to another interpreter.
set -uo pipefail
ROOT="${ROOMTRACE_ROOT:?submit through scripts/slurm/submit.sh}"
cd "$ROOT" || exit 1

if [ -z "${ROOMTRACE_PYTHON:-}" ]; then
  set +u   # conda activate scripts read unset variables
  # shellcheck disable=SC1091
  . "$HOME/miniconda3/etc/profile.d/conda.sh"
  if ! conda env list | grep -qE '^roomtrace\s'; then
    # first job builds the env (README Setup); a lock keeps two jobs from building it at once
    LOCK="$HOME/miniconda3/envs/.roomtrace.lock"
    if mkdir "$LOCK" 2>/dev/null; then
      echo "[env] creating conda env roomtrace  $(date +%T)"
      { conda create -n roomtrace python=3.11 -y \
        && conda run -n roomtrace pip install -r "$ROOT/requirements.txt"; } || { rmdir "$LOCK"; echo "FATAL env build failed"; exit 1; }
      rmdir "$LOCK"; echo "[env] env ready  $(date +%T)"
    else
      echo "[env] another job is building roomtrace; waiting"; while [ -d "$LOCK" ]; do sleep 30; done
    fi
  fi
  conda activate roomtrace || { echo "FATAL conda env 'roomtrace' missing (see README Setup)"; exit 1; }
  ROOMTRACE_PYTHON="$(command -v python)"
  # re-sync when requirements.txt changed since the env was last synced
  MARK="$CONDA_PREFIX/.roomtrace_requirements.sha"; SHA="$(sha256sum "$ROOT/requirements.txt" | cut -c1-64)"
  if [ "$(cat "$MARK" 2>/dev/null)" != "$SHA" ]; then
    echo "[env] syncing requirements.txt"
    pip install -q -r "$ROOT/requirements.txt" || { echo "FATAL pip install failed"; exit 1; }
    echo "$SHA" > "$MARK"
  fi
  set -u
fi
export ROOMTRACE_PYTHON

# Gated models (FLUX 3 Klein): token from file, never printed. Do not set HF_HUB_OFFLINE.
HF_TOKEN_FILE="${HF_TOKEN_FILE:-$HOME/.cache/huggingface/token}"   # override: HF_TOKEN_FILE=/path/to/token
# another account must bring its own token (FLUX licence accepted on that HF account), never borrow this default
[ -O "$HF_TOKEN_FILE" ] || { echo "FATAL $HF_TOKEN_FILE is not yours: set HF_TOKEN_FILE to your own token file"; exit 1; }
[ -r "$HF_TOKEN_FILE" ] || { echo "FATAL HF token file not readable: HF_TOKEN_FILE"; exit 1; }
HF_TOKEN="$(tr -d '[:space:]' < "$HF_TOKEN_FILE")"; export HF_TOKEN
unset HF_HUB_OFFLINE
export PYTHONUNBUFFERED=1

echo "[env] job=${SLURM_JOB_ID:-?} node=$(hostname) python=$ROOMTRACE_PYTHON"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
