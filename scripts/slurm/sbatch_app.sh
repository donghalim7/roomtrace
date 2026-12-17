#!/bin/bash
# RoomTrace Gradio playground on 2 GPUs (FLUX on cuda:0, pup + Qwen3.5-9B on cuda:1).
# Submit with:  scripts/slurm/submit.sh app [--share --auth user:password]
# Holds 2 of the 4 debug GPUs for up to 3 h; scancel when done.
# job-name/partition/wckey/time are passed by submit.sh (bundle-sbatch wants them on the CLI).
#SBATCH --nodes=1


. "$ROOMTRACE_ROOT/scripts/slurm/env.sh" || exit 1
PORT="${ROOMTRACE_PORT:-7860}"
echo "[app] after 'Running on', from the login node:  ssh -N -L $PORT:$(hostname):$PORT <login-node>  → http://localhost:$PORT"
# ROOMTRACE_AUTH=user:password (env, not argv, so it does not show in scontrol) adds --auth
AUTH=(); [ -n "${ROOMTRACE_AUTH:-}" ] && AUTH=(--auth "$ROOMTRACE_AUTH")
# --study needs the study rooms; make candidates first if they are missing (FLUX loads once more, ~5 min),
# and use seed 11 until someone picks better ones (rooms are read at page load, so swapping needs no restart)
if [[ " $* " == *" --study "* ]] && [ ! -f assets/room2.jpg ]; then
  "$ROOMTRACE_PYTHON" tools/make_rooms.py && for r in room2 practice; do
    "$ROOMTRACE_PYTHON" -c "from PIL import Image; Image.open('outputs/rooms/${r}_s11.png').convert('RGB').save('assets/$r.jpg', quality=95)"
  done
fi
exec "$ROOMTRACE_PYTHON" app/app.py --port "$PORT" "${AUTH[@]}" "$@"
