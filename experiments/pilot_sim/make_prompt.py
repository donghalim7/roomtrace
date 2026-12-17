"""Fill brief.md for one simulated participant.
Usage: python experiments/pilot_sim/make_prompt.py P01 <driver_port> <study_url> <study_log_dir> [gens] [run] > prompt.md
  gens: generations per tool (default 4 = first + 3 revisions); run: output folder outputs/<run>/ (default pilot_sim)
  and suffix for the participant id in the server logs when run != pilot_sim, so runs never mix.
  study_url: the --study server, e.g. http://worker-node107:7860; study_log_dir: the "[study] logs:" path it printed.
"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
pid, port, url, logdir = sys.argv[1:5]
gens = int(sys.argv[5]) if len(sys.argv) > 5 else 4
run = sys.argv[6] if len(sys.argv) > 6 else "pilot_sim"
persona_id = pid
if run != "pilot_sim":
    pid = f"{pid}{run.replace('pilot_sim', '').replace('_', '')}"   # e.g. P02g1
py = sys.executable
p = {x["id"]: x for x in json.loads((R / "experiments/pilot_sim/personas.json").read_text())}[persona_id]
out = R / "outputs" / run / pid
out.mkdir(parents=True, exist_ok=True)
print((R / "experiments/pilot_sim/brief.md").read_text().format(
    persona=p["persona"], ai_use=p["ai_use"], first=p["first"], second="B" if p["first"] == "A" else "A",
    room_A=p["room_A"], room_B=p["room_B"], root=R, port=port, py=py, url=url, out=out, pid=pid, logdir=logdir,
    gens_text="1 generation (one edit, no revisions)" if gens == 1 else f"{gens} generations (the first one plus {gens - 1} revisions)",
    do=f"SIM_PORT={port} {py} {R}/tools/sim_driver.py do"))
