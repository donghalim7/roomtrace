"""Fill brief.md for one simulated participant.
Usage: python experiments/pilot_sim/make_prompt.py P01 <driver_port> <study_url> <study_log_dir> > prompt.md
  study_url: the --study server, e.g. http://worker-node107:7860; study_log_dir: the "[study] logs:" path it printed.
"""
import json, sys
from pathlib import Path

R = Path(__file__).resolve().parents[2]
pid, port, url, logdir = sys.argv[1:5]
py = sys.executable
p = {x["id"]: x for x in json.loads((R / "experiments/pilot_sim/personas.json").read_text())}[pid]
out = R / "outputs/pilot_sim" / pid
out.mkdir(parents=True, exist_ok=True)
print((R / "experiments/pilot_sim/brief.md").read_text().format(
    persona=p["persona"], ai_use=p["ai_use"], first=p["first"], second="B" if p["first"] == "A" else "A",
    room_A=p["room_A"], room_B=p["room_B"], root=R, port=port, py=py, url=url, out=out, pid=pid, logdir=logdir,
    do=f"SIM_PORT={port} {py} {R}/tools/sim_driver.py do"))
