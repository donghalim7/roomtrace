"""Blind final-room pick for a simulated pilot participant: put the two final rooms side by side in random order,
unlabeled, and keep the key in a separate file (the participant reads only the image).
Usage: python experiments/pilot_sim/blind_pair.py <study_log_dir> <participant> <out_dir>
"""
import json, random, sys
from pathlib import Path
from PIL import Image

logs, pid, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
rooms = {c: Image.open(logs / f"{c}_{pid}_final.png").convert("RGB").resize((1024, 576)) for c in ("baseline", "roomtrace")}
order = random.Random(pid).sample(["baseline", "roomtrace"], 2)
g = Image.new("RGB", (2 * 1024 + 24, 576), "white")
for i, c in enumerate(order):
    g.paste(rooms[c], (i * (1024 + 24), 0))
out.mkdir(parents=True, exist_ok=True)
g.save(out / "blind_pair.png")
(out.parent / f".{pid}_blind_key.json").write_text(json.dumps({"left": order[0], "right": order[1]}))
print(out / "blind_pair.png")
