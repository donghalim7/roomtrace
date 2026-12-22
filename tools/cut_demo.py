"""Turn the raw recording from tools/record_demo.py into a slide-ready MP4 (H.264, 1920x1080).

Drops everything before the page was ready (login), plays each generation wait at high speed so it lasts
WAIT_S seconds (the page caption says it is generating), keeps the rest at normal speed.
  python tools/cut_demo.py outputs/demo_video [target_s]   → outputs/demo_video/roomtrace_demo[_<target>s].mp4
With target_s, waits last 1.5 s each and everything else is sped up evenly so the video lasts target_s.
"""
import json, subprocess, sys
from pathlib import Path

WAIT_S = 2.5
d = Path(sys.argv[1])
target = float(sys.argv[2]) if len(sys.argv) > 2 else None
if target:
    WAIT_S = 1.5
meta = json.loads((d / "events.json").read_text())
ev = meta["events"]
t = {e["kind"]: e["t"] for e in ev if e["kind"] in ("ready", "end")}
waits = [(s["t"], e["t"]) for s, e in zip([x for x in ev if x["kind"] == "wait_start"],
                                          [x for x in ev if x["kind"] == "wait_end"])]
segs, cur = [], t["ready"]
for a, b in waits:
    segs.append((cur, a, 1.0)); segs.append((a, b, (b - a) / WAIT_S)); cur = b
segs.append((cur, t["end"], 1.0))
if target:
    normal = sum(b - a for a, b, sp in segs if sp == 1.0)
    k = normal / (target - WAIT_S * len(waits))
    segs = [(a, b, k if sp == 1.0 else sp) for a, b, sp in segs]
parts, labels = [], []
for i, (a, b, speed) in enumerate(segs):
    parts.append(f"[0:v]trim=start={a}:end={b},setpts=(PTS-STARTPTS)/{speed:.4f}[v{i}]")
    labels.append(f"[v{i}]")
fc = ";".join(parts) + ";" + "".join(labels) + f"concat=n={len(segs)}:v=1:a=0,fps=30," \
     "scale=1728:1080:flags=lanczos,pad=1920:1080:(ow-iw)/2:0:color=white[out]"
out = d / (f"roomtrace_demo_{target:.0f}s.mp4" if target else "roomtrace_demo.mp4")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", meta["video"], "-filter_complex", fc, "-map", "[out]",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(out)], check=True)
dur = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
                     capture_output=True, text=True).stdout.strip()
print(out, f"{float(dur):.1f} s")
