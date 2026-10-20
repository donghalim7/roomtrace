"""Call the running demo's /generate endpoint with a hand-drawn loop and save base/A/B plus a zoomed crop.
Usage: ROOMTRACE_AUTH=user:password python tools/api_check.py NAME OBJ WORDS x1 y1 x2 y2 [URL]
(loop ellipse in 1024x576 pixels; URL defaults to http://localhost:7860)
"""
import os, shutil, sys
from pathlib import Path
from PIL import Image, ImageDraw
from gradio_client import Client, handle_file

name, obj, words = sys.argv[1:4]
x1, y1, x2, y2 = map(int, sys.argv[4:8])
ROOT = Path(__file__).resolve().parents[1]
URL = sys.argv[8] if len(sys.argv) > 8 else "http://localhost:7860"
D = ROOT / "outputs" / "api_checks" / name; D.mkdir(parents=True, exist_ok=True)
room = Image.open(ROOT / "assets" / "room.jpg").convert("RGB").resize((1024, 576)); room.save(D / "base.png")
layer = Image.new("RGBA", (1024, 576), (0, 0, 0, 0))
ImageDraw.Draw(layer).ellipse([x1, y1, x2, y2], outline=(229, 72, 77, 255), width=8)
layer.save(D / "layer.png")
auth = tuple(os.environ["ROOMTRACE_AUTH"].split(":", 1)) if os.environ.get("ROOMTRACE_AUTH") else None
c = Client(URL, auth=auth, verbose=False)
a, b, info = c.predict({"background": handle_file(str(D / "base.png")), "layers": [handle_file(str(D / "layer.png"))],
                        "composite": None, "id": None}, obj, "(nothing specific)", words, api_name="/generate")
shutil.copy(a, D / "A.png"); shutil.copy(b, D / "B.png"); print(info)
pad = 2 * max(x2 - x1, y2 - y1)
crop = (max(0, x1 - pad), max(0, y1 - pad), min(1024, x2 + pad), min(576, y2 + pad))
ims = [Image.open(D / n).convert("RGB").resize((1024, 576)).crop(crop) for n in ("base.png", "A.png", "B.png")]
w, h = ims[0].size; k = 400 / h
g = Image.new("RGB", (int(w * k) * 3 + 20, 400), "white")
for i, im in enumerate(ims):
    g.paste(im.resize((int(w * k), 400)), (i * (int(w * k) + 10), 0))
g.save(D / "zoom.png"); print(D / "zoom.png")
