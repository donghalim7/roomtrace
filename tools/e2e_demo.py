"""End-to-end check of the running demo in a headless browser: circle an object, generate A/B, pick one.

Examples (demo on localhost:7860, password in ROOMTRACE_AUTH="user:password"):
  python tools/e2e_demo.py --obj chair --chip "looks too heavy"
  python tools/e2e_demo.py --obj lamp --words "want a bigger lamp" --loop 487 232 30 45
"""
import argparse, math, os, re, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:7860")
ap.add_argument("--obj", default="chair")
ap.add_argument("--chip", default=None, help="one of the complaint chips, e.g. 'looks too heavy'")
ap.add_argument("--words", default="", help="free-text complaint")
ap.add_argument("--loop", type=float, nargs=4, default=[500, 345, 55, 75], metavar=("CX", "CY", "RX", "RY"),
                help="ellipse to draw, in 1024x576 image pixels")
ap.add_argument("--choose", default="A", choices=["A", "B"])
args = ap.parse_args()
OUT = Path(__file__).resolve().parents[1] / "outputs" / "e2e"; OUT.mkdir(parents=True, exist_ok=True)
tag = OUT / args.obj

with sync_playwright() as p:
    b = p.chromium.launch(channel="chromium")
    page = b.new_page(viewport={"width": 1400, "height": 1700})
    page.goto(args.url, wait_until="domcontentloaded", timeout=60_000)
    if os.environ.get("ROOMTRACE_AUTH"):
        user, pw = os.environ["ROOMTRACE_AUTH"].split(":", 1)
        page.get_by_label("username").fill(user)
        page.get_by_label("password").fill(pw)
        page.get_by_role("button", name="Login").click()
    page.locator("canvas").first.wait_for()
    time.sleep(4)
    # the editor canvas is the largest <canvas>; drag a rough loop around the object
    cands = [c for c in (el.bounding_box() for el in page.locator("canvas").all()) if c]
    bb = max(cands, key=lambda r: r["width"] * r["height"])
    cx, cy, rx, ry = args.loop[0] / 1024, args.loop[1] / 576, args.loop[2] / 1024, args.loop[3] / 576
    pts = [(cx + rx * math.cos(t / 24 * 2 * math.pi), cy + ry * math.sin(t / 24 * 2 * math.pi)) for t in range(25)]
    page.mouse.move(bb["x"] + pts[0][0] * bb["width"], bb["y"] + pts[0][1] * bb["height"])
    page.mouse.down()
    for fx, fy in pts[1:]:
        page.mouse.move(bb["x"] + fx * bb["width"], bb["y"] + fy * bb["height"], steps=3)
    page.mouse.up()
    time.sleep(1.5)
    page.get_by_label("Object in the box").fill(args.obj)
    if args.chip:
        page.get_by_label(args.chip).check()
    if args.words:
        page.get_by_label("…or in your own words (optional)").fill(args.words)
    page.screenshot(path=f"{tag}_1_mark.png", full_page=True)
    t = time.time()
    page.get_by_role("button", name="Generate A / B").click()
    page.get_by_text(re.compile(rf"(for|of) the {args.obj}\b")).wait_for(timeout=300_000)
    print(f"A/B generated in {time.time() - t:.0f}s", flush=True)
    time.sleep(2)
    page.screenshot(path=f"{tag}_2_pair.png", full_page=True)
    t = time.time()
    page.get_by_role("button", name=f"I prefer {args.choose}").click()
    rec = page.get_by_text(f"Recorded: {args.obj}")
    rec.wait_for(timeout=120_000)
    print(f"choice recorded in {time.time() - t:.0f}s:", rec.inner_text(), flush=True)
    time.sleep(2)
    page.screenshot(path=f"{tag}_3_profile.png", full_page=True)
    b.close()
