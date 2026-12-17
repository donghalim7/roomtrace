"""End-to-end check of the running demo in a headless browser: box an object (two clicks), generate A/B, pick one.

Examples (demo on localhost:7860, password in ROOMTRACE_AUTH="user:password"):
  python tools/e2e_demo.py --obj chair --chip "looks too heavy"
  python tools/e2e_demo.py --obj lamp --words "want a bigger lamp" --loop 487 232 30 45
"""
import argparse, os, re, time
from pathlib import Path
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:7860")
ap.add_argument("--obj", default="chair")
ap.add_argument("--chip", default=None, help="one of the complaint chips, e.g. 'looks too heavy'")
ap.add_argument("--words", default="", help="free-text complaint")
ap.add_argument("--loop", type=float, nargs=4, default=[500, 345, 55, 75], metavar=("CX", "CY", "RX", "RY"),
                help="box centre and half-size, in 1024x576 image pixels")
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
    room = page.locator("img[src*='gradio_api/file']").first
    room.wait_for(timeout=60_000)
    time.sleep(4)
    # click two opposite corners of the box around the object
    cx, cy, rx, ry = args.loop
    for x, y in ((cx - rx, cy - ry), (cx + rx, cy + ry)):
        bb = room.bounding_box()
        page.mouse.click(bb["x"] + x / 1024 * bb["width"], bb["y"] + y / 576 * bb["height"])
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
