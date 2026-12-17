"""Capture clean, high-DPI screenshots of the running demo (two real rounds).
Usage: python tools/capture_demo.py URL user:password"""
import math, re, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

URL, AUTH = sys.argv[1], sys.argv[2]
OUT = Path(__file__).resolve().parents[1] / "outputs" / "captures"; OUT.mkdir(parents=True, exist_ok=True)


def editor_box(page):
    cands = [c for c in (el.bounding_box() for el in page.locator("canvas").all()) if c]
    return max(cands, key=lambda r: r["width"] * r["height"])


def loop(page, cx, cy, rx, ry):
    bb = editor_box(page)
    pts = [(cx + rx * math.cos(t / 28 * 2 * math.pi), cy + ry * math.sin(t / 28 * 2 * math.pi)) for t in range(30)]
    page.mouse.move(bb["x"] + pts[0][0] / 1024 * bb["width"], bb["y"] + pts[0][1] / 576 * bb["height"])
    page.mouse.down()
    for x, y in pts[1:]:
        page.mouse.move(bb["x"] + x / 1024 * bb["width"], bb["y"] + y / 576 * bb["height"], steps=3)
    page.mouse.up()
    time.sleep(1.5)


def shot(page, name, el_boxes, pad=10):
    x1 = min(b["x"] for b in el_boxes) - pad; y1 = min(b["y"] for b in el_boxes) - pad
    x2 = max(b["x"] + b["width"] for b in el_boxes) + pad; y2 = max(b["y"] + b["height"] for b in el_boxes) + pad
    page.screenshot(path=str(OUT / f"{name}.png"), clip={"x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1})


def run_round(page, tag, obj, words, chip, loop_args, choose):
    time.sleep(2)
    page.get_by_text(re.compile("processing")).first.wait_for(state="hidden", timeout=120_000)
    time.sleep(2)
    loop(page, *loop_args)
    page.get_by_label("Object in the box").fill(obj)
    if chip:
        page.get_by_label(chip).check()
    page.get_by_label("…or in your own words (optional)").fill(words)
    # step 1: the marked room and the inputs
    ed = page.locator("canvas").all()
    shot(page, f"{tag}_1_mark", [editor_box(page), page.get_by_label("Object in the box").bounding_box(),
                                 page.get_by_text("What bothers you about it?").bounding_box(),
                                 page.get_by_label("…or in your own words (optional)").bounding_box()])
    t = time.time()
    page.get_by_role("button", name="Generate A / B").click()
    info = page.get_by_text(re.compile(rf"(for|of) the {obj}\b"))
    info.wait_for(timeout=300_000)
    print(tag, "generated in", round(time.time() - t), "s:", info.inner_text(), flush=True)
    time.sleep(3)
    imgs = [b for b in (i.bounding_box() for i in page.locator("img").all()) if b and b["width"] > 300]
    ab = sorted(imgs, key=lambda b: (b["y"], b["x"]))[-2:]
    shot(page, f"{tag}_2_pair", [info.bounding_box()] + ab)
    page.get_by_role("button", name=f"I prefer {choose}").click()
    rec = page.get_by_text(f"Recorded: {obj}")
    rec.wait_for(timeout=120_000)
    time.sleep(3)
    print(tag, rec.inner_text(), flush=True)
    shot(page, f"{tag}_3_profile", [page.locator("table").first.bounding_box(), rec.bounding_box()])


with sync_playwright() as p:
    b = p.chromium.launch(channel="chromium")
    page = b.new_page(viewport={"width": 1400, "height": 1800}, device_scale_factor=2)
    page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
    user, pw = AUTH.split(":", 1)
    page.get_by_label("username").fill(user); page.get_by_label("password").fill(pw)
    page.get_by_role("button", name="Login").click()
    page.locator("canvas").first.wait_for(); time.sleep(4)
    run_round(page, "r1_lamp", "lamp", "want a bigger lamp", None, (487, 232, 32, 48), "A")
    page.locator("canvas").first.wait_for(); time.sleep(3)
    run_round(page, "r2_chair", "chair", "", "looks too heavy", (500, 345, 58, 78), "A")
    page.screenshot(path=str(OUT / "full_page.png"), full_page=True)
    b.close()
