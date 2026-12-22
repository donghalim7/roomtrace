"""Record a demo video of a running RoomTrace app (real model), for slides.

A headless browser circles objects, types complaints, waits for the two options, picks one and shows the taste
profile. A visible cursor and a caption bar are drawn into the page. Generation waits are logged and later
shortened by tools/cut_demo.py (ffmpeg), with a caption saying so.

  ROOMTRACE_AUTH_FILE=auth.txt python tools/record_demo.py --url https://xxx.gradio.live --out outputs/demo_video
"""
import argparse, json, math, os, time
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--out", default="outputs/demo_video")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
W, H = 1440, 900

# Rounds on assets/room.jpg (1024x576 image pixels). chip = preset complaint, words = typed complaint.
ROUNDS = [
    {"box": (440, 262, 560, 425), "obj": "chair", "chip": "looks too heavy", "words": "",
     "caption": "Circle an object, name it, say what bothers you"},
    {"box": (600, 285, 1010, 540), "obj": "bed", "chip": "", "words": "the green throw feels a bit gloomy",
     "caption": "Or say it in your own words, however vague"},
]

OVERLAY = """
(() => {
  const add = () => {
    if (!document.body || document.getElementById('demo-cursor')) return;
    const c = document.createElement('div'); c.id = 'demo-cursor';
    Object.assign(c.style, {position: 'fixed', left: '-50px', top: '-50px', width: '22px', height: '22px',
      borderRadius: '50%', background: 'rgba(229,72,77,0.35)', border: '2px solid #E5484D', zIndex: 99999,
      pointerEvents: 'none', transform: 'translate(-50%,-50%)', transition: 'width .1s, height .1s'});
    const cap = document.createElement('div'); cap.id = 'demo-caption';
    Object.assign(cap.style, {position: 'fixed', left: '50%', top: '14px', transform: 'translateX(-50%)',
      background: 'rgba(10,37,64,0.88)', color: '#fff', font: '600 26px system-ui, sans-serif',
      padding: '12px 26px', borderRadius: '14px', zIndex: 99998, pointerEvents: 'none', maxWidth: '85%',
      textAlign: 'center', opacity: 0, transition: 'opacity .3s'});
    document.body.append(c, cap);
    addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    addEventListener('mousedown', () => { c.style.width = c.style.height = '30px'; }, true);
    addEventListener('mouseup', () => { c.style.width = c.style.height = '22px'; }, true);
  };
  window.demoCaption = (t) => { add(); const cap = document.getElementById('demo-caption');
    cap.textContent = t || ''; cap.style.opacity = t ? 1 : 0; };
  document.addEventListener('DOMContentLoaded', add); setInterval(add, 500);
})();
"""


def main():
    auth = open(os.environ["ROOMTRACE_AUTH_FILE"]).read().strip() if os.environ.get("ROOMTRACE_AUTH_FILE") else None
    events = []
    with sync_playwright() as pw:
        br = pw.chromium.launch(channel="chromium")
        ctx = br.new_context(viewport={"width": W, "height": H}, record_video_dir=str(OUT / "raw"),
                             record_video_size={"width": W, "height": H})
        ctx.add_init_script(OVERLAY)
        page = ctx.new_page()
        t0 = time.time()
        mark = lambda kind, **kw: events.append({"t": round(time.time() - t0, 2), "kind": kind, **kw})
        cap = lambda text: page.evaluate("t => window.demoCaption && window.demoCaption(t)", text)
        mouse = {"x": W / 2, "y": H / 2}

        def move(x, y, steps=25):
            page.mouse.move(x, y, steps=steps); mouse.update(x=x, y=y)

        def click(loc):
            loc.scroll_into_view_if_needed()
            bb = loc.bounding_box(); move(bb["x"] + bb["width"] / 2, bb["y"] + bb["height"] / 2)
            page.wait_for_timeout(250); loc.click()

        def scroll_to(y):
            page.evaluate("y => window.scrollTo({top: y, behavior: 'smooth'})", y); page.wait_for_timeout(1200)

        page.goto(args.url, wait_until="domcontentloaded", timeout=90_000)
        if auth:   # the login form renders after DOMContentLoaded
            page.get_by_label("username").wait_for(timeout=60_000)
            u, p = auth.split(":", 1)
            page.get_by_label("username").fill(u); page.get_by_label("password").fill(p)
            page.get_by_role("button", name="Login").click()
        page.locator("#room img").first.wait_for(timeout=90_000)
        page.wait_for_timeout(2500)
        mark("ready")
        cap("RoomTrace: find your taste by choosing, not describing"); page.wait_for_timeout(3000)

        for k, r in enumerate(ROUNDS, 1):
            scroll_to(0)
            cap(r["caption"]); page.wait_for_timeout(800)
            page.evaluate("window.rtClear && window.rtClear()")
            cv = page.locator("#room canvas.rt-draw"); bb = cv.bounding_box()
            sx, sy = bb["width"] / 1024, bb["height"] / 576
            x1, y1, x2, y2 = r["box"]; cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
            pts = [(bb["x"] + (cx + rx * math.cos(-math.pi / 2 + t / 36 * 2 * math.pi)) * sx,
                    bb["y"] + (cy + ry * math.sin(-math.pi / 2 + t / 36 * 2 * math.pi)) * sy) for t in range(38)]
            move(*pts[0]); page.mouse.down()
            for x, y in pts[1:]:
                move(x, y, steps=2); page.wait_for_timeout(15)
            page.mouse.up(); page.wait_for_timeout(600)
            box = page.get_by_label("Object in the box"); click(box); box.fill("")
            box.press_sequentially(r["obj"], delay=90)
            if r["chip"]:
                click(page.get_by_label(r["chip"], exact=True))
            if r["words"]:
                t = page.get_by_placeholder("e.g. it feels cramped"); click(t); t.fill("")
                t.press_sequentially(r["words"], delay=55)
            page.wait_for_timeout(700)
            gen = page.get_by_role("button", name="Generate A / B")
            click(gen)
            mark("wait_start", round=k)
            cap("Generating two options, each changing one attribute…")
            info = page.locator("p, span").filter(has_text=f"the {r['obj']}")
            t = time.time()
            while time.time() - t < 400:
                txt = page.locator("body").inner_text()
                if ("Two readings of" in txt or "This round varies" in txt) and f"the {r['obj']}" in txt \
                        and page.locator("img[alt]").count() >= 0 and _pair_ready(page):
                    break
                page.wait_for_timeout(500)
            page.wait_for_timeout(1200)
            mark("wait_end", round=k)
            # pick the option that changed the circled region more (a visible example for the video)
            base = _img(page, page.locator("#room img").first)
            opts = [o for o in (_pair_imgs(page))]
            diffs = [float(np.abs(np.asarray(o.resize((1024, 576)), np.float32)
                                  - np.asarray(base.resize((1024, 576)), np.float32))[y1:y2, x1:x2].mean()) for o in opts]
            pick = "A" if diffs[0] >= diffs[1] else "B"
            cap("Two readings side by side: pick the one that feels right")
            A = page.get_by_role("button", name="I prefer A")
            A.scroll_into_view_if_needed(); page.wait_for_timeout(300)
            y_pair = page.evaluate("() => window.scrollY")
            scroll_to(max(0, y_pair - 560)); page.wait_for_timeout(4000)
            click(page.get_by_role("button", name=f"I prefer {pick}"))
            page.get_by_text("Recorded:").first.wait_for(timeout=120_000)
            mark("chosen", round=k, pick=pick, diffs=diffs)
            scroll_to(0)
            cap("The room updates, and the choice becomes part of your taste profile"); page.wait_for_timeout(4500)

        cap("Every choice is kept as an editable taste profile, with the evidence"); page.wait_for_timeout(4000)
        cap(""); page.wait_for_timeout(800)
        mark("end")
        video = page.video.path()
        ctx.close(); br.close()
    (OUT / "events.json").write_text(json.dumps({"video": str(video), "events": events}, indent=1))
    print(json.dumps({"video": str(video), "events": events}))


def _img(page, loc):
    src = loc.get_attribute("src")
    return Image.open(BytesIO(page.context.request.get(page.url.split("?")[0].rstrip("/") + "/" + src.lstrip("/")
                                                       if not src.startswith("http") else src).body())).convert("RGB")


def _pair_locs(page):
    return [page.locator(".block").filter(has_text=lab).locator("img").last for lab in ("A", "B")]


def _pair_ready(page):
    try:
        return len(_pair_imgs(page, check=True)) == 2
    except Exception:
        return False


def _pair_imgs(page, check=False):
    # the two result images are the last two non-room images on the page
    imgs = [i for i in page.locator("img").all() if (i.get_attribute("src") or "").find("gradio_api/file") >= 0]
    room = page.locator("#room img").first.get_attribute("src")
    imgs = [i for i in imgs if i.get_attribute("src") != room]
    if len(imgs) < 2:
        if check:
            return []
        raise RuntimeError("pair not found")
    return imgs[-2:] if check else [_img(page, i) for i in imgs[-2:]]


if __name__ == "__main__":
    main()
