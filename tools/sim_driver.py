"""Drive the study server (app.py --study) in a headless browser, one command at a time, for simulated pilot
participants (LLM agents). The browser stays open in a small local daemon so the Gradio session survives between
commands; every command saves a screenshot and the relevant images, and prints a short JSON result.

  python tools/sim_driver.py serve --url http://worker-nodeX:7860 --out outputs/pilot/P01 [--port 8765] &
  python tools/sim_driver.py do open tool=b room=room2 p=P01
  python tools/sim_driver.py do circle x1=440 y1=260 x2=560 y2=430          # box in 1024x576 room pixels; drawn as a loop
  python tools/sim_driver.py do generate obj=chair words="looks too heavy"   # Tool B
  python tools/sim_driver.py do choose which=1 note="..."                    # Tool B: 1 | 2 | N (neither)
  python tools/sim_driver.py do instruct text="make the chair lighter"       # Tool A
  python tools/sim_driver.py do keep n=1 | discard | undo                    # Tool A
  python tools/sim_driver.py do look                                         # current room, page text
  python tools/sim_driver.py do quit
"""
import json, math, os, re, sys, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def client(port, cmd, kv):
    q = urllib.parse.urlencode(dict(a.split("=", 1) for a in kv))
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/{cmd}?{q}", timeout=900) as r:
        print(r.read().decode())


def serve(url, out, port):
    from playwright.sync_api import sync_playwright
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    pw = sync_playwright().start()
    br = pw.chromium.launch(channel="chromium")
    page = br.new_page(viewport={"width": 1400, "height": 1600})
    st = {"n": 0, "tool": None}

    def log(rec):
        with open(out / "actions.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time(), 2), **rec}, ensure_ascii=False) + "\n")

    def shot(tag):
        st["n"] += 1
        p = out / f"{st['n']:03d}_{st['tool']}_{tag}.png"
        page.screenshot(path=str(p), full_page=True)
        return str(p)

    def save_img(elem, tag):
        loc = page.locator(f"#{elem} img")
        if loc.count() == 0:
            return None
        src = loc.first.get_attribute("src")
        if not src:
            return None
        body = page.context.request.get(urllib.parse.urljoin(page.url, src)).body()
        p = out / f"{st['n']:03d}_{st['tool']}_{tag}.png"
        p.write_bytes(body)
        return str(p)

    def text(elem):
        loc = page.locator(f"#{elem}")
        return loc.first.inner_text().strip() if loc.count() else ""

    def toast():
        loc = page.locator(".toast-body")
        msg = " | ".join(t.strip() for t in loc.all_inner_texts() if t.strip()) if loc.count() else ""
        for b in page.locator(".toast-close").all():
            try:
                b.click(timeout=1000)
            except Exception:
                pass
        return msg

    def wait_change(elem, before, timeout=600, done=None):
        """Until the element's text changes to a finished message (matching `done`, if given) or an error toast."""
        t = time.time()
        while time.time() - t < timeout:
            err = page.locator(".toast-body")
            if err.count():
                return toast()
            cur = text(elem)
            busy = page.locator(f"#{elem} .pending, #{elem} .eta-bar").count() or "processing" in cur.lower()
            if cur and cur != before and not busy and (done is None or re.search(done, cur)):
                return None
            page.wait_for_timeout(500)
        return "timeout"

    def wait_imgs(elems, timeout=600):
        t = time.time()
        while time.time() - t < timeout:
            if page.locator(".toast-body").count():
                return toast()
            if all(page.locator(f"#{e} img").count() for e in elems):
                return None
            page.wait_for_timeout(500)
        return "timeout"

    def do(cmd, a):
        r = {"cmd": cmd}
        if cmd == "open":
            st["tool"] = a.get("tool", "b").lower()
            q = urllib.parse.urlencode({"room": a.get("room", "room"), "p": a.get("p", "anon")})
            page.goto(f"{url.rstrip('/')}/{st['tool']}/?{q}", wait_until="domcontentloaded", timeout=120_000)
            if os.environ.get("ROOMTRACE_AUTH") and page.get_by_label("username").count():
                u, pw_ = os.environ["ROOMTRACE_AUTH"].split(":", 1)
                page.get_by_label("username").fill(u); page.get_by_label("password").fill(pw_)
                page.get_by_role("button", name="Login").click()
            page.locator("#room img, #bview img").first.wait_for(timeout=120_000)
            page.wait_for_timeout(3000)
            r["room"] = save_img("room" if st["tool"] == "b" else "bview", "room")
        elif cmd == "circle":
            x1, y1, x2, y2 = (float(a[k]) for k in ("x1", "y1", "x2", "y2"))
            page.evaluate("window.rtClear && window.rtClear()")
            page.wait_for_timeout(300)
            bb = page.locator("#room canvas.rt-draw").bounding_box()
            cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
            pts = [(cx + rx * math.cos(t / 24 * 2 * math.pi), cy + ry * math.sin(t / 24 * 2 * math.pi)) for t in range(25)]
            sx, sy = bb["width"] / 1024, bb["height"] / 576
            page.mouse.move(bb["x"] + pts[0][0] * sx, bb["y"] + pts[0][1] * sy); page.mouse.down()
            for x, y in pts[1:]:
                page.mouse.move(bb["x"] + x * sx, bb["y"] + y * sy, steps=3)
            page.mouse.up(); page.wait_for_timeout(800)
        elif cmd == "generate":
            page.get_by_label("Object in the box").fill(a.get("obj", ""))
            chip = a.get("chip") or "(nothing specific)"
            page.get_by_label(chip, exact=True).check()
            page.get_by_placeholder("e.g. it feels cramped").fill(a.get("words", ""))
            before = text("info"); t = time.time()
            page.get_by_role("button", name="Generate two options").click()
            r["error"] = wait_change("info", before, done=r"(for|of) the ")
            r["wait_s"] = round(time.time() - t, 1)
            if not r["error"]:
                page.wait_for_timeout(1500)
                r["option1"], r["option2"] = save_img("img_a", "option1"), save_img("img_b", "option2")
            r["info"] = text("info")
        elif cmd == "choose":
            if a.get("note"):
                page.get_by_label("Anything else? (optional)").fill(a["note"])
            which = {"A": "1", "B": "2"}.get(a.get("which", "1").upper(), a.get("which", "1").upper())
            before = text("last")
            page.get_by_role("button", name={"1": "I prefer option 1", "2": "I prefer option 2"}.get(which, "Neither"), exact=True).click()
            r["error"] = wait_change("last", before, 120, done=r"^Recorded")
            page.wait_for_timeout(1500)
            r["recorded"] = text("last"); r["room"] = save_img("room", "room")
        elif cmd == "instruct":
            page.get_by_label("What should change?").fill(a.get("text", ""))
            before = text("binfo"); t = time.time()
            page.get_by_role("button", name="Generate", exact=True).click()
            r["error"] = wait_change("binfo", before, done=r"^Generated in")
            r["wait_s"] = round(time.time() - t, 1)
            if not r["error"]:
                r["error"] = wait_imgs(["res1", "res2"], 60)
                page.wait_for_timeout(1500)
                r["result1"], r["result2"] = save_img("res1", "result1"), save_img("res2", "result2")
            r["info"] = text("binfo")
        elif cmd in ("keep", "discard", "undo"):
            name = {"keep": f"Keep result {a.get('n', '1')}", "discard": "Discard both", "undo": "Undo last keep"}[cmd]
            before = text("binfo")
            page.get_by_role("button", name=name, exact=True).click()
            r["error"] = wait_change("binfo", before, 120, done=r"^(Kept|Discarded|Undone)")
            page.wait_for_timeout(1500)
            r["info"] = text("binfo"); r["room"] = save_img("bview", "room")
        elif cmd == "look":
            if st["tool"] == "b":
                r.update(status=text("status"), info=text("info"), recorded=text("last"),
                         profile=text("prof").split("Drop CSV")[0].strip(), meanings=text("meant"),
                         room=save_img("room", "room"))
            else:
                r.update(info=text("binfo"), room=save_img("bview", "room"))
        else:
            r["error"] = f"unknown command {cmd}"
        r["screenshot"] = shot(cmd)
        log({k: v for k, v in r.items() if k != "screenshot"} | {"args": a, "tool": st["tool"]})
        return r

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            cmd, a = u.path.strip("/"), dict(urllib.parse.parse_qsl(u.query))
            if cmd == "quit":
                self.send_response(200); self.end_headers(); self.wfile.write(b'{"bye": true}')
                raise KeyboardInterrupt
            try:
                res = do(cmd, a)
            except Exception as e:  # report, keep the daemon alive
                res = {"cmd": cmd, "error": f"{type(e).__name__}: {e}"[:500]}
                try:
                    res["screenshot"] = shot("error")
                except Exception:
                    pass
            body = json.dumps(res, ensure_ascii=False, indent=1).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    srv = HTTPServer(("127.0.0.1", port), H)
    print(f"[driver] ready on 127.0.0.1:{port} → {url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    br.close(); pw.stop()


if __name__ == "__main__":
    port = int(os.environ.get("SIM_PORT", "8765"))
    if sys.argv[1] == "serve":
        import argparse
        ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--url", required=True)
        ap.add_argument("--out", required=True); ap.add_argument("--port", type=int, default=port)
        x = ap.parse_args(); serve(x.url, x.out, x.port)
    elif sys.argv[1] == "do":
        client(port, sys.argv[2], sys.argv[3:])
