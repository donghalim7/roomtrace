"""Room-wide relighting and shadow-aware object edits, old vs new, on assets/room.jpg (1024x576).

Uses the app's own functions and models (FLUX on cuda:0, pup + Qwen3.5-9B on cuda:1), so it needs 2 GPUs.
  Every case also has baseline = direct prompting: the plain sentence ("Change the <obj> to <option>." /
               "Make the <obj> give off <option>.") on the whole image, no box/mask/transfer (app.direct_edit).
  LAMP cases (L1, L2): old = zoomed local edit restored outside the box (the app before lighting support),
               room_relight = whole-room relight (the first lighting version; physically too much for a lamp),
               lamp_local = lamp light on nearby surfaces with distance falloff (app.lamp_light, current).
  ROOM case (L3): old; new_raw = whole-room relight (app.relight, current default); new_transfer = light only.
  SHADOW cases: old = old prompt + box composite; prompt_only = shadow prompt + box composite;
               new_t{12,20,30} = shadow prompt + changed-pixel mask at that threshold (20 is the app default).
Outputs: outputs/relight_shadow/{case}_{variant}.png, {case}_mask_t*.png, sheet_{case}.jpg, log.json.
"""
import json, sys, time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
import app  # noqa: E402  (builds the Gradio UI object but does not launch it)

OUT = ROOT / "outputs" / "relight_shadow"; OUT.mkdir(parents=True, exist_ok=True)
base = app.START                      # 1024x576
W, H = base.size

# boxes (x1, y1, x2, y2) in 1024x576 pixels
DESK_LAMP = (466, 200, 506, 274)
BED_LAMP = (968, 312, 1024, 436)
CHAIR = (448, 270, 558, 418)
PLANT = (300, 288, 442, 462)
BED = (553, 230, 1024, 541)
WINDOW = (619, 46, 818, 279)

CEILING = (300, 0, 1000, 40)
LIGHT = {
    "L1_desklamp_warm": (DESK_LAMP, "desk lamp", "warm, dim amber light"),
    "L2_bedlamp_cool": (BED_LAMP, "bedside lamp", "bright, cool white light"),
    "L3_room_evening": (CEILING, "ceiling light", "warm, dim evening light from the ceiling lamps"),
}
SHADOW = {
    "S1_chair_armchair": (CHAIR, "chair", "a bulky upholstered armchair", "form"),
    "S2_plant_taller": (PLANT, "potted plant", "a much taller fiddle-leaf fig tree in a bigger pot", "size"),
    "S3_bed_upholstered": (BED, "bed", "a bulky, upholstered dark grey bed frame", "form"),
}
THRESH = (12, 20, 30)

f32 = lambda im: np.asarray(im, np.float32)
B = f32(base)


def outside(box, pad_frac=0.15):
    x1, y1, x2, y2 = box
    pad = int(max(12, pad_frac * max(x2 - x1, y2 - y1)))
    keep = np.ones((H, W), bool)
    keep[max(0, y1 - pad):min(H, y2 + pad), max(0, x1 - pad):min(W, x2 + pad)] = False
    return keep


def lum(a):
    return a @ np.array([0.299, 0.587, 0.114], np.float32)


def highpass(a):
    return a - f32(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)))


def metrics(img, box):
    a = f32(img); keep = outside(box)
    wx1, wy1, wx2, wy2 = WINDOW
    return {
        "outside_mad": float(np.abs(a - B)[keep].mean()),
        "outside_lum_change": float((lum(a) - lum(B))[keep].mean()),
        "outside_abs_lum_change": float(np.abs(lum(a) - lum(B))[keep].mean()),
        "detail_corr": float(np.corrcoef(highpass(B)[keep].ravel(), highpass(a)[keep].ravel())[0, 1]),
        "window_mad": float(np.abs(a - B)[wy1:wy2, wx1:wx2].mean()),
    }


def sheet(name, items):
    """items: list of (label, image). One row, labelled, saved as JPEG."""
    tw = 512; th = int(H * tw / W)
    s = Image.new("RGB", (tw * len(items), th + 28), "white"); d = ImageDraw.Draw(s)
    for i, (lab, im) in enumerate(items):
        s.paste(im.resize((tw, th), Image.LANCZOS), (i * tw, 28)); d.text((i * tw + 6, 7), lab, fill="black")
    s.save(OUT / f"sheet_{name}.jpg", quality=90)


def overlay(mask, box):
    o = base.copy(); red = Image.new("RGB", base.size, (229, 72, 77))
    o = Image.composite(red, o, mask.point(lambda v: int(v * 0.55)))
    ImageDraw.Draw(o).rectangle(box, outline=(40, 120, 255), width=2)
    return o


def timed(fn, *a, **k):
    t = time.time(); r = fn(*a, **k); return r, time.time() - t


log = {"seed": app.SEED, "size": [W, H], "cases": {}}
t = time.time(); app.load_models(); log["load_s"] = time.time() - t

import os
ONLY = os.environ.get("ROOMTRACE_EXP_CASES", "LS")
if "L" not in ONLY:
    LIGHT = {}
if "S" not in ONLY:
    SHADOW = {}
for name, (box, obj, opt) in LIGHT.items():
    rec = {"box": box, "obj": obj, "option": opt, "latency_s": {}, "metrics": {}}
    (gen_old, u, crop), rec["latency_s"]["old"] = timed(app.zoomed_edit, base, box, obj, opt, "color", "", shadows=False)
    old = app.box_composite(gen_old, base, u)
    raw, rec["latency_s"]["room_relight"] = timed(app.relight_raw, base, box, obj, opt)
    bl, rec["latency_s"]["baseline"] = timed(app.direct_edit, base, f"Make the {obj} give off {opt}.")
    if app.is_room_light(obj):
        imgs = {"baseline": bl, "old": old, "new_raw": raw, "new_transfer": app.transfer_light(raw, base, box)}
    else:
        (loc, _, lmask), rec["latency_s"]["lamp_local"] = timed(app.lamp_light, base, box, obj, opt, return_parts=True)
        overlay(lmask, box).save(OUT / f"{name}_lamp_mask.png")
        imgs = {"baseline": bl, "old": old, "room_relight": raw, "lamp_local": loc,
                "baseline_falloff": Image.composite(bl, base, lmask)}   # baseline's own image, same falloff
    for k, im in imgs.items():
        im.save(OUT / f"{name}_{k}.png"); rec["metrics"][k] = metrics(im, box)
    sheet(name, [("original", base)] + [(k, im) for k, im in imgs.items()])
    log["cases"][name] = rec
    print(name, json.dumps(rec["metrics"]), flush=True)

for name, (box, obj, opt, attr) in SHADOW.items():
    rec = {"box": box, "obj": obj, "option": opt, "attribute": attr, "latency_s": {}, "metrics": {}, "mask_area_outside": {}}
    (g_old, u, crop), rec["latency_s"]["old"] = timed(app.zoomed_edit, base, box, obj, opt, attr, "", shadows=False)
    (g_new, u2, crop2), rec["latency_s"]["new"] = timed(app.zoomed_edit, base, box, obj, opt, attr, "", shadows=True)
    ubox = tuple(int(v) for v in u2)
    bl, rec["latency_s"]["baseline"] = timed(app.direct_edit, base, f"Change the {obj} to {opt}.")
    imgs = {"baseline": bl, "old": app.box_composite(g_old, base, u), "prompt_only": app.box_composite(g_new, base, u2),
            "raw_crop": g_new}
    masks = {}
    for th in THRESH:
        m = app.changed_mask(g_new, base, u2, crop2, thresh=th)
        masks[th] = m
        imgs[f"new_t{th}"] = Image.composite(g_new, base, m)
        overlay(m, ubox).save(OUT / f"{name}_mask_t{th}.png")
        rec["mask_area_outside"][th] = float((f32(m) / 255)[outside(ubox)].mean())
    for k, im in imgs.items():
        im.save(OUT / f"{name}_{k}.png"); rec["metrics"][k] = metrics(im, ubox)
    sheet(name, [("original", base), ("baseline", bl), ("old", imgs["old"]), ("prompt_only", imgs["prompt_only"]),
                 ("new_t20", imgs["new_t20"]), ("mask_t20", overlay(masks[20], ubox))])
    log["cases"][name] = rec
    print(name, json.dumps(rec["metrics"]), json.dumps(rec["mask_area_outside"]), flush=True)

json.dump(log, open(OUT / "log.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("DONE", OUT, flush=True)
