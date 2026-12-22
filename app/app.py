"""RoomTrace minimal demo: box a region, compare two FLUX 3 Klein variants, build an editable taste profile.

GPU 0: FLUX 3 Image Klein. GPU 1: its prompt upsampler (pup) + Qwen3.5-9B as the profile LLM (both fit in 48 GB).
Run on a 2-GPU node:  python app/app.py --port 7860 [--share --auth user:password]
"""
import argparse, json, os, re, time
from pathlib import Path

import gradio as gr
import torch
from PIL import Image, ImageDraw, ImageFilter

import flux3_bbox as bbox

ROOT = Path(__file__).resolve().parents[1]  # repo root
SEED = 1
SCAFFOLD = ("Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n"
            "User editing instruction: {instruction}\n"
            "Decide the edit, imagine the target image, and output the annotation record.")
# The next round asks the first axis of this object not yet in the profile (computed here, not by the LLM).
AXES = ["material", "color", "form", "style"]
# Light sources get a "lighting" axis first; that edit relights the whole room (relight()), not just the box.
# A lamp lights only its surroundings (falloff); room lighting (ceiling, overall, ambient) relights the whole room.
LIGHT_OBJ = re.compile(r"\b(lamp|light|lights|lighting|chandelier|sconce|pendant|bulb|lantern|room|ceiling)\b", re.I)
ROOM_LIGHT = re.compile(r"\b(room|ceiling|overhead|chandelier|ambient|lighting)\b", re.I)
# a lamp cannot change the time of day; these words are dropped from lamp options
TIME_WORDS = re.compile(r"\s*\b(in the |at )?(evening|night|nighttime|morning|sunset|sunrise|dusk|dawn|daytime|afternoon)\b", re.I)


def axes_for(obj):
    return (["lighting"] + AXES) if LIGHT_OBJ.search(obj) else AXES


def is_room_light(obj):
    return bool(ROOM_LIGHT.search(obj))


FALLBACK = {
    "lighting": ("warm, dim amber light", "bright, cool white light"),
    "material": ("light natural oak", "dark walnut wood"),
    "color": ("warm cream and beige tones", "cool grey and white tones"),
    "form": ("slim, minimal shape", "bulky, upholstered shape"),
    "style": ("modern Scandinavian style", "vintage style"),
}
# ROOMTRACE_SHADOWS=0 restores the old box-only composite; ROOMTRACE_RELIGHT=transfer moves only the low-frequency
# light of a room relight onto the original (keeps detail, but dulls the window); raw (default) keeps the model's image.
SHADOWS = os.environ.get("ROOMTRACE_SHADOWS", "1") != "0"
RELIGHT = os.environ.get("ROOMTRACE_RELIGHT", "raw")
# Study log: one JSON line per event (outputs/study_logs/<condition>_<participant>_<start>.jsonl), set in __main__.
# --study: one directory, one file per condition and participant (participant from the page URL, ?p=P01).
LOG = {"path": None, "dir": None, "participant": "anon"}


def log_file(cond):
    if LOG["path"] is not None:
        return LOG["path"]
    if LOG["dir"] is not None:
        return LOG["dir"] / f"{cond}_{LOG['participant']}.jsonl"
    return None


def save_room(img, cond="roomtrace"):
    """Study: keep every room the participant accepts (<log>_rooms/stepNN.png) and the latest as <log>_final.png,
    for the blind final-room pick."""
    path = log_file(cond)
    if path is None or img is None:
        return
    d = path.with_name(path.stem + "_rooms")
    d.mkdir(parents=True, exist_ok=True)
    img.save(d / f"step{len(list(d.glob('step*.png'))):02d}.png")
    img.save(path.with_name(path.stem + "_final.png"))


def log_event(kind, cond="roomtrace", **kw):
    path = log_file(cond)
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": round(time.time(), 2), "event": kind, **kw}, ensure_ascii=False) + "\n")


COLS = ["object", "attribute", "value", "stance", "confidence", "evidence"]
M = {}


# ---------------------------------------------------------------- models
def load_models():
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from diffusers import ModularPipeline
    pid = "black-forest-labs/flux-3-image-klein-pup"
    M["pup_proc"] = AutoProcessor.from_pretrained(pid)
    M["pup"] = Qwen3_5ForConditionalGeneration.from_pretrained(pid, dtype=torch.bfloat16, device_map="cuda:1").eval()
    M["sp"] = json.load(open(hf_hub_download(pid, "system_prompts.json")))
    pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
    pipe.load_components(dtype=torch.bfloat16)
    pipe.to("cuda:0")
    M["pipe"] = pipe
    qid = "Qwen/Qwen3.5-9B"
    M["llm_proc"] = AutoProcessor.from_pretrained(qid)
    M["llm"] = Qwen3_5ForConditionalGeneration.from_pretrained(qid, dtype=torch.bfloat16, device_map="cuda:1").eval()
    for d in (0, 1):
        print(f"cuda:{d} {torch.cuda.memory_allocated(d) / 1e9:.1f} GB", flush=True)


def chat(proc, model, system, content, max_new_tokens=600):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": content}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt", enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
    return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def json_of(text):
    try:
        return json.loads(text[text.find("{"): text.rfind("}") + 1])
    except Exception:
        return None


# ---------------------------------------------------------------- profile LLM (GPU 1)
def propose_pair(crop, obj, axis, profile):
    sys_p = ("You design A/B comparisons for an interior-taste app. Given a crop of one object, propose two "
             "clearly different options that differ ONLY in the given attribute and suit the room. "
             "For the attribute 'lighting', describe only the light the object gives off (brightness, colour temperature); "
             "never mention a time of day. "
             'Output only JSON: {"A": short phrase, "B": short phrase}.')
    liked = [f"{r['attribute']}: {r['value']} ({r['stance']})" for r in profile if r["object"] == obj]
    text = f"Object: {obj}. Attribute to vary: {axis}. Already decided for this object: {liked or 'nothing'}."
    obj_json = json_of(chat(M["llm_proc"], M["llm"], sys_p, [{"type": "image", "image": crop}, {"type": "text", "text": text}], 120))
    if obj_json and isinstance(obj_json.get("A"), str) and isinstance(obj_json.get("B"), str):
        return obj_json["A"], obj_json["B"], "llm"
    return *FALLBACK[axis], "fallback"


INTERP_ATTRS = ["color", "material", "form", "size", "style", "pattern"]
COMPLAINTS = ["(nothing specific)", "looks too heavy", "too dark", "too bright", "too plain", "doesn't match the room"]


def interpret_pair(crop, obj, complaint, profile):
    """Two different readings of a vague complaint, each changing ONE different attribute of the object."""
    attrs = (INTERP_ATTRS + ["lighting"]) if LIGHT_OBJ.search(obj) else INTERP_ATTRS
    sys_p = ("You help a non-expert redesign one object in their room. The user gave a vague complaint. "
             "Propose two DIFFERENT interpretations of what could fix it, each changing exactly one attribute "
             f"of the object, and the two must use different attributes from {attrs}. "
             "If a word in the complaint has more than one sense (e.g. 'light' = pale colour or low weight, 'heavy' = "
             "dark colour or bulky form), let A and B take different senses. Each change must be clearly visible. "
             "'lighting' means only the light the object gives off (brightness, colour temperature), never a time of day. "
             'Output only JSON: {"A": {"attribute": ..., "change": short phrase}, "B": {"attribute": ..., "change": short phrase}}.')
    learned = [f"'{r['attribute'][7:]}' meant {r['value']}" for r in profile if r["attribute"].startswith("means: ")]
    text = (f"Object: {obj}. Complaint: \"{complaint}\". "
            f"Earlier, for this user: {learned or 'nothing learned yet'}. Put the likelier reading as A.")
    j = json_of(chat(M["llm_proc"], M["llm"], sys_p, [{"type": "image", "image": crop}, {"type": "text", "text": text}], 160))
    try:
        a, b = j["A"], j["B"]
        if a["attribute"] in attrs and b["attribute"] in attrs and a["attribute"] != b["attribute"]:
            return (a["attribute"], str(a["change"])), (b["attribute"], str(b["change"])), "llm"
    except (TypeError, KeyError):
        pass
    return ("color", "a lighter, softer color"), ("form", "a slimmer, simpler shape"), "fallback"


def profile_item(a, b, obj, axis, choice, note, rnd):
    sys_p = ("You maintain a user's interior taste profile. The user compared two images A and B of the same room "
             "that differ only in one attribute of one object. Output only JSON: "
             '{"value": short phrase describing the chosen option as seen in the image (or the rejected options if neither), '
             '"stance": "like" or "dislike", "confidence": number 0-1 (one choice is weak evidence, at most 0.6), '
             '"evidence": short phrase naming the round and choice}.')
    text = (f"First image = A, second image = B. Object: {obj}. Varied attribute: {axis}. Round {rnd}. "
            f"User choice: {choice}. User note: {note or 'none'}.")
    item = json_of(chat(M["llm_proc"], M["llm"], sys_p,
                        [{"type": "image", "image": a}, {"type": "image", "image": b}, {"type": "text", "text": text}], 200))
    if not item or "value" not in item:
        item = {"value": "unclear", "stance": "dislike" if choice == "neither" else "like",
                "confidence": 0.3, "evidence": f"R{rnd}: {choice}"}
    conf = min(float(item.get("confidence", 0.5)), 0.6)
    return {"object": obj, "attribute": axis, "value": str(item["value"]), "stance": str(item.get("stance", "like")),
            "confidence": round(conf, 2), "evidence": str(item.get("evidence", f"R{rnd}: {choice}"))}


# ---------------------------------------------------------------- image edit (GPU 0)
def caption_for(instruction, rows, ref):
    text = SCAFFOLD.format(instruction=bbox.upsampling_input(instruction, rows))
    cap = chat(M["pup_proc"], M["pup"], M["sp"]["i2i_bbox"], [{"type": "image", "image": ref}, {"type": "text", "text": text}], 3584)
    return bbox.reconcile(cap, rows)


GROW = re.compile(r"\b(bigger|larger|taller|wider|bulkier|more voluminous|increase)", re.I)
SHRINK = re.compile(r"\b(smaller|shorter|narrower|compact|slimmer|reduce)", re.I)


def size_scale(attribute, text):
    """1.5 to grow, 0.75 to shrink, 1.0 to keep the object's footprint."""
    if GROW.search(text):
        return 1.5
    if SHRINK.search(text) and attribute in ("size", "form"):
        return 0.75
    return 1.0


def context_crop(u, W, H, factor=2.5, min_side=320):
    """A crop around region u=(x1,y1,x2,y2), about `factor` times its size, kept inside the image."""
    ux1, uy1, ux2, uy2 = u
    side = max(min_side, factor * max(ux2 - ux1, uy2 - uy1))
    cw, ch = min(W, int(side * 1.3)), min(H, int(side))
    cx, cy = (ux1 + ux2) / 2, (uy1 + uy2) / 2
    x0 = int(min(max(0, cx - cw / 2), W - cw)); y0 = int(min(max(0, cy - ch / 2), H - ch))
    return x0, y0, x0 + cw, y0 + ch


def zoomed_edit(base, box_px, obj, option, attribute="", hint="", shadows=True):
    """Edit only the marked object, zoomed in: crop around it, upscale so the object is large for the model,
    edit, scale back. A size change gets a scaled target box (anchored at the bottom centre).
    Returns (gen, u, crop): the full-size image with the edited crop pasted in (not yet composited),
    the union u of source and target boxes, and the crop rectangle."""
    W, H = base.size
    x1, y1, x2, y2 = box_px
    s = size_scale(attribute, f"{option} {hint}")
    w, h, cx = (x2 - x1) * s, (y2 - y1) * s, (x1 + x2) / 2
    t1, t2 = max(0, cx - w / 2), min(W, cx + w / 2)
    t_top, t_bot = max(0, y2 - h), y2
    u = (min(x1, t1), min(y1, t_top), max(x2, t2), max(y2, t_bot))
    c0x, c0y, c1x, c1y = context_crop(u, W, H)
    cw, ch = c1x - c0x, c1y - c0y
    crop = base.crop((c0x, c0y, c1x, c1y))
    zoom = 1024 / max(cw, ch)
    zimg = crop.resize((max(32, round(cw * zoom / 32) * 32), max(32, round(ch * zoom / 32) * 32)), Image.LANCZOS)
    rel = lambda a, b, c, d: [(b - c0y) / ch, (a - c0x) / cw, (d - c0y) / ch, (c - c0x) / cw]
    src, tgt = rel(x1, y1, x2, y2), rel(t1, t_top, t2, t_bot)
    rows = bbox.to_canvas([{"id": "obj_1", "from": "ref_image_0", "src_bbox": src, "tgt_bbox": tgt, "desc": ""}])
    keep = "Keep its position and size." if s == 1.0 else "Resize it to fill its target box; keep it standing in the same place."
    if shadows:
        rest = ("Update the shadows, reflections and contact shading it casts on the floor, walls and nearby objects "
                "to match the new object under the same light. Everything else stays identical to the source.")
    else:
        rest = "Everything else stays identical to the source."
    instr = f"Change the {obj} <obj_1> to: {option}. {keep} {rest}"
    out = M["pipe"](prompt=caption_for(instr, rows, zimg), image=zimg,
                    generator=torch.Generator().manual_seed(SEED), output="images")[0]
    gen = base.copy()
    gen.paste(out.resize((cw, ch), Image.LANCZOS), (c0x, c0y))
    return gen, u, (c0x, c0y, c1x, c1y)


def box_composite(gen, base, u):
    """Old behaviour: keep the union box plus a 15% pad, restore everything else (cuts shadows)."""
    W, H = base.size
    pad = int(max(12, 0.15 * max(u[2] - u[0], u[3] - u[1])))
    mask = Image.new("L", (W, H), 0)
    mask.paste(255, (max(0, int(u[0]) - pad), max(0, int(u[1]) - pad), min(W, int(u[2]) + pad), min(H, int(u[3]) + pad)))
    return Image.composite(gen, base, mask.filter(ImageFilter.GaussianBlur(max(6, pad // 2))))


def changed_mask(gen, base, u, crop, thresh=20.0, step=9, max_iter=80):
    """Pixels that changed and are connected to the edited object: shadows and reflections stay, unrelated drift
    elsewhere in the crop is restored. Morphological reconstruction from the (padded) object box inside the
    blurred difference map, limited to the crop, then closed and feathered. Returns an L-mode mask."""
    import numpy as np
    W, H = base.size
    d = np.abs(np.asarray(gen, np.float32) - np.asarray(base, np.float32)).mean(-1)
    d = np.asarray(Image.fromarray(np.clip(d, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3)), np.float32)
    pad = int(max(12, 0.15 * max(u[2] - u[0], u[3] - u[1])))
    seed = np.zeros((H, W), bool)
    seed[max(0, int(u[1]) - pad):min(H, int(u[3]) + pad), max(0, int(u[0]) - pad):min(W, int(u[2]) + pad)] = True
    allowed = np.zeros((H, W), bool)
    allowed[crop[1]:crop[3], crop[0]:crop[2]] = True
    allowed &= (d > thresh) | seed
    region = seed & allowed
    for _ in range(max_iter):
        grown = np.asarray(Image.fromarray(region.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(step))) > 0
        grown &= allowed
        if (grown == region).all():
            break
        region = grown
    m = Image.fromarray(region.astype(np.uint8) * 255)
    m = m.filter(ImageFilter.MaxFilter(15)).filter(ImageFilter.MinFilter(15))   # close small holes
    return m.filter(ImageFilter.GaussianBlur(6))


def edit_region(base, box_px, obj, option, attribute="", hint=""):
    """One object edit. 'lighting' relights the whole room; everything else is a zoomed local edit whose
    shadows and reflections are kept (changed-pixel mask) while unrelated pixels are restored from base."""
    if attribute == "lighting":
        return relight(base, box_px, obj, option) if is_room_light(obj) else lamp_light(base, box_px, obj, option)
    gen, u, crop = zoomed_edit(base, box_px, obj, option, attribute, hint, shadows=SHADOWS)
    if not SHADOWS:
        return box_composite(gen, base, u)
    return Image.composite(gen, base, changed_mask(gen, base, u, crop))


def relight_raw(base, box_px, obj, option):
    """Whole-image edit: the light source changes and the room is relit by it."""
    W, H = base.size
    x1, y1, x2, y2 = box_px
    b = [y1 / H, x1 / W, y2 / H, x2 / W]
    rows = bbox.to_canvas([{"id": "obj_1", "from": "ref_image_0", "src_bbox": b, "tgt_bbox": b, "desc": ""}])
    instr = (f"Change the {obj} <obj_1> so the room is lit by {option}. Relight the whole room to match: walls, "
             "floor, furniture, highlights and shadows all change consistently. Keep every object, the layout and "
             "the camera unchanged; only the lighting changes.")
    img = base.resize((round(W / 32) * 32, round(H / 32) * 32), Image.LANCZOS)
    out = M["pipe"](prompt=caption_for(instr, rows, img), image=img,
                    generator=torch.Generator().manual_seed(SEED), output="images")[0]
    return out.resize((W, H), Image.LANCZOS)


def transfer_light(gen, base, box_px, radius=None):
    """Keep base's detail and layout, take gen's low-frequency illumination: base * blur(gen) / blur(base).
    The light source itself (padded box) is taken from gen."""
    import numpy as np
    W, H = base.size
    r = radius or max(W, H) / 64
    gb = np.asarray(gen.filter(ImageFilter.GaussianBlur(r)), np.float32)
    bb = np.asarray(base.filter(ImageFilter.GaussianBlur(r)), np.float32)
    ratio = np.clip((gb + 4) / (bb + 4), 0.2, 4.0)
    out = Image.fromarray(np.clip(np.asarray(base, np.float32) * ratio, 0, 255).astype(np.uint8))
    x1, y1, x2, y2 = box_px
    pad = int(max(8, 0.2 * max(x2 - x1, y2 - y1)))
    mask = Image.new("L", (W, H), 0)
    mask.paste(255, (max(0, x1 - pad), max(0, y1 - pad), min(W, x2 + pad), min(H, y2 + pad)))
    return Image.composite(gen, out, mask.filter(ImageFilter.GaussianBlur(pad / 2)))


def direct_edit(base, instruction, n=1):
    """Baseline (direct prompting): the user's sentence on the whole image through the model's standard i2i
    upsampler. No box, zoom, mask, relight transfer or shadow instruction; nothing is restored."""
    W, H = base.size
    img = base.resize((round(W / 32) * 32, round(H / 32) * 32), Image.LANCZOS)
    text = ("Reference images follow in order (the first image, the second image, ...).\n"
            f"User request: {instruction}\nOutput the caption.")
    cap = chat(M["pup_proc"], M["pup"], M["sp"]["i2i"], [{"type": "image", "image": img}, {"type": "text", "text": text}], 3584)
    outs = [M["pipe"](prompt=cap, image=img, generator=torch.Generator().manual_seed(SEED + k), output="images")[0]
            .resize((W, H), Image.LANCZOS) for k in range(n)]
    return outs[0] if n == 1 else outs


def lamp_falloff(box_px, size, radius):
    """1 inside the lamp box, smoothly falling to 0 at `radius` px from it (a light pool, not a room change)."""
    import numpy as np
    W, H = size
    x1, y1, x2, y2 = box_px
    xs, ys = np.arange(W)[None, :], np.arange(H)[:, None]
    dx = np.maximum(0, np.maximum(x1 - xs, xs - x2)); dy = np.maximum(0, np.maximum(y1 - ys, ys - y2))
    d = np.sqrt(dx ** 2 + dy ** 2) / radius
    w = np.clip(1 - d, 0, 1) ** 2 * (3 - 2 * np.clip(1 - d, 0, 1))   # smoothstep
    return Image.fromarray((w * 255).astype(np.uint8))


def lamp_light(base, box_px, obj, option, return_parts=False):
    """A lamp's light changes the lamp and the nearby surfaces only, fading with distance; daylight, window and the
    rest of the room stay. Generated on the whole image (a zoomed crop wide enough for the light pool shrank the
    lamp and the model switched it off), then composited with a distance falloff around the lamp."""
    option = TIME_WORDS.sub("", option).strip(" ,") or option
    W, H = base.size
    x1, y1, x2, y2 = box_px
    radius = min(400, max(120, 3 * max(x2 - x1, y2 - y1)))
    b = [y1 / H, x1 / W, y2 / H, x2 / W]
    rows = bbox.to_canvas([{"id": "obj_1", "from": "ref_image_0", "src_bbox": b, "tgt_bbox": b, "desc": ""}])
    instr = (f"The {obj} <obj_1> stays switched on and now gives off {option}. Its light falls on the surfaces "
             "right around it and fades with distance. Do not change the daylight, the window, the time of day, "
             "the furniture or anything else.")
    img = base.resize((round(W / 32) * 32, round(H / 32) * 32), Image.LANCZOS)
    out = M["pipe"](prompt=caption_for(instr, rows, img), image=img,
                    generator=torch.Generator().manual_seed(SEED), output="images")[0]
    gen = out.resize((W, H), Image.LANCZOS)
    mask = lamp_falloff(box_px, (W, H), radius)
    res = Image.composite(gen, base, mask)
    return (res, gen, mask) if return_parts else res


def relight(base, box_px, obj, option):
    """Room lighting (ceiling light, overall light, time of day): the whole room is relit."""
    gen = relight_raw(base, box_px, obj, option)
    return gen if RELIGHT == "raw" else transfer_light(gen, base, box_px)


# ---------------------------------------------------------------- UI logic
def box_from_marks(marks, size):
    """Bounding box (x1, y1, x2, y2) of the points the user drew, in image pixels. `marks` is the JSON list of
    [x, y] points (image pixels) that DRAW_JS writes into the hidden #marks textbox."""
    try:
        pts = json.loads(marks or "[]")
    except ValueError:
        return None
    if len(pts) < 2:
        return None
    W, H = size
    xs = [min(W, max(0, float(p[0]))) for p in pts]; ys = [min(H, max(0, float(p[1]))) for p in pts]
    return int(min(xs)), int(min(ys)), int(max(xs)) + 1, int(max(ys)) + 1


# Freehand marking on a plain 2D canvas laid over the room image. gr.ImageEditor (WebGL) re-exported and
# re-uploaded its layers ~27 times in 12 s after every choice; over a share link and in Safari it froze.
# Here only the stroke points travel to the server (hidden #marks textbox); the canvas clears when the image changes.
DRAW_JS = """
() => {
  const COLOR = '#E5484D';
  const setMarks = (v) => {
    const t = document.querySelector('#marks textarea, #marks input');
    if (!t) return;
    t.value = v; t.dispatchEvent(new Event('input', {bubbles: true}));
  };
  let pts = [], src = null;
  const geom = (img) => {           // displayed image area inside the <img> box (object-fit: contain)
    const r = img.getBoundingClientRect(), nw = img.naturalWidth || 1, nh = img.naturalHeight || 1;
    const s = Math.min(r.width / nw, r.height / nh), w = nw * s, h = nh * s;
    return {x: (r.width - w) / 2, y: (r.height - h) / 2, w, h, s, nw, nh, r};
  };
  const attach = () => {
    const root = document.querySelector('#room');
    const img = root && root.querySelector('img');
    if (!img || !img.complete || !img.naturalWidth) return;
    const host = img.parentElement; host.style.position = 'relative';
    let cv = host.querySelector('canvas.rt-draw');
    if (!cv) {
      cv = document.createElement('canvas'); cv.className = 'rt-draw';
      Object.assign(cv.style, {position: 'absolute', zIndex: 20, cursor: 'crosshair', touchAction: 'none'});
      host.appendChild(cv);
      let down = false;
      const at = (e) => { const g = geom(img), b = cv.getBoundingClientRect();
        return [(e.clientX - b.left) / g.s, (e.clientY - b.top) / g.s]; };
      const line = (p, q) => { const c = cv.getContext('2d'), g = geom(img);
        c.strokeStyle = COLOR; c.lineWidth = 6; c.lineCap = 'round'; c.lineJoin = 'round';
        c.beginPath(); c.moveTo(p[0] * g.s, p[1] * g.s); c.lineTo(q[0] * g.s, q[1] * g.s); c.stroke(); };
      cv.addEventListener('pointerdown', (e) => { down = true; cv.setPointerCapture(e.pointerId);
        const p = at(e); pts.push(p); line(p, p); e.preventDefault(); });
      cv.addEventListener('pointermove', (e) => { if (!down) return; const p = at(e);
        line(pts[pts.length - 1], p); pts.push(p); e.preventDefault(); });
      const up = () => { if (!down) return; down = false;
        setMarks(JSON.stringify(pts.map(([x, y]) => [Math.round(x), Math.round(y)]))); };
      cv.addEventListener('pointerup', up); cv.addEventListener('pointercancel', up);
    }
    const g = geom(img), hb = host.getBoundingClientRect();
    Object.assign(cv.style, {left: (g.r.left - hb.left + g.x) + 'px', top: (g.r.top - hb.top + g.y) + 'px',
                             width: g.w + 'px', height: g.h + 'px'});
    if (cv.width !== Math.round(g.w) || cv.height !== Math.round(g.h)) {
      cv.width = Math.round(g.w); cv.height = Math.round(g.h);
      const c = cv.getContext('2d'), s = g.s;           // resizing wipes the canvas: redraw the points
      for (let i = 1; i < pts.length; i++) { c.strokeStyle = COLOR; c.lineWidth = 6; c.lineCap = 'round';
        c.beginPath(); c.moveTo(pts[i-1][0] * s, pts[i-1][1] * s); c.lineTo(pts[i][0] * s, pts[i][1] * s); c.stroke(); }
    }
    if (src !== img.src) {                                // a new room: start clean
      if (src !== null) { pts = []; cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); setMarks(''); }
      src = img.src;
    }
  };
  window.rtClear = () => { pts = []; const cv = document.querySelector('#room canvas.rt-draw');
    if (cv) cv.getContext('2d').clearRect(0, 0, cv.width, cv.height); setMarks(''); };
  new MutationObserver(attach).observe(document.body, {subtree: true, childList: true, attributes: true,
                                                       attributeFilter: ['src', 'style', 'class']});
  window.addEventListener('resize', attach);
  document.addEventListener('load', attach, true);
  setInterval(attach, 1000);
}
"""
DRAW_CSS = "#marks { display: none !important; }"


def to_rows(profile):
    """Table rows: attribute preferences only; what the user's words meant is shown separately (meanings_md)."""
    return [[r[c] for c in COLS] for r in profile if not r["attribute"].startswith("means: ")]


def meanings_md(profile):
    m = [f"- “{r['attribute'][7:]}” ({r['object']}) → {r['value']}" for r in profile if r["attribute"].startswith("means: ")]
    return ("**What your words meant**\n" + "\n".join(m)) if m else ""


def with_confidence(profile, item):
    """A repeated choice in the same direction raises confidence (0.15 a time, at most 0.9); a reversal resets it."""
    prev = next((r for r in profile if r["object"] == item["object"] and r["attribute"] == item["attribute"]), None)
    if prev and prev["stance"] == item["stance"]:
        item["confidence"] = round(min(0.9, max(float(prev["confidence"]), float(item["confidence"])) + 0.15), 2)
    return item


ADD_REMOVE = re.compile(r"\b(remove|delete|get rid|add|put|place|insert)\b", re.I)


def generate(base, marks, last_box, obj, chip, words, profile):
    box_px, reused = box_from_marks(marks, base.size), False
    if box_px is None and last_box:
        # nothing drawn this round: reuse the previous circle (said in the info line)
        box_px, reused = tuple(last_box), True
    if box_px is None:
        raise gr.Error("No circle yet: drag over the object in the room picture to circle it.")
    if not (obj or "").strip():
        raise gr.Error("Type the object's name (e.g. chair, desk lamp).")
    if ADD_REMOVE.search(obj):
        raise gr.Error("Type only the object's name (e.g. desk lamp). This tool changes one attribute of an "
                       "object that is already there; it does not add or remove objects.")
    if (box_px[2] - box_px[0]) < 16 or (box_px[3] - box_px[1]) < 16:
        raise gr.Error("That mark is too small. Circle the whole object.")
    obj = obj.strip().lower()
    complaint = (words or "").strip() or ("" if chip in (None, COMPLAINTS[0]) else chip)
    if complaint:
        t = time.time()
        (att_a, ch_a), (att_b, ch_b), src = interpret_pair(base.crop(box_px), obj, complaint, profile)
        a = edit_region(base, box_px, obj, ch_a, att_a, complaint)
        b = edit_region(base, box_px, obj, ch_b, att_b, complaint)
        info = (f"Two readings of **“{complaint}”** for the **{obj}**.  Option 1 ({att_a}): *{ch_a}*  ·  "
                f"Option 2 ({att_b}): *{ch_b}*")
        log_event("generate", obj=obj, mode="interpret", complaint=complaint, box=box_px,
                  A=[att_a, ch_a], B=[att_b, ch_b], source=src, latency_s=round(time.time() - t, 1))
        if reused:
            info = "(Used your previous circle.) " + info
        return a, b, {"obj": obj, "mode": "interpret", "complaint": complaint, "attrs": [att_a, att_b],
                      "changes": [ch_a, ch_b]}, info, list(box_px)
    done = {r["attribute"] for r in profile if r["object"] == obj}
    axis = next((a for a in axes_for(obj) if a not in done), None)
    if axis is None:
        raise gr.Error(f"All attributes of the {obj} are decided. Mark another object.")
    t = time.time()
    opt_a, opt_b, src = propose_pair(base.crop(box_px), obj, axis, profile)
    a = edit_region(base, box_px, obj, opt_a, axis)
    b = edit_region(base, box_px, obj, opt_b, axis)
    info = f"This round varies the **{axis}** of the **{obj}**.  Option 1: *{opt_a}*  ·  Option 2: *{opt_b}*"
    log_event("generate", obj=obj, mode="axis", axis=axis, box=box_px, A=opt_a, B=opt_b, source=src,
              latency_s=round(time.time() - t, 1))
    if reused:
        info = "(Used your previous circle.) " + info
    return a, b, {"obj": obj, "mode": "axis", "axis": axis}, info, list(box_px)


LABEL = {"A": "option 1", "B": "option 2", "N": "neither"}


def choose(which, note, a, b, pending, profile, base):
    if not pending:
        raise gr.Error("Generate a pair first.")
    rnd = 1 + sum(1 for r in profile if not r["attribute"].startswith("means: "))
    choice = {"A": "A", "B": "B", "N": "neither"}[which]
    obj = pending["obj"]
    if pending["mode"] == "interpret":
        attrs = pending["attrs"]
        axis = attrs[0] if which == "A" else attrs[1] if which == "B" else f"{attrs[0]} or {attrs[1]}"
        ch = pending["changes"]
        # stance and value follow the choice itself; the LLM only describes, it never decides like/dislike
        item = {"object": obj, "attribute": axis,
                "value": ch[0] if which == "A" else ch[1] if which == "B" else f"not '{ch[0]}', not '{ch[1]}'",
                "stance": "dislike" if which == "N" else "like", "confidence": 0.4,
                "evidence": f"R{rnd}: chose {LABEL[which]} for '{pending['complaint']}'" + (f"; note: {note}" if note else "")}
        meaning = {"object": obj, "attribute": f"means: {pending['complaint']}",
                   "value": axis if which != "N" else f"not {attrs[0]}, not {attrs[1]}",
                   "stance": "like" if which != "N" else "dislike", "confidence": 0.4, "evidence": f"R{rnd}: chose {LABEL[which]}"}
        item, meaning = with_confidence(profile, item), with_confidence(profile, meaning)
        profile = [r for r in profile if not (r["object"] == obj and r["attribute"] in (item["attribute"], meaning["attribute"]))]
        profile += [item, meaning]
    else:
        item = profile_item(a, b, obj, pending["axis"], choice, note, rnd)
        item["stance"] = "dislike" if which == "N" else "like"
        item = with_confidence(profile, item)
        profile = [r for r in profile if not (r["object"] == obj and r["attribute"] == item["attribute"])] + [item]
    if which == "A":
        base = a
    elif which == "B":
        base = b
    log_event("choose", obj=obj, choice=choice, note=note or "", recorded=item)
    if which != "N":
        save_room(base)
    room = gr.skip() if which == "N" else base   # Neither: the room is unchanged
    return profile, to_rows(profile), base, room, "", None, None, {}, "", \
        f"Recorded: {item['object']} / {item['attribute']} → {item['value']} ({item['stance']}, {item['confidence']})", \
        meanings_md(profile)


def edit_profile(df, profile):
    """The user corrects the profile directly (DG3). Word meanings are not in the table; keep them."""
    rows = df.values.tolist() if hasattr(df, "values") else df
    out = [r for r in profile if r["attribute"].startswith("means: ")]
    for r in rows:
        if r and r[0] and r[1]:
            rec = dict(zip(COLS, r))
            try:
                rec["confidence"] = float(rec["confidence"])
            except (TypeError, ValueError):
                rec["confidence"] = 0.5
            out.append(rec)
    return out


# --room / --tool are read here because the UIs below are built at import time (they are repeated in __main__ for --help)
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--room", default="room")
_pre.add_argument("--tool", default="")
_PRE = _pre.parse_known_args()[0]
ROOM_FILE = Path(_PRE.room) if Path(_PRE.room).suffix else ROOT / "assets" / f"{_PRE.room}.jpg"
START = Image.open(ROOM_FILE).convert("RGB").resize((1024, 576))
# The study shows the conditions only as "Tool A" / "Tool B" so participants cannot tell which one is ours.
TITLE = f"Tool {_PRE.tool}" if _PRE.tool else "Room editor"
HEAD = {"roomtrace": TITLE, "baseline": TITLE}   # --study sets Tool B / Tool A


def page_load(cond, request: gr.Request):
    """Each page load starts a fresh session; ?room=<name in assets/> picks the room, ?p=<id> the participant."""
    q = dict(request.query_params) if request is not None else {}
    room = q.get("room", "")
    img = START
    if re.fullmatch(r"[a-z0-9_]+", room) and (ROOT / "assets" / f"{room}.jpg").exists():
        img = Image.open(ROOT / "assets" / f"{room}.jpg").convert("RGB").resize((1024, 576))
    if re.fullmatch(r"[A-Za-z0-9_-]+", q.get("p", "")):
        LOG["participant"] = q["p"]
    log_event("load", cond=cond, room=room or str(ROOM_FILE.stem))
    save_room(img, cond=cond)
    return img, img, f"## {HEAD[cond]}"


def rt_load(request: gr.Request):
    return page_load("roomtrace", request)


def bl_load(request: gr.Request):
    return page_load("baseline", request)

with gr.Blocks(title=TITLE) as demo:
    head_rt = gr.Markdown(f"## {TITLE}")
    gr.Markdown("Circle an object, name it, optionally say what bothers you, then compare two variants that each change **one** attribute.")
    base, profile, pending = gr.State(START), gr.State([]), gr.State({})
    last_box = gr.State(None)
    with gr.Row():
        with gr.Column(scale=3):
            # plain image + DRAW_JS canvas overlay (see DRAW_JS for why not gr.ImageEditor)
            canvas = gr.Image(value=START, label="Current room: drag to circle or paint over one object",
                              type="pil", interactive=False, elem_id="room", buttons=[])
            marks = gr.Textbox(elem_id="marks", container=False, show_label=False)
            with gr.Row():
                status = gr.Markdown(elem_id="status", value="Drag over the object you want to change (a rough circle is enough).")
                clear = gr.Button("Clear marks", size="sm", scale=0)
            with gr.Row():
                obj = gr.Textbox(label="Object in the box", placeholder="e.g. bed, chair, desk lamp, or 'room lighting'", scale=3)
                go = gr.Button("Generate two options", variant="primary", scale=1)
            chip = gr.Radio(COMPLAINTS, value=COMPLAINTS[0], label="What bothers you about it? (optional)")
            words = gr.Textbox(label="…or in your own words (optional; used instead of the choice above)", placeholder="e.g. it feels cramped")
        with gr.Column(scale=2):
            last = gr.Markdown(elem_id="last")
            meant = gr.Markdown(elem_id="meant")
    info = gr.Markdown(elem_id="info")
    with gr.Row():
        img_a = gr.Image(label="Option 1", interactive=False, type="pil", elem_id="img_a")
        img_b = gr.Image(label="Option 2", interactive=False, type="pil", elem_id="img_b")
    note = gr.Textbox(label="Anything else? (optional)", placeholder="e.g. the grey looks too heavy")
    with gr.Row():
        pa, pb, pn = gr.Button("I prefer option 1"), gr.Button("I prefer option 2"), gr.Button("Neither")
    # full width so every column (value, stance, confidence, evidence) stays visible
    prof = gr.Dataframe(elem_id="prof", headers=COLS, label="Taste profile (AI estimate, editable)", interactive=True,
                        col_count=(len(COLS), "fixed"), wrap=True,
                        column_widths=["12%", "12%", "30%", "9%", "11%", "26%"])

    clear.click(None, None, None, js="() => { window.rtClear && window.rtClear(); }")
    go.click(generate, [base, marks, last_box, obj, chip, words, profile], [img_a, img_b, pending, info, last_box])
    for btn, w in ((pa, "A"), (pb, "B"), (pn, "N")):
        btn.click(lambda n, a, b, p, pr, bs, w=w: choose(w, n, a, b, p, pr, bs),
                  [note, img_a, img_b, pending, profile, base],
                  [profile, prof, base, canvas, marks, img_a, img_b, pending, note, last, meant]).then(
            lambda: "Updated. Circle the next object (or press Generate again to reuse the previous circle).",
            None, status)
    prof.input(edit_profile, [prof, profile], [profile])
    # typed words replace the preset complaint: clear the radio while typing, clear the text when a preset is picked
    words.input(None, [words], [chip], js="(w) => (w && w.trim()) ? null : '(nothing specific)'")
    chip.input(None, [chip], [words], js="(c) => ''")
    demo.load(rt_load, None, [base, canvas, head_rt])

# ---------------------------------------------------------------- baseline condition (direct prompting)
def bl_generate(cur, instr):
    if not (instr or "").strip():
        raise gr.Error("Describe the change you want first.")
    t = time.time()
    r1, r2 = direct_edit(cur, instr.strip(), n=2)   # same caption, two seeds: as many images per round as Tool B
    log_event("generate", cond="baseline", instruction=instr.strip(), latency_s=round(time.time() - t, 1))
    return r1, r2, f"Generated in {time.time() - t:.0f} s. Keep one of the two results, or discard both."


def bl_keep(which, cur, c1, c2, hist):
    cand = c1 if which == 1 else c2
    if cand is None:
        raise gr.Error("Generate first.")
    log_event("keep", cond="baseline", result=which)
    save_room(cand, cond="baseline")
    return cand, cand, hist + [cur], None, None, "", f"Kept result {which}. It is now your room."


def bl_discard():
    log_event("discard", cond="baseline")
    return None, None, "Discarded both."


def bl_undo(cur, hist):
    if not hist:
        raise gr.Error("Nothing to undo.")
    log_event("undo", cond="baseline")
    save_room(hist[-1], cond="baseline")
    return hist[-1], hist[-1], hist[:-1], "Undone."


with gr.Blocks(title=TITLE) as baseline_demo:
    head_bl = gr.Markdown(f"## {TITLE}")
    gr.Markdown("Describe in your own words what you want to change in the room, then keep one of "
                "the two results or discard both.")
    b_cur, b_hist = gr.State(START), gr.State([])
    b_view = gr.Image(value=START, label="Current room", type="pil", interactive=False, elem_id="bview")
    with gr.Row():
        b_instr = gr.Textbox(label="What should change?", placeholder="e.g. make the chair look lighter", scale=4)
        b_go = gr.Button("Generate", variant="primary", scale=1)
    b_info = gr.Markdown(elem_id="binfo")
    with gr.Row():
        b_c1 = gr.Image(label="Result 1", type="pil", interactive=False, elem_id="res1")
        b_c2 = gr.Image(label="Result 2", type="pil", interactive=False, elem_id="res2")
    with gr.Row():
        b_k1, b_k2 = gr.Button("Keep result 1"), gr.Button("Keep result 2")
        b_drop, b_undo = gr.Button("Discard both"), gr.Button("Undo last keep")
    b_go.click(bl_generate, [b_cur, b_instr], [b_c1, b_c2, b_info])
    for btn, w in ((b_k1, 1), (b_k2, 2)):
        btn.click(lambda c, x, y, h, w=w: bl_keep(w, c, x, y, h), [b_cur, b_c1, b_c2, b_hist],
                  [b_cur, b_view, b_hist, b_c1, b_c2, b_instr, b_info])
    b_drop.click(bl_discard, [], [b_c1, b_c2, b_info])
    b_undo.click(bl_undo, [b_cur, b_hist], [b_cur, b_view, b_hist, b_info])
    baseline_demo.load(bl_load, None, [b_cur, b_view, head_bl])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--baseline", action="store_true", help="study baseline: free-text whole-image editing (direct prompting)")
    ap.add_argument("--participant", default="anon", help="participant id for the study log")
    ap.add_argument("--room", default="room", help="start room: a name in assets/ (room, room2, practice) or an image path")
    ap.add_argument("--study", action="store_true", help="user study: Tool A (baseline) at /a, Tool B (RoomTrace) at "
                    "/b on one server and one set of models; ?room=room2&p=P01 picks the room and participant")
    ap.add_argument("--tool", default="", help="study label shown as the page title, e.g. A or B (hides which tool is ours)")
    ap.add_argument("--share", action="store_true", help="public *.gradio.live link (always with --auth)")
    ap.add_argument("--auth", help="user:password required to open the demo")
    args = ap.parse_args()
    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    if args.share and not auth:
        raise SystemExit("--share needs --auth user:password")
    if args.study:
        import uvicorn
        from fastapi import FastAPI
        LOG["dir"] = ROOT / "outputs" / "study_logs" / f"study_{time.strftime('%Y%m%d-%H%M%S')}"
        LOG["dir"].mkdir(parents=True, exist_ok=True)
        print(f"[study] logs: {LOG['dir']}", flush=True)
        HEAD.update(roomtrace="Tool B", baseline="Tool A")
        demo.title, baseline_demo.title = "Tool B", "Tool A"
        load_models()
        srv = FastAPI()
        for blk, path in ((baseline_demo, "/a"), (demo, "/b")):
            blk.queue(default_concurrency_limit=1)
            srv = gr.mount_gradio_app(srv, blk, path=path, auth=auth, js=DRAW_JS, css=DRAW_CSS)
        print(f"[study] ready: http://<node>:{args.port}/a (Tool A)  /b (Tool B)", flush=True)
        uvicorn.run(srv, host="0.0.0.0", port=args.port)
        raise SystemExit(0)
    cond = "baseline" if args.baseline else "roomtrace"
    (ROOT / "outputs" / "study_logs").mkdir(parents=True, exist_ok=True)
    LOG["path"] = ROOT / "outputs" / "study_logs" / f"{cond}_{args.participant}_{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    print(f"[{cond}] study log: {LOG['path']}", flush=True)
    load_models()
    log_event("start", condition=cond, participant=args.participant, room=str(ROOM_FILE), tool=args.tool)
    save_room(START)
    (baseline_demo if args.baseline else demo).queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0", server_port=args.port, js=DRAW_JS, css=DRAW_CSS,
                                                    share=args.share, auth=auth)
