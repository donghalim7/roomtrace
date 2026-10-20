"""RoomTrace minimal demo: box a region, compare two FLUX 3 Klein variants, build an editable taste profile.

GPU 0: FLUX 3 Image Klein. GPU 1: its prompt upsampler (pup) + Qwen3.5-9B as the profile LLM (both fit in 48 GB).
Run on a 2-GPU node:  python app/app.py --port 7860 [--share --auth user:password]
"""
import argparse, json, re, time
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
FALLBACK = {
    "material": ("light natural oak", "dark walnut wood"),
    "color": ("warm cream and beige tones", "cool grey and white tones"),
    "form": ("slim, minimal shape", "bulky, upholstered shape"),
    "style": ("modern Scandinavian style", "vintage style"),
}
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
             'Output only JSON: {"A": short phrase, "B": short phrase}.')
    liked = [f"{r['attribute']}: {r['value']} ({r['stance']})" for r in profile if r["object"] == obj]
    text = f"Object: {obj}. Attribute to vary: {axis}. Already decided for this object: {liked or 'nothing'}."
    obj_json = json_of(chat(M["llm_proc"], M["llm"], sys_p, [{"type": "image", "image": crop}, {"type": "text", "text": text}], 120))
    if obj_json and isinstance(obj_json.get("A"), str) and isinstance(obj_json.get("B"), str):
        return obj_json["A"], obj_json["B"], "llm"
    return *FALLBACK[axis], "fallback"


INTERP_ATTRS = ["color", "material", "form", "size", "style", "pattern"]
COMPLAINTS = ["(nothing specific)", "looks too heavy", "too dark", "too plain", "doesn't match the room"]


def interpret_pair(crop, obj, complaint, profile):
    """Two different readings of a vague complaint, each changing ONE different attribute of the object."""
    sys_p = ("You help a non-expert redesign one object in their room. The user gave a vague complaint. "
             "Propose two DIFFERENT interpretations of what could fix it, each changing exactly one attribute "
             f"of the object, and the two must use different attributes from {INTERP_ATTRS}. "
             'Output only JSON: {"A": {"attribute": ..., "change": short phrase}, "B": {"attribute": ..., "change": short phrase}}.')
    learned = [f"'{r['attribute'][7:]}' meant {r['value']}" for r in profile if r["attribute"].startswith("means: ")]
    text = (f"Object: {obj}. Complaint: \"{complaint}\". "
            f"Earlier, for this user: {learned or 'nothing learned yet'}. Put the likelier reading as A.")
    j = json_of(chat(M["llm_proc"], M["llm"], sys_p, [{"type": "image", "image": crop}, {"type": "text", "text": text}], 160))
    try:
        a, b = j["A"], j["B"]
        if a["attribute"] in INTERP_ATTRS and b["attribute"] in INTERP_ATTRS and a["attribute"] != b["attribute"]:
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


def edit_region(base, box_px, obj, option, attribute="", hint=""):
    """Edit only the marked object, zoomed in: crop around it, upscale so the object is large for the model,
    edit, scale back and paste. A size change gets a scaled target box (anchored at the bottom centre).
    Pixels outside the union of source and target boxes are restored from base."""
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
    instr = f"Change the {obj} <obj_1> to: {option}. {keep} Everything else stays identical to the source."
    out = M["pipe"](prompt=caption_for(instr, rows, zimg), image=zimg,
                    generator=torch.Generator().manual_seed(SEED), output="images")[0]
    gen = base.copy()
    gen.paste(out.resize((cw, ch), Image.LANCZOS), (c0x, c0y))
    pad = int(max(12, 0.15 * max(u[2] - u[0], u[3] - u[1])))
    mask = Image.new("L", (W, H), 0)
    mask.paste(255, (max(0, int(u[0]) - pad), max(0, int(u[1]) - pad), min(W, int(u[2]) + pad), min(H, int(u[3]) + pad)))
    return Image.composite(gen, base, mask.filter(ImageFilter.GaussianBlur(max(6, pad // 2))))


# ---------------------------------------------------------------- UI logic
def box_from_strokes(ed, size):
    """Bounding box (x1, y1, x2, y2) of everything the user painted or circled, in image pixels."""
    import numpy as np
    layers = (ed or {}).get("layers") or []
    alpha = None
    for layer in layers:
        if layer is None:
            continue
        a = np.asarray(layer.convert("RGBA").resize(size))[..., 3] > 0
        alpha = a if alpha is None else (alpha | a)
    if alpha is None or not alpha.any():
        return None
    ys, xs = np.nonzero(alpha)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def to_rows(profile):
    return [[r[c] for c in COLS] for r in profile]


def generate(base, ed, obj, chip, words, profile):
    box_px = box_from_strokes(ed, base.size)
    if box_px is None or not obj.strip():
        raise gr.Error("Circle or paint over the object first, and name it.")
    if (box_px[2] - box_px[0]) < 16 or (box_px[3] - box_px[1]) < 16:
        raise gr.Error("That mark is too small. Circle the whole object.")
    obj = obj.strip().lower()
    complaint = (words or "").strip() or ("" if chip in (None, COMPLAINTS[0]) else chip)
    if complaint:
        t = time.time()
        (att_a, ch_a), (att_b, ch_b), src = interpret_pair(base.crop(box_px), obj, complaint, profile)
        a = edit_region(base, box_px, obj, ch_a, att_a, complaint)
        b = edit_region(base, box_px, obj, ch_b, att_b, complaint)
        info = (f"Two readings of **“{complaint}”** for the **{obj}**.  A ({att_a}): *{ch_a}*  ·  "
                f"B ({att_b}): *{ch_b}*  ({'profile LLM' if src == 'llm' else 'fallback'}, {time.time() - t:.0f} s)")
        return a, b, {"obj": obj, "mode": "interpret", "complaint": complaint, "attrs": [att_a, att_b],
                      "changes": [ch_a, ch_b]}, info
    done = {r["attribute"] for r in profile if r["object"] == obj}
    axis = next((a for a in AXES if a not in done), None)
    if axis is None:
        raise gr.Error(f"All attributes of the {obj} are decided. Circle another object.")
    t = time.time()
    opt_a, opt_b, src = propose_pair(base.crop(box_px), obj, axis, profile)
    a = edit_region(base, box_px, obj, opt_a, axis)
    b = edit_region(base, box_px, obj, opt_b, axis)
    info = (f"This round varies the **{axis}** of the **{obj}**.  A: *{opt_a}*  ·  B: *{opt_b}*  "
            f"({'proposed by the profile LLM' if src == 'llm' else 'fallback options'}, {time.time() - t:.0f} s)")
    return a, b, {"obj": obj, "mode": "axis", "axis": axis}, info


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
                "evidence": f"R{rnd}: chose {choice} for '{pending['complaint']}'" + (f"; note: {note}" if note else "")}
        meaning = {"object": obj, "attribute": f"means: {pending['complaint']}",
                   "value": axis if which != "N" else f"not {attrs[0]}, not {attrs[1]}",
                   "stance": "like" if which != "N" else "dislike", "confidence": 0.4, "evidence": f"R{rnd}: chose {choice}"}
        profile = [r for r in profile if not (r["object"] == obj and r["attribute"] in (item["attribute"], meaning["attribute"]))]
        profile += [item, meaning]
    else:
        item = profile_item(a, b, obj, pending["axis"], choice, note, rnd)
        item["stance"] = "dislike" if which == "N" else "like"
        profile = [r for r in profile if not (r["object"] == obj and r["attribute"] == item["attribute"])] + [item]
    if which == "A":
        base = a
    elif which == "B":
        base = b
    return profile, to_rows(profile), base, base, [], None, None, {}, "", \
        f"Recorded: {item['object']} / {item['attribute']} → {item['value']} ({item['stance']}, {item['confidence']})"


def edit_profile(df):
    """The user corrects the profile directly (DG3)."""
    rows = df.values.tolist() if hasattr(df, "values") else df
    out = []
    for r in rows:
        if r and r[0] and r[1]:
            rec = dict(zip(COLS, r))
            try:
                rec["confidence"] = float(rec["confidence"])
            except (TypeError, ValueError):
                rec["confidence"] = 0.5
            out.append(rec)
    return out


START = Image.open(ROOT / "assets" / "room.jpg").convert("RGB").resize((1024, 576))
with gr.Blocks(title="RoomTrace demo") as demo:
    gr.Markdown("## RoomTrace demo\nCircle an object, name it, optionally say what bothers you, then compare two variants that each change **one** attribute.")
    base, pts, profile, pending = gr.State(START), gr.State([]), gr.State([]), gr.State({})
    with gr.Row():
        with gr.Column(scale=3):
            canvas = gr.ImageEditor(value=START, label="Current room: drag to circle or paint over one object",
                                    type="pil", sources=(), transforms=(), layers=False, canvas_size=(1024, 576),
                                    brush=gr.Brush(colors=["#E5484D"], default_size=10, color_mode="fixed"),
                                    eraser=gr.Eraser(default_size=24))
            status = gr.Markdown("Drag over the object you want to change (a rough circle is enough).")
            with gr.Row():
                obj = gr.Textbox(label="Object in the box", placeholder="e.g. bed, chair, rug", scale=3)
                go = gr.Button("Generate A / B", variant="primary", scale=1)
            chip = gr.Radio(COMPLAINTS, value=COMPLAINTS[0], label="What bothers you about it? (optional)")
            words = gr.Textbox(label="…or in your own words (optional)", placeholder="e.g. it feels cramped")
        with gr.Column(scale=2):
            prof = gr.Dataframe(headers=COLS, label="Taste profile (AI estimate, editable)", interactive=True,
                                col_count=(len(COLS), "fixed"), wrap=True)
            last = gr.Markdown()
    info = gr.Markdown()
    with gr.Row():
        img_a = gr.Image(label="A", interactive=False, type="pil")
        img_b = gr.Image(label="B", interactive=False, type="pil")
    note = gr.Textbox(label="Anything else? (optional)", placeholder="e.g. the grey looks too heavy")
    with gr.Row():
        pa, pb, pn = gr.Button("I prefer A"), gr.Button("I prefer B"), gr.Button("Neither")

    go.click(generate, [base, canvas, obj, chip, words, profile], [img_a, img_b, pending, info])
    for btn, w in ((pa, "A"), (pb, "B"), (pn, "N")):
        btn.click(lambda n, a, b, p, pr, bs, w=w: choose(w, n, a, b, p, pr, bs),
                  [note, img_a, img_b, pending, profile, base],
                  [profile, prof, base, canvas, pts, img_a, img_b, pending, note, last])
    prof.input(edit_profile, [prof], [profile])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="public *.gradio.live link (always with --auth)")
    ap.add_argument("--auth", help="user:password required to open the demo")
    args = ap.parse_args()
    auth = tuple(args.auth.split(":", 1)) if args.auth else None
    if args.share and not auth:
        raise SystemExit("--share needs --auth user:password")
    load_models()
    demo.queue(default_concurrency_limit=1).launch(server_name="0.0.0.0", server_port=args.port,
                                                    share=args.share, auth=auth)
