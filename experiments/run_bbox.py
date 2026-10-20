"""Region-scoped A/B test: the user boxes an object, FLUX 3 Klein edits only that region.

Box format and upsampler scaffold follow the reference code (flux3/bbox.py, flux3/pup.py,
vendored as app/flux3_bbox.py). Phases keep the upsampler and the pipeline off the GPU at the same time.
"""
import gc, json, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "app"))
import flux3_bbox as bbox

ROOT = Path(__file__).resolve().parents[1]  # repo root
OUT = ROOT / "outputs" / "region"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 1
SCAFFOLD = ("Reference images follow in attachment order: ref_image_0, ref_image_1, ...\n"
            "User editing instruction: {instruction}\n"
            "Decide the edit, imagine the target image, and output the annotation record.")

room = Image.open(ROOT / "assets" / "room.jpg").convert("RGB"); room.thumbnail((1024, 1024))
W, H = room.size

# boxes are [y_min, x_min, y_max, x_max] on the 0-1000 canvas
BED = [400, 540, 940, 1000]
CHAIR = [470, 435, 730, 545]
EDITS = {
    "b1_bed_A": ("bed_1", BED, "Replace the bed <bed_1> with a slim, low-profile light oak bed frame with white bedding."),
    "b1_bed_B": ("bed_1", BED, "Replace the bed <bed_1> with a bulky, upholstered dark grey bed with white bedding."),
    "b2_chair_A": ("chair_1", CHAIR, "Replace the desk chair <chair_1> with a white minimalist molded plastic chair."),
    "b2_chair_B": ("chair_1", CHAIR, "Replace the desk chair <chair_1> with a woven rattan armchair."),
}
KEEP = " Everything outside the box stays identical to the source."


def load_pup():
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    pid = "black-forest-labs/flux-3-image-klein-pup"
    proc = AutoProcessor.from_pretrained(pid)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(pid, dtype=torch.bfloat16, device_map="cuda").eval()
    sp = json.load(open(hf_hub_download(pid, "system_prompts.json")))
    return proc, model, sp


def upsample_bbox(pup, instruction, rows, ref):
    proc, model, sp = pup
    text = SCAFFOLD.format(instruction=bbox.upsampling_input(instruction, rows))
    msgs = [{"role": "system", "content": sp["i2i_bbox"]},
            {"role": "user", "content": [{"type": "image", "image": ref}, {"type": "text", "text": text}]}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt", enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=3584, do_sample=False)
    caption = proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return bbox.reconcile(caption, rows)


def box_mask(box, dilate_px=12, feather_px=10):
    """1 inside the (dilated) box, 0 outside, with a soft edge."""
    y1, x1, y2, x2 = box
    m = Image.new("L", (W, H), 0)
    px = [int(x1 / 1000 * W) - dilate_px, int(y1 / 1000 * H) - dilate_px,
          int(x2 / 1000 * W) + dilate_px, int(y2 / 1000 * H) + dilate_px]
    m.paste(255, (max(0, px[0]), max(0, px[1]), min(W, px[2]), min(H, px[3])))
    return m.filter(ImageFilter.GaussianBlur(feather_px)), px


def outside_diff(img, box):
    """Mean absolute RGB difference (0-255) to the original, outside the dilated box only."""
    _, px = box_mask(box)
    a = np.asarray(img.resize((W, H)), dtype=np.float32); b = np.asarray(room, dtype=np.float32)
    keep = np.ones((H, W), bool); keep[max(0, px[1]):px[3], max(0, px[0]):px[2]] = False
    return float(np.abs(a - b)[keep].mean())


log = {"seed": SEED, "boxes": {"bed": BED, "chair": CHAIR}, "captions": {}, "latency_s": {}, "outside_mad": {}}

t = time.time(); pup = load_pup(); log["load_pup_s"] = time.time() - t
for k, (rid, box, instr) in EDITS.items():
    t = time.time()
    rows = bbox.to_canvas([{"id": rid, "from": "ref_image_0", "src_bbox": [v / 1000 for v in box],
                            "tgt_bbox": [v / 1000 for v in box], "desc": ""}])
    log["captions"][k] = upsample_bbox(pup, instr + KEEP, rows, room)
    log["latency_s"]["pup_" + k] = time.time() - t
    print("caption", k, f"{log['latency_s']['pup_' + k]:.1f}s", flush=True)
proc, model, sp = pup; del pup, proc, model; gc.collect(); torch.cuda.empty_cache()

from diffusers import ModularPipeline
t = time.time()
pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
pipe.load_components(dtype=torch.bfloat16); pipe.to("cuda")
log["load_pipe_s"] = time.time() - t

for k, (rid, box, _) in EDITS.items():
    torch.cuda.synchronize(); t = time.time()
    img = pipe(prompt=log["captions"][k], image=room, generator=torch.Generator().manual_seed(SEED), output="images")[0]
    torch.cuda.synchronize(); log["latency_s"][k] = time.time() - t
    img = img.resize((W, H)); img.save(OUT / f"{k}_raw.png")
    mask, _ = box_mask(box)
    comp = Image.composite(img, room, mask); comp.save(OUT / f"{k}_composite.png")
    log["outside_mad"][k] = {"raw": outside_diff(img, box), "composite": outside_diff(comp, box)}
    print("image", k, f"{log['latency_s'][k]:.1f}s", log["outside_mad"][k], flush=True)

# yesterday's whole-image (no box) bed edits, same metric, for comparison
for k in ("t2_furn_A", "t2_furn_B"):
    log["outside_mad"][k + "_nobox"] = {"raw": outside_diff(Image.open(ROOT / "outputs" / "whole_image" / f"{k}.png").convert("RGB"), BED)}
log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
json.dump(log, open(OUT / "run_bbox_log.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("DONE", json.dumps(log["outside_mad"]), flush=True)
