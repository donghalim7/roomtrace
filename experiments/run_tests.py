"""RoomTrace FLUX 3 Image Klein feasibility tests (run on a single local GPU).

Phases keep peak memory under 48 GB: the prompt upsampler (pup) and the
image pipeline are never on the GPU at the same time.
"""
import gc, json, time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # repo root
OUT = ROOT / "outputs" / "whole_image"; OUT.mkdir(parents=True, exist_ok=True)
SEED = 1
KEEP = ("Keep the room layout, window, walls, bed position, desk position and "
        "camera angle exactly the same as the reference.")

room = Image.open(ROOT / "assets" / "room.jpg").convert("RGB")
room.thumbnail((1024, 1024))

# name -> edit request on the original room (T1, T2)
EDITS = {
    "t1_scandi": "Restyle the room in a Scandinavian minimal style.",
    "t1_vintage": "Restyle the room in a warm vintage style.",
    "t2_light_A": "Change only the lighting to warm, dim indirect lamp light in the evening.",
    "t2_light_B": "Change only the lighting to bright, cool daylight from a white ceiling light.",
    "t2_furn_A": "Replace only the bed with a slim, low-profile light oak bed frame.",
    "t2_furn_B": "Replace only the bed with a bulky, upholstered dark grey bed.",
}
ROUND2 = ("t3_round2", "t2_light_A", "Change only the bedding to sage green linen.")


def load_pup():
    from huggingface_hub import hf_hub_download
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    pid = "black-forest-labs/flux-3-image-klein-pup"
    proc = AutoProcessor.from_pretrained(pid)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(pid, dtype=torch.bfloat16, device_map="cuda").eval()
    sp = json.load(open(hf_hub_download(pid, "system_prompts.json")))
    return proc, model, sp


def upsample(pup, prompt, images):
    proc, model, sp = pup
    text = ("Reference images follow in order (the first image, the second image, ...).\n"
            f"User request: {prompt}\nOutput the caption.")
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": text}]
    msgs = [{"role": "system", "content": sp["i2i"]}, {"role": "user", "content": content}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt", enable_thinking=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=3584, do_sample=False)
    return proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def load_pipe():
    from diffusers import ModularPipeline
    pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
    pipe.load_components(dtype=torch.bfloat16)
    pipe.to("cuda")
    return pipe


def edit(pipe, caption, ref):
    torch.cuda.synchronize(); t = time.time()
    img = pipe(prompt=caption, image=ref, generator=torch.Generator().manual_seed(SEED), output="images")[0]
    torch.cuda.synchronize()
    return img, time.time() - t


def free(*objs):
    for o in objs:
        del o
    gc.collect(); torch.cuda.empty_cache()


log = {"gpu": torch.cuda.get_device_name(0), "seed": SEED, "captions": {}, "latency_s": {}, "load_s": {}}

# Phase 1: captions for T1/T2
t = time.time(); pup = load_pup(); log["load_s"]["pup"] = time.time() - t
for k, req in EDITS.items():
    t = time.time()
    log["captions"][k] = upsample(pup, f"{req} {KEEP}", [room])
    log["latency_s"][f"pup_{k}"] = time.time() - t
    print("caption", k, f"{log['latency_s'][f'pup_{k}']:.1f}s", flush=True)
proc, model, sp = pup; del pup, proc, model; gc.collect(); torch.cuda.empty_cache()

# Phase 2: images for T1/T2
t = time.time(); pipe = load_pipe(); log["load_s"]["pipe"] = time.time() - t
outs = {}
for k, cap in log["captions"].items():
    img, dt = edit(pipe, cap, room)
    img.save(OUT / f"{k}.png"); outs[k] = img
    log["latency_s"][k] = dt
    print("image", k, f"{dt:.1f}s", img.size, flush=True)
del pipe; gc.collect(); torch.cuda.empty_cache()

# Phase 3: caption for T3 (second edit on top of round 1)
name, base, req = ROUND2
pup = load_pup()
log["captions"][name] = upsample(pup, f"{req} Keep the warm lighting and everything else unchanged. {KEEP}", [outs[base]])
proc, model, sp = pup; del pup, proc, model; gc.collect(); torch.cuda.empty_cache()

# Phase 4: image for T3
pipe = load_pipe()
img, dt = edit(pipe, log["captions"][name], outs[base])
img.save(OUT / f"{name}.png"); log["latency_s"][name] = dt
print("image", name, f"{dt:.1f}s", flush=True)
log["peak_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9

json.dump(log, open(OUT / "run_log.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("DONE", json.dumps({k: round(v, 1) for k, v in log["latency_s"].items()}), flush=True)
