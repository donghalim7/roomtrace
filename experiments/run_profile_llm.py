"""Can the FLUX prompt upsampler (Qwen3.5-9B fine-tune) double as the taste-profile LLM?

Each case gives the model the A/B images, the user's choice and marks, and the current profile, and
asks for an updated profile as JSON. We check: JSON validity, schema, and whether the update matches
the choice (simple keyword checks, reported per case; read the outputs too).
Usage: python experiments/run_profile_llm.py [model_id]   (default: the pup upsampler; run run_tests.py first)
"""
import json, sys, time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]  # repo root
MODEL = sys.argv[1] if len(sys.argv) > 1 else "black-forest-labs/flux-3-image-klein-pup"
TAG = MODEL.split("/")[-1]

SYSTEM = """You maintain a user's interior-design taste profile for a room-editing app.
The user saw two candidate images of the same room, A and B, that differ in one attribute, and gave feedback.
Update the profile from this feedback. Output ONLY one JSON object, no prose, with this schema:
{"profile": [{"attribute": one of ["color","material","furniture","lighting","layout"],
              "value": short phrase describing the preferred or disliked option as seen in the images,
              "stance": one of ["like","dislike","keep","unsure"],
              "confidence": number between 0 and 1,
              "evidence": short phrase naming the round and choice}],
 "next_axis": the attribute in the profile with the lowest confidence (or one not yet in the profile)}
Keep existing profile items unless the feedback contradicts them."""

img = lambda n: Image.open(ROOT / "outputs" / "whole_image" / f"{n}.png").convert("RGB").resize((768, 432))
CASES = [
    {"name": "light_choose_A", "A": "t2_light_A", "B": "t2_light_B", "round": 1, "axis": "lighting",
     "feedback": "I prefer A.", "profile": [],
     "expect": {"attribute": "lighting", "stance": "like", "words": ["warm", "dim", "indirect", "evening", "lamp"]}},
    {"name": "light_choose_B", "A": "t2_light_A", "B": "t2_light_B", "round": 1, "axis": "lighting",
     "feedback": "I prefer B.", "profile": [],
     "expect": {"attribute": "lighting", "stance": "like", "words": ["bright", "cool", "daylight", "white", "ceiling"]}},
    {"name": "bed_choose_A_keep_color", "A": "t2_furn_A", "B": "t2_furn_B", "round": 2, "axis": "furniture",
     "feedback": "I prefer A. Keep the color palette. The grey bed feels too heavy.",
     "profile": [{"attribute": "lighting", "value": "warm indirect lamp light", "stance": "like", "confidence": 0.7, "evidence": "R1: chose A"}],
     "expect": {"attribute": "furniture", "stance": "like", "words": ["oak", "light", "slim", "low", "wood"]}},
    {"name": "bed_neither", "A": "t2_furn_A", "B": "t2_furn_B", "round": 3, "axis": "furniture",
     "feedback": "Neither. I don't like either bed.",
     "profile": [{"attribute": "lighting", "value": "warm indirect lamp light", "stance": "like", "confidence": 0.7, "evidence": "R1: chose A"}],
     "expect": {"attribute": "furniture", "stance": None, "words": []}},
]


def user_msg(c):
    text = (f"Round {c['round']}. The varied attribute was: {c['axis']}.\n"
            f"First image = A, second image = B.\n"
            f"User feedback: {c['feedback']}\n"
            f"Current profile: {json.dumps(c['profile'])}\n"
            "Output the updated profile JSON.")
    return [{"type": "image", "image": img(c["A"])}, {"type": "image", "image": img(c["B"])}, {"type": "text", "text": text}]


def parse(text):
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`"); s = s[s.find("{"):]
    try:
        return json.loads(s[s.find("{"): s.rfind("}") + 1]), None
    except Exception as e:
        return None, str(e)


def check(c, obj):
    if not isinstance(obj, dict) or not isinstance(obj.get("profile"), list):
        return {"schema": False}
    items = [p for p in obj["profile"] if isinstance(p, dict)]
    keys_ok = all({"attribute", "value", "stance", "confidence", "evidence"} <= set(p) for p in items)
    e = c["expect"]
    hit = [p for p in items if p.get("attribute") == e["attribute"]]
    res = {"schema": keys_ok, "has_attr": bool(hit), "kept_prior": all(
        any(q.get("attribute") == p["attribute"] for q in items) for p in c["profile"])}
    if hit and e["stance"]:
        v = str(hit[0].get("value", "")).lower()
        res["stance_ok"] = hit[0].get("stance") == e["stance"]
        res["value_matches_choice"] = any(w in v for w in e["words"])
    if hit and e["stance"] is None:
        res["neither_not_like"] = hit[0].get("stance") != "like"
    return res


from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
t = time.time()
proc = AutoProcessor.from_pretrained(MODEL)
model = Qwen3_5ForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
print(f"loaded {MODEL} in {time.time() - t:.0f}s", flush=True)

results = []
for c in CASES:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_msg(c)}]
    inp = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                   return_tensors="pt", enable_thinking=False).to(model.device)
    t = time.time()
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=800, do_sample=False)
    text = proc.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    obj, err = parse(text)
    r = {"case": c["name"], "latency_s": round(time.time() - t, 1), "json_ok": obj is not None,
         "checks": check(c, obj) if obj else {}, "raw": text}
    results.append(r)
    print(json.dumps({k: v for k, v in r.items() if k != "raw"}), flush=True)
    print("   RAW:", text[:600].replace("\n", " "), flush=True)

json.dump(results, open(ROOT / "outputs" / f"profile_llm_{TAG}.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("DONE", TAG)
