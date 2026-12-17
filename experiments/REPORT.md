# FLUX feasibility report (2026-10-19)

- Model: `black-forest-labs/flux-3-image-klein` (distilled, BF16, diffusers ModularPipeline) + prompt upsampler `black-forest-labs/flux-3-image-klein-pup`
- GPU: 1× NVIDIA RTX A6000 48 GB. Upsampler and pipeline loaded in separate phases to fit memory.
- Input: `assets/room.jpg` resized to 1024×576. Seed 1 for every edit. Every request appended "keep layout, window, walls, bed, desk and camera unchanged".
- Script: `experiments/run_tests.py`. Outputs: `outputs/whole_image/*.png`; summary image `docs/images/whole_image_tests.jpg`.

| Test | Output | Result | Notes |
|---|---|---|---|
| T1 Structure preservation | t1_scandi, t1_vintage | Pass | Window, bed, desk and camera stable; style edits also swap or remove props (shelves, plants) |
| T2 Attribute isolation: lighting | t2_light_A / t2_light_B | Pass | Furniture and layout identical; warm-light A also turns the window to evening |
| T2 Attribute isolation: furniture | t2_furn_A / t2_furn_B | Pass | Only the bed changes; A (slim oak) differs subtly, B (bulky grey) clearly |
| T3 Preference carryover | t3_round2 (from t2_light_A) | Pass | Bedding turned sage green; warm evening lighting kept |
| T4 Latency | — | Pass | Image edit 16.4–20.8 s (16 steps); upsampler caption 7–9 s (21.6 s first call); `flash-linear-attention` not installed, so captions could be faster |

Caveat: `run_log.json` (full captions) was not saved in this run because of an encoding bug; the bug is fixed in `experiments/run_tests.py`.

# Region editing and profile LLM (2026-10-20)

- Region edits: `experiments/run_bbox.py` (box + restore outside). Mean absolute RGB difference outside the box: 5.8–8.7 raw, 0.03–0.15 after restoring outside pixels; whole-image edits without a box: 7.2–7.8. Summary image `docs/images/region_tests.jpg`.
- Small objects: a desk lamp did not grow with a scaled target box alone; it grew after zoomed-in (crop-and-upscale) editing, now used in `app/app.py`. Example `docs/images/lamp_zoomed_edit.jpg` (one case, qualitative).
- Profile LLM: `experiments/run_profile_llm.py`, 4 feedback cases. Valid JSON: prompt upsampler 0/4, base Qwen3.5-9B 4/4.
- Demo latency: one A/B round (two candidates) took 49–91 s on two A6000s.

# Lighting and shadows (2026-12-17)

- Script: `experiments/run_relight_shadow.py` (A100 80 GB x2, seed 1, 1024x576). One run per case; qualitative.
- Baseline = direct prompting: the plain sentence on the whole image, nothing restored (`app.direct_edit`).
- Mean absolute RGB difference outside the lamp box (window region in brackets):

| Case | Baseline | Old (box restore) | Whole-room relight | Lamp local (falloff) |
|---|---|---|---|---|
| L1 desk lamp, warm | 5.2 (5.4) | 0.0 (0.0) | 69.6 (121.3) | 0.7 (0.4) |
| L2 bedside lamp, cool | 7.8 (5.1) | 0.0 (0.0) | 33.1 (13.1) | 1.7 (0.7) |

- Whole-room relight for a lamp is physically wrong in this sunlit room (the whole room and the sky change); a first option text containing "evening" also made the model change the time of day. Lamp options now drop time-of-day words, and a lamp edit is composited with a distance falloff around the lamp.
- Lamp local vs. the baseline image under the same falloff: 0.7 vs 0.7 (L1), 1.7 vs 1.9 (L2): the gain comes from the falloff, not the prompt.
- A zoomed crop wide enough for the light pool made the lamp small and the model switched it off; the lamp edit is now generated on the whole image.
- Room lighting (L3, ceiling light, warm evening): whole-room relight is consistent (night window, sun patches gone); baseline looks similar; old box restore darkens only the window. Low-frequency light transfer dulls the window, so `raw` is the default.
- Shadows: changed-pixel mask (threshold 20) keeps a grown plant whole with its wall shadow (S2; the old box restore cut the top); for a chair and a bed (S1, S3) the model added no shadow outside the box, so results equal the old ones.
