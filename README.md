# RoomTrace

Discovering interior preferences through contrastive image feedback. Team AGIS term project (KAIST, Generative Models and Unsupervised Learning, Fall 2026).

A user circles one object in a room photo and may add a vague complaint ("looks too heavy"). The system shows two readings of that complaint, each changing one attribute of the object, and records the choice in an editable taste profile, including what the user's words meant.

![Two readings of "want a bigger lamp"](docs/images/demo_two_readings.jpg)

## Layout

```
app/
  app.py              Gradio playground (circle → complaint → A/B → taste profile)
  flux3_bbox.py       box format helpers, vendored from black-forest-labs/flux-3-image-klein (Apache-2.0)
experiments/
  run_tests.py        whole-image feasibility tests (structure, attribute isolation, carryover, latency)
  run_bbox.py         region edits with outside-pixel restore
  run_profile_llm.py  profile-LLM JSON test (upsampler vs. base Qwen3.5-9B)
  REPORT.md           results
tools/
  e2e_demo.py         headless-browser round trip against a running demo
  capture_demo.py     high-DPI screenshots of two demo rounds
  api_check.py        call /generate through gradio_client and save A/B
assets/room.jpg       example room photo
docs/images/          result figures
```

## Models

| Role | Model | GPU (2× A6000 48 GB) |
|---|---|---|
| Image editing | `black-forest-labs/flux-3-image-klein` (5.6B, distilled, BF16) | 0 (~39 GB) |
| Scene caption + box table | `black-forest-labs/flux-3-image-klein-pup` (Qwen3.5-9B fine-tune) | 1 |
| Taste profile, two readings | `Qwen/Qwen3.5-9B` | 1 (with pup, ~38 GB) |

All models are used frozen. FLUX 3 Image Klein is released under the FLUX Kommunity License (non-commercial); accept it on the model pages before downloading:

- https://huggingface.co/black-forest-labs/flux-3-image-klein
- https://huggingface.co/black-forest-labs/flux-3-image-klein-pup

## Setup

```bash
conda create -n roomtrace python=3.11 -y && conda activate roomtrace
pip install -r requirements.txt
hf auth login                      # a token with read access
python -m playwright install chromium   # only for tools/
```

## Run

The playground needs two A6000-class GPUs. On a SLURM cluster:

```bash
salloc -p a6000 --gres=gpu:2 -c 12 --mem=96G -t 04:00:00 --no-shell
srun --jobid=<JOBID> --overlap python app/app.py --port 7860
# a password-protected public link (images pass through Gradio's tunnel servers):
srun --jobid=<JOBID> --overlap python app/app.py --port 7860 --share --auth user:password
```

Use: circle or paint over one object, type its name, optionally pick or type a complaint, press **Generate A / B** (about 50–90 s), then choose. After a choice, wait until the editor stops showing "processing" before drawing the next circle.

Experiments (one GPU each is enough; run `run_tests.py` before `run_profile_llm.py`):

```bash
python experiments/run_tests.py
python experiments/run_bbox.py
python experiments/run_profile_llm.py                 # upsampler
python experiments/run_profile_llm.py Qwen/Qwen3.5-9B # base model
```

Outputs go to `outputs/` (git-ignored).

## Known issues

- After choosing A or B the editor reloads for ~10 s; strokes drawn during that time are lost.
- Restoring pixels outside the region can cut the shadow of an object that grows.
- When stopping the app through `srun`, check that no `app.py` process is left on the GPU node.
