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
  run_relight_shadow.py  lamp / room lighting and shadow-aware edits vs. old and direct-prompting baseline (2 GPUs)
  REPORT.md           results
tools/
  e2e_demo.py         headless-browser round trip against a running demo
  capture_demo.py     high-DPI screenshots of two demo rounds
  api_check.py        call /generate through gradio_client and save A/B
scripts/slurm/        kakao cluster submission (bundle-sbatch): submit.sh, env.sh, sbatch_*.sh
assets/room.jpg       example room photo (study room 1; room2.jpg and practice.jpg come from tools/make_rooms.py)
tools/make_rooms.py   generate candidate study rooms with FLUX 3 Klein text-to-image
tools/sim_driver.py   headless-browser daemon that simulated pilot participants drive one command at a time
experiments/pilot_sim/  LLM-persona pilot of the study protocol (personas, brief, blind pick, analysis); not study data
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

On the kakao cluster, plain `sbatch` is rejected; submit through `bundle-sbatch` with the wrapper (wckey, `debug` partition, 3 h, long job name):

```bash
scripts/slurm/submit.sh app [--share --auth user:password]   # 2 GPUs; log path printed, tunnel hint inside
scripts/slurm/submit.sh exp [tests bbox pup qwen]            # 1 GPU; default runs all four in order
```

Do not set `MODEL_OUTPUT_DIR` yourself: `bundle-sbatch` sets it to `<bundle>/code-output` and refuses a submission that already has it. Logs go to `<bundle>/logs/slurm.out`. The jobs use the conda env `roomtrace` (or `ROOMTRACE_PYTHON=/path/to/python`) and read the HF token from `HF_TOKEN_FILE` (default `~/.cache/huggingface/token`).

Use: circle or paint over one object, type its name, optionally pick or type a complaint, press **Generate A / B** (about 50–90 s), then choose. After a choice the room updates at once; circle the next object.

### User study

Each participant uses both conditions; the page title shows only `--tool A|B`, so nothing says which one is ours.

```bash
ROOMTRACE_AUTH=user:password scripts/slurm/submit.sh app --tool B --room room2 --participant P03 --share   # RoomTrace
ROOMTRACE_AUTH=user:password scripts/slurm/submit.sh app --baseline --tool A --room room --participant P03 --share   # direct prompting
```

One server for both tools (models load once): `scripts/slurm/submit.sh app --study` serves Tool A (baseline) at `/a` and Tool B at `/b`; the room and participant come from the URL, e.g. `http://<node>:7860/b/?room=room2&p=P03`, and logs go to `outputs/study_logs/study_<time>/<condition>_<participant>.jsonl`. On first start it generates `assets/room2.jpg` and `assets/practice.jpg` if they are missing. Another account needs its own HF token with the FLUX licences accepted: `HF_TOKEN_FILE=/path/to/token scripts/slurm/submit.sh app --study`.

- `--baseline`: the user's sentence edits the whole image; each Generate gives two results (same caption, two seeds), so both conditions show two images per round. Keep one, discard both, or undo.
- `--room`: `room`, `room2`, `practice` (files in `assets/`) or an image path.
- Log: `outputs/study_logs/<condition>_<participant>_<time>.jsonl` (events with timestamps and generation latency, so active time = session time − Σ latency). Every accepted room is saved to `…_rooms/stepNN.png` and the latest to `…_final.png` for the blind final-room pick.

Experiments (one GPU each is enough; run `run_tests.py` before `run_profile_llm.py`):

```bash
python experiments/run_tests.py
python experiments/run_bbox.py
python experiments/run_profile_llm.py                 # upsampler
python experiments/run_profile_llm.py Qwen/Qwen3.5-9B # base model
```

Outputs go to `outputs/` (git-ignored).

## Known issues

- The circle is drawn on a plain 2D canvas over the room image (`DRAW_JS` in `app/app.py`); only the stroke points go to the server. The earlier `gr.ImageEditor` re-uploaded its layers about 27 times in 12 s after every choice and froze over a share link and in Safari. Pressing Generate without a new circle reuses the previous one.
- Object edits keep changed pixels connected to the object (shadows, a grown plant); in two of three test cases the model added no new shadow outside the box.
- Lamp lighting is applied only around the lamp; type 'room lighting' or 'ceiling light' as the object to relight the whole room.
- When stopping the app through `srun`, check that no `app.py` process is left on the GPU node.
