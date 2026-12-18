# Language-Guided Robotic Manipulation with SmolVLA

Fine-tuning the pretrained **SmolVLA** vision-language-action model (`lerobot/smolvla_base`, 450M
parameters) on real **SO-100 robot-arm pick-and-place demonstrations** (`lerobot/svla_so100_pickplace`),
using the official Hugging Face **LeRobot** training stack. Trained and evaluated on a single
8 GB laptop GPU (RTX 4060). A small **action-conditioned latent world model** is trained alongside it.

> **Research question:** How effectively can a pretrained VLA model be adapted to a robotic manipulation
> task with demonstration-based fine-tuning, and how much does the amount of data matter?

## Results at a glance (v2)

**These are offline action-prediction errors, not robot task success.** The model's predicted
50-step action chunk is compared with what the demonstrator did. No robot or simulator was run. The
dataset also has a single instruction, so language understanding is not tested.

Evaluation uses 10 held-out episodes, 2 per cube position: 383 frames, scored on identical frames
and mask for every model. Each fine-tuning run is 3,000 steps at batch 16 and takes about 37 min on
an RTX 4060 Laptop. Every setting was trained with 2 seeds.

| Model | Train episodes | Action MAE (°), seed 1000 / 1001 | Mean | First-step MAE (°), mean |
|---|---|---|---|---|
| Train-set mean action (baseline) | – | – | 16.79 | 16.64 |
| Pretrained `smolvla_base` (zero-shot) | 0 | – | 13.00 | 3.47 |
| Hold position, i.e. "don't move" (baseline) | – | – | 9.31 | 1.61 |
| Fine-tuned | 10 | 4.50 / 4.51 | 4.51 | 1.56 |
| Fine-tuned | 20 | 4.18 / 4.23 | 4.21 | 1.53 |
| **Fine-tuned** | 40 | 4.01 / 4.01 | **4.01** | 1.60 |

* **Fine-tuning works.** 40 demonstrations bring MAE from 13.00° (zero-shot) to 4.01°, well below
  the 9.31° of holding still. The result holds for both seeds and every cube position.
* **The zero-shot model is worse than not moving** (negative result).
* **More data helps, modestly:** 4.51° → 4.21° → 4.01° for 10 / 20 / 40 episodes. Seeds differ by
  at most 0.05°, but two seeds are not a significance test.
* **The very next action is no better than holding still** (about 1.6° for both). The gain from
  fine-tuning shows up over the longer horizon: at step 50 it is 6.65° vs 17.13°.
* **v1 was confounded.** The first round's 10-episode subset contained no episodes of one cube
  position, and its validation set had none of another. It also used one seed and a fixed 5,000-step
  schedule that made small runs overfit. As a result, v1 overstated the 10 → 20 episode gain: 1.13°
  there, 0.30° in v2. [docs/experiments.md](docs/experiments.md) lists which v1 conclusions
  survived. The unseen-position experiment (Experiment B) exists only in v1.

**World model** ([docs/world_model.md](docs/world_model.md)). A from-scratch 3.4M-parameter
transformer predicts how frozen DINOv2 image features change 0.5 s ahead, from the current features,
the state and the next 15 actions.
* It halves the error of the "nothing changes" baseline: skill vs. copy is +50% (top camera) and
  +48% (wrist camera), with both seeds agreeing.
* It really uses the actions:
  * with the true actions it beats a no-action version of the same model (+45% / +42% skill);
  * with shuffled actions its error rises by 61–110%.

![data quantity](outputs/plots/v2_data_quantity.png)
![per position](outputs/plots/v2_per_position.png)
![error vs horizon](outputs/plots/v2_error_vs_horizon.png)
![world model](outputs/plots/v2_world_model.png)

Full tables: [outputs/metrics/results_v2.md](outputs/metrics/results_v2.md) (generated). Analysis:
[docs/experiments.md](docs/experiments.md). The v1 results and plots are archived in
`outputs/legacy_v1/`.

## 1. Problem formulation

At each time step *t* the policy receives:

* two RGB images: a fixed **top** camera and a **wrist** camera (480×640 each);
* a natural-language instruction: *"Pick up the cube and place it in the box."*;
* the 6-D robot state *s_t* (5 arm joint angles + gripper, in degrees).

It predicts an **action chunk** *a_{t:t+49}*: the next 50 joint-position targets (1.67 s at 30 fps).
The model is trained by imitation (behavior cloning) on human teleoperated demonstrations, with a
**flow-matching** generative objective.

## 2. Architecture

```
 top cam ──┐                                         noise (50×32)
 wrist cam ┼─► SigLIP (frozen) ─► 64 tokens/cam ─┐        │
 "Pick up the cube…" ─► SmolLM2 token embeddings ├─► SmolLM2 layers 1-16 ──KV──► Action expert (trained)
 joint state ─► state_proj (trained) ─► 1 token ─┘      (frozen)                 16 layers, width 720
                                                                                       │ 10 Euler steps
                                                                                       ▼
                                                                         50 future joint targets
```

| Component | Role | Params | Trained? |
|---|---|---|---|
| SigLIP vision encoder | image → patch features (512×512, pixel-shuffled to 64 tokens per camera) | 86M | frozen |
| SmolLM2 decoder (16 of 32 layers) | fuses vision, language and state tokens | 252M | frozen |
| Action expert | flow-matching transformer; alternates cross-attention to the VLM with joint attention | 98M | **yes** |
| state / action / time projections | map state and noisy actions into the transformers | ~2M | **yes** |

In total, **99.9M of 450M parameters** are trained. Details, with the math, are in
[docs/architecture.md](docs/architecture.md).

**Flow matching in three lines.**
1. With clean actions *A* and noise *ε*: *x_τ = τε + (1−τ)A*.
2. The expert learns the velocity *v_θ(x_τ, τ | obs) ≈ ε − A* with an MSE loss.
3. At inference it starts from noise and takes 10 Euler steps *x ← x − 0.1·v_θ*.

## 3. Dataset

`lerobot/svla_so100_pickplace` (LeRobot format v3.0), inspected with
[scripts/inspect_dataset.py](scripts/inspect_dataset.py):

| | |
|---|---|
| Episodes / frames | 50 / 19,631 at 30 fps (10.9–19.2 s per episode, 13.1 s mean) |
| Cameras | `observation.images.top`, `observation.images.wrist` (480×640 video) |
| State / action | 6-D: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper |
| Tasks | 1: "Pick up the cube and place it in the box." |
| Cube start positions | 5 positions × 10 consecutive episodes (found by [scripts/detect_cube_positions.py](scripts/detect_cube_positions.py)) |

![camera views](outputs/plots/dataset_camera_views.png)
![cube positions](outputs/plots/cube_positions.png)

**Split** (`configs/split_v2.json`, from [scripts/make_split.py](scripts/make_split.py), seed 42):
* Episode-level and **stratified by cube position**: 8 train / 2 validation episodes per position,
  so 40 train / 10 validation in total.
* Validation episodes: 3, 7, 13, 15, 25, 27, 37, 38, 46, 49.
* The training subsets of 10 / 20 / 40 episodes are nested and balanced: 2 / 4 / 8 per position.
* Splitting by episode instead of by frame keeps near-duplicate frames from leaking between train and
  validation.

The v1 split is kept in `configs/split_v1.json`.

## 4. Installation

Requires an NVIDIA GPU (≥ 8 GB) and conda. Tested on Windows 11, Python 3.12, CUDA 12.6.

```bash
bash scripts/setup_env.sh          # Linux / macOS / Git Bash
# or, in PowerShell:
./scripts/setup_env.ps1
```

This creates `./.venv` and installs PyTorch 2.14.1 (cu126) and
`lerobot[smolvla,dataset,training]==0.7.1`. Exact versions are in `requirements.txt` and
`requirements-lock.txt`.

## 5. Reproducing everything

One command runs every stage in order. It skips stages that are already done:

```bash
HF_HUB_OFFLINE=0 bash scripts/run_pipeline.sh   # first run must be online to download model + data
```

Or run the stages individually (`PY=./.venv/python.exe`, or `./.venv/bin/python` on Linux):

```bash
# data, cube positions, stratified split
$PY scripts/inspect_dataset.py
$PY scripts/detect_cube_positions.py           # configs/position_groups.json
$PY scripts/make_split.py                      # configs/split_v2.json

# references on the 10 validation episodes: zero-shot model, then hold-position / mean-action baselines
$PY scripts/evaluate.py --checkpoint lerobot/smolvla_base --name v2_pretrained
$PY scripts/baselines.py

# fine-tuning queue (train -> evaluate -> verify -> delete optimizer state), one GPU job at a time
bash scripts/run_v2.sh v2_smoke_test           # 20-step pipeline check
bash scripts/run_v2.sh                         # 10/20/40 episodes x seeds 1000/1001

# world model: DINOv2 features, overfit check, 4 runs, then the report
bash scripts/run_world_model.sh

# tables + plots from saved files only
$PY scripts/make_report.py                     # v2 -> outputs/metrics/results_v2.md, outputs/plots/v2_*.png
$PY scripts/make_report_v1.py                  # archived v1 report

$PY -m pytest                                  # unit tests
```

**What [scripts/train.py](scripts/train.py) does:**
* It wraps the official `lerobot-train`: a JSON config becomes CLI arguments, and the config,
  environment and hardware info are saved next to the run, along with the full log.
* v2 configs use **clean-run mode**. A run is never resumed. A killed or failed attempt restarts from
  step 0 and is recorded in `run_status.json`; only an out-of-memory crash is retried, once.
* Only the final checkpoint is kept. Its optimizer state is deleted only after the evaluation has
  been verified.
* Uploads are disabled: `--policy.push_to_hub=false`, `--trackio.enable=false`.

### Training configuration (v2)

| Setting | Value |
|---|---|
| Init | `lerobot/smolvla_base` (vision encoder + VLM frozen; expert + projections trained) |
| Steps / batch size | 3,000 / 16 |
| Optimizer | AdamW, lr 1e-4 (LeRobot SmolVLA defaults otherwise) |
| Schedule | linear warmup 300 steps, cosine decay over 3,000 steps |
| Precision | BF16 autocast (accelerate) |
| Seeds | 1000 and 1001 (training), 42 (split), 0 (evaluation noise) |
| Data workers | 2 (planned 4; lowered because system RAM was nearly full; affects speed only) |
| Hardware | RTX 4060 Laptop 8 GB; ~0.72 s/step, 4.34 GB peak GPU memory, ~37 min per run |

On Windows, the "Best power efficiency" power mode throttles background processes, which made
training 2.5× slower. The scripts opt out of this throttling for their own process
([src/utils/winperf.py](src/utils/winperf.py)) without changing any system setting.

## 6. Evaluation protocol

[scripts/evaluate.py](scripts/evaluate.py) runs every model on the **same 10 held-out episodes**,
sampling every 10th frame (383 samples). Both models go through the same preprocessing:
* the official `make_policy` / `make_pre_post_processors` calls;
* the same camera mapping;
* the same dataset normalization statistics.

Noise is fixed (seed 0), so every model sees identical noise. The baselines
([scripts/baselines.py](scripts/baselines.py)) are scored on exactly the same frames and mask.

* **Action MSE / MAE:** the sampled 50-step action chunk vs. the recorded demonstration, in raw joint
  units (degrees). Padded steps past the episode end are masked out.
* **First-step MAE:** error of the very next action only.
* **Per-position MAE** and **error vs. prediction horizon**.
* **Validation flow-matching loss:** the training objective on held-out data, with a fixed noise and
  timestep draw.

## 7. Limitations

* **Offline only.** A low imitation error doesn't guarantee closed-loop success: errors compound, and
  the robot can drift into states never seen in the demonstrations.
* **Small data.** One task, 50 demonstrations, 5 cube positions, and only 10 validation episodes
  (2 per position).
* **Two seeds** per configuration: enough to see the trends above, but not for significance claims.
* **Short schedule:** 3,000 steps, vs. the 20k–30k used in the SmolVLA paper.
* **No language test.** The dataset has a single instruction.
* **Normalization statistics.** They come from LeRobot's dataset-level `stats.json`, which covers all
  50 episodes, validation included. This is the standard LeRobot behavior. It only rescales inputs and
  outputs, but it is a minor information leak. (The world model computes its statistics from training
  episodes only.)
* **"Zero-shot" is unverified.** The baseline is zero-shot for this dataset, but we did not check
  whether these demonstrations overlap with SmolVLA's pretraining mixture.

## 8. Future work

* Closed-loop evaluation: real SO-100 trials per cube position, or a matched simulator, to measure
  success rate.
* 3+ seeds and longer schedules; LoRA on the VLM to adapt perception.
* The unseen-position experiment on the v2 split, rotating over all 5 positions.
* More varied data (distractors, lighting, novel objects, paraphrased instructions) to test language
  grounding.
* Using the world model for planning or to score candidate action chunks.

## Repository layout

```
configs/      v2 run configs, world-model configs (wm_*), split_v2.json, position_groups.json;
              v1/ and split_v1.json (archived)
scripts/      inspect_dataset, detect_cube_positions, make_split, train (+ lerobot entry), evaluate,
              baselines, check_run, finalize_run, run_v2.sh, extract_features, train_world_model,
              run_world_model.sh, make_report (v2), make_report_v1, run_pipeline.sh, setup_env
src/          dataset/splits.py, evaluation/{metrics,evaluator,baselines}.py,
              models/world_model{,_data}.py, utils/{common,cleanup,winperf}.py
tests/        unit tests (splits, metrics, baselines, clean runs, cleanup, world model, cube detection)
docs/         architecture.md, experiments.md, world_model.md
notebooks/    01_dataset_exploration.ipynb
outputs/      metrics/ (JSON, logs, results_v2.md), plots/ (PNG), legacy_v1/ (archived v1 metrics and plots);
              checkpoints/ is git-ignored
data/         features/ (DINOv2 features, git-ignored)
```
