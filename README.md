# Language-Guided Robotic Manipulation with SmolVLA

Fine-tuning the pretrained **SmolVLA** vision-language-action model (`lerobot/smolvla_base`, 450M
parameters) on real **SO-100 robot-arm pick-and-place demonstrations** (`lerobot/svla_so100_pickplace`),
using the official Hugging Face **LeRobot** training stack. Trained and evaluated on a single
8 GB laptop GPU (RTX 4060).

> **Research question:** How effectively can a pretrained VLA model be adapted to a robotic manipulation
> task with demonstration-based fine-tuning?

## Results at a glance

All numbers are measured on **10 held-out demonstration episodes** (offline action prediction, not
robot task success). Each run is 5,000 steps at batch size 16 on one RTX 4060 Laptop GPU (8 GB),
taking 52–62 min per run. Logs, checkpoints and metrics are under `outputs/`.

| Model | Train episodes | Val flow-matching loss | Action MSE | Action MAE (°) | First-step MAE (°) |
|---|---|---|---|---|---|
| Pretrained `smolvla_base` (zero-shot) | 0 | 0.648 | 384.3 | 13.38 | 3.35 |
| Fine-tuned, 25% data | 10 | 0.397 | 78.8 | 5.24 | 1.68 |
| Fine-tuned, 50% data | 20 | 0.199 | 45.3 | 4.11 | 1.54 |
| **Fine-tuned, 100% data** | 40 | **0.133** | **41.8** | **3.88** | **1.48** |
| Fine-tuned, cube position 1 held out | 33 | 0.171 | 50.9 | 4.28 | 1.53 |

* **Fine-tuning cuts action error by 71% (MAE) and 89% (MSE)** relative to the pretrained model, with
  57–78% lower MAE on every joint.
* **Experiment A (data quantity):** error falls with more demonstrations, with diminishing returns
  (5.24° → 4.11° → 3.88°). With 10 or 20 episodes the model **overfits** a 5k-step schedule:
  validation loss is lowest at 1k and 2k steps respectively, then rises.
* **Experiment B (unseen cube position):** removing one of 5 start positions from training raises
  error on that position by 27% (3.58° → 4.56°), against +4% on the other positions. The policy still
  generalizes reasonably (4.56° vs. 14.25° zero-shot). Based on 3 validation episodes and one seed.

Full analysis: [docs/experiments.md](docs/experiments.md).

![pretrained vs fine-tuned](outputs/plots/compare_mse_mae.png)
![predicted vs recorded trajectory](outputs/plots/trajectory_comparison.png)
![train and validation loss](outputs/plots/train_val_loss.png)
![data quantity](outputs/plots/exp_a_data_quantity.png)
![unseen position](outputs/plots/exp_b_generalization.png)
![error vs horizon](outputs/plots/error_vs_horizon.png)
![per-joint error](outputs/plots/per_dim_error.png)

## 1. Problem formulation

At each time step *t* the policy receives

* two RGB images: a fixed **top** camera and a **wrist** camera (480×640 each),
* a natural-language instruction: *"Pick up the cube and place it in the box."*,
* the 6-D robot state *s_t* (5 arm joint angles + gripper, in degrees),

and predicts an **action chunk** *a_{t:t+49}*: the next 50 joint-position targets (1.67 s at 30 fps).
The model is trained by imitation (behavior cloning) on human teleoperated demonstrations with a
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

In total **99.9M of 450M parameters** are trained. Details, with the math, are in
[docs/architecture.md](docs/architecture.md).

**Flow matching in three lines.** With clean actions *A* and noise *ε*: *x_τ = τε + (1−τ)A*. The
expert learns the velocity *v_θ(x_τ, τ | obs) ≈ ε − A* with an MSE loss. At inference it starts from
noise and takes 10 Euler steps *x ← x − 0.1·v_θ*.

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

**Split.** Episode-level, seeded (`configs/split.json`): **40 train / 10 validation episodes**
(val = 4, 9, 11, 16, 19, 23, 25, 26, 29, 45). Splitting by episode instead of by frame prevents
near-duplicate frames from leaking between train and validation.

## 4. Installation

Requires an NVIDIA GPU (≥ 8 GB) and conda. Tested on Windows 11, Python 3.12, CUDA 12.6.

```bash
bash scripts/setup_env.sh          # Linux / macOS / Git Bash
# or, in PowerShell:
./scripts/setup_env.ps1
```

This creates `./.venv`, installs PyTorch 2.14.1 (cu126) and `lerobot[smolvla,dataset,training]==0.7.1`.
Exact versions are in `requirements.txt` and `requirements-lock.txt`.

## 5. Reproducing everything

One command runs every stage in order and skips stages that are already done:

```bash
HF_HUB_OFFLINE=0 bash scripts/run_pipeline.sh   # first run must be online to download model + data
```

Or run stages individually (`PY=./.venv/python.exe`, or `./.venv/bin/python` on Linux):

```bash
# data exploration
$PY scripts/inspect_dataset.py                 # schema, plots, outputs/metrics/dataset_report.json
$PY scripts/detect_cube_positions.py           # configs/position_groups.json

# baseline (zero-shot pretrained model) on the 10 held-out episodes
$PY scripts/evaluate.py --checkpoint lerobot/smolvla_base --name baseline_pretrained

# 20-step smoke test, then the real runs (all hyperparameters live in configs/*.json)
$PY scripts/train.py --config configs/smoke_test.json
$PY scripts/train.py --config configs/finetune_data100.json      # main model
$PY scripts/train.py --config configs/finetune_data50.json       # Experiment A
$PY scripts/train.py --config configs/finetune_data25.json       # Experiment A
$PY scripts/train.py --config configs/finetune_holdout_pos1.json # Experiment B

# evaluation of a fine-tuned checkpoint + validation-loss curve over its checkpoints
$PY scripts/evaluate.py --checkpoint outputs/checkpoints/finetune_data100/checkpoints/last/pretrained_model --name finetune_data100
$PY scripts/evaluate.py --run-dir outputs/checkpoints/finetune_data100 --name finetune_data100 --loss-only

# plots + tables
$PY scripts/make_report.py

# unit tests
$PY -m pytest
```

`scripts/train.py` is a thin wrapper around the official `lerobot-train`. It turns a JSON config
into CLI arguments, saves the config, environment and hardware info next to the run, writes the full
log, and auto-resumes from the last checkpoint if a run crashes. Uploads are explicitly disabled
(`--policy.push_to_hub=false`, `--trackio.enable=false`).

### Training configuration (all runs)

| Setting | Value |
|---|---|
| Init | `lerobot/smolvla_base` (vision encoder + VLM frozen; expert + projections trained) |
| Steps / batch size | 5,000 / 16 (80k samples, ≈ 5 epochs of the 40-episode training set) |
| Optimizer | AdamW, lr 1e-4, betas (0.9, 0.95), weight decay 1e-10, grad-clip 10 |
| Schedule | linear warmup 500 steps, cosine decay to 2.5e-6 at step 5,000 |
| Precision | BF16 autocast (accelerate) |
| Seed | 1000 (training), 42 (split), 0 (evaluation noise) |
| Checkpoints | every 1,000 steps |
| Hardware | RTX 4060 Laptop 8 GB; ~0.73 s/step, 4.3 GB peak GPU memory |

## 6. Evaluation protocol

[scripts/evaluate.py](scripts/evaluate.py) runs every model on the **same 10 held-out episodes**,
sampling every 10th frame (~390 samples). Both models go through the same preprocessing: the
official `make_policy` / `make_pre_post_processors` calls, the same camera mapping and the same
dataset normalization statistics. Noise is fixed so every checkpoint sees identical noise.

* **Action MSE / MAE**: sampled 50-step action chunk vs. recorded demonstration, in raw joint units
  (degrees), with padded steps past the episode end masked out.
* **First-step MAE**: error of the very next action only.
* **Per-joint MAE** and **error vs. prediction horizon**.
* **Validation flow-matching loss**: the training objective on held-out data, with a fixed noise and
  timestep draw.

**Important:** these are *offline action-prediction* metrics on recorded demonstrations. They are not
task success rates. No physical robot or simulator rollouts were run.

## 7. Limitations

* **Offline only.** Low imitation error doesn't guarantee closed-loop success: errors compound and
  the robot can drift into states never seen in the demonstrations.
* **Small data.** One task, 50 demonstrations, 5 cube positions. Only 10 validation episodes (3 for
  the held-out position in Experiment B), so differences of a few percent are within noise.
* **Single seed** per configuration, and a short schedule (5k steps vs. the 20k–30k used in the SmolVLA paper).
* Normalization statistics come from LeRobot's dataset-level `stats.json`, which covers all 50
  episodes, validation included. This is the standard LeRobot behavior. It only rescales inputs and
  outputs, but it is a minor information leak.
* The baseline is *zero-shot* for this dataset. We did not verify whether these demonstrations
  overlap with SmolVLA's pretraining mixture.

## 8. Future work

* Closed-loop evaluation: real SO-100 trials per cube position, or a matched simulator, to measure
  success rate.
* Multiple seeds and longer schedules; LoRA on the VLM to adapt perception.
* More varied data (distractors, lighting, novel objects, paraphrased instructions) to test
  language grounding. With a single fixed instruction, this dataset can't measure it.

## Repository layout

```
configs/      experiment configs, episode split, cube-position groups
scripts/      inspect_dataset, detect_cube_positions, train (+ lerobot entry), evaluate, make_report, run_pipeline, setup_env
src/          dataset/splits.py, evaluation/{metrics,evaluator}.py, utils/common.py
tests/        unit tests for splits, metrics, cube detection
docs/         architecture.md, experiments.md, interview_notes.md
notebooks/    01_dataset_exploration.ipynb
outputs/      metrics/ (JSON, logs, tables), plots/ (PNG); checkpoints/ is git-ignored
```
