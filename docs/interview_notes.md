# Interview notes: language-guided manipulation with SmolVLA

Short, precise answers to questions this project is likely to raise. Numbers marked *(measured)*
come from this repo's own outputs, and `docs/experiments.md` has the full results.

---

## 1. What is a Vision-Language-Action (VLA) model?

A policy π(a_{t:t+H} | images_t, instruction, state_t) that maps camera images, a natural-language
instruction and the robot's proprioceptive state to robot actions. A VLA is built by taking a
pretrained **vision-language model** (which already "understands" images and text) and attaching an
**action head**. The VLM brings semantic priors: what a "cube" or a "box" is, and where things are.
The action head learns the low-level motor mapping from demonstrations.

**SmolVLA** = SmolVLM2-500M (SigLIP vision encoder + SmolLM2 decoder, truncated to 16 layers) plus a
~100M-parameter **flow-matching action expert**. About 450M parameters in total, small enough to
fine-tune on a laptop GPU *(measured: 4.3 GB peak memory at batch size 16 with BF16 on an 8 GB RTX 4060)*.

## 2. Inputs and outputs in this project

| Input | Shape | Processing |
|---|---|---|
| top camera, wrist camera | 3×480×640 each | resize-with-pad to 512×512, scale to [-1,1], SigLIP, 64 tokens each |
| instruction | "Pick up the cube and place it in the box." | tokenized, ≤48 tokens |
| joint state | 6 (5 arm joints + gripper) | mean/std normalized, padded to 32, one token |
| **output** | 50 × 6 action chunk | joint position targets for the next 1.67 s |

## 3. Flow matching, explained simply but correctly

Goal: learn to *sample* realistic action chunks A given the observation. That's a generative-modeling
problem, because demonstrations are multimodal (there are several valid ways to grasp).

* Draw noise ε ~ N(0, I). Define a straight path between data and noise: **x_τ = τ·ε + (1−τ)·A**, τ ∈ [0,1].
* Along that path the velocity is constant: **dx_τ/dτ = ε − A**.
* Train a network v_θ(x_τ, τ, obs) to regress that velocity: **L = E‖v_θ(x_τ, τ, obs) − (ε − A)‖²**.
  This is a plain MSE loss, with no adversarial game and no likelihood computation.
* To sample, start at x₁ = ε and integrate the ODE backwards with Euler steps:
  **x_{τ−Δ} = x_τ − Δ·v_θ(x_τ, τ, obs)**. SmolVLA uses 10 steps (Δ = 0.1).
* τ is sampled from Beta(1.5, 1) during training, which puts more weight near τ = 1 (high noise).
  Those are the harder, more ambiguous steps.

**Why not plain regression (MSE straight to actions)?** If two different demonstrations are valid
for the same observation, regression predicts their *average*, which can be invalid (e.g. halfway
between going left and going right of an obstacle). A generative model can represent both modes.

**Flow matching vs. diffusion (DDPM):** both learn to transform noise into data. Flow matching uses
straight interpolation paths and regresses a velocity, which gives simpler training and fewer
integration steps (10 here vs. 50–100 for a typical DDPM).

## 4. Action chunking

The model predicts H = 50 future actions in one forward pass. Benefits: smoother, temporally
consistent motion; fewer model calls (the VLM runs once per chunk, and only the small expert runs
for each of the 10 denoising steps); and robustness to pauses and idle frames in human
demonstrations. The cost: the further into the chunk, the less accurate the prediction
*(measured: error grows with horizon, see `outputs/plots/error_vs_horizon.png`)*. A robot therefore
re-plans before the chunk runs out (`n_action_steps`).

## 5. What exactly was fine-tuned and why

* Trainable: action expert + state/action/time projections = **99.9M / 450M** parameters.
* Frozen: SigLIP vision encoder and the SmolLM2 layers (SmolVLA defaults `freeze_vision_encoder=True`,
  `train_expert_only=True`).
* Why: the VLM features are already general. Freezing them keeps memory low, makes training fast
  and avoids destroying pretrained knowledge with only 40 demonstrations.

## 6. Evaluation design (the scientifically important part)

* **Episode-level split** (40 train / 10 val, seed 42). Frames within an episode are highly
  correlated, so a random *frame* split would leak near-duplicates of validation frames into
  training and inflate scores.
* The **same** validation episodes, frame sampling (every 10th frame), noise seed and preprocessing
  are used for every model. The pretrained baseline is evaluated with this dataset's normalization
  statistics and camera mapping, exactly like the fine-tuned model.
* Metrics are computed in **raw joint units (degrees)** after un-normalization, and padded steps past
  the episode end are masked out.
* **Validation flow-matching loss** uses a fixed (noise, τ) draw so it's comparable across checkpoints.
* **Offline action error ≠ task success.** Low error on recorded demonstrations doesn't guarantee
  the robot succeeds in closed loop: small errors compound, and the robot visits states that never
  appear in the demonstrations (covariate shift). Success rate needs real or simulated rollouts,
  which this project did *not* do. The claims are limited to offline action-prediction accuracy.

## 7. Generalization experiment, in one sentence

The 50 episodes have 5 cube start positions (10 episodes each, found by color-thresholding the first
camera frame + k-means). Training a model **without** one position and testing on that position
measures how well it generalizes spatially, compared with a model that saw that position in training.

## 8. Normalization detail worth knowing

State and actions are normalized with mean/std **of the fine-tuning dataset**. The pretrained
checkpoint shipped stats from its pretraining mixture. Fine-tuning in LeRobot overrides them with the
new dataset's stats. Mixing these up silently produces wrong-unit actions, a common real-world bug.

## 9. Engineering issues hit and fixed (good "tell me about a bug" stories)

1. **Windows path bug in LeRobot 0.7.1**: `pretrained_path` is a `pathlib.Path`, so the Hub id
   `lerobot/smolvla_base` became `lerobot\smolvla_base` and failed Hub validation. Fixed without
   patching the library by resolving the model to its local snapshot directory first.
2. **Symlink privilege error**: LeRobot points `checkpoints/last` at the newest checkpoint with a
   symlink, which needs admin rights on Windows. A tiny entry-point wrapper swaps in a directory
   *junction*. Everything else is the stock training script.
3. **Uploads off by default**: LeRobot 0.7.1 enables Trackio logging with Hub sync and `policy.push_to_hub`
   by default. Both were explicitly disabled so nothing leaves the machine.

## 10. Likely follow-up questions

* *Why is first-step error much lower than full-chunk error?* The next action is close to the current
  state (the state is an input), so even a weak model does well there. The real test is the far
  horizon.
* *Would LoRA help?* LeRobot supports PEFT. Here full fine-tuning of the 100M expert already fits in
  memory, so it wasn't needed. LoRA on the VLM could help adapt perception to a new camera setup.
* *How would you measure success rate?* Deploy on an SO-100 arm (or a matched simulator), run N
  trials per cube position, and count successful placements. Report the mean and a binomial confidence interval.
* *What limits the results?* A small dataset (50 demonstrations, one task, 5 positions), a single
  training seed, a short schedule (5k steps vs. 20k–30k in the paper), offline-only evaluation, and
  only 10 validation episodes (3 for the held-out position).
