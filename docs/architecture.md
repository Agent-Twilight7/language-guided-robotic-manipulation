# SmolVLA architecture (as used in this project)

Everything below was checked against the installed LeRobot 0.7.1 source
(`lerobot/policies/smolvla/`) and the `lerobot/smolvla_base` checkpoint (parameter counts come from
reading its `model.safetensors` header). Nothing here is a re-implementation: training and evaluation
call the official code.

```
            camera "top" ─┐                                   noise x₁ ~ N(0, I)  (50 × 32)
          camera "wrist" ─┤                                           │
                          ▼                                           ▼
   ┌──────────────────────────────────────┐          ┌──────────────────────────────────┐
   │ SigLIP vision encoder (86M, frozen)  │          │ action_in_proj  + timestep τ     │
   │ 512×512 → 32×32 patches              │          │ (sin-cos embed, MLP)             │
   │ pixel-shuffle ×4 → 64 tokens/camera  │          └──────────────┬───────────────────┘
   │ connector: Linear(12288 → 960)       │                         ▼
   └───────────────┬──────────────────────┘          ┌──────────────────────────────────┐
                   │ 128 image tokens                │  Action expert (98M, TRAINED)    │
 "Pick up the cube │                                 │  16 layers, width 720            │
  and place it in  ├─ ≤48 language tokens            │  odd layers: cross-attn to VLM   │
  the box.\n"      │                                 │  even layers: joint attention    │
 joint state (6→32)├─ 1 state token (state_proj)     │  (causal over the 50 actions)    │
                   ▼                                 └──────────────┬───────────────────┘
   ┌──────────────────────────────────────┐   keys/values           ▼
   │ SmolLM2 decoder, first 16 of 32      │ ───────────────►  action_out_proj → velocity v (50 × 32)
   │ layers, width 960 (252M, frozen)     │                         │
   └──────────────────────────────────────┘                 10 Euler steps: x ← x − 0.1·v
                                                                    ▼
                                                   action chunk: 50 future joint targets (6 used)
```

## A. Vision-language backbone (SmolVLM2-500M, truncated)

| Part | What it does | Size |
|---|---|---|
| **SigLIP vision encoder** | 12-layer ViT, width 768. Each camera image is resized *with padding* (aspect ratio kept) to 512×512, scaled to [-1, 1], and cut into 16×16 patches → 1024 patch tokens. | 86.4M, frozen |
| **Connector** | Pixel-shuffle with factor 4 merges each 4×4 block of patch tokens into one token (1024 → **64 tokens per image**, 768·16 = 12288 dims), then a linear layer maps to the LM width 960. Few visual tokens is one of SmolVLA's main efficiency tricks. | 11.8M, frozen |
| **SmolLM2 decoder** | Only the first **16 of 32** layers are kept (`num_vlm_layers=16`). Features from the middle of an LLM are good enough for control and it halves the cost. Width 960, 15 query heads / 5 KV heads (grouped-query attention). | 251.9M (incl. 47M token embeddings), frozen |
| **Language tokens** | The instruction gets a trailing newline (`NewLineTaskProcessorStep`), is tokenized with the SmolVLM2 tokenizer (max 48 tokens) and embedded with the LM's embedding table. | – |
| **State projection** | The 6-D joint state is mean/std normalized, zero-padded to 32 dims (`max_state_dim`) and mapped by `state_proj: Linear(32 → 960)` to **one token**. | 31K, trained |

The prefix sequence is `[64 top-camera tokens][64 wrist-camera tokens][language tokens][state token]`.
The attention mask lets image and language tokens attend to each other, but **not** to the state token.
The pretrained checkpoint has three camera slots (`camera1..3`). This dataset has two cameras, so
`top → camera1` and `wrist → camera2` via LeRobot's `rename_map`, and the third slot is simply left out.

## B. Action expert (flow-matching transformer)

* A second, smaller transformer with the same depth as the truncated VLM (16 layers) but **0.75× the width
  (720)**. 98.2M parameters.
* Layers alternate (`self_attn_every_n_layers=2`, `attention_mode="cross_attn"`):
  * **even layers (0, 2, 4, …): joint attention**. The VLM layer and the expert layer each compute
    their own Q/K/V, which are concatenated into one attention over `[prefix ; action tokens]`.
    Action tokens see the whole prefix and the action tokens before them (the mask is causal across
    the 50 positions, `att_masks = [1] * chunk_size`). Prefix tokens never see action tokens.
  * **odd layers (1, 3, 5, …): cross-attention**. Action tokens are the queries. Keys and values come
    from the VLM's prefix hidden states, projected from width 960 to the expert's KV size.
  * Together these are how vision, language and state *condition* the generated actions.
* Input per action token: `action_in_proj(noisy action)` concatenated with a sine-cosine embedding of the
  flow time τ, mixed by a 2-layer MLP with SiLU (`action_time_mlp_in/out`).
* Output: `action_out_proj: Linear(720 → 32)` predicts a **velocity** for each of the 50 steps. The first
  6 of the 32 padded dims are the real joints.
* **Action chunking**: the model always predicts `chunk_size = 50` future actions (1.67 s at 30 fps) in
  one shot. At deployment a robot executes `n_action_steps` of them before re-planning. Predicting a
  chunk gives smoother motion and fewer model calls than predicting one action at a time.
* At inference, the VLM prefix is computed **once** and cached (`use_cache=True`). Only the small expert
  runs in each of the 10 denoising steps.

## C. Training

**Demonstrations → training samples.** For a frame *t* of an episode, LeRobot returns the two images
and the state at *t*, the task string, and (because the policy's `action_delta_indices = range(50)`)
the **50 recorded actions a_t … a_{t+49}**. Near the end of an episode, missing future steps are padded
and flagged by `action_is_pad`. Those steps are masked out of the loss.

**Normalization.** State and action use mean/std normalization with this dataset's statistics
(`NormalizationMode.MEAN_STD`). Images are only scaled to [-1, 1]. Fine-tuning *replaces* the
checkpoint's normalization stats with the dataset's stats. This project's evaluation does the same for
the zero-shot baseline, so both models get identical inputs.

**Flow-matching objective** (convention `NOISE_AT_ONE` in `lerobot/policies/common/flow_matching.py`):

```
A  = clean normalized action chunk           (50 × 32)
ε  ~ N(0, I)                                 same shape
τ  ~ Beta(1.5, 1.0) · 0.999 + 0.001          one per sample, biased towards τ≈1 (more noise)
x_τ = τ · ε + (1 − τ) · A                    straight line between data (τ=0) and noise (τ=1)
u   = ε − A                                  the (constant) velocity along that line
loss = mean over valid steps & 6 real dims of ‖ v_θ(x_τ, τ | images, text, state) − u ‖²
```

**Sampling** starts from pure noise at τ = 1 and integrates the learned velocity field back to τ = 0
with 10 Euler steps of size 0.1: `x ← x − 0.1 · v_θ(x, τ)`. The result is un-normalized to joint units.

**What is trained.** With the defaults `freeze_vision_encoder=True` and `train_expert_only=True`, only
the action expert and the small projections are updated: **99.9M of 450M parameters** (as printed by
`lerobot-train`). The VLM acts as a frozen perception and language feature extractor.

**Optimizer and schedule** (SmolVLA presets, `configuration_smolvla.py`):
AdamW, lr 1e-4, betas (0.9, 0.95), eps 1e-8, weight decay 1e-10, gradient-norm clip 10, and cosine
decay with linear warmup down to 2.5e-6. The presets assume 30k steps with 1k warmup. Our runs are
shorter, so we set warmup = 500 and decay = 5000 steps, which keeps the same curve shape over a
5000-step run.

**Mixed precision.** Training runs under `accelerate` BF16 autocast (`--accelerator.mixed_precision=bf16`).
Evaluation runs in FP32.
