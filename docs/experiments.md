# Experiments

Every number below comes from files in `outputs/metrics/`. Each run directory holds `train.log`,
`run_summary.json`, `eval_metrics.json` and `val_curve.json`. Plots are in `outputs/plots/`, made by
`scripts/make_report.py`.

## Common setup

* **Model:** `lerobot/smolvla_base`, fine-tuned with the official `lerobot-train` (LeRobot 0.7.1). The
  vision encoder and VLM are frozen; the action expert and projections (99.9M parameters) are trained.
* **Data:** `lerobot/svla_so100_pickplace`, 50 episodes. The same 10 validation episodes are used
  throughout: 4, 9, 11, 16, 19, 23, 25, 26, 29, 45 (`configs/split.json`, seed 42).
* **Training:** 5,000 steps, batch size 16, AdamW lr 1e-4, 500 warmup steps, cosine decay, BF16,
  seed 1000.
* **Evaluation:** every 10th frame of each validation episode (381 samples, 17,795 valid action
  steps). The policy samples a 50-step action chunk, which is compared with the recorded
  demonstration in raw joint units (degrees). Evaluation noise is fixed (seed 0), so all checkpoints
  see identical noise.
* **Hardware:** one RTX 4060 Laptop GPU (8 GB), Windows 11. Peak GPU memory was 4.3 GB, about
  0.73 s per step.

| Run | Train episodes | Wall-clock | Notes |
|---|---|---|---|
| `smoke_test` | 40 | 1.4 min | 20 steps, batch 8; checks the pipeline end to end |
| `finetune_data100` | 40 | 51.8 min **for steps 1000–5000 only** | CUDA OOM at step 1473 (shared WDDM GPU). Resumed from the step-1000 checkpoint; the loss at step 1050 matched the original run exactly. The first launch's duration was overwritten, so the total time is unknown. 8 data workers (the other runs used 4). |
| `finetune_data50` | 20 | 62.2 min | 4 data workers (lowered for system RAM; affects speed only) |
| `finetune_data25` | 10 | 61.9 min | 4 data workers |
| `finetune_holdout_pos1` | 33 | 62.3 min | 4 data workers |

## Main result: pretrained vs. fine-tuned

| Model | Val flow-matching loss | Action MSE | Action MAE (°) | First-step MAE (°) |
|---|---|---|---|---|
| Pretrained `smolvla_base` (zero-shot) | 0.648 | 384.3 | 13.38 | 3.35 |
| Fine-tuned, 40 episodes | **0.133** | **41.8** | **3.88** | **1.48** |

Fine-tuning reduced action MAE by **71%** and MSE by **89%** on held-out episodes. The improvement
holds for every joint (57–78% lower MAE per joint; see `outputs/metrics/results_table.md`). The
largest gains are on shoulder pan and shoulder lift, the joints that decide where the arm reaches,
which depends on where the cube is.

**Error vs. prediction horizon** (MAE in degrees at chunk steps 1, 8, 15, …, 50):

| Step | 1 | 8 | 15 | 22 | 29 | 36 | 43 | 50 |
|---|---|---|---|---|---|---|---|---|
| Pretrained | 3.35 | 7.65 | 11.26 | 13.85 | 15.64 | 17.08 | 18.27 | 19.19 |
| Fine-tuned | 1.48 | 2.15 | 2.74 | 3.46 | 4.20 | 5.06 | 5.89 | 6.52 |

Error grows with horizon, as expected: the far future of a demonstration is less predictable from
the current frame. This is one reason SmolVLA executes only part of each chunk before replanning.

**Seen vs. unseen episodes.** The fine-tuned model has MAE 2.93° on training episodes and 3.88° on
validation episodes (training episodes sampled every 40th frame). The 0.95° gap is a mild
generalization gap. For the pretrained model, which saw neither set during fine-tuning, the two
figures are similar (12.89° vs 13.38°).

![compare](../outputs/plots/compare_mse_mae.png)
![horizon](../outputs/plots/error_vs_horizon.png)
![trajectory](../outputs/plots/trajectory_comparison.png)

## Experiment A: amount of demonstration data

**Question.** How does performance scale with the number of demonstrations?

**Setup.** Nested random subsets of the 40 training episodes: 10 (25%), 20 (50%) and 40 (100%), seed
42. Every run uses the same 5,000-step schedule and the same validation set.

| Train episodes | Val loss (final) | Best val loss (step) | Action MSE | Action MAE (°) | First-step MAE (°) |
|---|---|---|---|---|---|
| 0 (zero-shot) | 0.648 | – | 384.3 | 13.38 | 3.35 |
| 10 | 0.397 | 0.231 (1k) | 78.8 | 5.24 | 1.68 |
| 20 | 0.199 | 0.169 (2k) | 45.3 | 4.11 | 1.54 |
| 40 | 0.133 | 0.132 (4k) | 41.8 | 3.88 | 1.48 |

**Observations.**
1. **More data helps, with diminishing returns.** Going from 10 to 20 episodes cuts MAE by 1.13°.
   Going from 20 to 40 cuts it by only 0.23°.
2. **Even 10 demonstrations give a large gain** over zero-shot: MAE drops from 13.4° to 5.2°.
3. **The small runs overfit under a fixed step budget.** With 10 episodes, validation loss is lowest
   at step 1,000 and then rises steadily to 0.397, while training loss keeps falling (0.134 →
   0.045). With 20
   episodes, the minimum is at step 2,000. With 40 episodes, validation loss keeps improving until
   about step 4,000. The right number of steps depends on dataset size; with little data, early
   stopping on a held-out set matters.
4. Action MAE degrades less than validation loss does, comparing 10 with 40 episodes. The loss
   measures the denoising error at one random noise level, while MAE measures the final sampled
   trajectory, so the two need not move in proportion.

![exp A](../outputs/plots/exp_a_data_quantity.png)
![loss curves](../outputs/plots/train_val_loss.png)

## Experiment B: generalization to an unseen cube position

**Question.** Does the fine-tuned policy generalize to a cube start position it never saw during
training?

**Setup.** `scripts/detect_cube_positions.py` finds the red cube in the first top-camera frame of
each episode and clusters the positions with k-means. It recovers 5 start positions, each covering
exactly 10 consecutive episodes. All of **position group 1** (episodes 10–19) was removed from
training, leaving 33 training episodes. The model was evaluated on the same 10 validation episodes,
split into position-1 episodes (11, 16, 19) and the other 7.

| Model | MAE, position-1 val episodes (°) | MAE, other val episodes (°) |
|---|---|---|
| Pretrained (zero-shot) | 14.25 | 13.02 |
| Fine-tuned, 40 episodes (position 1 seen) | 3.58 | 4.00 |
| Fine-tuned, position 1 held out (33 episodes) | 4.56 | 4.16 |

**Observations.**
1. Holding out position 1 raises the error on that position from 3.58° to **4.56° (+27%)**. On the
   other positions, error rises only from 4.00° to 4.16° (+4%). Some of the drop is specific to the
   unseen position.
2. The model still generalizes well. On the unseen position it is far better than zero-shot (4.56°
   vs 14.25°) and only about 0.4° worse than on the positions it was trained on. Position 1
   (center ≈ (402, 339) px in the top camera) lies slightly outside the triangle spanned by the
   other positions' centers, toward the near-right corner (see `outputs/plots/cube_positions.png`).
   It is a mild extrapolation; its nearest neighbors are positions 2 (above it) and 3 (same depth).
3. **Caveats.** The comparison rests on only 3 validation episodes and one seed. The held-out run
   also trained on 33 episodes instead of 40, so part of its higher error comes from having less
   data, not only from the missing position. The +4% on other positions gives a rough estimate of
   that effect.

![exp B](../outputs/plots/exp_b_generalization.png)

## What these experiments do **not** show

* **Task success rate.** No physical robot or simulator rollouts were run. All metrics compare
  predicted actions with recorded demonstrations offline. A low action error is necessary but not
  sufficient for closed-loop success.
* **Statistical significance.** Each configuration was trained once (one seed), with 10 validation
  episodes. Treat differences under about 0.3° MAE as noise.
* **Language understanding.** The dataset has a single instruction, so it cannot test whether the
  model follows different commands.

## Future work

* Closed-loop trials on an SO-100 arm (or a matched simulator), per cube position.
* 3+ seeds per configuration, and early stopping chosen on validation loss.
* Experiment B with a training set of equal size, and a rotation over all 5 held-out positions
  (leave-one-position-out) to average out position-specific effects.
