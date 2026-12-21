# Experiments

There are two rounds of experiments.

* **v2 (current):** a corrected redo of the data-quantity experiment. It uses a position-balanced
  split, 2 seeds, simple baselines and a fixed 3,000-step schedule. A small action-conditioned world
  model is also trained (see [world_model.md](world_model.md)).
* **v1 (archived):** the first round, kept for the record. Its data-quantity result was confounded
  (see below). Experiment B (unseen cube position) exists only in v1.

Every number below comes from a saved file.
* v2 numbers come from `outputs/metrics/<run>/` and the generated summary
  `outputs/metrics/results_v2.md` (made by `scripts/make_report.py`).
* v1 numbers come from `outputs/legacy_v1/metrics/` (made by `scripts/make_report_v1.py`).

The two rounds use **different validation episodes**, so their numbers cannot be compared directly.

## What all results are (and are not)

* **These are offline action-prediction errors, not robot task success.** The policy predicts a
  50-step action chunk from a recorded frame, and that chunk is compared with what the human
  demonstrator did. No robot or simulator was run. A low error is necessary for success, but it is
  not sufficient.
* **Language understanding is not tested.** Every episode in the dataset uses the same instruction,
  so the experiments cannot show whether the model follows different commands.
* **Two seeds are not enough for significance claims.** The v2 seed-to-seed differences are reported
  so you can judge them, but no statistical test is possible with n = 2.

## v2

### Why a v2: the v1 data-quantity result was confounded

* **Position imbalance.** The dataset has 5 cube start positions with 10 episodes each. v1 drew its
  validation set and nested training subsets at random, without regard to position.
  * The 10-episode subset contained **no** episodes from position 2, and the 20-episode subset only
    1.
  * The v1 validation set had 4 position-2 episodes and **none** from position 3.
  * As a result, the 10- and 20-episode runs were scored mostly on a position they had barely seen.
* **One fixed, long schedule.** Every v1 run trained for 5,000 steps. The 10-episode run reached its
  best validation loss at step 1,000 and then overfit. Its final score therefore mixed "less data"
  with "too many steps for this much data".
* **One seed per run.** There was no way to tell a real difference from run-to-run noise.

### v2 setup

* **Split** (`configs/split_v2.json`, made by `scripts/make_split.py`, seed 42):
  * stratified by cube position, 8 train / 2 validation episodes per position;
  * validation episodes: 3, 7, 13, 15, 25, 27, 37, 38, 46, 49;
  * the training subsets of 10 / 20 / 40 episodes are nested and balanced: 2 / 4 / 8 episodes per
    position.
* **Training:**
  * the official `lerobot-train` (LeRobot 0.7.1) from `lerobot/smolvla_base`;
  * 3,000 steps, 300 warmup steps, cosine decay over 3,000 steps;
  * batch 16, AdamW lr 1e-4, BF16;
  * seeds 1000 and 1001.
  * Clean-run mode: a run is never resumed. If an attempt is killed or fails, the run restarts from
    step 0 and the failed attempt is recorded in `run_status.json`. Only the final checkpoint is
    saved. Its optimizer state is deleted only after the evaluation has been verified
    (`scripts/finalize_run.py`).
* **Evaluation** (`scripts/evaluate.py`):
  * every 10th frame of each validation episode: 383 samples and 17,865 valid action steps;
  * fixed sampling noise (seed 0), identical for every model;
  * MAE / MSE in raw joint units (degrees), averaged over the 50 chunk steps and 6 joints;
  * padded steps past the episode end are excluded.
* **Baselines** (`scripts/baselines.py`), scored on exactly the same frames and mask:
  * **Hold position:** every future action equals the current joint state, i.e. "don't move".
  * **Train-set mean action:** the mean action of the 40 training episodes, repeated.
  * The script cross-checks its targets against the raw dataset before scoring.
* **Hardware and deviations:**
  * RTX 4060 Laptop (8 GB), Windows 11; peak GPU memory 4.33–4.34 GB in every run.
  * **2 data workers instead of the planned 4.** System RAM was nearly full and 4 workers made
    swapping likely. This affects speed only.
  * **Windows power throttling.** In the "Best power efficiency" power mode, Windows throttled the
    background training process, so a step took 1.8 s instead of about 0.72 s. The scripts now opt
    out of throttling for their own process (`src/utils/winperf.py`), and the system power setting
    was left unchanged.
  * The first attempt of `v2_s1000_ep40` was killed while I was diagnosing the slowdown. The run was
    redone from step 0 (attempt 2). About its first 350 steps were still throttled, so its
    45.0 min is inflated; the other runs took 36.6–38.2 min.
  * Five runs record `git_dirty: true`. The only uncommitted change while they ran was a timing
    correction in this document; no code changed.
  * The `git_commit` hashes stored in `run_status.json` predate history rewrites that cleaned up commit messages and removed local
    file paths from committed logs. The code in those commits is unchanged. Old → new hashes:
    `842acf8 → e108c11` (v2_s1000_ep40), `0dce24f → 0ccc78b` (the other five runs). The smoke test
    recorded `3db2027`, now `b97045c`.
  * The 20-step smoke-test checkpoint was deleted after the runs. Its metrics and log are kept in
    `outputs/metrics/v2_smoke_test/`.

### v2 results

| Model | Train episodes | Val loss | Action MSE | Action MAE (°) | First-step MAE (°) |
|---|---|---|---|---|---|
| Hold position (baseline) | – | – | 253.9 | 9.31 | 1.61 |
| Train-set mean action (baseline) | 40 (mean only) | – | 480.2 | 16.79 | 16.64 |
| Pretrained SmolVLA (zero-shot) | 0 | 0.675 | 366.6 | 13.00 | 3.47 |
| Fine-tuned, seed 1000 / 1001 | 10 | 0.214 / 0.215 | 63.0 / 63.3 | 4.50 / 4.51 | 1.54 / 1.58 |
| Fine-tuned, seed 1000 / 1001 | 20 | 0.143 / 0.144 | 54.0 / 55.5 | 4.18 / 4.23 | 1.56 / 1.49 |
| Fine-tuned, seed 1000 / 1001 | 40 | 0.126 / 0.126 | 47.3 / 47.1 | 4.01 / 4.01 | 1.57 / 1.63 |
| **Fine-tuned, mean of 2 seeds** | 10 / 20 / 40 | 0.214 / 0.143 / 0.126 | 63.1 / 54.8 / 47.2 | **4.51 / 4.21 / 4.01** | 1.56 / 1.53 / 1.60 |

**MAE per cube position** (°, 2 validation episodes each):

| Model | Pos 0 | Pos 1 | Pos 2 | Pos 3 | Pos 4 |
|---|---|---|---|---|---|
| Hold position | 8.65 | 10.70 | 9.66 | 9.15 | 8.41 |
| Pretrained (zero-shot) | 12.08 | 14.03 | 13.81 | 13.29 | 11.83 |
| Fine-tuned, 10 ep (2-seed mean) | 3.38 | 4.30 | 4.95 | 5.20 | 4.70 |
| Fine-tuned, 20 ep (2-seed mean) | 3.32 | 4.24 | 5.03 | 4.31 | 4.18 |
| Fine-tuned, 40 ep (2-seed mean) | 3.34 | 3.93 | 4.58 | 4.00 | 4.23 |

**MAE vs. step within the predicted chunk** (°, at 30 fps):

| Model | 1 | 8 | 15 | 22 | 29 | 36 | 43 | 50 |
|---|---|---|---|---|---|---|---|---|
| Hold position | 1.61 | 3.90 | 6.18 | 8.44 | 10.68 | 12.82 | 15.07 | 17.13 |
| Pretrained | 3.47 | 7.47 | 10.88 | 13.35 | 15.18 | 16.58 | 17.70 | 18.62 |
| Fine-tuned, 10 ep | 1.56 | 2.31 | 3.13 | 4.12 | 5.04 | 5.89 | 6.94 | 7.78 |
| Fine-tuned, 40 ep | 1.60 | 2.23 | 2.86 | 3.75 | 4.48 | 5.07 | 6.03 | 6.65 |

![data quantity](../outputs/plots/v2_data_quantity.png)
![per position](../outputs/plots/v2_per_position.png)
![horizon](../outputs/plots/v2_error_vs_horizon.png)

### v2 observations

1. **Fine-tuning helps a lot.** With 40 episodes, MAE is 4.01°, compared with 13.00° zero-shot and
   9.31° for "hold position". This holds for both seeds and for every cube position.
2. **The pretrained model is worse than not moving** (negative result). Zero-shot SmolVLA scores
   13.00° MAE, while the hold-position baseline scores 9.31°. It is worse at every position and at
   every chunk step. Without fine-tuning, the base model's actions are not usable for this robot
   setup.
3. **The first predicted step is no better than holding still.** For every fine-tuned model,
   first-step MAE (1.49–1.63°) is about the same as hold position (1.61°). The model's advantage
   appears from step 8 onward and grows with the horizon: at step 50 it is 6.65° vs 17.13°.
   Step-1 accuracy on its own is therefore a poor metric for this task.
4. **More data helps, but much less than v1 suggested.**
   * The mean MAE goes 4.51° → 4.21° → 4.01° for 10 / 20 / 40 episodes: −0.30° from 10 to 20 and
     −0.20° from 20 to 40.
   * Validation loss and MSE follow the same order.
   * The two seeds differ by at most 0.05° MAE, which is smaller than these steps. Still, with
     n = 2 that is an observation, not a significance claim.
5. **The data gain is uneven across positions.** Position 0 is flat (3.38° → 3.34°). Positions 3 and
   4 gain the most (5.20° → 4.00° and 4.70° → 4.23°). Position 2 stays the hardest at 40 episodes
   (4.58°). Each position has only 2 validation episodes, so per-position numbers are noisy.

### Which v1 conclusions survived

| v1 conclusion | v2 verdict |
|---|---|
| Fine-tuning gives a large improvement over zero-shot | **Survived** (13.00° → 4.01°). The new hold-position baseline shows it is also a large gain over a trivial predictor. |
| Even 10 demonstrations give a large gain | **Survived** (4.51° with 10 episodes). |
| More data helps, with steeply diminishing returns (10 → 20 cut 1.13°, 20 → 40 cut 0.23°) | **Partly.** More data still helps and the gains still shrink, but the 10 → 20 gain is 0.30°, not 1.13°. Most of the large v1 jump came from the confounds above. |
| Small runs overfit under a long fixed schedule | **Not re-tested.** v2 uses a shorter 3,000-step schedule and does not record validation curves. |
| Error grows with prediction horizon | **Survived**, for every model. |
| Unseen cube position costs about 27% MAE (Experiment B) | **Not re-tested.** Experiment B is v1 only (1 seed, 3 validation episodes). |

## v1 (archived)

The v1 artifacts are in `outputs/legacy_v1/`, the configs in `configs/v1/`, and the split in
`configs/split_v1.json`. The conclusions above supersede the v1 data-quantity analysis. The v1
numbers are kept as they were measured.

### v1 setup

* **Model:** `lerobot/smolvla_base`, fine-tuned with `lerobot-train`. The vision encoder and VLM are
  frozen; the action expert and projections (99.9M parameters) are trained.
* **Split:** 10 random validation episodes: 4, 9, 11, 16, 19, 23, 25, 26, 29, 45 (seed 42). This
  split was not stratified by position.
* **Training:** 5,000 steps, batch 16, AdamW lr 1e-4, 500 warmup steps, cosine decay, BF16, seed
  1000 only.
* **Evaluation:** every 10th validation frame (381 samples, 17,795 valid action steps), fixed noise
  (seed 0).

| Run | Train episodes | Wall-clock | Notes |
|---|---|---|---|
| `finetune_data100` | 40 | 51.8 min **for steps 1000–5000 only** | CUDA OOM at step 1473 (shared WDDM GPU). Resumed from the step-1000 checkpoint; the loss at step 1050 matched the original run exactly. The first launch's duration was overwritten, so the total time is unknown. 8 data workers (the other runs used 4). |
| `finetune_data50` | 20 | 62.2 min | 4 data workers |
| `finetune_data25` | 10 | 61.9 min | 4 data workers |
| `finetune_holdout_pos1` | 33 | 62.3 min | 4 data workers |

### v1 main result and Experiment A (data quantity)

| Train episodes | Val loss (final) | Best val loss (step) | Action MSE | Action MAE (°) | First-step MAE (°) |
|---|---|---|---|---|---|
| 0 (zero-shot) | 0.648 | – | 384.3 | 13.38 | 3.35 |
| 10 | 0.397 | 0.231 (1k) | 78.8 | 5.24 | 1.68 |
| 20 | 0.199 | 0.169 (2k) | 45.3 | 4.11 | 1.54 |
| 40 | 0.133 | 0.132 (4k) | 41.8 | 3.88 | 1.48 |

* The 10-episode run reached its best validation loss at step 1,000 and then rose steadily to 0.397,
  while its training loss kept falling (0.134 → 0.045).
* For the fine-tuned 40-episode model, MAE was 2.93° on training episodes vs 3.88° on validation
  episodes.

![v1 compare](../outputs/legacy_v1/plots/compare_mse_mae.png)
![v1 exp A](../outputs/legacy_v1/plots/exp_a_data_quantity.png)
![v1 loss curves](../outputs/legacy_v1/plots/train_val_loss.png)

### v1 Experiment B: unseen cube position (v1 only)

**Setup.**
* `scripts/detect_cube_positions.py` finds the red cube in the first top-camera frame of each
  episode and clusters the positions with k-means. It finds 5 start positions, each covering 10
  consecutive episodes.
* All of position 1 (episodes 10–19) was removed from training, leaving 33 episodes.
* Evaluation used the v1 validation set, split into position-1 episodes (11, 16, 19) and the other
  7.

| Model | MAE, position-1 val episodes (°) | MAE, other val episodes (°) |
|---|---|---|
| Pretrained (zero-shot) | 14.25 | 13.02 |
| Fine-tuned, 40 episodes (position 1 seen) | 3.58 | 4.00 |
| Fine-tuned, position 1 held out (33 episodes) | 4.56 | 4.16 |

* Holding out position 1 raised the error on that position by 27% (3.58° → 4.56°). On the other
  positions it rose by 4% (4.00° → 4.16°).
* **Caveats:**
  * there are only 3 validation episodes and one seed;
  * the held-out run also had 7 fewer training episodes;
  * the result was not repeated in v2.

![v1 exp B](../outputs/legacy_v1/plots/exp_b_generalization.png)

## Future work

* Closed-loop trials on an SO-100 arm (or a matched simulator), per cube position: the only way to
  measure task success.
* 3+ seeds per configuration, for confidence intervals.
* Experiment B redone on the v2 split with equal training-set sizes, rotating over all 5 positions
  (leave-one-position-out).
* A dataset with several instructions, to test language conditioning.
