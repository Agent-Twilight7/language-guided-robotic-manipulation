# Action-conditioned world model (v2 add-on)

**Question.** From the current camera images, the robot state and the next 0.5 s of commanded actions,
can a small model predict what the cameras will see 0.5 s later, better than assuming nothing changes?
And does it actually use the actions to do so?

This is a *latent* world model: it predicts frozen image features, not pixels. It is offline: it is
trained and evaluated on the recorded demonstrations of `lerobot/svla_so100_pickplace`; nothing is
rolled out on a robot or in a simulator.

## Pipeline

```
frames (480x640, top + wrist)                       every 3rd frame of every episode
   │ resize whole frame to 224x224 (no crop)
   ▼
DINOv2-small (frozen, 22M params) ─► 16x16 patch tokens x 384 ─► 2x2 average pool ─► 64 tokens x 384 per camera
                                                                                    (float16, data/features/, ~0.65 GB)

world model input at frame t:   [ 64 top tokens | 64 wrist tokens | state_t | actions t..t+14 ]
world model output:             change of every image token between t and t+15  (0.5 s at 30 fps)
```

* **Feature extraction** ([scripts/extract_features.py](../scripts/extract_features.py)). Each camera is one
  MP4 holding all episodes back to back; it is decoded once and frames are mapped to (episode, frame) from the
  episode timestamps. A check against LeRobot's own decoding gave pixel-identical frames for both cameras.
  Pooling 256 patch tokens to 64 keeps the spatial layout (an 8x8 grid) while cutting storage by 4x.
* **Model** ([src/models/world_model.py](../src/models/world_model.py)), written from scratch in PyTorch:
  linear projections of image tokens, state and each action into a 256-d space, learned position
  embeddings, a 4-layer pre-norm Transformer encoder (4 heads), and a linear head on the image tokens.
  The head is zero-initialized, so the untrained model *is* the copy baseline (predicted change = 0).
  The "no actions" variant is the same model with the 15 action tokens left out.
* **Samples** ([src/models/world_model_data.py](../src/models/world_model_data.py)): a sample exists only if
  frame t+15 is in the same episode, so no target crosses an episode end.
* **Training** ([scripts/train_world_model.py](../scripts/train_world_model.py)): v2 episode split (40 train /
  10 validation episodes, 8 / 2 per cube position). Inputs are normalized per camera and feature dimension,
  and the target change is scaled by its per-dimension std; all statistics come from training episodes
  only. MSE loss, AdamW, linear warmup then cosine decay, gradient clipping at 1.0. Before the real runs, the
  model has to overfit one batch of 64 samples (loss must drop by more than 90%).

## Evaluation

All on the 10 validation episodes, reported **per camera**, in raw DINOv2 feature units:

| Metric | Meaning |
|---|---|
| MSE (model) | error of predicted future features |
| MSE (copy) | error of "nothing changes": future = current features |
| Skill vs. copy | 1 − MSE(model) / MSE(copy); > 0 means better than copying |
| MSE with shuffled actions | the same trained model, but every validation sample gets another sample's 15 actions (fixed permutation without fixed points) |
| Shuffle increase | MSE(shuffled) / MSE(model) − 1; > 0 means the predictions depend on the actions |

**High-motion samples.** Most of a pick-and-place episode is slow motion, where copying is already good.
A sample counts as high-motion when its commanded motion (mean |a_{t+k} − s_t| over the 15 steps and 6
joints, in degrees) is above the 75th percentile of the *training* samples. The threshold uses only
actions and state, never the image features, and is fixed before evaluation.

Two variants (with / without actions) x 2 seeds, all with the same fixed number of steps.

## Results

These runs all share the same setup:
* 8,000 steps (batch 64) per run. This step count was fixed from a 200-step timing test at
  0.059 s/step.
* 5,099 training samples and 1,210 validation samples, of which 308 are high-motion. The
  high-motion threshold is 6.16°, fixed from the training samples.
* About 3.4M parameters. Training took 342–373 s per run, with 1.5 GB peak GPU memory.
* The overfit check passed: loss went from 0.992 to 0.048 on one batch
  (`outputs/metrics/wm_actions_s0/overfit_check.json`).

Every number below comes from `outputs/metrics/wm_*/metrics.json`, via
`outputs/metrics/results_v2.md`.

**All validation samples** (MSE in raw DINOv2 feature units; copy baseline: top 0.6442, wrist 1.6454):

| Camera | Variant | MSE, seed 0 / 1 | Skill vs. copy, seed 0 / 1 | MSE with shuffled actions, seed 0 / 1 | Shuffle increase |
|---|---|---|---|---|---|
| top | no actions | 0.3519 / 0.3508 | +45.4% / +45.5% | – | – |
| top | with actions | 0.3213 / 0.3200 | **+50.1% / +50.3%** | 0.6749 / 0.6372 | +110% / +99% |
| wrist | no actions | 0.9552 / 0.9560 | +41.9% / +41.9% | – | – |
| wrist | with actions | 0.8523 / 0.8520 | **+48.2% / +48.2%** | 1.4177 / 1.3706 | +66% / +61% |

**High-motion validation samples** (commanded motion above the training 75th percentile; copy baseline: top 1.2259, wrist 2.3238):

| Camera | Variant | MSE, seed 0 / 1 | Skill vs. copy, seed 0 / 1 | MSE with shuffled actions, seed 0 / 1 | Shuffle increase |
|---|---|---|---|---|---|
| top | no actions | 0.5176 / 0.5111 | +57.8% / +58.3% | – | – |
| top | with actions | 0.4568 / 0.4534 | **+62.7% / +63.0%** | 0.8923 / 0.8877 | +95% / +96% |
| wrist | no actions | 1.1679 / 1.1681 | +49.7% / +49.7% | – | – |
| wrist | with actions | 1.0928 / 1.0856 | **+53.0% / +53.3%** | 1.5618 / 1.5746 | +43% / +45% |

![world model](../outputs/plots/v2_world_model.png)

**What this shows**

1. **The model beats the copy baseline clearly.**
   * Both variants, both cameras and both seeds roughly halve the error of "nothing changes": skill
     ranges from +42% to +50% on all samples.
   * On high-motion samples, where copying is worst, skill rises to +50% to +63%.
2. **It really uses the actions.**
   * *Given the true actions:* the action-conditioned model has lower error than the no-action model
     on every camera and seed. MSE drops from 0.351 to 0.321 for the top camera and from 0.956 to
     0.852 for the wrist camera.
   * *Given shuffled actions:* the same trained model's error rises by 61–110% on all samples. That puts it far
     above the no-action model, and on the top camera even above the copy baseline (0.675 and 0.637
     vs. 0.644).
   * So the predictions depend strongly on the actions it is given, not only on the image.
3. **Most of the skill does not need the actions.** The no-action model already gets about 45% of the
   way. The current image and state alone say a lot about the typical next motion, because these are
   demonstrations of one task. The actions add a further 4.7–6.3 points of skill on all samples, and
   3.3–4.9 points on high-motion samples.
4. **The two seeds agree closely:** skill differs by at most 0.5 points. As with the VLA runs, two
   seeds are an observation, not a significance test.

## Limitations

* Offline only: predicting features of recorded demonstrations says nothing about closed-loop control.
* Two seeds, 10 validation episodes: enough to see large effects, not to claim small differences.
* The actions in this dataset are the demonstrator's, so "action" and "what happens next" are strongly
  correlated with the current scene. The shuffled-action test is what separates "uses the actions" from
  "guesses the typical next motion from the image".
* DINOv2 features are frozen and pooled; the model cannot predict details the 8x8 pooled features do not hold.
