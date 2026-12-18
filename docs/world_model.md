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

<!-- WM_RESULTS -->

## Limitations

* Offline only: predicting features of recorded demonstrations says nothing about closed-loop control.
* Two seeds, 10 validation episodes: enough to see large effects, not to claim small differences.
* The actions in this dataset are the demonstrator's, so "action" and "what happens next" are strongly
  correlated with the current scene. The shuffled-action test is what separates "uses the actions" from
  "guesses the typical next motion from the image".
* DINOv2 features are frozen and pooled; the model cannot predict details the 8x8 pooled features do not hold.
