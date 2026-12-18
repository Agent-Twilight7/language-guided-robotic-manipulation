| Model | Train episodes | Val flow-matching loss | Action MSE | Action MAE (deg) | First-step MAE (deg) | Normalized MAE |
|---|---|---|---|---|---|---|
| Pretrained (zero-shot) | 0 (zero-shot) | 0.6480 | 384.30 | 13.38 | 3.35 | 0.651 |
| Fine-tuned, 25% data | 10 | 0.3973 | 78.81 | 5.24 | 1.68 | 0.282 |
| Fine-tuned, 50% data | 20 | 0.1989 | 45.26 | 4.11 | 1.54 | 0.224 |
| Fine-tuned, 100% data | 40 | 0.1334 | 41.84 | 3.88 | 1.48 | 0.210 |
| Fine-tuned, position 1 held out | 33 | 0.1705 | 50.86 | 4.28 | 1.53 | 0.230 |

Per-joint MAE (degrees; gripper in its own units), held-out episodes:

| Joint | Pretrained MAE | Fine-tuned MAE | Reduction |
|---|---|---|---|
| main_shoulder_pan | 18.85 | 4.13 | 78% |
| main_shoulder_lift | 24.50 | 5.53 | 77% |
| main_elbow_flex | 10.32 | 3.80 | 63% |
| main_wrist_flex | 11.55 | 3.76 | 67% |
| main_wrist_roll | 8.70 | 3.30 | 62% |
| main_gripper | 6.39 | 2.75 | 57% |

Experiment B (action MAE, degrees):

| Model | Position 1 val episodes (held-out position) | Other val episodes |
|---|---|---|
| Pretrained (zero-shot) | 14.25 | 13.02 |
| Fine-tuned, 100% data | 3.58 | 4.00 |
| Fine-tuned, position 1 held out | 4.56 | 4.16 |

Seen (training) vs. unseen (validation) episodes:

| Model | MAE on training episodes | MAE on held-out episodes |
|---|---|---|
| Pretrained (zero-shot) | 12.89 | 13.38 |
| Fine-tuned, 100% data | 2.93 | 3.88 |
