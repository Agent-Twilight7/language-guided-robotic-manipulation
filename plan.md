# Project: Language-Guided Robotic Manipulation using Vision-Language-Action Models

Act as a senior Machine Learning Research Engineer specializing in Vision-Language-Action (VLA) models, robotics, PyTorch and multimodal learning.

I want you to build a complete, reproducible research project that fine-tunes a pretrained SmolVLA model for robotic manipulation using the Hugging Face LeRobot ecosystem.

The project must be implemented end-to-end, with clean code, proper experiment tracking, evaluation and documentation.

IMPORTANT: Do not just generate boilerplate code. Inspect the actual libraries, model APIs, dataset schema and available hardware before implementing anything.

## 1. Research Objective

Build a language-conditioned robotic manipulation system using a pretrained Vision-Language-Action model.

The model should take:

1. Visual observations from a robotic camera.
2. A natural-language manipulation instruction.
3. The current robot sensorimotor state.

It should predict continuous robot action sequences.

Use the pretrained SmolVLA model as the foundation.

Primary research question:

"How effectively can a pretrained Vision-Language-Action model be adapted to a robotic manipulation task using demonstration-based fine-tuning?"

## 2. Technology Stack

Use:

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face LeRobot
- SmolVLA
- Hugging Face Datasets / Hub
- NumPy
- Matplotlib
- Pandas
- TensorBoard or another lightweight experiment logger

Primary pretrained model:
`lerobot/smolvla_base`

Primary dataset:
`lerobot/svla_so100_pickplace`

Use official LeRobot training and evaluation utilities wherever possible.

Official references:
- https://huggingface.co/docs/lerobot/main/smolvla
- https://huggingface.co/blog/smolvla
- https://github.com/huggingface/lerobot
- https://huggingface.co/lerobot/smolvla_base
- https://huggingface.co/datasets/lerobot/svla_so100_pickplace

Do not assume that APIs or command-line arguments from older LeRobot versions still work. Inspect the currently installed version and its actual source code.

## 3. Phase 0: Hardware and Environment Inspection

Before installing anything:

1. Inspect Python version.
2. Inspect CUDA version.
3. Check whether PyTorch is installed.
4. Run nvidia-smi if available.
5. Identify GPU model and VRAM.
6. Check available disk space and RAM.
7. Check whether Hugging Face authentication is available.
8. Check whether the model and dataset are already cached.

Based on available hardware, recommend appropriate:
- Batch size.
- Image resolution.
- Data-loader workers.
- Mixed precision (BF16/FP16).
- Training steps.
- Gradient accumulation, if supported.

Do not assume that a particular GPU is available.

The target is a working implementation that can run on the detected hardware.

If full training is too expensive, implement a short smoke-test configuration first, followed by a realistic training configuration.

Do not silently downgrade the model or change the research objective.

## 4. Phase 1: Repository and Environment Setup

Create a clean project repository with this structure:

configs/
data/
scripts/
src/
  dataset/
  models/
  evaluation/
  utils/
outputs/
  checkpoints/
  metrics/
  plots/
notebooks/

README.md
requirements.txt
.gitignore

Requirements:

- Use a virtual environment.
- Install compatible versions of PyTorch and LeRobot.
- Install the SmolVLA dependencies.
- Record dependency versions.
- Avoid unnecessary dependencies.
- Keep downloaded datasets and checkpoints out of Git.
- Never commit access tokens or credentials.

Create a setup script that can reproduce the environment.

## 5. Phase 2: Dataset Exploration

Download and inspect:

`lerobot/svla_so100_pickplace`

Before training, understand the complete dataset structure.

Inspect:

- Available episodes.
- Number of frames.
- Camera observation keys.
- Robot state dimensions.
- Action dimensions.
- Task/instruction fields.
- Sampling frequency, if available.
- Dataset feature definitions.

Create:

`scripts/inspect_dataset.py`

It should:

1. Load the dataset using the official LeRobot API.
2. Print its schema and feature names.
3. Display representative camera observations.
4. Display sample robot states.
5. Display sample action vectors.
6. Display the corresponding language instruction.
7. Plot selected action dimensions over time.
8. Report dataset size and episode distribution.

Create a small dataset exploration notebook as well.

Do not invent feature names. Derive them from the actual dataset.

## 6. Phase 3: Model Architecture Understanding

Use the official pretrained checkpoint:

`lerobot/smolvla_base`

Understand and document its architecture.

The documentation should cover:

A. Vision-language backbone:
- SigLIP visual encoder.
- SmolLM2 language decoder.
- Visual token processing.
- Language token processing.
- Robot-state projection.

B. Action expert:
- Flow-matching Transformer.
- Conditioning on vision-language representations.
- Continuous action generation.
- Action chunk prediction.

C. Training:
- How the model receives demonstrations.
- How action chunks are constructed.
- Flow-matching training objective.
- Loss calculation.
- Optimizer and learning-rate scheduler.

Do not implement a fake simplified model and call it SmolVLA.

Use the actual official implementation and checkpoint.

Create a concise architecture document in:

`docs/architecture.md`

## 7. Phase 4: Baseline Evaluation

Before fine-tuning, evaluate the pretrained SmolVLA checkpoint.

Build an evaluation pipeline that measures its predictions on a held-out set of episodes.

Important:
- Split at episode level where supported.
- Avoid random frame splitting that can cause temporal leakage.
- Keep the validation split identical for pretrained and fine-tuned evaluation.
- Use the correct preprocessing and action normalization.
- Verify that predictions and ground-truth actions have matching dimensions and units.

Calculate:

1. Action prediction MSE.
2. Action prediction MAE.
3. Per-action-dimension error.
4. Validation loss, if supported by the official evaluation API.

Create plots comparing predicted and ground-truth action trajectories.

Do not fabricate a baseline result.

## 8. Phase 5: Fine-Tuning

Fine-tune SmolVLA on the selected pick-and-place dataset.

Prefer the official LeRobot training pipeline.

Start with a short smoke test to verify:

- Model loading.
- Dataset compatibility.
- Forward pass.
- Loss calculation.
- Backpropagation.
- Optimizer updates.
- Checkpoint saving.

After the smoke test passes, run the actual fine-tuning experiment.

Configure:

- Fixed random seed.
- Batch size based on GPU memory.
- Learning rate based on official defaults and hardware.
- Training steps.
- Optimizer.
- Learning-rate scheduler.
- Checkpoint intervals.
- Logging intervals.
- Validation intervals, if supported.

Use mixed precision where compatible.

Save:

- Training configuration.
- Checkpoints.
- Training logs.
- Validation metrics.
- Environment information.

Never overwrite the pretrained checkpoint.

## 9. Phase 6: Fine-Tuned Model Evaluation

Evaluate the fine-tuned checkpoint using exactly the same held-out episodes and preprocessing as the pretrained baseline.

Calculate:

- Action prediction MSE.
- Action prediction MAE.
- Per-dimension prediction error.
- Validation loss, if available.

Compare pretrained and fine-tuned models.

Generate:

1. Training versus validation loss plot.
2. Pretrained versus fine-tuned MSE.
3. Pretrained versus fine-tuned MAE.
4. Ground-truth versus predicted action trajectories.
5. Per-action-dimension error plots.

Create a comparison table with actual results.

If simulation rollout is feasible with the available environment and time, add it as a separate optional evaluation.

Do not claim real-world robot success without actual robot execution.

Do not confuse action prediction accuracy with manipulation success rate.

## 10. Phase 7: Additional Experiments

Conduct two lightweight research experiments if resources permit.

Experiment A: Dataset Quantity

Compare fine-tuning with different amounts of training demonstrations.

Use consistent evaluation episodes.

Experiment B: Generalization

Evaluate performance on different object positions or configurations.

Clearly distinguish in-distribution evaluation from out-of-distribution generalization.

Keep all other experimental settings fixed when making comparisons.

If an experiment cannot be completed, document it as future work instead of inventing results.

## 11. Phase 8: Experiment Reproducibility

Implement:

- Fixed random seeds.
- Configuration files.
- Version tracking.
- Checkpoint naming.
- Experiment logs.
- Hardware information.
- Dataset metadata.
- Training duration.
- Evaluation scripts.

Each experiment should be reproducible from its saved configuration.

Use a simple logging approach rather than introducing an unnecessarily complicated experiment-management platform.

## 12. Phase 9: Final Documentation

Write a comprehensive README.md containing:

1. Project overview.
2. Research motivation.
3. Problem formulation.
4. Architecture diagram.
5. Explanation of the SmolVLA components.
6. Dataset description.
7. Installation instructions.
8. Training instructions.
9. Evaluation instructions.
10. Experimental results.
11. Limitations.
12. Future improvements.

Include actual plots and tables generated by the project.

Create a separate `docs/experiments.md` explaining:
- Experimental hypotheses.
- Training configurations.
- Results.
- Observations.
- Limitations.

Also create `docs/interview_notes.md` explaining the architecture and important technical concepts in simple but mathematically correct language.

## 13. Engineering Requirements

- Write modular, maintainable code.
- Add type hints where appropriate.
- Add useful error handling.
- Avoid duplicated logic.
- Add logging.
- Add unit tests for custom preprocessing and evaluation utilities.
- Make scripts executable and provide clear command-line arguments.
- Ensure paths are configurable.
- Keep the code compatible with the installed LeRobot version.

Do not modify upstream LeRobot source code unless absolutely necessary.

Prefer official APIs and thin wrappers.

Do not hardcode secrets or machine-specific paths.

## 14. Execution Instructions

Work in the following order:

1. Inspect environment.
2. Inspect official model and dataset APIs.
3. Create the project structure.
4. Set up dependencies.
5. Explore the dataset.
6. Implement baseline evaluation.
7. Run the smoke test.
8. Fine-tune the model.
9. Evaluate the fine-tuned model.
10. Run additional experiments if feasible.
11. Generate plots and reports.
12. Validate all commands and documentation.

Do not stop after creating files. Execute the pipeline and verify it.

If a stage fails:
- Identify the actual cause.
- Inspect the relevant library implementation.
- Fix the issue.
- Rerun the failed stage.
- Document any remaining limitation.

Do not silently skip failed stages.

Do not upload anything to Hugging Face or another external service without my explicit permission.

Do not purchase compute, create cloud resources, or connect to a physical robot.

Do not fabricate experimental results or claim successful training without logs and saved checkpoints.

## 15. Final Deliverables

At completion, provide:

1. Complete source code.
2. Reproducible setup instructions.
3. Dataset inspection report.
4. Pretrained baseline evaluation.
5. Fine-tuned checkpoint, if training succeeds.
6. Training and validation plots.
7. Pretrained versus fine-tuned comparison.
8. Experiment report.
9. Architecture documentation.
10. Interview preparation notes.
11. Exact commands to reproduce all experiments.

Finally, summarize:
- What was successfully implemented.
- What was actually trained.
- Training hardware and duration.
- Actual experimental results.
- What remains incomplete.
- Which claims are justified for a resume.

Prioritize a working, scientifically defensible project over unnecessary architectural complexity.