# Fixed-example distillation diagnostic

The November 29 local CPU check passed: the actual Transport/preservation loss
gave matching direct and replayed parameter gradients (atol 1e-10, rtol 1e-8).
A tiny linear surrogate using replay reduced its fixed-example loss from
0.62499999 to 0.00000981 in 100 updates. This does not validate the pretrained
image models, diffusion sampler, mixed precision, or CUDA checkpointing.

Run the actual image diagnostic on a CUDA GPU with the distillation dependencies:

```bash
python -m distillation.run all --config distillation/configs/overfit_alignment.json
python -m distillation.run all --config distillation/configs/overfit_joint.json
```

Both configurations use one prompt, two fixed student noises, two fixed SDXL
targets, 256px student images, 10 denoising steps, and 100 updates. All 10 steps
are differentiated for this diagnostic; the production default truncates to 8
of 30. Geometry rank is 4, LoRA rank is 4, and learning rate is 1e-5.
Outputs are isolated from previous experiments. The first run disables
preservation to test teacher alignment; the second starts fresh with weight 1.
Run the second only after inspecting the first. The local CPU check can be rerun
with `bash scripts/python.sh -m unittest discover -s tests -p test_distillation_replay.py`.

`diagnostic_fixed_batch` resets the sampling RNG each update and reuses the
step-zero noise seeds. It also asserts that features in the backward replay
match the graph-free forward pass (rtol/atol 1e-3). It defaults to false and
is recorded in checkpoints; old checkpoints remain compatible with false.

Inspect `train.jsonl`: losses are measured BEFORE each optimizer update, so
step 1 is the initial objective and step 100 measures 99 completed updates.
For alignment-only, a 90% reduction from the initial fixed loss is a useful
diagnostic target, not a guaranteed outcome or proof of correctness. For the
joint run, inspect total loss and both terms; competing objectives need not
individually approach zero. Failure requires investigation of learning rate,
gradient fidelity, target reachability, and adapter capacity before concluding
there is a code bug. Passing at this small resolution does not validate the
production resolution or truncated-gradient settings.

GPU status: not run in this session. The local environment has no CUDA device
and no gcloud executable. The historical GPU test covers only two updates.
