# Frozen-bank DPO checkpoint diagnostic

`distillation.dpo_probe` reads a completed schema-3 bank-cover DPO run, its
immutable source data, and explicitly selected checkpoints. It performs forward
passes only: no optimizer, backward pass, adapter update, generation, or source
file writes. Use a fresh output directory outside both source and training run.

```bash
python -u -m distillation.dpo_probe \
  --run output/MATCHED_DPO_RUN \
  --output output/DPO_FIXED_BANK_DIAGNOSTIC \
  --steps 250 \
  --train-prompts 32 --dev-prompts 32 \
  --pairs-per-prompt 4 --draws 8
```

This configuration measures 2,048 pair/noise combinations per checkpoint.
Defaults are 16 training prompts, no development prompts, four pairs, eight
draws, and the final checkpoint only. Optional `--steps 10 200 250` repeats the
identical plan at three checkpoints and verifies exact input/reference hashes.
Each extra checkpoint repeats the forward cost.

Training prompts are selected at evenly spaced positions in their first
shuffled epoch. Development prompts use evenly spaced source-split positions.
Four seeded random cover pairs are selected per prompt without consulting the
model or reward margins. Training labels are verified against saved preferences
and cached PickScore scores; development labels are explicitly derived from the
same cached 256px score policy, solely for this development diagnostic.

Each pair receives one randomly chosen timestep in each of eight equal strata
of the training schedule, fresh independent VAE posterior noise per image, and
shared diffusion noise within the pair. All draws are predeclared and repeatable.

Outputs are `report.json` and `draws-STEP.jsonl`. The report includes data, code,
checkpoint and adapter hashes; zero-adapter/reference checks; per-pair summaries;
equal-prompt split summaries; and timestep-stratum summaries. Partial draw files
remain available if a later check fails.

Interpret the reported quantities separately:

- **Mean draw loss** estimates the stochastic DPO objective on the selected
  bank. The base policy gives `log(2)` and zero relative margin.
- **Loss of the mean logit** is a different quantity. Its gap from mean draw
  loss reflects sampled noise and timestep heterogeneity through the nonlinear
  logistic loss.
- **Mean draw accuracy** counts preferences on individual noisy pairs.
- **MC preference accuracy** classifies the sign of each pair's averaged logit.
  It is neither generated-image PickScore gain nor human preference accuracy.
- Alternating-stratum sign agreement and logit dispersion describe sensitivity.
  Strata differ, so dispersion is not an IID Monte Carlo standard error and
  these checks do not provide a convergence proof or calibrated significance.

High final-checkpoint training accuracy with weak development accuracy would
suggest limited transfer. Weak accuracy on both could reflect insufficient
fitting, noise sensitivity, or a difficult objective; this probe alone cannot
identify the cause. The reused development split is not an untouched test set.

`--compare-unconditional` adds four UNet forwards per pair draw. It records
conditional, unconditional, and CFG-combined epsilon changes on the same noisy
teacher latents. These measurements do not replace a generated-image CFG sweep.
It is off by default to bound cost. All runs require offline strict FP32 and the
source's matched 256px or 512px teacher-image policy. A 512px probe requires a
512px-trained checkpoint and freshly computed 512px score/geometry banks; it
cannot silently reinterpret a 256px checkpoint or its cached labels.
