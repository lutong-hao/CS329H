# Experimental Plan: SigLIP2 vs. Qwen3-VL-8B for Human Preference Reward Modeling

## 1. Objective

Evaluate whether a large vision-language model fine-tuned on human preferences produces substantially better scalar reward predictions than a lightweight reward model trained on frozen vision-language embeddings.

**Primary question:** Does Qwen3-VL-8B with LoRA and a scalar reward head outperform SigLIP2 with a supervised MLP reward head on held-out human image preferences?

**Secondary questions:**
- How much does reward-head architecture matter for SigLIP2?
- Does fine-tuning the representation improve performance over a frozen backbone?
- Is Qwen's accuracy improvement worth its additional training and inference cost?
- Which approach is most promising for constructing a preference-sensitive geometry in SPOT?

The first experiment will focus exclusively on reward-model quality. Diffusion student fine-tuning and optimal transport are out of scope.

## 2. Dataset

**Primary:** [Pick-a-Pic v2](https://huggingface.co/datasets/yuvalkirstain/pickapic_v2).

Each observation contains a text prompt, two generated images, and human preference information.

### Initial dataset sizes

| Split | Preference pairs |
|---|---:|
| Training | 12,000 |
| Validation | 1,500 |
| Test | 2,000 |
| **Total** | **15,500** |

Select pairs using a fixed random seed, with the goal of obtaining at least 6,000 distinct training prompts. Avoid selecting too many comparisons from the same prompt.

Data preprocessing:
1. Remove unlabeled pairs, ties, and invalid images for the initial experiment.
2. Normalize prompts and deduplicate identical pairs.
3. Partition by prompt, not by individual comparison, ensuring no prompt or image occurs in multiple splits.
4. Prefer the dataset's official held-out test split where feasible, checking for prompt and image overlap.
5. Save the selected examples and split manifest locally and to Google Cloud Storage.

All models must train and evaluate on exactly the same examples.

**Optional extension:** Test on [HPDv3](https://huggingface.co/datasets/MizzenAI/HPDv3) to measure cross-dataset generalization. HPDv3 also offers annotator vote distributions, permitting soft-label preference training in a later experiment. Any overlapping prompts or images must be excluded.

## 3. Models

All trained models output an individual scalar score `r(image, prompt)`.

### Model A: SigLIP2 + simple scoring head

Backbone: `google/siglip2-so400m-patch16-384`.

Freeze the pretrained image and text encoders and extract their projected embeddings.

**A1 — Native similarity baseline**

Use the image–text similarity score directly to rank images. This requires no reward training.

**A2 — Linear interaction model**

Train a lightweight scoring function with image–text interaction features, rather than only concatenating image and text embeddings.

This provides a low-capacity supervised baseline.

### Model B: SigLIP2 + nonlinear MLP

Use the same frozen SigLIP2 encoder, but train a small nonlinear scoring network.

Proposed architecture:

- Inputs: normalized image and text embeddings, elementwise product, and absolute difference.
- MLP: 512 hidden units → GELU → 128 hidden units → GELU → 1 scalar.
- Optional residual contribution from native image–text cosine similarity.
- Dropout: 0.1.
- AdamW optimizer.
- Initial learning rate: 3e-4.
- Batch size: 128 preference pairs.
- Train up to 20 epochs, using early stopping.

Image and text embeddings can be cached before training, making the MLP experiments inexpensive.

### Model C: Qwen3-VL-8B + LoRA + scalar reward head

Backbone: `Qwen/Qwen3-VL-8B-Instruct`.

For each image and its prompt, run Qwen's vision-language backbone and extract a suitable final contextual hidden state.

Attach a trainable linear head that maps this representation to one scalar reward.

**Training configuration:**

| Parameter | Initial setting |
|---|---|
| Fine-tuning | LoRA on language backbone |
| Vision encoder | Frozen initially |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| LoRA learning rate | 1e-4 |
| Reward-head learning rate | 1e-3 |
| Image resolution | Approximately 448 px, with controlled image-token count |
| Precision | BF16 |
| Microbatch | 1–2 preference pairs |
| Gradient accumulation | Target effective batch of 16 pairs |
| Epochs | 1–2, with early stopping |
| Gradient checkpointing | Enabled |

Use the same single-image scoring prompt template for both preferred and rejected images. Qwen should output a numerical score through the reward head, not generate a score as text.

Start with language-model LoRA and a fully trainable reward head. Fine-tuning the vision backbone using additional adapters is a possible extension.

**Additional control, if compute permits:** Train a Qwen reward head with the Qwen backbone frozen. This helps distinguish the value of Qwen's pretrained representations from the value of LoRA fine-tuning.

## 4. Shared Training Objective

Train each supervised model using Bradley–Terry pairwise preference loss.

For each pair of images under the same text prompt:

`p = sigmoid(r_preferred - r_rejected)`

`loss = -log(p)`

For pairs with explicit binary labels in either ordering, use the corresponding binary cross-entropy.

This ensures that each model is evaluated on the same objective.

Use a consistent preprocessing and augmentation policy. Any differences in image resolution required by individual backbones should be documented.

## 5. Google Cloud Compute Setup

Use Google Compute Engine with separate instances for lightweight feature extraction and Qwen fine-tuning.

| Task | Machine | GPU |
|---|---|---|
| Dataset preparation and SigLIP2 feature extraction | `g2-standard-8` | 1× L4 24 GB |
| SigLIP2 head training and evaluation | Same L4 | 1× L4 24 GB |
| Qwen reward-model fine-tuning | `a2-ultragpu-1g` | 1× A100 80 GB |
| Qwen evaluation | Same A100 | 1× A100 80 GB |

Start with `us-central1`, selecting an available zone supporting the requested hardware. Verify GPU quota, machine availability, and current regional pricing before provisioning.

**Environment:**
- Ubuntu or Google Cloud Deep Learning VM image with compatible NVIDIA drivers and CUDA.
- PyTorch, Transformers, PEFT, Accelerate, Datasets, and scikit-learn.
- FlashAttention where compatible.
- TensorBoard or Weights & Biases for training metrics.
- Cloud Storage for split manifests, feature caches, checkpoints, and results.

Pin package versions and the Hugging Face model revisions so both experiments are reproducible.

Use persistent disk for active training and periodically copy important artifacts to Cloud Storage. Stop VMs immediately when experiments finish.

## 6. Execution Steps

### Phase 1 — Data preparation

Prepare the 15,500 comparison pairs, verify image decoding, filter invalid labels, and construct the prompt-disjoint train/validation/test splits.

Save an immutable dataset manifest containing image identifiers, prompt, preference label, split, and available generator metadata.

### Phase 2 — SigLIP2 experiments

Extract and cache the image and text embeddings for all selected examples.

Train the linear interaction head and the nonlinear MLP head. Compare both to native SigLIP2 similarity.

Select the best checkpoint using validation performance. Record reward distributions, training curves, and inference throughput.

### Phase 3 — Qwen smoke test

Before running a full training job:

1. Load Qwen3-VL-8B and attach its scalar head.
2. Verify that each image–prompt pair produces a finite scalar.
3. Check that preferred/rejected scores are computed independently with shared model parameters.
4. Run a 128-pair overfitting test to verify that loss decreases and LoRA parameters receive gradients.
5. Benchmark approximately 100–200 training steps to measure GPU memory, seconds per step, and projected training cost.

Use the actual benchmark to choose microbatch size, gradient accumulation, and checkpoint frequency.

### Phase 4 — Full Qwen pilot

Train on the same 12,000 comparisons as SigLIP2.

Start with one epoch and evaluate. Run a second epoch if validation performance is still improving.

Evaluate periodically and save the best validation checkpoint. Ensure the scalar reward head is included when saving the LoRA checkpoint.

If memory is insufficient, reduce image tokens and microbatch size before switching to 4-bit QLoRA.

### Phase 5 — Evaluation

Evaluate every model on the untouched 2,000-pair test set.

Report:

| Metric | Purpose |
|---|---|
| Pairwise accuracy | Fraction of correctly predicted preferences |
| Binary cross-entropy | Quality of predicted preference probabilities |
| Calibration / ECE | Whether predicted probabilities match observed preferences |
| Accuracy by image-generator pairing | Detect model-specific performance gaps |
| Inference throughput | Practical deployment cost |
| Training GPU-hours | Training efficiency |

Use temperature calibration fitted exclusively on validation data when reporting calibrated probabilities.

Compute 95% confidence intervals for pairwise accuracy and accuracy differences using a paired bootstrap grouped by prompt.

Inspect a small sample of disagreements between the models, looking for compositional errors, missing objects, aesthetics, text rendering, and style preferences.

## 7. Estimated Compute and Budget

These are initial planning ranges, not measured benchmarks.

| Workload | Hardware | Estimated time | Approximate compute cost |
|---|---|---:|---:|
| SigLIP2 extraction + all heads | L4 | 2–6 h | $2–$6 |
| Qwen smoke test, training, and evaluation | A100 80 GB | 8–25 h | $41–$127 |
| Setup, debugging, and reruns | Variable | Variable | $20–$60 allowance |

**Initial budget target: $75–$200**, with a suggested maximum of $250 before reassessing the experiment. Storage, network charges, and additional development time may increase total billing.

The Qwen estimate is particularly uncertain until a real throughput benchmark is completed. Set a Google Cloud billing budget alert and review consumption regularly.

Spot instances may reduce cost if checkpointing and restart logic are reliable, but on-demand instances are simpler for the initial pilot.

## 8. Deliverables and Decision Criteria

The experiment should produce:

- A reproducible, prompt-disjoint dataset manifest.
- Saved SigLIP2 reward heads and Qwen LoRA adapters with scalar head.
- Training and validation curves.
- Final test accuracy, cross-entropy, calibration, and confidence intervals.
- GPU time and total cloud cost per model.
- Qualitative examples where SigLIP2 and Qwen disagree.
- A short technical report recommending a reward-model architecture for SPOT.

**Decision criterion:** Prefer Qwen if it offers a meaningful, statistically supported improvement in held-out preference prediction that justifies its additional cost.

As an initial research threshold, investigate improvements of at least 2–3 percentage points in absolute pairwise accuracy, while also considering log loss, calibration, and the confidence interval on the difference.

If SigLIP2 performs comparably, prioritize its lower computational cost and easier integration into differentiable OT.

Finally, recognize that better preference-prediction accuracy does not guarantee a better preference-sensitive transport geometry. The selected reward model should subsequently undergo a separate gradient-geometry evaluation within SPOT.

## 9. Optional Follow-Up Experiment

If Qwen significantly outperforms frozen SigLIP2, run a third main model:

**SigLIP2 + vision-encoder LoRA + MLP reward head**

This determines whether the accuracy improvement comes primarily from adapting the visual representation to human preferences, rather than the much larger Qwen language backbone.

This follow-up is particularly relevant to SPOT because it directly tests whether preference fine-tuning creates a more informative feature geometry.

---

### Implementation references

- [Pick-a-Pic v2 / PickScore repository](https://github.com/yuvalkirstain/PickScore)
- [HPDv3 / HPSv3 repository](https://github.com/MizzenAI/HPSv3)
- [SigLIP2-SO400M checkpoint](https://huggingface.co/google/siglip2-so400m-patch16-384)
- [Qwen3-VL-8B-Instruct checkpoint](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
- [Qwen official fine-tuning framework](https://github.com/QwenLM/Qwen3-VL/tree/main/qwen-vl-finetune)
- [Hugging Face TRL reward modeling](https://huggingface.co/docs/trl/reward_trainer)
- [Google Cloud GPU machine types](https://cloud.google.com/compute/docs/gpus)