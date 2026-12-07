# Teacher-image SFT baseline

This earlier baseline trained an SD 1.5 LoRA adapter on SDXL teacher images with equal weights. The pilot used 500 training prompts, 50 validation prompts and four images per prompt. The same prompts and seeds pair the original and adapted students in the PickScore evaluation. [Archived evaluation](../../results/training-artifacts/sft-pickscore-evaluation/report.json) · [Independent analysis](../../results/training-artifacts/sft-pickscore-analysis/independent-validation.json)

## Check the source on CPU

Run these commands from this directory.

```sh
python scripts/preflight.py --cpu-only
python -m unittest discover -s tests
```

The pinned [trainer and license](vendor/diffusers/) come from Hugging Face Diffusers. Its source record includes the upstream and locally patched checksums. The generator and prompt parser also support the [SDXL paired-image expansion](../../docs/SDXL_EXPANSION.md).

## Run the smoke experiment

On a Linux CUDA machine with Python 3.11, the baseline has its own environment and pinned dependencies. The smoke profile uses small hand-written prompt fixtures.

```sh
bash scripts/bootstrap.sh
source .venv/bin/activate
python scripts/prefetch.py --config configs/smoke.json
python scripts/prepare_prompts.py --demo --output-dir data/prompts/smoke
python scripts/preflight.py
for stage in teacher-train teacher-validation student-validation sft sft-validation; do
  bash scripts/run_stage.sh "$stage" smoke
done
```

For the pilot, obtain the HPDv3 training and official test prompt metadata. Prepare the original split before running the same stages with the `pilot` profile.

```sh
python scripts/prepare_prompts.py --input data/hpdv3/train.json --test-input data/hpdv3/test.json \
  --train-count 500 --validation-count 50 --test-count 200 --seed 329 --output-dir data/prompts/pilot
```

After generating both validation sets, score the image pairs with the pinned PickScore model. The independent analysis uses NumPy and Matplotlib and reads the original image metadata referenced by the evaluation.

```sh
python scripts/evaluate_sft_pickscore.py --output runs/pilot/sft-pickscore-evaluation
python scripts/analyze_scores.py --evaluation runs/pilot/sft-pickscore-evaluation --output runs/pilot/sft-pickscore-analysis
```
