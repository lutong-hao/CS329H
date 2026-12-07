# Reproducing the 512px diffusion experiments

The published figures and numerical checks run locally from the [saved evidence](../results/diffusion-512/README.md). For a fresh run, the [public-data GPU recipe](../../../README.md#train-the-512px-image-model-from-scratch-on-one-gpu) builds the input bank, downloads the pinned base models and trains new adapters. Replaying an existing checkpoint uses that run’s own saved adapter and evaluation receipts.

## Training the reported SPOT configuration

Use the [cluster setup guide](CLUSTER_SETUP.md) to prepare the Python environment, model cache, Slurm account and partition. Set `PICK_512_SOURCE` to the frozen 256px Pick-a-Pic input bank with its image files and preparation receipts. The default source is the 5,000-prompt bank under `PICK_OUTPUT_ROOT`. Set `PICK_512_ROOT` to a fresh campaign directory and run from the repository root.

```sh
export PICK_512_PROFILE=16-images-10-steps
cluster/public1k512.sh plan
cluster/public1k512.sh submit
cluster/public1k512.sh inspect
```

The [short-profile launcher](../cluster/public1k512_short.py) uses 16 images per model per prompt, ten DDIM steps, 32 balanced geometry anchors per prompt, and LoRA on steps 9 and 10. It prepares 1,000 training prompts and 200 development prompts and evaluates the standard SPOT arm every 50 updates through 250. The default learning rate is 0.00001 and the preservation weight is 0.01.

The [twenty-step preset](../distillation/configs/public1k64-inputs-512-ddim20-last4-dev200.json) is a separate experiment. Its final four steps have LoRA enabled. Omitting the short-profile setting selects that preset. Use distinct campaign directories. Existing job plans bind source-file hashes. The original short-profile training source is preserved at commit `4688739`.

## SPOT variants and DPO scoring

The two additional SPOT arms use the same frozen inputs. For the higher-rate arm, use the training fork command below. For the stronger-preservation arm, choose a separate destination and set the learning rate to 0.00001 and preservation weight to 0.02.

```sh
python cluster/fork_training.py create --source "$PICK_512_ROOT/inputs" --output "$VARIANT_RUN" \
  --learning-rate 2e-5 --preservation-weight 0.01 --updates 250 \
  --accumulation-steps 4 --gradient-steps 2 --link-inputs
python cluster/fork_training.py run "$VARIANT_RUN"
```

Both DPO schedules use weights from the same saved DPO training run. Set `DPO_RUN` to its directory with the training configuration, geometry identity, optimizer state and checkpoint receipts. Set `EVAL_ROOT` to a separate output directory. The first command uses the frozen source's final-two-step schedule. The second uses the DPO checkpoint's native schedule for the update-250 endpoint.

```sh
python -m distillation.evaluate_checkpoints --source "$PICK_512_ROOT/inputs" \
  --run "$DPO_RUN" --steps 50 100 150 200 250 --match-source-lora-schedule \
  --output "$EVAL_ROOT/last2"
python -m distillation.evaluate_checkpoints --source "$PICK_512_ROOT/inputs" \
  --run "$DPO_RUN" --steps 250 --output "$EVAL_ROOT/native-all10"
```

The source-schedule option requires verified DPO and geometry receipts and records the selected steps in the evaluation contract. The [DPO implementation](../distillation/dpo.py) contains the training and checkpoint logic. The short-profile launcher schedules the standard SPOT arm. The variant training and DPO weights used for the reported results came from separate follow-up jobs.

## Regenerating the checkpoint-150 image bank and HPSv3 scores

The [render script](../scripts/diffusion_512/external/render.py) uses the saved campaign layout. Its adapter list maps each arm to the original training and evaluation directories. For the two DPO schedules, it verifies the same checkpoint checksum. Training data, model weights and evaluation receipts are required. The renderer uses the frozen model cache specified by `HF_HOME`. The original run used A6000 GPUs for rendering and an H200 for HPSv3.

Prepare the scorer on a machine that can download models. Run from the repository root with the campaign environment active and `PICK_512_ROOT` set to an absolute path.

```sh
code=scripts/diffusion_512/external
run="$PICK_512_ROOT/followups/external-preference-u150"
mkdir -p "$run/setup"
git clone https://github.com/MizzenAI/HPSv3.git "$run/setup/HPSv3"
git -C "$run/setup/HPSv3" checkout --detach bd0c5fcb5f587617b0169c07222ab78d01e2f3c2
python -m pip install --no-deps --target "$run/setup/site" -r "$code/requirements-overlay.txt"
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 python "$code/download.py" "$run"
```

On a workstation with sufficient GPU memory, run the six render shards sequentially, then score and summarize the resulting PNGs. Scope the HPSv3 overlay to the scorer so the renderer uses the training environment.

```sh
(
  set -e
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  for shard in 0 1 2 3 4 5; do
    PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python "$code/render.py" "$shard"
  done
  PYTHONPATH="$run/setup/site:$run/setup/HPSv3:$PWD${PYTHONPATH:+:$PYTHONPATH}" \
    python "$code/score_hpsv3.py" --run-dir "$run"
  python "$code/summarize.py" --run-dir "$run"
)
```

On Slurm, submit the six render shards, then score the completed bank. Supply the account and partition belonging to your cluster allocation. Scoring first checks repeated and reordered calibration images. After the scoring job succeeds, the last command recomputes the report from the individual score receipts.

```sh
render_job=$(sbatch --parsable --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" "$code/render.sbatch")
sbatch --dependency="afterok:${render_job%%;*}" --account="$PICK_ACCOUNT" --partition="$PICK_PARTITION" "$code/score.sbatch"
# Run after the scoring job finishes.
python "$code/summarize.py" --run-dir "$run"
```

HPSv3 uses its official mean reward logit, bfloat16, SDPA attention and pinned HPSv3 and Qwen2-VL revisions. The bootstrap resamples whole prompts with all four seeds together. The results measure learned-evaluator preferences on development prompts. [Model and code references](../results/diffusion-512/report.md)
