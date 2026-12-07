# Train the 512px comparison

Run the commands in this guide from `experiments/diffusion_training/` using the cluster Python environment. All follow-up paths below match those expected by the Figure 4 and HPSv3 renderer. Set `HF_HOME` to the prepared model cache. Keep training, adapter and evaluation files together until external scoring has finished.

1. For the bootstrap job, export `PIP_CONSTRAINT="$PWD/../../requirements.txt"` before submitting environment setup. This pins the shared libraries alongside the CUDA wheel selection in the bootstrap script. Unset `PIP_CONSTRAINT` afterward so HPSv3 can use its own pinned overlay. Follow [cluster setup](../experiments/diffusion_training/docs/CLUSTER_SETUP.md). Export `PICK_REPO_ROOT="$PWD"`, your scheduler account and partition, a writable `PICK_512_ROOT`, and `PICK_512_SOURCE` pointing at a complete prepared input bank. The [bank preparation guide](../experiments/diffusion_training/docs/PUBLIC_5K_64_ANCHORS.md) describes public Pick-a-Pic data acquisition. The original team's raw bank, job receipts and trained 512px adapters are separate artifacts. Fresh training generates its own checkpoints.
2. Export `PICK_512_PROFILE=16-images-10-steps`. Run `bash cluster/public1k512.sh plan`, then `bash cluster/public1k512.sh submit`. Monitor with `bash cluster/public1k512.sh inspect`. Wait for the input preparation, geometry, standard SPOT run and evaluations to complete. The prepared bank should contain 16 teacher images per training prompt. The development evaluation has four matched seeds per prompt.
3. In a GPU allocation with the cluster environment active, train and evaluate each SPOT variant. Each fork reuses the frozen comparison inputs. Give the scheduler enough time to emit all five checkpoints.

   ```bash
   inputs="$PICK_512_ROOT/inputs"
   follow="$PICK_512_ROOT/followups"
   run_variant() {
     variant="$follow/$1"
     python cluster/fork_training.py create --source "$inputs" --output "$variant/run" \
       --learning-rate "$2" --preservation-weight "$3" --updates 250 \
       --accumulation-steps 4 --gradient-steps 2 --link-inputs &&
     python cluster/fork_training.py run "$variant/run" &&
     python -m distillation.evaluate_checkpoints --source "$inputs" --run "$variant/run" \
       --steps 50 100 150 200 250 --output "$variant/evaluations"
   }
   run_variant lr2e5-h200 2e-5 0.01
   run_variant pres002 1e-5 0.02
   ```

4. Prepare eight disjoint teacher-image pairs per training prompt, train the DPO baseline, and evaluate the same weights with both denoising schedules.

   ```bash
   dpo="$follow/diffusion-dpo-bank16"
   python -m distillation.dpo prepare --source "$inputs" --output "$dpo/run" \
     --updates 250 --checkpoint-every 50 --accumulation-steps 4 \
     --learning-rate 1e-5 --beta 5000 --preference-source pickscore --pairing-policy bank_cover
   python -m distillation.dpo train --output "$dpo/run" --resume
   python -m distillation.evaluate_checkpoints --source "$inputs" --run "$dpo/run" \
     --steps 50 100 150 200 250 --match-source-lora-schedule --output "$dpo/evaluations/last2"
   python -m distillation.evaluate_checkpoints --source "$inputs" --run "$dpo/run" \
     --steps 250 --output "$dpo/evaluations/native-all10"
   ```

5. Follow the [external scoring instructions](../experiments/diffusion_training/docs/DIFFUSION_512.md#regenerating-the-checkpoint-150-image-bank-and-hpsv3-scores) to download the pinned HPSv3 revision, render checkpoint 150, score the PNGs and collect the paired summary. The renderer binds each adapter to its evaluation receipt. The archived cohort uses 748 comparisons over 187 prompts. The four seeds for each prompt stay together in the bootstrap.
6. Compare the new run's outputs with the [reported checkpoint series and paired scores](../experiments/diffusion_training/results/diffusion-512/README.md). Use the checkpoint and paired prompt-bootstrap intervals, the same seed ordering and image domain when comparing. The CPU submission command reads the archived campaign. New GPU outputs are written to the campaign directory you specified.

The CLIP/SigLIP judge training environments and synthetic baselines are described separately in the [project README](../README.md#run-the-experiments).
