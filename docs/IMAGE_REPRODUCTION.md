# Train the 512px comparison

Use the [single-GPU instructions in the submission README](../README.md#train-the-512px-image-model-from-scratch-on-one-gpu) to install the environment, build the public bank, fit the geometry and train the standard SPOT arm. Continue from `experiments/diffusion_training/` in that environment. Keep `HF_HOME` and `PICK_512_ROOT` from the README. All follow-up paths below match the layout used by the Figure 4 and HPSv3 renderer.

### Optional Slurm launch for standard SPOT

A grader using Slurm can run steps 1–2 of the submission README and submit the standard arm in place of steps 3–4. Use a fresh campaign directory on a filesystem shared by the jobs. Export your site's `PICK_ACCOUNT` and `PICK_PARTITION`, and set `PICK_512_TRAIN_GPU` to a GPU type your scheduler provides.

```bash
export PICK_REPO_ROOT="$PWD" PICK_PROJECT_ROOT="$PWD" PICK_VENV="$VIRTUAL_ENV"
export PICK_HF_HOME="$HF_HOME" PICK_512_PROFILE=16-images-10-steps
bash cluster/public1k512.sh plan
bash cluster/public1k512.sh submit
bash cluster/public1k512.sh inspect
```

Wait for the standard arm and its evaluations to finish. Both the standalone and Slurm routes use the same seed, dataset, ten-step sampler and checkpoint schedule. [Cluster settings](../experiments/diffusion_training/docs/CLUSTER_SETUP.md)

### Train the comparison arms

1. In a GPU allocation with the cluster environment active, train and evaluate each SPOT variant. Each fork reuses the frozen comparison inputs. Give the scheduler enough time to emit all five checkpoints.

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

2. Prepare eight disjoint teacher-image pairs per training prompt, train the DPO baseline, and evaluate the same weights with both denoising schedules.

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

3. Follow the [external scoring instructions](../experiments/diffusion_training/docs/DIFFUSION_512.md#regenerating-the-checkpoint-150-image-bank-and-hpsv3-scores) to download the pinned HPSv3 revision, render checkpoint 150, score the PNGs and collect the paired summary. The renderer binds each adapter to its evaluation receipt. The archived cohort uses 748 comparisons over 187 prompts. The four seeds for each prompt stay together in the bootstrap.
4. Compare the new run's outputs with the [reported checkpoint series and paired scores](../experiments/diffusion_training/results/diffusion-512/README.md). Use the checkpoint and paired prompt-bootstrap intervals, the same seed ordering and image domain when comparing. The CPU submission command reads the archived campaign. New GPU outputs are written to the campaign directory you specified.

The CLIP/SigLIP judge training environments and synthetic baselines are described separately in the [project README](../README.md#run-the-experiments).
