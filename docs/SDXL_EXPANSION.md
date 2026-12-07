# Expand to 5,000 SDXL training pairs

## Public images are an alternative

Use this generation plan when the experiment requires the original pinned
SDXL 1.0 teacher and generation settings. Public cached pairs are another option:
the repository already selects SDXL-family pairs from a
[Pick-a-Pic v2 mirror](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2)
in `distillation/comparisons.py`. Its fields include prompts, image bytes,
generator names, and human preference labels. The
[Diffusion-DPO paper](https://arxiv.org/html/2311.12908#S5.SS1) used Pick-a-Pic v2,
including SDXL-beta and Dreamlike images; these are not the pinned SDXL 1.0
teacher used by our generated-image pilot.

Before choosing a public 5,000-pair subset, count eligible pairs and distinct
prompts after filtering, preserve official validation/test splits, and exclude
our existing development/test prompts. The present public loader does not yet
implement these external exclusions. Its streaming mode saves selected images,
but network scanning can transfer more than the final subset. Keep image data
on the cluster. The original dataset endpoint was unavailable during this
review; the mirror was accessible, but its full equivalence has not been audited.

A public-data comparison should train both methods on the same selected pairs
and refit the subspace on the new training split. Specify whether DPO uses human
labels or PickScore labels: the current DPO pilot derives PickScore labels and
does not automatically use the human labels in a public manifest. No generation
or public-data download jobs are launched by preparing these files.

## Generate matching SDXL 1.0 pairs

The default plan preserves the existing 500 training pairs and 50 development
pairs, and generates two images for each of 4,500 new training prompts. This
produces 5,000 training pairs across 5,000 distinct prompts. The 50 development
prompts remain development data; official test prompts are reserved. The new
images are stored on the cluster, and collection creates a manifest without
copying them or downloading them to a laptop.

Generation uses the original pinned SDXL 1.0 teacher at 1024 pixels, 30 DDIM
steps, guidance 5, fp16, and batch size one. It reuses the original project's
generator, environment, and model cache. The original project must still have
its HPDv3 source files, pilot prompt manifests, and generation script. The [teacher-image baseline](../baselines/teacher_image_sft/README.md) includes both source scripts and the pinned pilot configuration. A fresh checkout can use its baseline directory as `--original-project` once the original HPDv3 sources and pilot manifests are available under its `data/` directory.

## Time and storage

The saved pilot validation run produced 200 images on an RTX A6000 in 1,314
seconds, approximately 6.57 seconds per image, including setup and saving.
At that measured rate:

| Work | Images | Estimated GPU time |
|---|---:|---:|
| Expand the existing 500 pairs to 5,000 | 9,000 new | 16.4 hours |
| Generate all 5,000 pairs from scratch | 10,000 | 18.3 hours |
| One default expansion shard | 1,000 | 1.8 hours |

Allow roughly 18–22 hours for the expansion on one similar GPU, excluding queue
time, scoring, and training. Nine shards with two running concurrently take
five waves, approximately 9.1 hours at the measured rate before overhead and
queue delays. The four-hour limit is a limit per shard, not a runtime estimate.
Measure the first completed shard before relying on the extrapolation.

Existing training PNGs average about 1.56 MB each: approximately 14 GB of new
images, or 15.6 GB for the full 10,000-image training collection. Leave room for
metadata and later training caches. These are file-size estimates, not storage
reservations.

## Prepare and submit on the cluster

First transfer the updated `distillation/` and `cluster/` directories from the
local clone to this repository on the cluster using the existing private code
transfer procedure in [NEXT_EXPERIMENTS.md](NEXT_EXPERIMENTS.md). Do not copy raw
images or checkpoints.

In an authenticated cluster terminal, enter the repository and set the original
project directory, which contains `scripts/generate.py`, `configs/pilot.json`,
`data/hpdv3/`, and `data/prompts/pilot/`. Paths below are examples to replace.

```bash
cd /path/to/cluster/repository
pick_original=/path/to/original/project
pick_plan="$PWD/data/sdxl-pairs-5000"
pick_source="$PWD/output/generated-pilot-lr1e-5-pres1e-2-u1000"

.venv/bin/python -m distillation.expand_pairs prepare \
  --original-project "$pick_original" --source-run "$pick_source" \
  --output "$pick_plan" --target-pairs 5000 --shard-prompts 500
```

Preparation checks the local source files and selects new prompts without
loading a model. It excludes all old source prompts, the original pilot training
and validation prompts, every official test prompt, and any additional prompt
files supplied with `--exclude`. It must find enough eligible prompts; it does
not silently reduce the target. Read its reported counts before submitting.

Do not increase the old prompt-preparation script's train count in place: its
split slicing would move old validation prompts into training. This append-only
plan preserves the old comparison rows and immutable prompt identities.

Run a dry check, then submit the nine shards with your GPU allocation flags:

```bash
"$pick_original/.venv/bin/python" -m distillation.expand_pairs generate \
  --plan "$pick_plan" --shard 0 --dry-run

mkdir -p logs
pick_slurm=()
if [[ -n "${PICK_ACCOUNT:-}" ]]; then
  pick_slurm+=(--account="$PICK_ACCOUNT")
fi
if [[ -n "${PICK_PARTITION:-}" ]]; then
  pick_slurm+=(--partition="$PICK_PARTITION")
fi
sbatch "${pick_slurm[@]}" --array=0-8%1 cluster/generate_pairs.sbatch \
  "$pick_original" "$pick_plan"
```

The default `%1` runs one GPU task at a time. Use `%2` only when you want two
concurrent GPU tasks. For a different target or shard size, use the array bounds
reported by preparation instead of `0-8`.

The original generator verifies existing images and resumes unfinished shards
when the identical submission is repeated. It requires the same recorded
software and GPU environment; a hardware or platform mismatch is reported
instead of silently mixing environments. Completed shards are verified and
skipped. To retry only one interrupted shard, submit `--array=INDEX` with the
same project and plan arguments. Do not alter the plan or generation settings.

## Collect the completed pairs

```bash
squeue -u "$USER"
.venv/bin/python -m distillation.expand_pairs collect --plan "$pick_plan"
```

Collection refuses missing, incomplete, altered, or overlapping shards. Once
all nine shards pass, it writes `manifest.jsonl` and provenance in the plan
directory. The manifest references the preserved old images and new shard
images in place. Keep those source directories available.

The new pairs are initially unlabeled. Frozen PickScore must rank each pair
before DPO. Score the images with a documented preprocessing protocol, check
small preference margins, and use the same data split for comparisons.

The existing DPO pilot deliberately validates exactly 500 training pairs and
50 development pairs. It needs an explicit larger-dataset update and a newly
prepared source before this manifest can train a 5,000-pair DPO run. Do not point
the old DPO wrapper at this raw manifest or relabel it as a prepared source.
Also reconsider training exposure: 1,000 batch-one updates on 5,000 pairs visit
only about 906 distinct pairs in expectation. More images alone do not establish
better optimization or a reward gain.
