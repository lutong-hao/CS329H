# Sharing the experiment dataset

The downloadable private archive is named
`cs329h-public1k-images-and-geometry-2026-12-03.tar`. It contains the current
1,000-training / 200-development-prompt dataset, frozen geometry, and DPO labels.
The archive is distributed separately from Git. The accompanying checksum and
bundle receipt identify its exact contents. The [published bundle inventory](../results/shared-inputs-2026-12-03/README.md) records the verified archive checksum and sizes.

## Receive and verify

Keep the `.tar`, `.tar.sha256`, and `.tar.receipt.json` files together. Before
extracting, verify the archive with one of these commands:

```bash
# macOS
shasum -a 256 -c cs329h-public1k-images-and-geometry-2026-12-03.tar.sha256
# Linux
sha256sum -c cs329h-public1k-images-and-geometry-2026-12-03.tar.sha256
```

Extract into a fresh directory; keeping both archive and extracted files needs
roughly 14 GB of free space. To avoid that duplication, keep the archive until
your collaborator is ready to extract it on their own machine.

```bash
mkdir experiment-data
tar -xf cs329h-public1k-images-and-geometry-2026-12-03.tar -C experiment-data
cd experiment-data/cs329h-public1k-images-and-geometry-2026-12-03
python verify_bundle.py verify --bundle .
```

The final command checks every delivered file against the bundle manifest.
The source model weights and trained adapters are separate; this archive is
not an exact training-resume checkpoint.

## Bundle contents and reuse guide

This private collaboration bundle contains the frozen data and geometry used for
our 1,000-prompt selective-OT / Diffusion-DPO comparison. It is ready for image,
feature, geometry, and preference-label analysis. It is a prepared input dataset,
not a resumable trained model: base-model weights, trained adapters, and optimizer
states are not included.

## Contents

Sizes below are decimal GB, before archive overhead; the bundle manifest records
exact byte counts and SHA256 checksums.

| Contents | Count / coverage | Size |
|---|---|---:|
| Training SDXL-family JPEGs | 29,773 images; 1,000 prompts | 3.679 GB |
| Development SDXL-family JPEGs | 5,957 images; 200 prompts | 0.797 GB |
| `inputs/geometry.pt` | Frozen training geometry and tensors | 0.779 GB |
| `inputs/comparison-features.pt` | Training and development feature banks | 1.096 GB |
| `inputs/geometry-anchors/original-compact/` | 1,200 prompt caches; 41,070 SD1.5 anchors | 0.429 GB |
| `dpo/preferences.jsonl` | 14,970 PickScore-labeled training pairs | 0.006 GB |

There are **35,730 distinct cached teacher images**, all present when measured.
The image headers sampled for the size audit were 512×512 or 768×768; this is not
a claim that every stored image has one of those dimensions. The experiment
applies the shared 256×256 preprocessing described below. Original JPEG bytes
are retained.

SD1.5 geometry anchors were generated at 256×256 with ten DDIM steps, guidance
7.5, and strict FP32 execution. Their **RGB pixels were not retained**. The
compact caches contain features, scores, gradients, seeds, and image-tensor
hashes; those hashes cannot reconstruct images. Regeneration requires the
recorded prompts, seeds, pinned model revisions, sampler, and numerical policy.
Training-time student generations were also temporary.

## Verify after extraction

From the extracted bundle directory:

```bash
python verify_bundle.py verify --bundle .
```

Keep the archive checksum supplied alongside the download. Bundle file checksums
identify the delivered files. Source hashes in provenance identify the original
experiment inputs; a relocated or sanitized JSON serialization can have a
different delivered hash without changing the recorded scientific measurements.

## Read images, labels, and geometry

For CPU exploration, use an environment with Pillow and a compatible PyTorch
installation. Loading both tensor banks uses several GB of RAM. Run this from
the extracted bundle directory:

```python
import json
from pathlib import Path
from PIL import Image, ImageOps
import torch

bundle = Path.cwd()
inputs = bundle / "inputs"
rows = [json.loads(line) for line in
        (inputs / "data/comparisons.jsonl").read_text().splitlines()
        if line.strip()]
assert len(rows) == 1200
assert sum(row["split"] == "train" for row in rows) == 1000
assert sum(row["split"] == "heldout" for row in rows) == 200

row_index = 0
row = rows[row_index]
image_path = inputs / "data" / row["images"][0]
with Image.open(image_path) as image:
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    print("Image:", rgb.size, "Prompt:", row["prompt"])

geometry = torch.load(inputs / "geometry.pt", map_location="cpu",
                      weights_only=True)
bank = torch.load(inputs / "comparison-features.pt", map_location="cpu",
                  weights_only=True)
count = int(bank["teacher_counts"][row_index])
features = bank["features"][row_index, :count]
scores = bank["scores"][row_index, :count]
print("Actual teacher images:", count)
print("Features:", features.shape, "Scores:", scores.shape)
print("Global subspace U:", geometry["U"].shape)

pairs = [json.loads(line) for line in
         (bundle / "dpo/preferences.jsonl").read_text().splitlines()
         if line.strip()]
pair = pairs[0]
prompt_row = rows[pair["prompt_id"]]
a, b = pair["image_indices"]
print("Preference images:", prompt_row["images"][a], prompt_row["images"][b])
print("Winner within this pair:", pair["winner"])
```

The canonical manifest's row order and `prompt_id` are part of the cache
identity. `comparison-features.pt` covers all 1,200 rows; `train_mask` identifies
the 1,000 training rows. Its teacher `features`, `gradients`, and `scores` have
capacity 32. Always slice by `teacher_counts` or `teacher_mask`: zero padding is
not an extra observation.

`geometry.pt` contains the global 1280-dimensional gradient second moment `H`,
the 1280×64 basis `U`, and training-only conditional 64×64 matrices `Hc` and their
`root` factors. The comparison bank's `roots` covers all 1,200 rows. Global H/U
were fitted only on training prompts. `anchor_gradients` packs 64 anchors per
prompt: actual teacher gradients first, then original-SD1.5 gradients. The
source weights are 0.5 / teacher count and 0.5 / original count, respectively.

DPO preference indices refer to the same teacher-image order. Labels come from
frozen PickScore scores, not human votes. The 14,970 pairs cover all 29,773
training images; odd-sized banks account for 167 repeated image appearances.
No development pairs were used to construct these training labels.

## Code, preprocessing, and new experiments

Use the [experiment repository](https://github.com/lutong-hao/CS329H) at commit
[`5708a4e`](https://github.com/lutong-hao/CS329H/commit/5708a4eb3b0a6b17a9ac2e56e2b719e4eb050be9)
for the matching sampler, loss, DPO pairing, and geometry implementations.

```bash
git clone https://github.com/lutong-hao/CS329H.git
cd CS329H
git checkout 5708a4eb3b0a6b17a9ac2e56e2b719e4eb050be9
```

The shared teacher/DPO pixel preprocessing is
`distillation.image_preprocessing.image_tensor(image_path, 256)`: EXIF-oriented
RGB, bilinear antialiased shorter-edge resize, then center crop, as float32
pixels in [0, 1]. PickScore encoder preprocessing follows separately. Use this
code when matching the experiment rather than introducing a different crop or
resize implementation.

The delivered metadata uses portable paths or redacted source references.
`resolved-config.json` output/prompt locations and `request.json` manifest/image
locations must be rebound to a **separate working copy** before using the
repository's training launchers. Prepared-model snapshot locations must point
to the recipient's own model cache. Preserve pinned model revisions, canonical
manifest bytes, row order, image bytes, protocol, and tensor banks; changing
those can invalidate the geometry. Verify the original delivered bundle before
any working-copy edits, and record the new paths/configuration separately.
The archived DPO configuration is provenance for the recorded baseline, not a
ready-to-resume DPO run on a different machine.

A new model-training run also needs the project dependencies, a CUDA GPU, and
local caches for the pinned SD1.5, PickScore, and processor revisions. Model
weights are intentionally separate from this input-data bundle. The repository's
`cluster/fork_training.py` creates a fresh OT adapter/optimizer from validated
prepared inputs; `distillation.dpo` prepares fresh DPO runs. Neither should be
pointed at the immutable delivered bundle as a training output.

Keep all 200 development prompts outside training, geometry fitting, and DPO
label construction. They have already been used for development comparisons and
are not an untouched final test set. Changes to prompts, teachers, precision,
preprocessing, or generation settings may require new geometry; using more
images or a higher retained-energy fraction does not guarantee reward gain.

## Source attribution

Teacher images originate from the public
[Pick-a-Pic v2 mirror](https://huggingface.co/datasets/liuhuohuo2/pick-a-pic-v2),
revision `f602d48e244a68f04e9bcb6ca2a9ed5bcb578576`. Per-image UIDs, generator
labels, hashes, and source locators are retained in the canonical manifest.
The SDXL-family label includes beta generators; this is not exclusively SDXL
1.0 data. This selected frequent-prompt subset is not representative of the
full dataset, and no exclusion from reward-model pretraining is claimed.
Preserve the source attribution with private collaborator copies; this bundle
does not assert a separate public-redistribution license.


## Build a new bundle from prepared runs

The exporter is a standalone Python standard-library script. Use a CPU job on
the cluster for hashing and archiving. Supply the completed prepared-input run
and its matching DPO run; use a fresh staging directory outside both sources.
These environment variables should refer to paths on your own machine.

```bash
python scripts/share_experiment_bundle.py prepare \
  --source "$INPUT_RUN" --dpo-root "$DPO_RUN" \
  --destination "$BUNDLE_DIR" \
  --redact-literal "$PRIVATE_ACCOUNT" \
  --extra "README.md=$BUNDLE_README" \
  --extra "verify_bundle.py=$REPO/scripts/share_experiment_bundle.py"
python scripts/share_experiment_bundle.py archive \
  --bundle "$BUNDLE_DIR" --archive "$BUNDLE_DIR.tar"
```

By default, staging hard-links the immutable image and tensor files. Keep that
staging directory private and never modify its linked contents. Share the TAR,
whose members are independent regular files; archive ownership metadata is
normalized. Use `--copy` on `prepare` if an independent staging copy is needed.

The exporter verifies image hashes, DPO image associations, frozen geometry
receipts, prompt order, configuration/protocol consistency, and tensor pickle
metadata without unpickling. It records source hashes separately from hashes
of sanitized metadata. Model checkpoints, credentials, and unrelated datasets
are excluded. Archive creation verifies every payload again and writes its
`.sha256` and `.receipt.json` sidecars only after completion.
