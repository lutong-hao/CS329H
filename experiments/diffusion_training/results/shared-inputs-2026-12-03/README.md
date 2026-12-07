# Shared experiment inputs — 2026-12-03

The private handoff archive **`cs329h-public1k-images-and-geometry-2026-12-03.tar`** has been downloaded and verified.
It contains the prepared inputs used for the 1,000-prompt comparison. The large
archive is shared separately; this directory records its identity and contents.

- Archive size: **6,884,782,080 bytes** (6.885 GB / 6.412 GiB).
- Contents: **36,959 regular files**, including the bundle manifest.
- Training: **1,000 prompts and 29,773 SDXL-family images**.
- Development: **200 prompts and 5,957 SDXL-family images**; keep these outside training.
- Geometry: global H/U, conditional metrics, comparison features, and 1,200 compact original-SD1.5 anchor caches.
- DPO labels: **14,970 PickScore-labeled pairs**, covering the same training images.

The 41,070 original-SD1.5 anchors are stored as compact features, gradients,
scores, seeds, and tensor hashes. Their RGB images were not retained. Trained
adapters, optimizer states, base-model weights, and credentials are not included.

## Receive and inspect

Read the [sharing and reuse guide](../../docs/SHARING_EXPERIMENT_DATA.md) for
image/geometry loading examples, pinned code, preprocessing, and configuration
relocation. A copy of that guidance and a standalone verifier are in the archive.
Keep the TAR and its checksum together. On macOS, check the downloaded file with:

```bash
shasum -a 256 -c cs329h-public1k-images-and-geometry-2026-12-03.tar.sha256
```

On Linux, use `sha256sum -c` instead. To extract and verify each delivered file:

```bash
mkdir experiment-data
tar -xf cs329h-public1k-images-and-geometry-2026-12-03.tar -C experiment-data
cd experiment-data/cs329h-public1k-images-and-geometry-2026-12-03
python verify_bundle.py verify --bundle .
```

Keep a separate working copy for experiments. The archived configuration records
provenance and needs local paths/model caches rebound before launching training.
Budget about 14 GB if retaining both the archive and extracted input files.

## Verification and provenance

Archive SHA256:

```text
9018b5f04d677c21bce64b95221773d3a570591aecc2f777970d053213c00b70
```

The [summary](bundle-summary.json) records exact source hashes, counts, and
verification scope. Images match the canonical comparison manifest; tensor banks
match the frozen geometry receipt. DPO labels were checked against their source
hashes and image associations. Canonical scientific records remain byte-identical;
ancillary metadata has private paths/account details removed. Every exported file
was checked while archiving, followed by a separate archive checksum and structure
check. Archive ownership fields are normalized.

See the [training/debugging artifacts](../public1k-debug-2026-12-03/README.md)
for results and diagnostics. The scientific code reference is
[`5708a4e`](https://github.com/lutong-hao/CS329H/commit/5708a4eb3b0a6b17a9ac2e56e2b719e4eb050be9).
Teacher data provenance is the public Pick-a-Pic v2 mirror at revision
`f602d48e244a68f04e9bcb6ca2a9ed5bcb578576`; preserve its attribution.
These development prompts have already informed model comparisons and are not
an untouched final test set.
