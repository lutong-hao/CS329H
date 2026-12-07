"""Generate notebooks/colab_clip_features.ipynb (run this after editing the cells below).

    uv run python scripts/build_colab_notebook.py
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("md", """# SPOT-Diffusion: Pick-a-Pic → CLIP features (TODO 0.2 + 0.3)

This notebook downloads the images for our selected Pick-a-Pic pairs **chunk by chunk**, turns them into CLIP features on the GPU, and saves **only the features** (~300 MB) to Google Drive. The images themselves (~32 GB) are never stored.

**Before you start**
1. On your laptop run `bash scripts/make_colab_bundle.sh`, then upload `outputs/spot_colab_bundle.zip` to Google Drive as **`MyDrive/spot_diffusion/spot_colab_bundle.zip`**.
2. In Colab: **Runtime → Change runtime type → T4 GPU** (or better).
3. *(Optional, recommended)* Add your Hugging Face token as a Colab secret named **`HF_TOKEN`** (key icon in the left sidebar, then enable "Notebook access"). Without it, downloads still work but may be rate-limited.

**If Colab disconnects:** just run all cells again. Finished chunks are saved to Drive and skipped."""),
    ("code", """# 1. Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

DRIVE_DIR = '/content/drive/MyDrive/spot_diffusion'
BUNDLE = f'{DRIVE_DIR}/spot_colab_bundle.zip'
FEATURES_OUT = f'{DRIVE_DIR}/features/pickapic'
import os
assert os.path.exists(BUNDLE), f'Upload the bundle to {BUNDLE} first'"""),
    ("code", """# 2. Unpack the code + pair table into fast local disk
!rm -rf /content/spot && mkdir -p /content/spot && unzip -q -o "$BUNDLE" -d /content/spot
%cd /content/spot
!ls"""),
    ("code", """# 3. Install the one package Colab is missing (torch, pandas, pyarrow, etc. are preinstalled)
!pip install -q open_clip_torch"""),
    ("code", """# 4. Optional: use your HF token from Colab secrets (never paste tokens into the notebook itself)
try:
    from google.colab import userdata
    os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
    print('HF token: found')
except Exception:
    print('HF token: not set (fine, but downloads may be slower)')"""),
    ("code", """# 5. Check the GPU and the CLIP model
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python scripts/check_env.py --clip 2>&1 | grep -E 'device|gpu|clip|checks'"""),
    ("md", """## Run the extraction

* First try a small test (`--limit 200`) to see the speed, then run the full thing.
* Progress lines show pairs/second and the estimated minutes left.
* `--download-workers` = how many chunks download at once. If the GPU sits idle (check `nvidia-smi`), raise it to 6–8."""),
    ("code", """# 6a. Small test into a separate folder
!python scripts/extract_clip_features.py --pairs data/pickapic/pairs.parquet --out "$DRIVE_DIR/features/test_run" --limit 200
!python scripts/check_features.py --features "$DRIVE_DIR/features/test_run\""""),
    ("code", """# 6b. Full run (re-run this cell after any disconnect; it resumes)
!python scripts/extract_clip_features.py --pairs data/pickapic/pairs.parquet --out "$FEATURES_OUT" --download-workers 6 --batch-size 256"""),
    ("code", """# 7. Check the results + Baseline 0 (plain CLIP score accuracy, the number our reward model must beat)
!python scripts/check_features.py --features "$FEATURES_OUT"
!du -sh "$FEATURES_OUT"/*.npz"""),
    ("md", """## Done

`MyDrive/spot_diffusion/features/pickapic/` now has `image_features.npz`, `text_features.npz`, `pairs.parquet`, `summary.json`. Download that folder (about 300 MB) to `data/features/pickapic/` in the repo, or keep training the reward model (TODO 0.4) here in Colab.

You can delete `features/test_run` and `features/pickapic/shards/` afterwards to save Drive space."""),
]


def main() -> None:
    """Assemble CELLS into an nbformat-4 notebook and write notebooks/colab_clip_features.ipynb."""
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                     "kernelspec": {"name": "python3", "display_name": "Python 3"}},
        "cells": [],
    }
    for kind, src in CELLS:
        cell = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        nb["cells"].append(cell)
    out = ROOT / "notebooks" / "colab_clip_features.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(nb, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
