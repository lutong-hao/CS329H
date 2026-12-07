# Frozen CLIP preference judges (Section 4.1)

Original reward-head source from repository commit
`914495b6985502717354087c95bd7497b4d7e403`, retained with file hashes in
[source_provenance.json](source_provenance.json). This is the CLIP ViT-L/14
linear/MLP/bilinear pipeline; the SigLIP work is in `../preference/`.

From this directory, install the pinned `requirements.txt` (or use `uv sync`),
then run `scripts/prepare_pickapic.py`, `scripts/extract_clip_features.py`, and
`scripts/train_reward.py`. `scripts/judge_scaling.py` and `scripts/bilinear_heads.py`
contain the larger-sample/multi-seed comparisons. Inspect each script's CLI and
`configs/base.yaml` before model work. Input datasets and checkpoints are external;
checkpoint hashes are retained, but trained tensors are not duplicated here.

The recorded data protocol selects 100k cleaned pairs and splits by prompt into
approximately 80k/10k/10k. Do not describe all 100k as training pairs.
Run `python -m pytest tests` here for this package's separate unit tests.
