"""Evaluate Rae's committed CLIP-L heads on Pick-a-Pic v2 validation_unique."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import pyarrow.parquet as pq
import torch

from clip import ClipEncoder
from model import build_head

COMMIT = "914495b6985502717354087c95bd7497b4d7e403"
SHARD_SHA256 = "7ad8aa39590fc73b55ddb340c701bf6ca4f6aa785524dc9d8a9631f974cf0939"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def jpeg(blob):
    return blob["bytes"] if isinstance(blob, dict) else blob


@torch.inference_mode()
def run():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    folder = Path("output/preference/pickapic-validation-all500")
    checkpoints = Path("output/preference/rae-pickapic-validation/checkpoints")
    checksums = [line.split() for line in (checkpoints / "SHA256SUMS").read_text().splitlines() if line]
    assert len(checksums) == 6
    assert sha256(args.shard) == SHARD_SHA256

    heads, metadata, clip = {}, {}, None
    for expected, name in checksums:
        path = checkpoints / name
        assert sha256(path) == expected
        state = torch.load(path, map_location="cpu", weights_only=True)
        if clip is None:
            clip = state["clip"]
        assert set(state["clip"]) == set(clip) and state["clip"] == clip
        head = build_head(dim=state["dim"], **state["spec"])
        head.load_state_dict(state["state_dict"], strict=True)
        heads[name] = head.eval()
        metadata[name] = dict(sha256=expected, params=sum(param.numel() for param in head.parameters()),
                              spec=state["spec"], n_train=state.get("n_train", 24337))

    columns = ["ranking_id", "caption", "label_0", "are_different", "jpg_0", "jpg_1"]
    rows = pq.read_table(args.shard, columns=columns).to_pylist()
    assert len(rows) == 500
    assert len({row["ranking_id"] for row in rows}) == 500
    assert all(row["label_0"] in (0.0, 0.5, 1.0) for row in rows)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("LOADED", len(heads), "heads; preparing", clip["model"], "on", device, flush=True)
    encoder = ClipEncoder(clip["model"], clip["pretrained"], device, batch_size=32)
    print("ENCODER_READY", flush=True)
    started = time.monotonic()
    labels = torch.tensor([row["label_0"] for row in rows])
    names = ["CLIP similarity", *heads]
    margins = {name: [] for name in names}
    baseline = build_head("clip_score", dim=768).eval()
    scorers = dict([(names[0], baseline), *heads.items()])
    cutoffs = {name: 1e-6 for name in names}
    calibration = {name: 0.0 for name in names}
    refined = 0

    def rank(photos, text, amp):
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
            image = torch.from_numpy(encoder.encode_jpegs(photos)).float()
        result = {}
        for name, head in scorers.items():
            left, right = head(image, text.repeat(2, 1)).chunk(2)
            result[name] = left - right
        return result

    for start in range(0, len(rows), 16):
        group = rows[start:start + 16]
        captions = [row["caption"] for row in group]
        photos = [jpeg(row[f"jpg_{side}"]) for side in (0, 1) for row in group]
        text = torch.from_numpy(encoder.encode_texts(captions)).float()
        values = rank(photos, text, True)
        if start < 32:
            exact = rank(photos, text, False)
            for name in names:
                error = float((values[name] - exact[name]).abs().max())
                calibration[name] = max(calibration[name], error)
                cutoffs[name] = max(cutoffs[name], 4 * error)
            values = exact
        else:
            close = torch.where(torch.stack([values[name].abs() <= cutoffs[name] for name in names]).any(dim=0))[0]
            refined += len(close)
            if len(close):
                subset = close.tolist()
                exact = rank([photos[i + n] for n in (0,len(group)) for i in subset],text[close],False)
                for name in names:
                    values[name][close] = exact[name]
        for name in names:
            assert torch.isfinite(values[name]).all()
            margins[name].extend(values[name].tolist())
        completed = start + len(group)
        if completed % 32 == 0 or completed == len(rows):
            print("SCORED", completed, round(time.monotonic()-started, 1), flush=True)
    for name in names:
        metadata.setdefault(name, {})
    report = dict(commit=COMMIT, dataset="liuhuohuo2/pick-a-pic-v2", split="validation_unique",
                  shard_sha256=SHARD_SHA256, subset="all rows",
                  pairs=len(rows), encoder=clip, device=str(device), models=metadata,
                  precision="BF16 vision, FP32 text and heads, FP32 rechecks of near ties for all heads",
                  calibration_pairs=32, calibrated_max_errors=calibration, near_tie_cutoffs=cutoffs, refined_pairs=refined)
    with (folder / "rae-predictions.jsonl").open("w") as stream:
        for i, row in enumerate(rows):
            stream.write(json.dumps(dict(ranking_id=row["ranking_id"], label=row["label_0"], are_different=row["are_different"],
                                         margins={name: values[i] for name, values in margins.items()})) + "\n")
    (folder / "rae-provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print("COMPLETE", time.monotonic()-started, flush=True)


if __name__ == "__main__":
    run()
