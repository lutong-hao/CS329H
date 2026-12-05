import hashlib
import io
import json
from pathlib import Path
import sys

from PIL import Image, ImageOps
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor

SHARD = '7ad8aa39590fc73b55ddb340c701bf6ca4f6aa785524dc9d8a9631f974cf0939'
WEIGHTS = 'ef31ef6fc5ff4d9bb90dd232df4e145887ba62c5a03aa2841415f8c25f18d52e'


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read_image(blob):
    with Image.open(io.BytesIO(blob['bytes'] if isinstance(blob, dict) else blob)) as original:
        return ImageOps.exif_transpose(original).convert('RGB')


@torch.inference_mode()
def main():
    source = Path(sys.argv[1]); assert digest(source) == SHARD
    model_path = Path('/opt/siglip-attention/pretrained-geometry/models/pickscore')
    assert digest(model_path / 'model.safetensors') == WEIGHTS
    torch.set_num_threads(8)
    model = CLIPModel.from_pretrained(model_path, local_files_only=True, attn_implementation='eager').float().eval()
    processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
    columns = ['ranking_id', 'caption', 'label_0', 'are_different', 'jpg_0', 'jpg_1']
    dataset = pq.ParquetFile(source)
    assert dataset.metadata.num_rows == 500
    prefix = [json.loads(line) for line in Path('pickscore-fp32-prefix.jsonl').read_text().splitlines()]
    assert len(prefix) % 16 == 0 and 0 < len(prefix) < 500
    count = 0
    cutoff = .2
    calibration_errors = []
    refined = 0
    with Path('pickscore-fast-predictions.tmp').open('w') as stream:
        for batch in dataset.iter_batches(batch_size=16, columns=columns):
            rows = batch.to_pylist()
            if count < len(prefix):
                prior = prefix[count:count + len(rows)]
                assert [x['ranking_id'] for x in prior] == [x['ranking_id'] for x in rows]
                if count >= 32:
                    stream.writelines(json.dumps(row) + '\n' for row in prior)
                    count += len(rows)
                    continue
            pictures = [read_image(row[f'jpg_{side}']) for side in (0, 1) for row in rows]
            text = processor(text=[row['caption'] for row in rows], padding=True, truncation=True, max_length=77, return_tensors='pt')
            pixels = processor(images=pictures, return_tensors='pt')['pixel_values']
            text_features = F.normalize(model.text_projection(model.text_model(**text).pooler_output), dim=-1)

            def rank(pixel_batch, prompts, amp):
                with torch.autocast('cpu', dtype=torch.bfloat16, enabled=amp):
                    pooled = model.vision_model(pixel_values=pixel_batch).pooler_output
                image_features = F.normalize(model.visual_projection(pooled.float()), dim=-1)
                a, b = (model.logit_scale.exp() * (prompts.repeat(2, 1) * image_features).sum(-1)).chunk(2)
                return a - b

            margins = rank(pixels, text_features, True)
            if count < len(prefix):
                baseline = torch.tensor([row['margins']['PickScore v1'] for row in prior])
                errors = (margins-baseline).abs()
                calibration_errors.extend(errors.tolist())
                cutoff = max(cutoff, 4 * float(errors.max()))
                margins = baseline
            else:
                close = torch.where(margins.abs() <= cutoff)[0]
                refined += len(close)
                if len(close):
                    margins[close] = rank(pixels[torch.cat([close,close+len(rows)])],text_features[close],False)
            assert torch.isfinite(margins).all()
            for row, margin in zip(rows, margins.tolist()):
                stream.write(json.dumps(dict(ranking_id=row['ranking_id'], label=row['label_0'],
                                             are_different=row['are_different'], margins={'PickScore v1': margin})) + '\n')
            stream.flush()
            count += len(rows)
            if count % 64 == 0 or count == 500:
                print('SCORED', count, flush=True)
    assert count == 500
    Path('pickscore-fast-predictions.tmp').replace('pickscore-predictions.jsonl')
    Path('pickscore-provenance.json').write_text(json.dumps(dict(shard_sha256=SHARD, checkpoint_sha256=WEIGHTS,
                                                               precision='FP32 prefix; BF16 vision with FP32 projection and near-tie rechecks for remaining rows', rows=count, fp32_prefix=len(prefix), refined_pairs=refined, near_tie_margin_cutoff=cutoff, calibration_max_abs_margin_error=max(calibration_errors)), indent=2) + '\n')


if __name__ == '__main__':
    main()
