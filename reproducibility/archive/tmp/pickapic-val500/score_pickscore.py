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
    count = 0
    with Path('pickscore-predictions.tmp').open('w') as stream:
        for batch in dataset.iter_batches(batch_size=16, columns=columns):
            rows = batch.to_pylist()
            pictures = [read_image(row[f'jpg_{side}']) for side in (0, 1) for row in rows]
            text = processor(text=[row['caption'] for row in rows], padding=True, truncation=True, max_length=77, return_tensors='pt')
            pixels = processor(images=pictures, return_tensors='pt')['pixel_values']
            text_features = model.text_projection(model.text_model(**text).pooler_output)
            image_features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
            scores = model.logit_scale.exp() * (F.normalize(text_features, dim=-1).repeat(2, 1)
                                                * F.normalize(image_features, dim=-1)).sum(-1)
            a, b = scores.chunk(2)
            margins = a - b
            assert torch.isfinite(margins).all()
            for row, margin in zip(rows, margins.tolist()):
                stream.write(json.dumps(dict(ranking_id=row['ranking_id'], label=row['label_0'],
                                             are_different=row['are_different'], margins={'PickScore v1': margin})) + '\n')
            stream.flush()
            count += len(rows)
            if count % 64 == 0 or count == 500:
                print('SCORED', count, flush=True)
    assert count == 500
    Path('pickscore-predictions.tmp').replace('pickscore-predictions.jsonl')
    Path('pickscore-provenance.json').write_text(json.dumps(dict(shard_sha256=SHARD, checkpoint_sha256=WEIGHTS,
                                                               precision='float32', rows=count), indent=2) + '\n')


if __name__ == '__main__':
    main()
