import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps
import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


def read_image(path):
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert('RGB')


@torch.inference_mode()
def main():
    folder = Path('holdout')
    manifest = (folder / 'manifest.jsonl').read_bytes()
    selection = json.loads((folder / 'selection.json').read_text())
    assert hashlib.sha256(manifest).hexdigest() == selection['manifest_sha256']
    rows = [json.loads(line) for line in manifest.splitlines()]
    assert len(rows) == selection['rows']
    path = Path('/opt/siglip-attention/pretrained-geometry/models/pickscore')
    torch.set_num_threads(8)
    model = CLIPModel.from_pretrained(path, local_files_only=True, attn_implementation='eager').float().eval()
    processor = CLIPProcessor.from_pretrained(path, local_files_only=True, use_fast=False)
    predictions = []
    for offset in range(0, len(rows), 8):
        batch = rows[offset:offset + 8]
        images = [read_image(row['path_' + side]) for side in ('a', 'b') for row in batch]
        text = processor(text=[row['caption'] for row in batch], padding=True,
                         truncation=True, max_length=77, return_tensors='pt')
        pixels = processor(images=images, return_tensors='pt')['pixel_values']
        text_features = model.text_projection(model.text_model(**text).pooler_output)
        vision_features = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        scores = model.logit_scale.exp() * (F.normalize(text_features, dim=-1).repeat(2, 1)
                                            * F.normalize(vision_features, dim=-1)).sum(-1)
        a, b = scores.chunk(2)
        margins = a - b
        assert torch.isfinite(margins).all()
        predictions.extend(dict(ranking_id=row['ranking_id'], label=row['label'], margins={'PickScore v1': margin})
                           for row, margin in zip(batch, margins.tolist()))
        print('SCORED', len(predictions), len(rows), flush=True)
    output = Path('pickscore')
    output.mkdir(exist_ok=True)
    (output / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in predictions))
    margins = [row['margins']['PickScore v1'] for row in predictions]
    correct = sum((margin > 0) == row['label'] for row, margin in zip(predictions, margins))
    with (path / 'model.safetensors').open('rb') as weights:
        weight_hash = hashlib.file_digest(weights, 'sha256').hexdigest()
    result = dict(correct=correct, pairs=len(rows), accuracy=correct / len(rows),
                  tied_scores=margins.count(0), checkpoint_sha256=weight_hash, precision='float32')
    (output / 'report.json').write_text(json.dumps(dict(selection=selection, models={'PickScore v1': result}), indent=2) + '\n')


if __name__ == '__main__':
    main()
