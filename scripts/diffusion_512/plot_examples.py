"""Draw the two-seed qualitative panel from the twelve bundled source images."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    '--data-dir', type=Path, default=Path(__file__).resolve().parents[2] / 'results/diffusion-512'
)
parser.add_argument('--output-dir', type=Path, default=Path('output/diffusion-figures'))
args = parser.parse_args()
data = args.data_dir
stage = args.output_dir
stage.mkdir(parents=True, exist_ok=True)
from matplotlib import get_data_path

fontdir = Path(get_data_path()) / 'fonts/ttf'
for name, filename in [('DV', 'DejaVuSans.ttf'), ('DV-bold', 'DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(fontdir / filename)))

methods = [
    ('sd15', 'Original SD 1.5'),
    ('ot', 'SPOT'),
    ('ot-lr2e5', 'SPOT (2η)'),
    ('ot-pres002', 'SPOT (2λ)'),
    ('dpo-last2', 'DPO (last 2)'),
    ('dpo-all10', 'DPO (all 10)'),
]
archive = data / 'octopus-examples.zip'
score_file = data / 'scores-per-seed.jsonl'
scores = {
    r['seed']: r['models']
    for r in map(json.loads, score_file.read_text().splitlines())
    if r['prompt_id'] == 1009
}

width, left, gap, right = 396, 15.5, 2.65, 1.0
size = (width - left - right - (len(methods) - 1) * gap) / len(methods)
top, footer, group_gap = 14.0, 11.0, 5.0
y_seed2 = 1.0 + footer
y_seed1 = y_seed2 + size + group_gap + footer
height = y_seed1 + size + top
c = Canvas(str(stage / 'octopus-six-panel-150.pdf'), pagesize=(width, height), pageCompression=1)
c.setTitle('Octopus at checkpoint 150: six matched configurations')
c.setSubject(
    'Two matched noise seeds across original SD 1.5, three SPOT settings, and two DPO schedules.'
)
c.setFillColorRGB(1, 1, 1)
c.rect(0, 0, width, height, fill=1, stroke=0)
ink = HexColor('#202326')
c.setFillColor(ink)
for lbl, y, h in [('Seed 1', y_seed1, size), ('Seed 2', y_seed2, size)]:
    c.saveState()
    c.translate(9.1, y + h / 2)
    c.rotate(90)
    c.setFont('DV', 6.9)
    c.drawCentredString(0, 0, lbl)
    c.restoreState()
with ZipFile(archive) as z:
    manifest = json.loads(z.read('manifest.json'))
    assert manifest['prompts']['1009'] == 'A steampunk octopus playing the drums on a beach'
    assert (manifest['update'], manifest['steps'], manifest['resolution']) == (150, 10, 512)
    checks = manifest['checkpoints']
    assert checks['dpo-last2']['sha256'] == checks['dpo-all10']['sha256']
    assert all(checks[m]['active_steps'] == (10 if m == 'dpo-all10' else 2) for m, _ in methods[1:])
    rows = {(r['seed_index'], r['model']): r for r in manifest['images'] if r['prompt_id'] == 1009}
    for col, (model, title) in enumerate(methods):
        x = left + col * (size + gap)
        c.setFillColor(ink)
        c.setFont('DV-bold', 7.15)
        assert pdfmetrics.stringWidth(title, 'DV-bold', 7.15) < size
        c.drawCentredString(x + size / 2, height - 8.8, title)
        for seed, y in [(1, y_seed1), (2, y_seed2)]:
            r = rows[seed, model]
            base = rows[seed, 'sd15']
            assert (
                r['seed'] == base['seed'] and r['pickscore'] == scores[r['seed']][model]['pickscore_raw']
            )
            assert abs(r['gain'] - r['pickscore'] + base['pickscore']) < 1e-10
            image_bytes = z.read(r['path'])
            if hashlib.sha256(image_bytes).hexdigest() != r['png_sha256']:
                raise ValueError(f'Image checksum mismatch for {r["path"]}')
            image = Image.open(io.BytesIO(image_bytes))
            assert image.mode == 'RGB' and image.size == (512, 512)
            reader = ImageReader(image)
            c.drawImage(reader, x, y, width=size, height=size)
            c.setFillColor(ink)
            c.setFont('DV', 6.85)
            label = f'Score {r["pickscore"]:.5f}' if model == 'sd15' else f'Δ {r["gain"]:+.5f}'
            c.drawCentredString(x + size / 2, y - 7.9, label)
c.showPage()
c.save()
