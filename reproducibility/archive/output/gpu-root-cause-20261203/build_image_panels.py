"""Render predetermined examples from complete baseline-quality GPU results."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/pickscore-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).resolve().parent
folder = HERE / 'collected/results/baseline-quality'
rows = json.loads((folder / 'records.json').read_text())
assert json.loads((folder / 'complete.json').read_text())['images'] == 64
lookup = {(r['resolution'], r['ddim_steps'], r['pid'], r['seed']): r for r in rows}
prompts = json.loads((folder / 'provenance.json').read_text())['prompts']
fig, axes = plt.subplots(4, 4, figsize=(14, 15), constrained_layout=True)
for i, pid in enumerate(range(4, 8)):
    seed = 800000 + pid * 100  # First seed chosen in advance; no score selection.
    for j, (resolution, steps) in enumerate([(256, 10), (256, 30), (512, 10), (512, 30)]):
        row = lookup[resolution, steps, pid, seed]
        ax = axes[i, j]
        ax.imshow(Image.open(folder / row['image_path']))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{resolution}px / {steps} steps · PickScore {row['score']:.3f}", fontsize=10)
        if j == 0:
            ax.set_ylabel(prompts[str(pid)].replace(' of ', ' of\n', 1), fontsize=9)
fig.suptitle('Frozen base student: resolution and sampling control\nFirst of four seeds for every development prompt; no adapter or training\nAcross resolutions, equal seed identifiers do not imply identical spatial noise', fontsize=14)
fig.savefig(HERE / 'baseline-quality-examples.png', dpi=140)
print(HERE / 'baseline-quality-examples.png')
