"""Draw the checkpoint trajectory and HPSv3 paper figures from saved measurements."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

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
with (data / 'pickscore-checkpoints.csv').open() as f:
    rows = list(csv.DictReader(f))
hps = json.loads((data / 'external-summary.json').read_text())
end = json.loads((data / 'comparison-250.json').read_text())

plt.rcParams.update(
    {
        'font.family': 'DejaVu Sans',
        'font.size': 8,
        'axes.labelsize': 8,
        'axes.titlesize': 9,
        'axes.titleweight': 'bold',
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'legend.fontsize': 7,
        'lines.linewidth': 1.5,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.axisbelow': True,
        'savefig.facecolor': 'white',
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
    }
)
colors = dict(
    gradient='#16718b',
    pca='#ae5a28',
    isotropic='#31946d',
    random='#777777',
    teacher='#263747',
    dpo='#bf5a9d',
)
# Identical schedules share a symbol and colour across the two plots.
methods = [
    ('SPOT', 'ot', 'original_ot', 'SPOT', 'gradient', 'o'),
    ('SPOT, 2× learning rate', 'ot-lr2e5', 'ot_lr_2e-5', 'SPOT, 2× learning rate', 'pca', '^'),
    (
        'SPOT, 2× preservation weight',
        'ot-pres002',
        'ot_preservation_0.02',
        'SPOT, 2× preservation',
        'isotropic',
        's',
    ),
    ('DPO, final 2 steps', 'dpo-last2', 'dpo_last2', 'DPO, final 2 steps', 'dpo', '>'),
    ('DPO, all 10 steps', 'dpo-all10', 'dpo_all10', 'DPO, all 10 steps', 'dpo', '>'),
]
height = 2.40
left, a = plt.subplots(figsize=(3.30, height))
right, b = plt.subplots(figsize=(2.652, height))
left.subplots_adjust(left=0.17, right=0.982, top=0.962, bottom=0.181)
right.subplots_adjust(left=0.285, right=0.962, top=0.962, bottom=0.181)
for ax in (a, b):
    ax.grid(alpha=0.14, linewidth=0.6)
    ax.tick_params(pad=2.4, length=2.6, width=0.65)
    for side in ('bottom', 'left'):
        ax.spines[side].set_linewidth(0.65)
        ax.spines[side].set_color('#444444')

legend = []
for name, arm, run, label, color_key, marker in methods[:-1]:
    selected = sorted((r for r in rows if r['method'] == name), key=lambda r: int(r['update']))
    assert [int(r['update']) for r in selected] == [50, 100, 150, 200, 250]
    assert all(
        (r['prompts'], r['matched_seeds_per_prompt'], r['lora_active_steps']) == ('200', '4', '2')
        for r in selected
    )
    x, y = [
        np.array([float(r[key]) for r in selected]) for key in ('preservation_squared', 'pickscore_gain')
    ]
    np.testing.assert_allclose(
        [x[-1], y[-1]],
        [end['methods'][run][key]['mean'] for key in ('preservation_squared', 'pickscore_gain')],
        atol=1e-14,
        rtol=0,
    )
    c = colors[color_key]
    a.plot([0, *x], [0, *y], color=c, solid_capstyle='round', zorder=2)
    a.plot(
        x[:-1], y[:-1], linestyle='none', marker=marker, ms=3.4, mfc='white', mec=c, mew=0.90, zorder=3
    )
    a.plot(x[-1], y[-1], linestyle='none', marker=marker, ms=4.5, mfc=c, mec=c, mew=0.70, zorder=4)
    legend.append(
        Line2D([], [], color=c, marker=marker, markersize=3.7, markeredgewidth=0.65, label=label)
    )
a.plot(0, 0, linestyle='none', marker='o', ms=2.25, color=colors['teacher'], zorder=5)
a.set(
    xlim=(-0.00012, 0.00564),
    ylim=(-0.00018, 0.00812),
    xlabel='Squared feature drift',
    ylabel='Mean PickScore gain',
)
a.set_xticks([0, 0.001, 0.002, 0.003, 0.004, 0.005])
a.set_yticks([0, 0.002, 0.004, 0.006, 0.008])
formatter = FuncFormatter(lambda v, pos: '0' if abs(v) < 1e-15 else f'{v:.3f}')
a.xaxis.set_major_formatter(formatter)
a.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: '0' if v == 0 else f'{v:.3f}'))
a.legend(
    handles=legend,
    loc='upper left',
    frameon=False,
    borderpad=0,
    borderaxespad=0.65,
    handlelength=1.1,
    handletextpad=0.44,
    labelspacing=0.19,
)

assert (hps['update'], hps['prompts'], hps['pairs'], hps['inference']['status']) == (
    150,
    187,
    748,
    'complete',
)
b.axvline(50, color=colors['random'], ls=(0, (3, 2)), lw=0.95, zorder=1)
for i, (_, arm, _, _, color_key, marker) in enumerate(methods):
    metric = hps['models_vs_original_sd15'][arm]['hpsv3']['win_fraction']
    mean = metric['mean'] * 100
    lower, upper = np.array(metric['ci95']) * 100
    c = colors[color_key]
    b.errorbar(
        mean,
        i,
        xerr=[[mean - lower], [upper - mean]],
        color=c,
        fmt=marker,
        markersize=4.5,
        markerfacecolor='white' if arm == 'dpo-all10' else c,
        markeredgecolor=c,
        markeredgewidth=0.85,
        elinewidth=1.5,
        capsize=2.5,
        capthick=0.85,
        zorder=3,
    )
b.set_yticks(range(5), ['SPOT', r'SPOT, $2\eta$', r'SPOT, $2\lambda$', 'DPO, last 2', 'DPO, all 10'])
b.tick_params(axis='y', pad=3)
b.set(ylim=(4.50, -0.50), xlim=(44.7, 61.7), xlabel='HPSv3 win rate (%)')
b.set_xticks([45, 50, 55, 60])
for fig, name in [(left, 'pickscore-checkpoint-drift'), (right, 'hpsv3-win-rate-150')]:
    fig.savefig(stage / (name + '.pdf'))
    fig.savefig(stage / (name + '.png'), dpi=300)
    plt.close(fig)
