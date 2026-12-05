"""Plot saved PickScore spectra; no model execution or cloud resources."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter

root = Path(__file__).resolve().parents[4]
out = Path(__file__).resolve().parent
smoke = json.loads((root / 'output/distillation/gce-check/results/output/distillation/gce_smoke/geometry-report.json').read_text())
e = np.array(smoke['eigenvalues'])
sources = {
    'GPU check: 8 anchors / 2 prompts': e,
    'Pick-a-Pic: 1,024 observed anchors': np.loadtxt(root / 'output/preference/pretrained-geometry/anchors-1024/pickscore-pooled/eigenvalues.csv', delimiter=',', skiprows=1)[:, 1],
    'HPDv3: 512 observed anchors': np.loadtxt(root / 'output/preference/hpdv3-geometry/results/pickscore-pooled/eigenvalues.csv', delimiter=',', skiprows=1)[:, 1],
}
colors = ['#6d28d9', '#0284c7', '#d97706']
plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={'width_ratios': [1, 1.3]})
ax = axs[0]
ax.semilogy(np.arange(1, 9), e[:8], 'o-', color=colors[0], linewidth=2)
ax.set(xticks=range(1, 9), xlabel='Eigenvalue rank', ylabel='Eigenvalue (log scale)', title='New GPU check: two dominant directions')
ax.grid(alpha=.18, which='both')
ax.annotate('1.058', (1, e[0]), xytext=(10, -3), textcoords='offset points')
ax.annotate('0.459', (2, e[1]), xytext=(12, 0), textcoords='offset points')
ax.text(.04, .07, 'Ranks 9–1,280: numerical zero\nEmpirical rank is at most 8 by construction', transform=ax.transAxes, fontsize=9, bbox=dict(facecolor='white', edgecolor='none', alpha=.9))
ax = axs[1]
summary = {}
for (label, values), color in zip(sources.items(), colors):
    values = np.maximum(values, 0)
    cumulative = np.cumsum(values) / values.sum()
    ax.plot(np.arange(1, 129), cumulative[:128] * 100, color=color, linewidth=2, label=label)
    summary[label] = {str(k): float(cumulative[k-1] * 100) for k in [1, 2, 4, 8, 64, 128]}
    if label != next(iter(sources)):
        ax.scatter([64, 128], cumulative[[63, 127]] * 100, color=color, s=22, zorder=3)
for k in [64, 128]:
    ax.axvline(k, color='#94a3b8', linestyle=':', alpha=.6)
ax.set_xscale('log', base=2)
ax.set(xticks=[1, 2, 4, 8, 16, 32, 64, 128], xlim=(1, 140), ylim=(40, 102), xlabel='Number of leading directions retained', ylabel='Cumulative gradient energy', title='Larger anchor sets have a longer tail')
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.yaxis.set_major_formatter(PercentFormatter())
ax.grid(alpha=.18)
ax.legend(loc='lower right', frameon=False, fontsize=9)
fig.suptitle('PickScore pooled embedding — uncentered H = E[ggᵀ], dimension 1,280', fontsize=14, y=1.01)
fig.text(.5, -.015, 'Energy = sum of retained eigenvalues / trace(H). Different anchor distributions; all are in-sample spectra.', ha='center', fontsize=9, color='#475569')
fig.tight_layout()
for ext in ['png', 'pdf']:
    fig.savefig(out / f'pickscore-spectrum.{ext}', dpi=180, bbox_inches='tight')
(out / 'cumulative-energy.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps(summary, indent=2))
