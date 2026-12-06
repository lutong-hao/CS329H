"""1x2 Matplotlib figure using the report's saved bootstrap statistics."""
from pathlib import Path
import json
import numpy as np
from matplotlib.lines import Line2D
from plot_style import plt, COLORS as C, grid

ROOT = Path(__file__).resolve().parents[1]
d = json.loads((ROOT / 'evidence/centered_plot_statistics.json').read_text())
assert d['coverage']['status'] == d['linear']['status'] == 'completed'
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1))
fig.subplots_adjust(left=.09, right=.98, bottom=.25, top=.95, wspace=.32)
series = [('gradient', 'Gradient'), ('pca', 'PCA'),
          ('random', 'Random')]
line_width = 1.5  # Same width as the synthetic trade-off plot.

ax = axes[0]
k = np.arange(1, 257)
for name, label in series:
    if name == 'random':
        y, ci = k / 1280 * 100, None
    else:
        stats = d['coverage']['bases'][name]
        y = np.array(stats['coverage_curve']) * 100
        ci = np.array(stats['ci95']) * 100
    emphasized = name in ('gradient', 'pca')
    ax.plot(k, y, color=C[name], lw=line_width,
            ls='-' if emphasized else '--')
    if emphasized:
        np.testing.assert_allclose(ci.mean(axis=1), y, atol=1e-10)
        ax.fill_between(k, ci[:, 0], ci[:, 1], color=C[name], alpha=.10, lw=0)
ax.set_xscale('log', base=2)
ax.set(xlabel='Subspace rank k',
       ylabel='Gradient energy retained (%)', xlim=(1, 256), ylim=(0, 100),
       xticks=[1, 4, 16, 64, 256], xticklabels=['1', '4', '16', '64', '256'],
       yticks=[0, 25, 50, 75, 100])
grid(ax)

ax = axes[1]
r = d['linear']
ranks = np.array(r['ranks'])
for name, label in series:
    stats = [r['models'][name][str(int(k))]['accuracy'] for k in ranks]
    y = np.array([s['estimate'] for s in stats]) * 100
    ci = np.array([s['ci95'] for s in stats]) * 100
    np.testing.assert_allclose(ci.mean(axis=1), y, atol=1e-10)
    emphasized = name in ('gradient', 'pca')
    ax.plot(ranks, y, color=C[name], lw=line_width,
            ls='-' if emphasized else '--', marker='o' if emphasized else None,
            ms=2.5, zorder=4 if emphasized else 2)
ax.set_xscale('log', base=2)
ax.set(xlabel='Subspace rank k',
       ylabel='Accuracy (%)', xlim=(1, 256), ylim=(52, 74),
       xticks=[1, 4, 16, 64, 256], xticklabels=['1', '4', '16', '64', '256'],
       yticks=[55, 60, 65, 70])
grid(ax)

handles = [Line2D([], [], color=C[n], lw=line_width,
                  ls='-' if n in ('gradient', 'pca') else '--', label=label)
           for n, label in series]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
           fontsize=7, columnspacing=1.4, bbox_to_anchor=(.53,.015))
fig.savefig(ROOT / 'plots/sensitivity_accuracy.png', dpi=300, facecolor='white')
plt.close(fig)
