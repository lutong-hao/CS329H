"""Plot a completed generated-anchor study without loading any neural models."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def plot(root):
    root = Path(root)
    report = json.loads((root / 'spectrum-report.json').read_text())
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    colors = ['#2563eb', '#d97706']
    for field, label, color in zip(('all_eigenvalues', 'fit_eigenvalues'),
                                  ('All anchors', 'Fit prompts only'), colors):
        values = np.asarray(report[field])
        positive = values > values[0] * 1e-10
        ranks = np.arange(1, len(values) + 1)
        axes[0].loglog(ranks[positive], values[positive], color=color, label=label)
        axes[1].plot(ranks, np.cumsum(values) / values.sum(), color=color, label=label)
    axes[0].set(xlabel='Eigenvalue rank', ylabel='Eigenvalue (log scale)',
                title='Uncentered gradient second moment')
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].set(xlim=(1, 256), ylim=(0, 1.02), xlabel='Leading directions retained',
                ylabel='Fraction of gradient energy', title='In-sample cumulative energy')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for k in (64, 128):
        axes[1].axvline(k, color='#94a3b8', linestyle=':', linewidth=1)
        value = report['all_anchor_energy'][str(k)]
        axes[1].scatter([k], [value], color=colors[0], s=30, zorder=3)
        axes[1].annotate(f'{k}: {value:.1%}', (k, value), xytext=(5, -22 if k == 64 else 8),
                         textcoords='offset points', fontsize=9)
    ax = axes[2]
    if report['comparison_valid']:
        labels = ['Balanced', 'SDXL', 'SD1.5']
        for j, k in enumerate((64, 128)):
            stats = [report['heldout'][name][str(k)] for name in
                     ('balanced', 'teacher', 'original_student')]
            y = np.array([s['fraction'] for s in stats])
            low = np.array([s['ci95'][0] for s in stats])
            high = np.array([s['ci95'][1] for s in stats])
            x = np.arange(3) + (j - .5) * .23
            # Draw intervals directly: percentile intervals need not contain the point estimate.
            ax.vlines(x, low, high, color=colors[j], linewidth=2)
            ax.scatter(x, y, color=colors[j], s=40, label=f'{k} directions', zorder=3)
        ax.set(xticks=range(3), xticklabels=labels, ylim=(0, 1.02),
               title=f'Held-out energy ({report["heldout_prompts"]} prompts)',
               ylabel='Fraction captured by fit-prompt basis')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, fontsize=9, loc='lower right')
    else:
        ax.text(.5, .5, report.get('reason', 'Insufficient data'), ha='center', va='center', wrap=True)
        ax.set_axis_off()
    for ax in axes:
        ax.grid(alpha=.17)
    fig.suptitle(f'PickScore pooled embedding, 1,280 dimensions — {report["completed_prompts"]} prompts / '
                 f'{report["total_gradients"]:,} generated-image gradients', fontsize=14)
    fig.text(.5, .01, 'SDXL 512px / SD1.5 256px; 10 DDIM steps. Error bars: 95% prompt-bootstrap intervals, conditional on the fitted basis.',
             ha='center', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0, .05, 1, .94))
    for ext in ('png', 'pdf'):
        fig.savefig(root / f'generated-spectrum.{ext}', dpi=180, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    plot(parser.parse_args().output)
