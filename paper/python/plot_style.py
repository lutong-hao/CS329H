"""Shared Matplotlib appearance for all figures in the current report."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = {'gradient':'#16718b', 'pca':'#ae5a28', 'prompt_only':'#8a549d',
          'random':'#777777', 'teacher':'#263747', 'isotropic':'#31946d', 'dpo':'#bf5a9d'}
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':8,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.titleweight':'bold',
    'axes.titlesize':9, 'axes.labelsize':8, 'xtick.labelsize':7, 'ytick.labelsize':7,
    'legend.fontsize':7, 'pdf.fonttype':42, 'ps.fonttype':42,
    'lines.linewidth':1.5, 'savefig.facecolor':'white', 'axes.axisbelow':True})

def grid(ax, axis='both'):
    ax.grid(axis=axis, alpha=.14, linewidth=.6)


def range_markers(ax, positions, estimates, bounds, color, marker, label,
                  horizontal=False, markersize=4):
    """Capped symmetric spreads centered on the displayed resampling mean."""
    import numpy as np
    np.testing.assert_allclose(bounds.mean(axis=1), estimates, atol=1e-10)
    center = estimates
    halfwidth = (bounds[:, 1] - bounds[:, 0]) / 2
    coordinates = (center, positions) if horizontal else (positions, center)
    errors = {'xerr': halfwidth} if horizontal else {'yerr': halfwidth}
    ax.errorbar(*coordinates, **errors, fmt='none', ecolor=color,
                elinewidth=1.1, capsize=2.5, capthick=1.1, zorder=2)
    coordinates = (estimates, positions) if horizontal else (positions, estimates)
    ax.plot(*coordinates, linestyle='none', marker=marker, color=color,
            markersize=markersize, markeredgecolor='white', markeredgewidth=.4,
            label=label, zorder=3)

