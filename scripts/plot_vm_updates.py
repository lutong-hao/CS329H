"""Plot saved VM test checkpoints without retraining or selecting on test data."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/cloud_64d_download'
vm = json.loads((OUT / 'seed0/summary.json').read_text())
local = json.loads((ROOT / 'results/efficiency/seed0/summary.json').read_text())
colors = ['#147f83', '#cf7b24', '#815cb0']
metrics = [('teacher_gap_closed', 'Reward gap recovered (%) ↑', 100),
           ('normalized_preservation_error', 'Style preservation error ↓', 1),
           ('normalized_teacher_error', 'Teacher content mismatch ↓', 1)]
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.facecolor': 'white'})

def draw_series(axs, rows, key, label, color, linestyle='-'):
    rows = sorted(rows, key=lambda r: r['step'])
    for ax, (metric, _, scale) in zip(axs, metrics):
        start = 1 if metric == 'normalized_teacher_error' else 0
        ax.plot([0] + [r['step'] for r in rows],
                [start] + [scale * r['metrics'][metric] for r in rows],
                marker='o', ms=4, lw=1.6, color=color, linestyle=linestyle, label=label)

fig, axes = plt.subplots(3, 3, figsize=(15, 11))
for i, family in enumerate(['preference', 'euclidean', 'dpo']):
    for j, (_, label, _) in enumerate(metrics):
        ax = axes[i, j]
        ax.set_title(label)
        ax.grid(alpha=.2)
        ax.set_xlabel('Adaptation updates')
        if j == 0:
            ax.axhline(100, color='#888', ls=':', lw=1)
            ax.set_ylim(-4, 165 if family == 'dpo' else 110)
        elif j == 1:
            ax.set_yscale('symlog', linthresh=.001)
            ax.axhline(1, color='#888', ls=':', lw=1)
            ax.set_ylim(-.0001, 1500 if family == 'dpo' else 1.3)
        else:
            ax.axhline(1, color='#888', ls=':', lw=1)
            ax.set_ylim(0, 1.3 if family != 'dpo' else 1000)
            if family == 'dpo': ax.set_yscale('symlog', linthresh=1)
        if family == 'dpo':
            ax.set_xscale('symlog', linthresh=400)
            ax.set_xticks([0, 400, 1200, 4000, 12000], ['0', '400', '1,200', '4,000', '12,000'])
        else:
            ax.set_xticks([0, 400, 1200], ['0', '400', '1,200'])
    if family != 'dpo':
        for penalty, color in zip([.1, 1., 10.], colors):
            rr = [r for r in vm['results'] if r['family'] == family and r['teacher_samples'] == 256 and r['lambda'] == penalty]
            draw_series(axes[i], rr, None, f'λ={penalty:g}', color)
    else:
        for beta, color in zip([1., 10., 100.], colors):
            for lr, ls in [(1e-4, '-'), (3e-4, '--')]:
                rr = [r for r in vm['results'] if r['family'] == family and r['beta_dpo'] == beta and r['lr'] == lr]
                draw_series(axes[i], rr, None, f'β={beta:g}, lr={lr:g}', color, ls)
    axes[i, 0].set_ylabel({'preference': 'Preference OT + penalty', 'euclidean': 'Euclidean OT + penalty', 'dpo': 'Diffusion-DPO'}[family], fontweight='bold')
    axes[i, 0].legend(fontsize=8, loc='upper left')
fig.suptitle('VM: reward, preservation, and teacher matching across updates', fontsize=18, y=.98)
fig.text(.07, .938, '64 dimensions · 8 preference directions · seed 0 only · OT uses 256 teacher samples per prompt', fontsize=11)
fig.subplots_adjust(left=.075, right=.98, top=.89, bottom=.11, hspace=.42, wspace=.25)
fig.text(.075, .025, 'Markers are saved test evaluations; connecting lines do not imply intermediate measurements. OT: only 400 and 1,200 updates saved.\n'
         'Style error uses a symlog scale; DPO content error and update axis also use symlog. Original = (reward 0%, style 0, content 1).\n'
         'Teacher = (100%, 1, 0). Reward above 100% does not establish better teacher matching. All six DPO settings are shown.', fontsize=9)
for ext in ['png', 'pdf']: fig.savefig(OUT / f'seed0_updates.{ext}', dpi=170)
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for i, family in enumerate(['preference', 'euclidean']):
    for penalty, color in zip([.1, 1., 10.], colors):
        for source, ls, suffix in [(local, '--', 'local'), (vm, '-', 'VM')]:
            rr = [r for r in source['results'] if r['family'] == family and r.get('teacher_samples') == 256]
            rr = [r for r in rr if r['lambda'] == penalty]
            draw_series(axes[i], rr, None, f'λ={penalty:g}, {suffix}', color, ls)
    for j, (_, label, _) in enumerate(metrics):
        ax = axes[i, j]; ax.set_title(label); ax.grid(alpha=.2)
        ax.set_xlabel('Adaptation updates'); ax.set_xticks([0, 400, 800, 1200])
        if j == 0: ax.axhline(100, color='#888', ls=':', lw=1); ax.set_ylim(-4, 125)
        elif j == 1: ax.set_yscale('symlog', linthresh=.0001); ax.set_ylim(-.00001, 1.1)
        else: ax.axhline(1, color='#888', ls=':', lw=1); ax.set_ylim(0, 1.2)
    axes[i, 0].set_ylabel('Preference OT' if i == 0 else 'Euclidean OT', fontweight='bold')
    axes[i, 0].legend(fontsize=8, ncol=2)
fig.suptitle('Local vs. VM: matched OT penalties, different synthetic problems', fontsize=17, y=.98)
fig.text(.075, .925, 'Dashed: local 8D / rank 2. Solid: VM 64D / rank 8. Seed 0 in each; 256 teacher samples per prompt.', fontsize=11)
fig.subplots_adjust(left=.075, right=.98, top=.86, bottom=.13, hspace=.4, wspace=.25)
fig.text(.075, .025, 'Each setup uses its own original/teacher normalization. Same seed ID does not mean the same world across dimensions.\n'
         'No checkpoint or penalty was selected using test results. Points are saved evaluations; VM has only two post-adaptation points.', fontsize=9)
for ext in ['png', 'pdf']: fig.savefig(OUT / f'seed0_local_vs_vm.{ext}', dpi=170)
plt.close(fig)
print('Wrote seed0_updates and seed0_local_vs_vm PNG/PDF files.')
