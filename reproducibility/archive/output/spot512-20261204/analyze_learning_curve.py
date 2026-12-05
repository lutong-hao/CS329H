"""Reconstruct matched training-guard scores from saved features; no generation."""
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'collected'
OUT = ROOT / 'learning-curve'


def main():
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    load = lambda p: torch.load(p, map_location='cpu', weights_only=False)
    bank = load(DATA / 'spot512/conditioning.pt')
    head = load(DATA / 'spot512/reward-head.pt')
    history = json.loads((DATA / 'main512/gated_local/history.json').read_text())
    index = {r['prompt_id']: i for i, r in enumerate(bank['prompts'])}
    train_ids = [r['prompt_id'] for r in bank['prompts'] if r['split'] == 'train'][:128]
    guard_ids = train_ids[::16][:8]
    projection = head['visual_projection'].double()
    scale = head['logit_scale'].double().exp()

    def scores(features, pid):
        projected = torch.nn.functional.normalize(features.double() @ projection.T, dim=-1)
        return scale * (projected * bank['texts'][index[pid]].double()).sum(-1)

    base = {}
    for pid in train_ids:
        records = [load(p) for p in sorted((DATA / 'spot512/cache' / str(pid)).glob('*.pt'))[:16]]
        assert len(records) == 16
        base[pid] = scores(torch.cat([r['feature'] for r in records]), pid)

    matched_gains = [np.zeros((8, 2))]
    rows = []
    largest_score_error = 0.0
    for number, row in enumerate(history, 1):
        state = load(DATA / f'main512/gated_local/features/step-{number:04d}.pt')
        assert state['step'] == row['step'] == number - 1
        assert state['prompt_ids'] == row['prompt_ids']
        guard_features = dict(zip(state['guards']['prompt_ids'], state['guards']['features']))
        guard_features.update({pid: f[:2] for pid, f in zip(state['prompt_ids'], state['after']) if pid in guard_ids})
        assert set(guard_features) == set(guard_ids)
        matched_gains.append(np.stack([(scores(guard_features[pid], pid) - base[pid][:2]).numpy() for pid in guard_ids]))
        before, after, reference = [], [], []
        for pid, f0, f1 in zip(state['prompt_ids'], state['before'], state['after']):
            s0, s1 = scores(f0, pid), scores(f1, pid)
            logged = torch.tensor([r['score'] for r in state['scores_after'] if r['prompt_id'] == pid], dtype=torch.double)
            assert len(logged) == len(s1) == 16
            largest_score_error = max(largest_score_error, float((s1 - logged).abs().max()))
            before.extend(s0.tolist())
            after.extend(s1.tolist())
            reference.extend(base[pid].tolist())
        before, after, reference = map(np.array, (before, after, reference))
        accepted = [t for t in row['trials'] if t['passed']]
        assert len(accepted) == 1
        assert abs(float((after-reference).mean()) - accepted[0]['mean_score_change']) < 1e-5
        rows.append({'update': number, 'prompt_ids': state['prompt_ids'],
                     'batch_gain_before_vs_base': float((before-reference).mean()),
                     'batch_gain_after_vs_base': float((after-reference).mean()),
                     'batch_gain_from_this_update': float((after-before).mean()),
                     'batch_objective_decrease': row['before']['total'] - row['after']['total'],
                     'learning_rate': row['learning_rate'], 'accepted_scale': row['accepted_scale']})
    assert largest_score_error < 1e-5
    gains = np.stack(matched_gains)
    prompt_means = gains.mean(2)
    means = prompt_means.mean(1)
    changes = np.diff(means)
    per_update = np.array([r['batch_gain_from_this_update'] for r in rows])
    peak = int(np.argmax(means))
    summary = {
        'scope': 'Fixed 8 training guard prompts, same 2 seeds each, after every accepted update. These prompts participated in training and drift acceptance checks; this is not held-out validation or human preference accuracy.',
        'heldout_curve_available': False,
        'heldout_evaluation': '96 prompts x 4 seeds, final checkpoint only (plus unadapted baseline).',
        'guard_prompt_ids': guard_ids,
        'guard_direct_training_updates': {str(p): next(r['update'] for r in rows if p in r['prompt_ids']) for p in guard_ids},
        'reconstructed_score_max_error_vs_gpu': largest_score_error,
        'guard_peak_update': peak,
        'guard_peak_mean_gain': float(means[peak]),
        'guard_final_mean_gain': float(means[-1]),
        'guard_drop_from_peak': float(means[-1] - means[peak]),
        'guard_up_transitions': int((changes > 1e-7).sum()),
        'guard_down_transitions': int((changes < -1e-7).sum()),
        'guard_largest_drop': float(changes.min()),
        'guard_largest_drop_update': int(np.argmin(changes)) + 1,
        'guard_final_positive_prompts': int((prompt_means[-1] > 0).sum()),
        'guard_selected_updates': {str(i): float(means[i]) for i in [0,1,4,8,12,16,20,24,28,32]},
        'batch_reward_improving_updates': int((per_update > 1e-7).sum()),
        'batch_reward_worsening_updates': int((per_update < -1e-7).sum()),
        'batch_objective_decreasing_updates': sum(r['batch_objective_decrease'] > 0 for r in rows),
        'batch_mean_increment_first_8': float(per_update[:8].mean()),
        'batch_mean_increment_last_8': float(per_update[-8:].mean()),
        'batch_increment_min': float(per_update.min()),
        'batch_increment_max': float(per_update.max()),
    }
    result = {'summary': summary, 'updates': rows,
              'guard_mean_gain': means.tolist(), 'guard_per_prompt_gain': prompt_means.tolist(),
              'guard_per_image_gain': gains.tolist()}
    (OUT / 'learning-curve.json').write_text(json.dumps(result, indent=2, allow_nan=False))

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 1, figsize=(10.8, 8), gridspec_kw={'height_ratios': [1.25, 1]})
    steps = np.arange(len(means))
    ax = axes[0]
    for j in range(len(guard_ids)):
        ax.plot(steps, prompt_means[:, j], color='#94a3b8', lw=1, alpha=.5,
                label='Individual training prompt (2 seeds)' if j == 0 else None)
    ax.plot(steps, means, color='#2563eb', lw=2.8, marker='o', ms=3.7, label='Fixed 8-prompt mean (16 images)')
    ax.axhline(0, color='#475569', lw=.8, ls='--')
    ax.set(title='Same training prompts and seeds: score gain over the original model',
           ylabel='PickScore change', xlabel='Completed updates', xlim=(0,32))
    ax.legend(loc='upper left', frameon=False, fontsize=9)
    ax.grid(alpha=.15)
    ax = axes[1]
    ax.bar(np.arange(1,33), per_update, color=np.where(per_update >= 0, '#0d9488', '#dc2626'))
    ax.axhline(0, color='#475569', lw=.8)
    ax.set(title='What each update changed on its own 4-prompt / 64-image batch',
           ylabel='PickScore after minus before', xlabel='Update', xlim=(0,33))
    ax.grid(axis='y', alpha=.15)
    fig.suptitle('512px OT training: 10 denoising steps, gradients through the final 2', fontsize=14, fontweight='bold')
    fig.text(.08,.015,'Training diagnostics only. Different batches in the lower panel; full 96-prompt validation was evaluated only at update 32.', fontsize=9, color='#475569')
    fig.tight_layout(rect=(0,.04,1,.95))
    fig.savefig(OUT / 'learning-curve.png', dpi=180)
    fig.savefig(OUT / 'learning-curve.pdf')
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
