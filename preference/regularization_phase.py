"""Change regularization in a copied full checkpoint, retaining training state."""
import copy
import math


def switch_phase(state, *, dropout, weight_decay, wandb_run_id, wandb_name):
    assert 0 <= dropout < 1 and math.isfinite(weight_decay) and weight_decay >= 0
    assert all(k in state for k in ('head', 'optimizer', 'rng', 'step', 'config'))
    result = copy.deepcopy(state)
    old = state['config']
    phase = dict(name='very-strong-regularization', started_step=state['step'],
        previous_wandb_run_id=old['wandb_run_id'], previous_dropout=old['dropout'],
        previous_weight_decay=old['weight_decay'], optimizer_moments_preserved=True,
        learning_rate_schedule_restarted=False, epoch_target_changed=False)
    result['config'].update(model=dict(old['model'], dropout=dropout), dropout=dropout,
        weight_decay=weight_decay, wandb_run_id=wandb_run_id, wandb_name=wandb_name,
        regularization_phase=phase)
    groups = result['optimizer']['param_groups']
    assert len(groups) == 2 and groups[1]['weight_decay'] == 0
    groups[0]['weight_decay'] = weight_decay
    return result
