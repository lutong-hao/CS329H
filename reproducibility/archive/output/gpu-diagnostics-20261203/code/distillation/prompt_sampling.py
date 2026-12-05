"""Prompt schedules indexed by successful update position, not mutable epochs.

The legacy policy consumes exactly one randint from the caller's generator.
Shuffled epochs use independent deterministic generators, leaving teacher-target
sampling RNG untouched. A failed AMP attempt may replay any draw indices without
advancing a hidden epoch cursor; completed checkpoint steps determine position.
"""
import hashlib

import torch


POLICIES = ('with_replacement', 'shuffled_epochs')
SHUFFLE_SCHEME = 'sha256-seed-prompt-shuffle-v1-epoch-torch-randperm'


def _nonnegative_integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')


class PromptSampler:
    def __init__(self, population, seed, policy='with_replacement'):
        if type(population) is not int or population < 1:
            raise ValueError('Prompt population must be a positive integer')
        if type(seed) is not int:
            raise ValueError('Prompt seed must be an integer')
        if policy not in POLICIES:
            raise ValueError(f'Unknown prompt sampling policy: {policy}')
        self.population, self.seed, self.policy = population, seed, policy
        self._epoch, self._permutation = None, None

    def draw(self, draw_index, rng=None):
        _nonnegative_integer(draw_index, 'draw_index')
        if self.policy == 'with_replacement':
            if rng is None:
                raise ValueError('Legacy prompt draws require the training RNG')
            # Do not change this call: teacher selection shares this RNG, so
            # even an equivalent vectorized draw could change historical runs.
            return int(torch.randint(self.population, (1,), generator=rng))
        epoch, offset = divmod(draw_index, self.population)
        if epoch != self._epoch:
            encoded = f'{self.seed}:prompt-shuffle-v1:{epoch}'.encode()
            seed = int.from_bytes(hashlib.sha256(encoded).digest()[:8], 'little') % (2**63 - 1)
            independent = torch.Generator(device='cpu').manual_seed(seed)
            self._permutation = torch.randperm(self.population, generator=independent)
            self._epoch = epoch
        return int(self._permutation[offset])

    def checkpoint_metadata(self, completed_updates, accumulation_steps):
        _nonnegative_integer(completed_updates, 'completed_updates')
        if type(accumulation_steps) is not int or accumulation_steps < 1:
            raise ValueError('accumulation_steps must be a positive integer')
        next_draw = completed_updates * accumulation_steps
        value = dict(version=1, policy=self.policy, population=self.population,
                     seed=self.seed, accumulation_steps=accumulation_steps, next_draw=next_draw)
        if self.policy == 'shuffled_epochs':
            epoch, offset = divmod(next_draw, self.population)
            value.update(scheme=SHUFFLE_SCHEME, next_epoch=epoch, next_epoch_offset=offset)
        else:
            value.update(scheme='torch-randint-training-rng',
                         position_note='Restore the saved training RNG; next_draw alone does not determine legacy draws.')
        return value

    def validate_checkpoint(self, metadata, completed_updates, accumulation_steps):
        expected = self.checkpoint_metadata(completed_updates, accumulation_steps)
        if metadata is None:
            if self.policy == 'shuffled_epochs':
                raise ValueError('Shuffled-epoch resume requires saved prompt_sampling_state')
            return False  # Historical replacement runs predate this metadata.
        if metadata != expected:
            raise ValueError('Checkpoint prompt sampling state does not match policy, seed, population, or update position')
        return True

    def update_metadata(self, step, accumulation_steps):
        start = self.checkpoint_metadata(step, accumulation_steps)
        stop = self.checkpoint_metadata(step + 1, accumulation_steps)
        return dict(policy=self.policy, draw_start=start['next_draw'], draw_stop_exclusive=stop['next_draw'],
                    epoch_start=start.get('next_epoch'),
                    epoch_last_draw=(stop['next_draw'] - 1) // self.population if self.policy == 'shuffled_epochs' else None,
                    next_epoch=stop.get('next_epoch'), next_epoch_offset=stop.get('next_epoch_offset'))
