"""Reduce an already prepared public bank without downloading or decoding images.

The first N training rows are a deterministic prefix of the importer's
SHA256(prompt-key) ordering. Development rows retain their existing order;
--eval-prompts optionally selects a smaller prefix. This selection never consults rewards, training results, or cache
completion. The parent geometry process must be stopped before this command.

For example, --train-prompts 1000 with the public1k64 preset creates 250
updates at four training prompts per update. The public2k64 preset and the
historical 2000-prompt default retain 250 updates at eight prompts per update.
By default every existing development prompt is retained. To keep the same
1000 training prompts but reduce development from 500 to 250, pass both
--train-prompts 1000 and --eval-prompts 250 with a fresh destination/config.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import time

from .config import Config, read_prompts
from .public_banks import atomic_json, file_sha, normalized, read_jsonl, write_jsonl


def read_json(path):
    return json.loads(Path(path).read_text())


def _order(row):
    return row['split'] != 'train', hashlib.sha256(row['prompt_key'].encode()).hexdigest()


def _validate_rows(rows, cfg, selection, request):
    if not rows or sorted(rows, key=_order) != rows:
        raise ValueError('Source must preserve the importer train-first SHA256 prompt ordering')
    counts = dict(Counter(row['split'] for row in rows))
    expected = {'train': request['train_pairs'], 'heldout': request['eval_pairs']}
    if counts != expected or selection.get('counts') != expected:
        raise ValueError('Source comparison counts disagree with request/selection')
    if any(selection['request'].get(key) != request[key] for key in ('train_pairs', 'eval_pairs')):
        raise ValueError('Source selection and experiment quotas disagree')
    keys, uids, pixels = set(), set(), set()
    for i, row in enumerate(rows):
        if row.get('prompt_id') != i or type(row.get('prompt_id')) is not int:
            raise ValueError('Source prompt IDs must follow the prepared row order')
        key = normalized(row.get('prompt'))
        if not key or key != row['prompt_key'] or key in keys:
            raise ValueError('Invalid or duplicate source prompt key')
        keys.add(key)
        count = len(row['images'])
        if not cfg.min_teacher_samples <= count <= cfg.teacher_samples:
            raise ValueError('Source teacher count is outside its configured range')
        for field in ('image_sha256', 'decoded_hashes', 'uids', 'generators'):
            if len(row.get(field, [])) != count:
                raise ValueError(f'Source {field} length does not match its teacher count')
        if row.get('winner') is not None:
            raise ValueError('Grouped teacher banks must not claim a pair winner')
        if not all(isinstance(g, str) and g.startswith('stable-diffusion-xl') for g in row['generators']):
            raise ValueError('Source contains a non-SDXL teacher')
        for field, seen in (('uids', uids), ('decoded_hashes', pixels)):
            values = row[field]
            if len(set(values)) != count or set(values) & seen:
                raise ValueError('Source has duplicate images or cross-prompt image overlap')
            seen.update(values)
    return counts


def _check_preset(source_cfg, preset, output, updates):
    # These are the resolved fields intentionally rewritten by experiment.run.
    resolved_fields = {'output', 'prompts', 'teacher_model', 'teacher_revision',
                       'teacher_variant', 'comparison_manifest_sha256'}
    for name, value in preset.to_dict().items():
        if name in resolved_fields or name in ('updates', 'accumulation_steps'):
            continue
        if value != getattr(source_cfg, name):
            raise ValueError(f'Subset preset changes {name}; only prompt count, optimizer prompt batch, and updates may change')
    if preset.updates != updates:
        raise ValueError(f'Subset preset must request {updates} updates for one prompt pass')
    if Path(preset.output).name != output.name:
        raise ValueError('Subset preset output name must match the new output directory')


def _link_verified(source_data, target_data, name, checksum):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not relative.parts or relative.parts[0] != 'images':
        raise ValueError('Teacher image path must stay inside data/images')
    source = (source_data / relative).resolve()
    if not source.is_relative_to(source_data.resolve()) or not source.is_file():
        raise ValueError('Source image is missing or escapes source/data')
    if file_sha(source) != checksum:
        raise ValueError('Source teacher image checksum changed')
    target = target_data / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError as exc:
        raise ValueError('Subset images require hard links on the same filesystem; '
                         'no image copies or external symlinks are made') from exc
    if file_sha(target) != checksum:
        raise ValueError('Source teacher image changed during linking')


def prepare_subset(source, output, config, *, train_prompts=2000, eval_prompts=None, source_stopped=False):
    """Create a new prepared source; never change the parent or copy adapters."""
    if not source_stopped:
        raise ValueError('Stop the parent geometry job and wait for it to leave squeue; then use --source-stopped')
    source, output, config = Path(source).resolve(), Path(output).resolve(), Path(config).resolve()
    if output.exists():
        raise ValueError('Subset output already exists; choose a fresh output directory')
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Subset and parent must be separate sibling experiment directories')
    if type(train_prompts) is not int or train_prompts < 1:
        raise ValueError('train_prompts must be a positive integer')
    start = time.monotonic()
    names = ('resolved-config.json', 'request.json', 'data/comparisons.jsonl',
             'data/selection.json', 'train-prompts.jsonl', 'prepared-models.json')
    source_hashes = {name: file_sha(source / name) for name in names}
    source_cfg = Config.load(source / 'resolved-config.json')
    request = read_json(source / 'request.json')
    selection = read_json(source / 'data/selection.json')
    all_rows = list(read_jsonl(source / 'data/comparisons.jsonl'))
    if (source_cfg.comparison_manifest_sha256 != source_hashes['data/comparisons.jsonl']
            or selection.get('manifest_sha256') != source_cfg.comparison_manifest_sha256):
        raise ValueError('Source comparison manifest checksum does not match its configuration')
    if (not source_cfg.variable_teacher_samples or source_cfg.geometry_anchors != 'balanced_fill'
            or source_cfg.teacher_source != 'cached_comparisons' or not request.get('allow_unlabeled')):
        raise ValueError('Subset requires a prepared unlabeled variable balanced-fill public teacher bank')
    old_counts = _validate_rows(all_rows, source_cfg, selection, request)
    if eval_prompts is None:
        eval_prompts = old_counts['heldout']
    if type(eval_prompts) is not int or eval_prompts < 1:
        raise ValueError('eval_prompts must be a positive integer or omitted to retain all development prompts')
    if train_prompts > old_counts['train'] or eval_prompts > old_counts['heldout']:
        raise ValueError('Subset cannot increase either the training or development prompt count')
    if train_prompts == old_counts['train'] and eval_prompts == old_counts['heldout']:
        raise ValueError('Subset must reduce the training or development prompt count')
    if read_prompts(source / 'train-prompts.jsonl') != [r['prompt'] for r in all_rows if r['split'] == 'train']:
        raise ValueError('Source training prompt order differs from the manifest')
    preset = Config.load(config)
    if type(preset.accumulation_steps) is not int or preset.accumulation_steps < 1:
        raise ValueError('Subset accumulation_steps must be a positive integer')
    if train_prompts % preset.accumulation_steps:
        raise ValueError('Choose a training count divisible by accumulation_steps for an exact one-pass budget')
    updates = train_prompts // preset.accumulation_steps
    _check_preset(source_cfg, preset, output, updates)
    selected = [row for row in all_rows if row['split'] == 'train'][:train_prompts]
    selected += [row for row in all_rows if row['split'] == 'heldout'][:eval_prompts]
    mapping = {row['prompt_id']: i for i, row in enumerate(selected)}
    selected = [dict(deepcopy(row), prompt_id=i) for i, row in enumerate(selected)]
    output.mkdir(parents=True)
    data_dir = output / 'data'
    data_dir.mkdir()
    try:
        for i, row in enumerate(selected):
            for name, checksum in zip(row['images'], row['image_sha256']):
                _link_verified(source / 'data', data_dir, name, checksum)
            if (i + 1) % 32 == 0 or i + 1 == len(selected):
                print(f'SUBSET_IMAGES {i+1}/{len(selected)} prompts verified and linked', flush=True)
        manifest = data_dir / 'comparisons.jsonl'
        write_jsonl(manifest, selected)
        manifest_sha = file_sha(manifest)
        new_selection = deepcopy(selection)
        new_selection['request'].update(train_pairs=train_prompts, eval_pairs=eval_prompts,
                                        manifest_sha256=manifest_sha)
        development_policy = ('All original development prompts retained' if eval_prompts == old_counts['heldout']
                              else 'First N development rows of the verified SHA256(prompt_key) order; independent of scores, training outcomes, and cache completion')
        new_selection.update(counts={'train': train_prompts, 'heldout': eval_prompts},
            scanned_rows=len(all_rows), generator_counts=dict(Counter(g for r in selected for g in r['generators'])),
            source_counts=dict(Counter(r.get('source', 'local manifest') for r in selected)),
            labeled_counts={'train': 0, 'heldout': 0}, source_manifest=str(manifest),
            manifest_sha256=manifest_sha,
            split_policy='Preserved original splits; deterministic SHA256 prompt-order training prefix; ' + development_policy,
            parent_manifest_sha256=source_cfg.comparison_manifest_sha256)
        atomic_json(data_dir / 'selection.json', new_selection)
        write_jsonl(output / 'train-prompts.jsonl', [{'prompt': r['prompt']} for r in selected if r['split'] == 'train'])
        resolved = source_cfg.to_dict()
        resolved.update(output=str(output), prompts=str(output / 'train-prompts.jsonl'),
                        comparison_manifest_sha256=manifest_sha, teacher_revision=manifest_sha,
                        updates=updates, accumulation_steps=preset.accumulation_steps)
        atomic_json(output / 'resolved-config.json', resolved)
        new_request = deepcopy(request)
        new_request.update(config=read_json(config), train_pairs=train_prompts, eval_pairs=eval_prompts, updates=updates,
                           manifest=str(manifest), images=str(data_dir), precision=source_cfg.precision)
        atomic_json(output / 'request.json', new_request)
        atomic_json(output / 'prepared-models.json', read_json(source / 'prepared-models.json'))
        # Preserve source audit documents without confusing them with new quotas.
        for name in ('request.json', 'data/selection.json', 'resolved-config.json'):
            destination = output / 'parent-provenance' / name
            atomic_json(destination, read_json(source / name))
        write_jsonl(output / 'subset-prompt-map.jsonl', [dict(parent_prompt_id=old, prompt_id=new,
            split=selected[new]['split'], prompt_key_sha256=hashlib.sha256(selected[new]['prompt_key'].encode()).hexdigest())
            for old, new in mapping.items()])
        from .anchor_cache_transfer import transfer_anchor_cache
        anchor_transfer = transfer_anchor_cache(source, output, mapping)
        anchor_summary = {key: value for key, value in anchor_transfer.items()
                          if key not in ('transferred', 'skipped')}
        if any(file_sha(source / name) != value for name, value in source_hashes.items()):
            raise ValueError('Parent source metadata changed during subset creation')
        report = dict(schema_version=1, status='complete',
            counts_by_split={'train': train_prompts, 'heldout': eval_prompts},
            parent_counts_by_split=old_counts, prompt_count=len(selected),
            image_count=sum(len(r['images']) for r in selected),
            teacher_count_histogram=dict(Counter(len(r['images']) for r in selected)),
            minimum_teacher_images=source_cfg.min_teacher_samples,
            selected_training_policy='First N training rows of the verified SHA256(prompt_key) order; independent of scores, training outcomes, and cache completion.',
            selected_development_policy=development_policy,
            training_prompt_bank_unchanged=train_prompts == old_counts['train'],
            all_selected_prompt_ids_preserved=all(old == new for old, new in mapping.items()),
            source_hashes=source_hashes, files={'comparisons.jsonl': manifest_sha},
            image_validation_performed=True,
            image_validation='Existing prepared decoded-pixel/UID checks retained; encoded file hashes rechecked before and after hard linking. No images downloaded, copied, or re-encoded.',
            anchor_cache_transfer=anchor_summary, updates=updates,
            accumulation_steps=preset.accumulation_steps,
            checkpoints_every=source_cfg.checkpoint_every,
            limitations=['This is a deterministic subset of the original frequent-prompt selection, not a fresh uniform sample of Pick-a-Pic.',
                        'Selected development texts and teacher images are unchanged. IDs may be remapped when the training count shrinks; all methods must use fresh evaluations bound to this new source.',
                        'Global geometry must be fitted anew from these training prompts. No parent geometry or training checkpoint is reused.'],
            seconds_this_invocation=time.monotonic()-start)
        atomic_json(output / 'subset-report.json', report)
        atomic_json(output / 'materialization-report.json', report)
        atomic_json(output / 'status.json', dict(status='prepared', precision=source_cfg.precision,
            stage='subset-ready-for-geometry', seconds_this_invocation=time.monotonic()-start))
        print('SUBSET_PREPARED ' + json.dumps(dict(output=str(output), **report['counts_by_split'],
            updates=updates, anchor_cache_transfer=anchor_summary)), flush=True)
        return report
    except Exception as exc:
        atomic_json(output / 'status.json', dict(status='failed', stage='subset-preparation',
                    error=f'{type(exc).__name__}: {exc}'))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--train-prompts', type=int, default=2000,
                        help='Training prefix size, e.g. 1000 or 2000; divisible by accumulation_steps.')
    parser.add_argument('--eval-prompts', type=int,
                        help='Optional development prefix size, e.g. 250; default retains all development rows.')
    parser.add_argument('--source-stopped', action='store_true',
                        help='Confirm the source geometry job has stopped and left the queue')
    args = parser.parse_args()
    prepare_subset(**vars(args))


if __name__ == '__main__':
    main()
