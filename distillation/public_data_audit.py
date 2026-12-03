"""Audit a selected public comparison bank and its cached text tokenizers.

This CPU-only report does not load images/model weights, change selection, or
contact the network. Image-byte validation remains the responsibility of data().
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from .config import Config
from .public_preflight import normalized


SCHEMA_VERSION = 1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selected_bank(root):
    """Validate manifest metadata without reopening thousands of image files."""
    root = Path(root)
    cfg = Config.load(root / 'resolved-config.json')
    manifest = root / 'data/comparisons.jsonl'
    selection_path = root / 'data/selection.json'
    selection = json.loads(selection_path.read_text())
    manifest_hash = sha(manifest)
    if (cfg.teacher_source != 'cached_comparisons'
            or cfg.comparison_manifest_sha256 != manifest_hash
            or cfg.teacher_revision != manifest_hash
            or selection.get('manifest_sha256') != manifest_hash):
        raise ValueError('Selected manifest hash differs from its resolved configuration or receipt')
    request = selection['request']
    if request.get('dataset') == 'local manifest' or not request.get('dataset_revision'):
        raise ValueError('This audit requires a pinned public comparison selection')
    wanted = {'train': request['train_pairs'], 'heldout': request['eval_pairs']}
    if cfg.teacher_samples != 2 or any(type(n) is not int or n < 1 for n in wanted.values()):
        raise ValueError('Public comparison audit requires two-image pairs and positive split quotas')
    for revision in (cfg.student_revision, cfg.pickscore_revision, cfg.processor_revision,
                     request['dataset_revision']):
        if (not isinstance(revision, str) or len(revision) != 40
                or any(c not in '0123456789abcdef' for c in revision)):
            raise ValueError('Dataset and model/tokenizer revisions must be pinned commit hashes')
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
    counts = Counter(row.get('split') for row in rows)
    if dict(counts) != wanted or selection.get('counts') != wanted:
        raise ValueError('Selected split counts differ from the requested quotas')
    seen = {name: set() for name in ('prompt', 'uids', 'decoded_hashes', 'images')}
    generators, labels = Counter(), Counter()
    for index, row in enumerate(rows):
        prompt = row.get('prompt')
        key = normalized(prompt) if isinstance(prompt, str) else ''
        if not key or key != row.get('prompt_key') or key in seen['prompt']:
            raise ValueError('Selected normalized prompts must be nonempty and disjoint')
        seen['prompt'].add(key)
        if (row.get('prompt_id') != index or type(row.get('winner')) is not int
                or row['winner'] not in (0, 1)):
            raise ValueError('Selected prompt ordering or decisive winner label is invalid')
        if index < wanted['train'] and row['split'] != 'train':
            raise ValueError('Selected manifest must retain its train-first order')
        labels[row['split']] += 1
        for name in ('uids', 'decoded_hashes', 'images'):
            values = row.get(name)
            if (not isinstance(values, list) or len(values) != cfg.teacher_samples
                    or any(not isinstance(v, str) or not v for v in values)
                    or len(set(values)) != len(values) or set(values) & seen[name]):
                raise ValueError(f'Selected {name} must be distinct within and across prompts')
            seen[name].update(values)
        checksums = row.get('image_sha256', [])
        if len(checksums) != cfg.teacher_samples or any(
                not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v)
                for v in checksums):
            raise ValueError('Selected image checksum metadata is invalid')
        models = row.get('generators', [])
        if len(models) != cfg.teacher_samples or any(
                not isinstance(m, str) or not m.startswith('stable-diffusion-xl') for m in models):
            raise ValueError('Selected images must retain SDXL-family generator provenance')
        generators.update(models)
    if selection.get('generator_counts') != dict(generators) or selection.get('labeled_counts') != dict(labels):
        raise ValueError('Selected generator/label counts differ from the selection receipt')
    return cfg, rows, dict(
        manifest_sha256=manifest_hash, selection_sha256=sha(selection_path),
        resolved_config_sha256=sha(root / 'resolved-config.json'),
        dataset=request['dataset'], dataset_revision=request['dataset_revision'],
        counts=dict(counts), labeled_counts=dict(labels), generator_counts=dict(generators),
        unique_images=len(seen['images']), unique_normalized_prompts=len(seen['prompt']))


def load_tokenizers(cfg):
    # These match the slow CLIP tokenizers in the student and reward paths.
    # local_files_only is explicit on both calls, including after a cache miss.
    from transformers import CLIPProcessor, CLIPTokenizer
    student = CLIPTokenizer.from_pretrained(cfg.student_model, revision=cfg.student_revision,
                                            subfolder='tokenizer', local_files_only=True)
    reward = CLIPProcessor.from_pretrained(cfg.pickscore_processor, revision=cfg.processor_revision,
                                           use_fast=False, local_files_only=True).tokenizer
    return student, reward


def quantile(values, fraction):
    values = sorted(values)
    location = (len(values) - 1) * fraction
    lower, upper = math.floor(location), math.ceil(location)
    return values[lower] + (values[upper] - values[lower]) * (location - lower)


def token_lengths(tokenizer, prompts):
    lengths = []
    for start in range(0, len(prompts), 256):
        encoded = tokenizer(prompts[start:start + 256], add_special_tokens=True,
                            truncation=False, padding=False, return_attention_mask=False,
                            verbose=False)
        lengths.extend(len(ids) for ids in encoded['input_ids'])
    if len(lengths) != len(prompts):
        raise ValueError('Tokenizer returned a different number of prompts')
    return lengths


def length_report(lengths, rows, maximum):
    if type(maximum) is not int or not 1 <= maximum <= 100000:
        raise ValueError('Tokenizer must declare a finite usable context length')
    result = dict(effective_max_length=maximum, includes_special_tokens=True, splits={})
    for split in ('train', 'heldout'):
        values = [n for n, row in zip(lengths, rows) if row['split'] == split]
        truncated = sum(n > maximum for n in values)
        result['splits'][split] = dict(prompts=len(values), truncated_prompts=truncated,
            truncation_fraction=truncated / len(values),
            token_length_quantiles={name: quantile(values, q) for name, q in
                (('min', 0), ('p50', .5), ('p90', .9), ('p95', .95), ('p99', .99), ('max', 1))})
    return result


def audit(root, *, tokenizers=None):
    cfg, rows, selection = selected_bank(root)
    student, reward = load_tokenizers(cfg) if tokenizers is None else tokenizers
    prompts = [row['prompt'] for row in rows]
    student_lengths, reward_lengths = token_lengths(student, prompts), token_lengths(reward, prompts)
    # Student conditioning uses pipe.tokenizer.model_max_length; reward encode_text
    # explicitly supplies max_length=77 in models.py, even if metadata differs.
    student_report = length_report(student_lengths, rows, student.model_max_length)
    reward_report = length_report(reward_lengths, rows, 77)
    student_report.update(model=cfg.student_model, revision=cfg.student_revision,
                          subfolder='tokenizer', tokenizer_class=type(student).__name__,
                          declared_model_max_length=student.model_max_length)
    reward_report.update(model=cfg.pickscore_processor, revision=cfg.processor_revision,
                         tokenizer_class=type(reward).__name__,
                         declared_model_max_length=reward.model_max_length,
                         length_policy='Explicit max_length=77 in PickScoreFeatures.encode_text')
    mismatch = {}
    for split in ('train', 'heldout'):
        indices = [i for i, row in enumerate(rows) if row['split'] == split]
        count = sum((student_lengths[i] > student.model_max_length) != (reward_lengths[i] > 77)
                    for i in indices)
        mismatch[split] = dict(prompts=len(indices), truncation_status_disagreements=count,
                               fraction=count / len(indices))
    for relative, key in (('data/comparisons.jsonl', 'manifest_sha256'),
                          ('data/selection.json', 'selection_sha256'),
                          ('resolved-config.json', 'resolved_config_sha256')):
        if sha(Path(root) / relative) != selection[key]:
            raise ValueError('Selected input changed during its tokenizer audit')
    return dict(schema_version=SCHEMA_VERSION, status='complete', selection=selection,
        model_pins=dict(student=dict(model=cfg.student_model, revision=cfg.student_revision),
                        pickscore=dict(model=cfg.pickscore_model, revision=cfg.pickscore_revision),
                        processor=dict(model=cfg.pickscore_processor, revision=cfg.processor_revision)),
        tokenizers=dict(student=student_report, pickscore=reward_report),
        truncation_status_comparison=mismatch,
        target_policy='Both selected images are equally weighted OT targets; human winner labels do not weight the targets or geometry.',
        limitations=[
            'Truncation rates are informational: no prompts are filtered or rewritten by this audit.',
            'Different tokenizers can retain different text even when truncation status agrees.',
            'Held-out prompts are development data, not an untouched final test set; exclusion from reward-model pretraining is not established.',
            'Image bytes are not reopened here. Preparation validates image bytes; this audit validates the recorded manifest identities and metadata.',
        ])


def run(root, output=None):
    root = Path(root)
    output = Path(output) if output else root / 'data-audit.json'
    report = audit(root)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=output.parent, prefix=output.name + '.',
                                         suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(report, indent=2) + '\n')
        os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    try:
        report = run(args.run, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f'Public data audit failed: {error}\n')
    print('PUBLIC_DATA_AUDIT', json.dumps(dict(status=report['status'],
        counts=report['selection']['counts'], tokenizers=report['tokenizers'])), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
