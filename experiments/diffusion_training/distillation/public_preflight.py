"""Count public SDXL-pair candidates without requesting image payload columns.

This is a preliminary metadata check, not a completed data selection. Image
decoding, pixel duplicates and image IDs shared between prompts can still reduce
the usable counts. No model is loaded and no image is decoded or saved here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import tempfile
import unicodedata

from .public_stream import closing_iterator, load_public_stream


# Keep these pins and the shuffle contract aligned with comparisons.data.
# They are repeated here so this metadata-only CLI does not import torch/numpy.
DATASET = 'liuhuohuo2/pick-a-pic-v2'
REVISION = 'f602d48e244a68f04e9bcb6ca2a9ed5bcb578576'
METADATA_COLUMNS = ('caption', 'has_label', 'label_0', 'label_1', 'model_0',
                    'model_1', 'image_0_uid', 'image_1_uid')
SCHEMA_VERSION = 1


def request_settings(train_pairs=10000, eval_pairs=500, seed=329, max_rows=1000000):
    for name, value in (('train_pairs', train_pairs), ('eval_pairs', eval_pairs),
                        ('max_rows', max_rows)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    if type(seed) is not int or seed < 0:
        raise ValueError('seed must be a nonnegative integer')
    return dict(train_pairs=train_pairs, eval_pairs=eval_pairs, seed=seed,
                max_rows=max_rows, dataset=DATASET, dataset_revision=REVISION,
                dataset_split='train', metadata_columns=list(METADATA_COLUMNS),
                shuffle_buffer_size=32, generator_prefix='stable-diffusion-xl')


def normalized(prompt):
    return ' '.join(unicodedata.normalize('NFKC', prompt).split()).casefold()


def prompt_split(key, request):
    value = int.from_bytes(hashlib.sha256(f"{request['seed']}:{key}".encode()).digest()[:8], 'big') / 2**64
    return 'heldout' if value < request['eval_pairs'] / (request['train_pairs'] + request['eval_pairs']) else 'train'


def count_candidates(stream, *, train_pairs=10000, eval_pairs=500, seed=329,
                     max_rows=1000000, on_progress=None):
    """Count unique metadata-valid prompt candidates, stopping at both quotas.

    The iterable must already use the same seeded shuffle as the data loader.
    Deliberately do not reject UIDs reused by another prompt: the resulting
    candidate counts are an upper bound until full image selection validates it.
    """
    request = request_settings(train_pairs, eval_pairs, seed, max_rows)
    wanted = {'train': train_pairs, 'heldout': eval_pairs}
    counts = {'train': 0, 'heldout': 0}
    rejected = Counter()
    seen = set()
    scanned = 0
    reason = 'stream_exhausted'
    for row in islice(stream, max_rows):
        scanned += 1
        if not isinstance(row, dict) or any(name not in row for name in METADATA_COLUMNS):
            raise ValueError('Dataset metadata schema changed: required columns are missing')
        prompt = row['caption']
        key = normalized(prompt) if isinstance(prompt, str) else ''
        generators = (row['model_0'], row['model_1'])
        uids = (row['image_0_uid'], row['image_1_uid'])
        if not row['has_label'] or (row['label_0'], row['label_1']) not in ((0, 1), (1, 0)):
            rejected['missing_or_tied_label'] += 1
        elif not key:
            rejected['empty_or_invalid_prompt'] += 1
        elif not all(isinstance(m, str) and m.startswith(request['generator_prefix']) for m in generators):
            rejected['non_sdxl_generator'] += 1
        elif not all(isinstance(uid, str) and uid for uid in uids) or uids[0] == uids[1]:
            rejected['invalid_or_identical_pair_uids'] += 1
        elif key in seen:
            rejected['duplicate_normalized_prompt'] += 1
        else:
            split = prompt_split(key, request)
            if counts[split] >= wanted[split]:
                rejected['split_quota_already_filled'] += 1
            else:
                counts[split] += 1
                seen.add(key)
        if on_progress is not None and scanned % 10000 == 0:
            on_progress(scanned, dict(counts))
        if counts == wanted:
            reason = 'requested_candidate_counts_reached'
            break
    else:
        if scanned == max_rows:
            reason = 'max_rows_reached'
    enough = counts == wanted
    return dict(schema_version=SCHEMA_VERSION, kind='public_comparison_metadata_preflight',
        status='candidate_sufficient' if enough else 'insufficient_candidates',
        request=request, candidate_counts=counts, scanned_rows=scanned,
        stop_reason=reason, rejected_rows=dict(sorted(rejected.items())),
        filters=dict(prompt='NFKC normalization, collapsed whitespace, casefold; one candidate per unique prompt',
                     labels='has_label and (label_0,label_1) equal to (1,0) or (0,1); ties excluded',
                     generators='Both model names start with stable-diffusion-xl; SDXL family, not necessarily SDXL 1.0',
                     image_ids='Two nonempty distinct image UIDs within each pair',
                     split='First 8 bytes of SHA256(seed:normalized_prompt), divided by 2**64; heldout below eval/(train+eval)',
                     order='Dataset train split, pinned revision, streaming shuffle with the recorded seed and buffer size'),
        image_payload_columns_requested=False, image_validation_performed=False,
        caveat=('Preliminary upper-bound candidate counts only. Image decoding, missing/corrupt images, '
                'duplicate decoded pixels, and image IDs shared across prompts are not checked. '
                'Reaching both counts does not guarantee full image selection succeeds within max_rows. '
                'No exclusions against earlier experiments or reward-model pretraining are applied. '
                'Only metadata columns are requested; provider metadata/range reads may still occur.'))


def metadata_stream(request):
    return load_public_stream(request['dataset'], revision=request['dataset_revision'],
                              split=request['dataset_split'], columns=request['metadata_columns'],
                              seed=request['seed'], buffer_size=request['shuffle_buffer_size'])


def existing_report(path, request):
    report = json.loads(Path(path).read_text())
    if (report.get('schema_version') != SCHEMA_VERSION
            or report.get('kind') != 'public_comparison_metadata_preflight'
            or report.get('request') != request):
        raise ValueError('Existing preflight report has different settings or schema; choose a new --output')
    counts = report.get('candidate_counts')
    wanted = {'train': request['train_pairs'], 'heldout': request['eval_pairs']}
    scanned = report.get('scanned_rows')
    if (not isinstance(counts, dict) or set(counts) != set(wanted)
            or any(type(counts[k]) is not int or not 0 <= counts[k] <= wanted[k] for k in wanted)
            or type(scanned) is not int or not sum(counts.values()) <= scanned <= request['max_rows']
            or report.get('image_payload_columns_requested') is not False
            or report.get('image_validation_performed') is not False
            or report.get('status') != ('candidate_sufficient' if counts == wanted else 'insufficient_candidates')
            or report.get('stop_reason') not in ('requested_candidate_counts_reached', 'stream_exhausted', 'max_rows_reached')
            or (report['stop_reason'] == 'requested_candidate_counts_reached') != (counts == wanted)):
        raise ValueError('Existing preflight report is incomplete or inconsistent; choose a new --output')
    return report


def run(output, *, train_pairs=10000, eval_pairs=500, seed=329, max_rows=1000000):
    request = request_settings(train_pairs, eval_pairs, seed, max_rows)
    path = Path(output)
    if path.exists():
        return existing_report(path, request)
    with closing_iterator(metadata_stream(request)) as stream:
        report = count_candidates(stream, train_pairs=train_pairs,
            eval_pairs=eval_pairs, seed=seed, max_rows=max_rows,
            on_progress=lambda scanned, counts: print('METADATA', scanned, counts, flush=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(json.dumps(report, indent=2) + '\n')
        # Publish atomically without overwriting another job's completed report.
        try:
            os.link(temporary, path)
        except FileExistsError:
            return existing_report(path, request)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-pairs', type=int, default=10000)
    parser.add_argument('--eval-pairs', type=int, default=500)
    parser.add_argument('--seed', type=int, default=329)
    parser.add_argument('--max-rows', type=int, default=1000000)
    parser.add_argument('--output', type=Path, required=True,
                        help='JSON report; an existing report is reused only for identical settings.')
    args = parser.parse_args(argv)
    try:
        report = run(args.output, train_pairs=args.train_pairs, eval_pairs=args.eval_pairs,
                     seed=args.seed, max_rows=args.max_rows)
    except (ValueError, OSError) as error:
        parser.exit(2, f'Preflight failed: {error}\n')
    print('PUBLIC_PREFLIGHT', report['status'], report['candidate_counts'],
          f"scanned={report['scanned_rows']}", f'report={args.output}', flush=True)
    print(report['caveat'], flush=True)
    return 0 if report['status'] == 'candidate_sufficient' else 2


if __name__ == '__main__':
    raise SystemExit(main())
