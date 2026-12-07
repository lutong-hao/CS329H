"""Reuse completed SDXL 1.0 teacher runs as unlabeled per-prompt image banks.

By default sample indices 0 and 1 are selected; --samples-per-prompt selects a
larger distinct bank when it exists. Images are referenced in place, never
copied or repeated to inflate sample counts. Test runs are not accepted.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata


MODEL = 'stabilityai/stable-diffusion-xl-base-1.0'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def prompt_key(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()


def read_run(directory, expected_split, samples_per_prompt=2):
    from PIL import Image, ImageOps

    if type(samples_per_prompt) is not int or samples_per_prompt < 2:
        raise ValueError('samples_per_prompt must be an integer of at least two')
    selected_indices = tuple(range(samples_per_prompt))
    directory = Path(directory).resolve()
    run_path, metadata_path = directory / 'run.json', directory / 'metadata.jsonl'
    run = json.loads(run_path.read_text())
    metadata = [json.loads(line) for line in metadata_path.read_text().splitlines() if line.strip()]
    model = run.get('model', {})
    if run.get('schema_version') != 1 or run.get('status') != 'complete':
        raise ValueError(f'Teacher generation must be complete: {directory}')
    if run.get('split') != expected_split or model.get('role') != 'teacher':
        raise ValueError(f'Expected teacher split={expected_split}; test runs are never imported: {directory}')
    revision = model.get('resolved_revision', '')
    if model.get('id') != MODEL or not re.fullmatch(r'[0-9a-f]{40}', str(revision)) or run.get('lora') is not None:
        raise ValueError(f'Expected an unadapted SDXL 1.0 teacher with a pinned model revision: {directory}')
    count = run.get('expected_samples')
    per_prompt = run.get('generation', {}).get('samples_per_prompt')
    if type(count) is not int or count < 1 or run.get('completed_samples') != count or len(metadata) != count:
        raise ValueError(f'Completed sample counts do not match metadata: {directory}')
    if type(per_prompt) is not int or per_prompt < samples_per_prompt:
        raise ValueError(f'Need {samples_per_prompt} distinct generated samples per prompt: {directory}')
    prompts, text_keys, groups, paths = {}, {}, defaultdict(dict), set()
    for row in metadata:
        if not isinstance(row, dict):
            raise ValueError(f'Invalid metadata row: {directory}')
        for field, expected in (('split', expected_split), ('model_role', 'teacher'),
                                ('model_id', MODEL), ('model_revision', revision), ('lora_sha256', None)):
            if field not in row or row[field] != expected:
                raise ValueError(f'Metadata {field} differs from teacher run: {directory}')
        identity, text = row.get('prompt_id'), row.get('text')
        if not isinstance(identity, str) or not identity or not isinstance(text, str) or not text.strip():
            raise ValueError(f'Missing prompt identity or text: {directory}')
        key = prompt_key(text)
        if identity in prompts and prompts[identity] != text:
            raise ValueError(f'One prompt ID has inconsistent text: {identity}')
        if key in text_keys and text_keys[key] != identity:
            raise ValueError(f'Duplicate normalized prompt has different IDs: {directory}')
        prompts[identity], text_keys[key] = text, identity
        index, seed = row.get('sample_index'), row.get('seed')
        if type(index) is not int or not 0 <= index < per_prompt or type(seed) is not int or seed < 0:
            raise ValueError(f'Invalid sample index or seed: {directory}')
        if index in groups[identity]:
            raise ValueError(f'Duplicate prompt/sample ID: {identity}/{index}')
        filename = row.get('file_name')
        if not isinstance(filename, str) or not filename or Path(filename).is_absolute() or '..' in Path(filename).parts:
            raise ValueError(f'Image filename must be inside its teacher run: {directory}')
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory) or path.suffix.lower() != '.png' or path in paths:
            raise ValueError(f'Invalid or duplicate PNG path: {path}')
        paths.add(path)
        groups[identity][index] = (row, path)
    if len(prompts) != run.get('selected_prompts') or any(set(g) != set(range(per_prompt)) for g in groups.values()):
        raise ValueError(f'Incomplete prompt/sample grid: {directory}')

    run_sha, metadata_sha = digest(run_path), digest(metadata_path)
    output, pixel_ids = [], set()
    for identity in sorted(prompts):
        selected = [groups[identity][i] for i in selected_indices]
        checksums, pixels = [], []
        for row, path in selected:
            checksum = digest(path)
            if checksum != row.get('image_sha256'):
                raise ValueError(f'Image SHA256 mismatch: {path}')
            with Image.open(path) as image:
                if image.format != 'PNG':
                    raise ValueError(f'Selected image is not a PNG: {path}')
                rgb = ImageOps.exif_transpose(image).convert('RGB')
                pixel_id = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            if pixel_id in pixel_ids:
                raise ValueError(f'Duplicate selected image pixels: {path}')
            pixel_ids.add(pixel_id)
            pixels.append(pixel_id)
            checksums.append(checksum)
        output.append(dict(
            prompt=prompts[identity], images=[str(path) for _, path in selected],
            generators=['stable-diffusion-xl-base-1.0'] * samples_per_prompt,
            label=None, split='train' if expected_split == 'train' else 'heldout',
            uids=[f'{MODEL}@{revision}:{identity}:{i}' for i in selected_indices],
            image_sha256=checksums, source='generated_sdxl_1.0',
            provenance=dict(source_run=str(directory), source_split=expected_split,
                source_prompt_id=identity, model=model, generation=run['generation'],
                sample_indices=list(selected_indices), seeds=[row['seed'] for row, _ in selected],
                run_sha256=run_sha, metadata_sha256=metadata_sha, decoded_hashes=pixels)))
    summary = dict(directory=str(directory), original_split=expected_split,
        model=model, generation=run['generation'], run_sha256=run_sha,
        metadata_sha256=metadata_sha, prompts=len(prompts), original_images=count,
        selected_images=samples_per_prompt * len(prompts),
        unused_images=count - samples_per_prompt * len(prompts))
    return output, summary, set(prompts), set(text_keys), pixel_ids


def import_generated(train, validation, output, samples_per_prompt=2):
    """Validate sources before publishing a manifest; retry partial imports safely."""
    train_rows, train_source, train_ids, train_texts, train_pixels = read_run(train, 'train', samples_per_prompt)
    val_rows, val_source, val_ids, val_texts, val_pixels = read_run(validation, 'validation', samples_per_prompt)
    if train_source['model']['resolved_revision'] != val_source['model']['resolved_revision']:
        raise ValueError('Train and validation teacher model revisions differ')
    if train_ids & val_ids or train_texts & val_texts:
        raise ValueError('Train and validation prompts overlap by ID or normalized text')
    if train_pixels & val_pixels:
        raise ValueError('Train and validation selected image pixels overlap')
    destination = Path(output).resolve()
    manifest = destination / 'manifest.jsonl'
    if manifest.exists():
        raise ValueError('Imported manifest already exists; use a new --output directory')
    partial_names = {'provenance.json', 'provenance.tmp', 'manifest.tmp'}
    if destination.exists() and any(p.name not in partial_names for p in destination.iterdir()):
        raise ValueError('Import output must be new or contain only an interrupted import')
    content = ''.join(json.dumps(row) + '\n' for row in train_rows + val_rows)
    provenance = dict(schema_version=1, source='generated_sdxl_1.0',
        sources={'train': train_source, 'heldout': val_source},
        manifest_sha256=hashlib.sha256(content.encode()).hexdigest(),
        selected_sample_indices=list(range(samples_per_prompt)), human_preference_labels=False,
        selection=('Original train/validation splits preserved; sample indices 0 and 1 per prompt. Remaining images are unused. Test runs are never imported.'
                   if samples_per_prompt == 2 else
                   f'Original train/validation splits preserved; first {samples_per_prompt} distinct samples per prompt. Remaining images are unused. Test runs are never imported.'))
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / 'provenance.tmp'
    temporary.write_text(json.dumps(provenance, indent=2) + '\n')
    temporary.replace(destination / 'provenance.json')
    temporary = destination / 'manifest.tmp'
    temporary.write_text(content)
    temporary.replace(manifest)
    print(f'Imported {len(train_rows)} train and {len(val_rows)} held-out prompts; '
          f'{samples_per_prompt} images each, no human labels: {manifest}', flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples-per-prompt', type=int, default=2,
                        help='Number of distinct teacher images to retain per prompt (default: 2).')
    args = parser.parse_args()
    import_generated(args.train, args.validation, args.output, args.samples_per_prompt)


if __name__ == '__main__':
    main()
