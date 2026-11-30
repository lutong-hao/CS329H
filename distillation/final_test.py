"""Freeze model selection, then evaluate a separate untouched generated test set.

--freeze writes the selection contract without reading the test set. A subsequent
invocation requires that same contract, excludes every training/development
prompt and image, freezes U, and uses the shared matched evaluator.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path

from .config import write_json
from .matched_evaluation import validate_inputs, digest, read_rows
from .import_generated import read_run, prompt_key


def require_disjoint(test, development):
    keys = {prompt_key(row['prompt']) for row in development}
    images = {value for row in development for value in row.get('image_sha256', [])}
    if any(prompt_key(row['prompt']) in keys or images.intersection(row['image_sha256']) for row in test):
        raise ValueError('Final test overlaps training/development prompts or images')


def run(args):
    source, adapter = args.source.resolve(), args.adapter.resolve()
    cfg, samples, contract = validate_inputs(source, adapter)
    if args.freeze:
        if args.selection.exists():
            raise FileExistsError('Selection already frozen; never overwrite after inspecting test outcomes')
        write_json(args.selection, contract)
        return
    if json.loads(args.selection.read_text()) != contract:
        raise ValueError('Selected checkpoint, source artifacts or evaluation settings changed')
    if args.test is None or args.output is None:
        raise ValueError('--test and --output are required after freezing selection')
    if args.output.exists():
        raise FileExistsError('Final-test output must be new')
    test, provenance, _, _, _ = read_run(args.test, 'test')
    require_disjoint(test, read_rows(source / 'data/comparisons.jsonl'))
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from .models import StudentSampler, PickScoreFeatures, require_cuda
    from .prepare import load, sample_seed, atomic_save
    from .experiment import evaluate
    require_cuda(cfg)
    geometry = load(source / 'geometry.pt')
    u = geometry['U'].to('cuda')
    sampler, model = StudentSampler(cfg), PickScoreFeatures(cfg)
    features, scores, roots = [], [], []
    with torch.no_grad():
        for i, row in enumerate(test):
            row.update(prompt_id=i, split='heldout')  # Shared evaluator; report retains explicit final-test scope.
            text = model.encode_text([row['prompt']])
            f = []
            for path in row['images']:
                with Image.open(path) as image:
                    rgb = np.asarray(ImageOps.exif_transpose(image).convert('RGB')).copy()
                f.append(model.encode_images(torch.from_numpy(rgb).permute(2, 0, 1)[None].to('cuda').float() / 255))
            teacher = torch.cat(f)
            anchors = teacher[:cfg.anchors_per_source]
            if cfg.geometry_anchors == 'balanced':
                conditioning = sampler.conditioning(row['prompt'])
                original = [model.encode_images(sampler.sample(sampler.noise(
                    sample_seed(cfg.seed, 'final-test-anchor', i, j)), conditioning)) for j in range(len(anchors))]
                anchors = torch.cat([anchors, *original])
            g = model.gradients(anchors, text.expand(len(anchors), -1)) @ u
            h = g.double().T @ g.double() / len(g)
            values, vectors = torch.linalg.eigh(h)
            roots.append(((vectors * values.clamp_min(0).sqrt()) @ vectors.T).float().cpu())
            features.append(teacher.cpu()); scores.append(model.score(teacher, text).cpu())
    bank = {'features': features, 'scores': scores, 'roots': torch.stack(roots)}
    del model, sampler
    torch.cuda.empty_cache()
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'test-provenance.json', provenance)
    write_json(args.output / 'selection.json', contract)
    atomic_save(bank, args.output / 'test-features.pt')
    evaluate(replace(cfg, output=str(args.output)), samples, inputs=source, checkpoint=adapter,
             evaluation_data={'comparisons': test, 'bank': bank})
    if validate_inputs(source, adapter)[2] != contract:
        raise RuntimeError('Frozen inputs changed during test evaluation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--selection', type=Path, required=True)
    parser.add_argument('--freeze', action='store_true')
    parser.add_argument('--test', type=Path)
    parser.add_argument('--output', type=Path)
    run(parser.parse_args())


if __name__ == '__main__':
    main()
