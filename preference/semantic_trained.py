"""Expanded semantic analysis of cached images and three frozen trained heads.

All inputs are read-only. No training, downloads, or test-split evaluation.
"""
import argparse
import gc
import hashlib
import json
import re
import time
from pathlib import Path

import numpy as np

from semantic_statistics import (family_stability, grouped, local_probe_projections,
    mean_interval, predictive_comparison, unit, weighted_correlation)


TRIALS = ['continue-final-lr1e-5', 'scratch-lr3e-5', 'scratch-lr3e-5-reg']


def write(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def log(stage, **kwargs):
    print(json.dumps(dict(stage=stage, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kwargs)), flush=True)


def encode_concepts(a, bank, control_prompts):
    import torch
    from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor
    path = a.out / (a.encoder+'-text.npz')
    if path.exists():
        return
    model_path = a.root/'model' if a.encoder == 'siglip' else a.root/'pretrained-geometry/models/pickscore'
    cls, proc = (AutoModel, AutoProcessor) if a.encoder == 'siglip' else (CLIPModel, CLIPProcessor)
    model = cls.from_pretrained(model_path, local_files_only=True).float().eval().requires_grad_(False)
    processor = proc.from_pretrained(model_path, local_files_only=True, use_fast=False)
    limit = 64 if a.encoder == 'siglip' else 77

    @torch.no_grad()
    def encode(texts, allow_truncation=False):
        results = []
        lengths = [len(v) for v in processor.tokenizer(texts, truncation=False, padding=False)['input_ids']]
        if not allow_truncation and max(lengths) > limit:
            raise ValueError('Concept description exceeds encoder context window')
        for start in range(0, len(texts), 16):
            inputs = processor(text=texts[start:start+16], padding='max_length',
                               truncation=True, max_length=limit, return_tensors='pt')
            if a.encoder == 'siglip':
                features = model.text_model(input_ids=inputs['input_ids']).pooler_output
            else:
                features = model.get_text_features(**inputs)
            results.append(torch.nn.functional.normalize(features, dim=-1).float().numpy())
            if start % 256 == 0 or start+16 >= len(texts):
                log('encode_'+a.encoder, completed=min(start+16, len(texts)), total=len(texts))
        return np.concatenate(results), sum(n > limit for n in lengths)

    concepts = bank['concepts']
    k = len(concepts[0]['pairs'])
    positive, _ = encode([p['positive'] for c in concepts for p in c['pairs']])
    negative, _ = encode([p['negative'] for c in concepts for p in c['pairs']])
    positive, negative = positive.reshape(len(concepts), k, -1), negative.reshape(len(concepts), k, -1)
    axes, stability = family_stability(positive, negative, [[p['wording_id'] for p in c['pairs']] for c in concepts])
    extra = {}
    if a.encoder == 'pickscore':
        prompts, truncated = encode(control_prompts, allow_truncation=True)
        extra = dict(prompt_embeddings=prompts, prompt_ids=np.array(control_prompts),
                     logit_scale=np.array(float(model.logit_scale.exp())), truncated_prompts=np.array(truncated))
    np.savez_compressed(path, positive=positive, negative=negative, axes=axes, **extra)
    write(a.out/(a.encoder+'-concepts.json'), dict(encoder=a.encoder,
        checkpoint_sha256=sha(model_path/'model.safetensors'), stability=stability,
        concept_cosines=(axes@axes.T).tolist(), concepts=[c['name'] for c in concepts],
        concept_token_limit=limit, concept_descriptions_truncated=0))
    del model
    gc.collect()


def load_heads(a):
    import torch
    from frozen_sweep_common import make_head, EXPANDED_MANIFEST
    heads, info = [], []
    for name in TRIALS:
        path = a.sweep/'trials'/name/'best.pt'
        saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        config = saved['config']
        assert config['manifest'] == EXPANDED_MANIFEST and config['name'] == name
        head = make_head(model_config=config['model']).eval().requires_grad_(False)
        head.load_state_dict(saved['head'], strict=True)
        heads.append(head)
        info.append(dict(name=name, checkpoint=str(path), sha256=sha(path), step=saved['step'],
            native_weight=float(head.log_native_weight.exp()), model_config=config['model'],
            parameters=sum(p.numel() for p in head.parameters())))
    write(a.out/'checkpoints.json', info)
    return heads, info


def score_images(a, rows, cache, heads, axes):
    import torch
    path = a.out/'image-scores.npz'
    if path.exists():
        return
    pooled = np.stack([cache.take('image_pooled', [r['images'][side] for r in rows]).numpy()
                       for side in (0, 1)], axis=1)
    normalized = unit(pooled)
    semantic = normalized@axes.T
    rng = np.random.default_rng(329)
    random_axes = unit(rng.normal(size=axes.shape))
    random_scores = normalized@random_axes.T
    scores, native = [], []
    started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = cache.batch(rows[start:start+8])
            n = len(rows[start:start+8])
            native.append(batch[-1].reshape(2, n).T.numpy())
            with torch.autocast('cpu', dtype=torch.bfloat16):
                scores.append(np.stack([h(*batch).reshape(2, n).T.float().numpy() for h in heads], axis=1))
            if start % 400 == 0 or start+8 >= len(rows):
                log('score_images', pairs=min(start+8, len(rows)), total=len(rows), seconds=time.monotonic()-started)
    np.savez_compressed(path, scores=np.concatenate(scores), native=np.concatenate(native),
        semantic=semantic, random_scores=random_scores, labels=np.array([r['label'] for r in rows]),
        prompt_ids=np.array([r['prompt'] for r in rows]))


def geometry(a, rows, cache, heads, axes, eval_prompts):
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead

    if (a.out/'geometry.npz').exists():
        return
    config = AutoConfig.from_pretrained(a.root/'model', local_files_only=True)
    assert config.model_type == 'siglip'
    pool = SiglipMultiheadAttentionPoolingHead(config.vision_config).float().eval().requires_grad_(False)
    with safe_open(a.root/'model/model.safetensors', framework='pt', device='cpu') as f:
        prefix = 'vision_model.head.'
        pool.load_state_dict({key[len(prefix):]: f.get_tensor(key) for key in f.keys() if key.startswith(prefix)}, strict=True)
    def normalize_pool(v):
        return F.normalize(pool(v), dim=-1)
    candidates = {}
    for row in rows:
        if row['prompt'] in eval_prompts:
            candidates.setdefault(row['prompt'], row)
    keys = sorted(candidates, key=lambda x: hashlib.sha256(('geometry-329'+x).encode()).hexdigest())[:a.geometry_prompts]
    anchors = [(candidates[p], side) for p in keys for side in (0, 1)]
    axes_t = torch.from_numpy(axes).float()
    records, checks = [], []
    start_time = time.monotonic()
    for index, (row, side) in enumerate(anchors):
        v = cache.take('image', [row['images'][side]]).requires_grad_(True)
        text = cache.take('text', [row['prompt']])
        mask = cache.take('mask', [row['prompt']]).bool()
        tp = cache.take('text_pooled', [row['prompt']])
        z = normalize_pool(v)
        native = cache.scale*(z*tp).sum(-1)
        native_grad = torch.autograd.grad(native.sum(), v, retain_graph=True)[0].flatten()
        learned_grads = []
        for h in heads:
            score = h(text, mask, v, torch.zeros_like(native))
            learned_grads.append(torch.autograd.grad(score.sum(), v)[0].flatten())
        learned = torch.stack(learned_grads)
        weights = torch.stack([h.log_native_weight.exp() for h in heads])
        full = learned+weights[:, None]*native_grad[None]
        projections, semnorm = local_probe_projections(normalize_pool, v, axes_t,
                                                       torch.cat([full, learned, native_grad[None]], dim=0))
        pool_cos = float(F.cosine_similarity(z.detach(), cache.take('image_pooled', [row['images'][side]])).item())
        if pool_cos < .999:
            raise ValueError('Pooler reconstruction disagrees with cached shared embedding')
        if index == 0:
            # Compare the explicit residual decomposition with direct backprop.
            direct = heads[1](text, mask, v, native)
            direct_grad = torch.autograd.grad(direct.sum(), v)[0].flatten()
            relative = float((direct_grad-full[1]).norm()/full[1].norm().clamp_min(1e-12))
            if relative > 1e-5:
                raise ValueError('Full/learned/native gradient decomposition failed')
            target = int(projections[1].abs().argmax())
            sem = (normalize_pool(v)*axes_t[target]).sum()
            u = torch.autograd.grad(sem, v)[0]; u = u/u.norm()
            def score(x):
                nz = normalize_pool(x)
                return heads[1](text, mask, x, cache.scale*(nz*tp).sum(-1))
            finite = []
            for eps in (.1, .03):
                with torch.no_grad():
                    fd = float((score(v+eps*u)-score(v-eps*u))/(2*eps))
                analytic = float(projections[1, target])
                finite.append(dict(epsilon=eps, analytic=analytic, finite_difference=fd,
                                   relative_error=abs(fd-analytic)/max(abs(analytic), 1e-8)))
            if min(x['relative_error'] for x in finite) > .03:
                raise ValueError('Semantic-direction finite difference failed')
            checks.append(dict(gradient_decomposition_relative_error=relative,
                               concept_index=target, finite_differences=finite))
            write(a.out/'gradient-checks.json', checks)
        records.append(dict(projections=projections.detach().numpy(),
            full_norm=full.norm(dim=1).numpy(), learned_norm=learned.norm(dim=1).numpy(),
            semantic_norm=semnorm.detach().numpy(), pool_cos=pool_cos))
        if (index+1) % 8 == 0 or index+1 == len(anchors):
            log('local_geometry', anchors=index+1, total=len(anchors), seconds=time.monotonic()-start_time)
    np.savez_compressed(a.out/'geometry.npz',
        **{key: np.stack([r[key] for r in records]) for key in records[0]},
        prompt_ids=np.array([r['prompt'] for r, _ in anchors]),
        images=np.array([r['images'][side] for r, side in anchors]))
    write(a.out/'geometry-protocol.json', dict(
        prompts=len(keys), anchors=len(anchors), ambient_dimension=576*1152,
        formula='s_a(v)=normalize(MAP_pool(v)) dot t_a; u_a(v)=grad_v s_a / norm(grad_v s_a); L_a=E[(grad_v r dot u_a(v))^2]',
        meaning='Local Euclidean steepest-semantic-ascent probe in actual patch-token coordinates; not global t^T H t.',
        limitations='Feature-space perturbations need not correspond to realizable image edits. Text/image semantics and concept specificity need visual validation.',
        precision='FP32 pool and head gradients; cached FP16 encoder tokens; BF16 used only for large pairwise forward evaluation',
        split='Prompt-disjoint from explanatory regression fit; validation split previously used for checkpoint selection',
        minimum_pool_cosine=min(r['pool_cos'] for r in records)))


def statistics(a, bank, rows, checkpoint_info, train):
    d = np.load(a.out/'image-scores.npz', allow_pickle=False)
    x = d['semantic'][:, 0]-d['semantic'][:, 1]
    y = d['scores'][:, :, 0]-d['scores'][:, :, 1]
    native = d['native'][:, 0]-d['native'][:, 1]
    ids, labels = d['prompt_ids'], d['labels']
    human_delta = (2*labels-1)[:, None]*x
    hmean, hci = mean_interval(human_delta, ids)
    names = [c['name'] for c in bank['concepts']]
    result = dict(pairs=len(rows), prompts=len(set(ids.tolist())), concepts=names,
        split='validation, previously used to select these checkpoints; exploratory, not an untouched test evaluation',
        intervals='95% prompt-cluster bootstrap intervals, not corrected for searching across concepts/models',
        human_preferred_mean_concept_delta=hmean.tolist(), human_delta_bootstrap_95=hci.tolist(), models={})
    for index, info in enumerate(checkpoint_info):
        learned = y[:, index]-info['native_weight']*native
        full_corr, full_ci = weighted_correlation(x, y[:, index], ids)
        learned_corr, learned_ci = weighted_correlation(x, learned, ids)
        fit_corr, _ = weighted_correlation(x[train], learned[train], ids[train], draws=100)
        held_corr, held_ci = weighted_correlation(x[~train], learned[~train], ids[~train])
        correct = np.where(y[:, index] == 0, .5, (y[:, index] > 0) == labels)
        delta_random = d['random_scores'][:, 0]-d['random_scores'][:, 1]
        metrics = dict(checkpoint=info, pairwise_accuracy=float(correct.mean()),
            prompt_balanced_accuracy=float(grouped(correct[:, None], ids).mean()),
            full_reward_correlation=full_corr.tolist(), full_correlation_bootstrap_95=full_ci.tolist(),
            learned_branch_correlation=learned_corr.tolist(), learned_correlation_bootstrap_95=learned_ci.tolist(),
            fit_learned_correlation=fit_corr.tolist(), heldout_learned_correlation=held_corr.tolist(),
            heldout_learned_correlation_bootstrap_95=held_ci.tolist(),
            explanatory_regression=predictive_comparison(x, delta_random, native, y[:, index], train, ids))
        # Prompt intent can reverse apparent preferences for realism/style.
        subgroups = {}
        for group, pattern in [('photo_requested', r'photo|photorealis|realistic'),
                               ('illustration_requested', r'cartoon|anime|illustration|painting|watercolor|sketch')]:
            selected = np.array([bool(re.search(pattern, p, re.I)) for p in ids]) & ~train
            if len(set(ids[selected].tolist())) >= 20:
                corr, ci = weighted_correlation(x[selected], learned[selected], ids[selected], draws=300)
                subgroups[group] = dict(prompts=len(set(ids[selected].tolist())), pairs=int(selected.sum()),
                                        learned_correlation=corr.tolist(), bootstrap_95=ci.tolist())
        metrics['prompt_intent_subgroups'] = subgroups
        result['models'][info['name']] = metrics
    native_correct = np.where(native == 0, .5, (native > 0) == labels)
    result['native_pairwise_accuracy'] = float(native_correct.mean())
    result['native_prompt_balanced_accuracy'] = float(grouped(native_correct[:, None], ids).mean())
    write(a.out/'associations.json', result)
    if (a.out/'geometry.npz').exists():
        geom = np.load(a.out/'geometry.npz', allow_pickle=False)
        local = dict(protocol=json.loads((a.out/'geometry-protocol.json').read_text()), models={})
        for i, info in enumerate(checkpoint_info):
            full, learned = geom['projections'][:, i], geom['projections'][:, i+3]
            native_part = geom['projections'][:, 6]*info['native_weight']
            np.testing.assert_allclose(full, learned+native_part, rtol=1e-4, atol=1e-5)
            energy, ci = mean_interval(full**2, geom['prompt_ids'])
            learned_energy = grouped(learned**2, geom['prompt_ids']).mean(0)
            trace = float(grouped(geom['full_norm'][:, i:i+1]**2, geom['prompt_ids']).mean())
            learned_trace = float(grouped(geom['learned_norm'][:, i:i+1]**2, geom['prompt_ids']).mean())
            local['models'][info['name']] = dict(sensitivity=energy.tolist(), bootstrap_95=ci.tolist(),
                learned_sensitivity=learned_energy.tolist(),
                native_sensitivity=grouped(native_part**2, geom['prompt_ids']).mean(0).tolist(),
                cross_term=grouped(2*learned*native_part, geom['prompt_ids']).mean(0).tolist(),
                signed_derivative=grouped(full, geom['prompt_ids']).mean(0).tolist(),
                enrichment=(energy/(trace/(576*1152))).tolist(),
                learned_enrichment=(learned_energy/(learned_trace/(576*1152))).tolist(),
                mean_gradient_cosine=grouped(full/geom['full_norm'][:, i:i+1], geom['prompt_ids']).mean(0).tolist())
        write(a.out/'local-geometry.json', local)


def examples(a, bank, rows, train):
    from PIL import Image, ImageOps
    d = np.load(a.out/'image-scores.npz', allow_pickle=False)
    margins = d['scores'][:, :, 0]-d['scores'][:, :, 1]
    native = d['native'][:, 0]-d['native'][:, 1]
    labels = d['labels']
    standard_good = (margins[:, 1] > 0) == labels
    native_good = (native > 0) == labels
    safe = np.array([not re.search(r'\b(nude|naked|nudes|nsfw|porn|sex|sexual|topless|breasts|genitals|gore|gory)\b|spreading legs|tentacle monster', r['prompt'], re.I) for r in rows])
    candidates = []
    def add(category, strength, mask, count=2):
        indices = np.flatnonzero(mask & safe & ~train)
        seen = set()
        for i in sorted(indices, key=lambda i: -float(strength[i])):
            if rows[i]['prompt'] in seen:
                continue
            seen.add(rows[i]['prompt'])
            candidates.append((int(i), category))
            if len(seen) == count:
                break
    add('trained_correct_native_wrong', abs(margins[:, 1]), standard_good & ~native_good, 4)
    add('native_correct_trained_wrong', abs(margins[:, 1]), native_good & ~standard_good, 4)
    scaled = margins/(np.std(margins, axis=0)+1e-8)
    add('standard_regularized_disagree', abs(scaled[:, 1]-scaled[:, 2]),
        (margins[:, 1] > 0) != (margins[:, 2] > 0), 4)
    axes = [c['name'] for c in bank['concepts']]
    for concept in ['photorealism', 'color_saturation', 'balanced_composition', 'legible_text', 'anatomical_coherence', 'shadow_consistency']:
        i = axes.index(concept)
        mask = np.ones(len(rows), dtype=bool)
        if concept == 'legible_text':
            mask = np.array([bool(re.search(r'sign|text|letter|word|menu|poster|logo|book', r['prompt'], re.I)) for r in rows])
        if concept == 'anatomical_coherence':
            mask = np.array([bool(re.search(r'person|woman|\bman\b|portrait|horse|\bdog\b|\bcat\b|human', r['prompt'], re.I)) for r in rows])
        add('concept_'+concept, abs(d['semantic'][:, 0, i]-d['semantic'][:, 1, i]), mask)
    folder = a.out/'examples'; folder.mkdir(exist_ok=True)
    result = []
    for number, (i, category) in enumerate(candidates):
        row = rows[i]
        images = []
        for side, key in enumerate(row['images']):
            if Path(key).name != key:
                raise ValueError('Invalid image key')
            source = a.data/'images'/(key+'.jpg')
            if not source.exists():
                for base in [a.root/'large-attention-v1/data', a.root/'overnight-data']:
                    candidate = base/'images'/(key+'.jpg')
                    if candidate.exists():
                        source = candidate; break
            target = folder/f'{number:02d}-{side}.jpg'
            with Image.open(source) as im:
                im = ImageOps.exif_transpose(im).convert('RGB'); im.thumbnail((448, 448)); im.save(target, quality=90)
            images.append(str(target.relative_to(a.out)))
        gaps = d['semantic'][i, 0]-d['semantic'][i, 1]
        top = np.argsort(abs(gaps))[-5:][::-1]
        result.append(dict(category=category, validation_index=i, pair_id=row['pair_id'], prompt=row['prompt'],
            image_keys=row['images'], images=images, human_preferred_side='left' if row['label'] else 'right',
            model_left_minus_right=dict(zip(TRIALS, margins[i].tolist())), native_left_minus_right=float(native[i]),
            largest_concept_gaps={axes[k]: float(gaps[k]) for k in top},
            selection='Exploratory extreme/disagreement from explanatory-regression evaluation prompts; not randomly representative'))
    write(a.out/'examples.json', result)


def main():
    import torch
    from frozen_sweep_common import FrozenCache, EXPANDED_MANIFEST
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('/opt/siglip-attention'))
    p.add_argument('--sweep', type=Path, default=Path('/mnt/pickapic360k/train-360k-v1'))
    p.add_argument('--data', type=Path, default=Path('/mnt/pickapic360k/run/data'))
    p.add_argument('--bank', type=Path, default=Path(__file__).with_name('semantic_concepts_expanded.json'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--geometry-prompts', type=int, default=64)
    p.add_argument('--control-prompts', type=int, default=4096)
    p.add_argument('--skip-pickscore', action='store_true')
    a = p.parse_args()
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    bank = json.loads(a.bank.read_text())
    if a.smoke:
        bank['concepts'] = bank['concepts'][:4]
        for c in bank['concepts']:
            c['pairs'] = [c['pairs'][i] for i in [0, 1, 8, 9, 16, 17]]
        a.geometry_prompts, a.control_prompts = 2, 32
    manifest = a.data/'manifest.jsonl'
    if sha(manifest) != EXPANDED_MANIFEST:
        raise ValueError('Manifest identity differs from the trained-head protocol')
    cache = FrozenCache(a.root)
    rows, training_prompts = [], set()
    for line in manifest.open():
        r = json.loads(line)
        if r['split'] == 'validation':
            rows.append(r)
        elif r['split'] == 'train' and r['prompt'] in cache.locations['text']:
            training_prompts.add(r['prompt'])
    assert len(rows) == 6000
    prompt_order = sorted({r['prompt'] for r in rows}, key=lambda x: hashlib.sha256(('split-329'+x).encode()).hexdigest())
    if a.smoke:
        selected = set(prompt_order[:16])
        rows = [r for r in rows if r['prompt'] in selected][:64]
        prompt_order = [p for p in prompt_order if p in {r['prompt'] for r in rows}]
    fit_prompts = set(prompt_order[:int(.7*len(prompt_order))])
    eval_prompts = set(prompt_order)-fit_prompts
    train = np.array([r['prompt'] in fit_prompts for r in rows])
    cache.validate_coverage(rows)
    control = prompt_order[:a.control_prompts]
    extra = sorted(training_prompts-set(control), key=lambda x: hashlib.sha256(('control-329'+x).encode()).hexdigest())
    control += extra[:max(0, a.control_prompts-len(control))]
    spec = dict(bank_sha256=sha(a.bank), smoke=a.smoke, concepts=len(bank['concepts']),
        pairs_per_concept=len(bank['concepts'][0]['pairs']), validation_pairs=len(rows),
        validation_prompts=len(prompt_order), control_prompts=len(control),
        control_validation_prompts=len(set(control)&set(prompt_order)),
        control_training_prompts=len(set(control)-set(prompt_order)),
        geometry_prompts=a.geometry_prompts, manifest_sha256=EXPANDED_MANIFEST,
        test_evaluated=False, training_performed=False,
        limitations='Exploratory validation analysis; prior model selection used this split; image semantic scores are unvalidated proxies; local gradient probes are not image interventions.')
    if (a.out/'protocol.json').exists() and json.loads((a.out/'protocol.json').read_text()) != spec:
        raise ValueError('Cannot resume a different protocol')
    write(a.out/'protocol.json', spec); write(a.out/'concept-bank.json', bank)
    (a.out/'validation-rows.jsonl').write_text(''.join(json.dumps(dict(r, explanation_fit=bool(f)))+'\n' for r, f in zip(rows, train)))
    (a.out/'control-prompts.jsonl').write_text(''.join(json.dumps(dict(prompt=p, source_split='validation' if p in set(prompt_order) else 'train'))+'\n' for p in control))
    a.encoder = 'siglip'; encode_concepts(a, bank, control)
    axes = np.load(a.out/'siglip-text.npz')['axes']
    heads, checkpoint_info = load_heads(a)
    score_images(a, rows, cache, heads, axes)
    geometry(a, rows, cache, heads, axes, eval_prompts)
    statistics(a, bank, rows, checkpoint_info, train)
    if not a.smoke:
        examples(a, bank, rows, train)
    del heads; gc.collect()
    if not a.skip_pickscore:
        a.encoder = 'pickscore'; encode_concepts(a, bank, control)
        from semantic_geometry import analyze, COORDINATES
        text = np.load(a.out/'pickscore-text.npz')
        identity = json.loads((a.out/'pickscore-concepts.json').read_text())['checkpoint_sha256']
        control_data = dict(positive=text['positive'], negative=text['negative'],
            concept_names=np.array([c['name'] for c in bank['concepts']]),
            gradients=text['prompt_embeddings']*text['logit_scale'], anchor_prompt_ids=text['prompt_ids'],
            direction_coordinates=np.array(COORDINATES), gradient_coordinates=np.array(COORDINATES),
            direction_encoder=np.array(identity), gradient_encoder=np.array(identity))
        report = analyze(control_data)
        report.update(control='PickScore prompt-only shared-space ambient control', images_evaluated=0,
                      truncated_prompts=int(text['truncated_prompts']))
        write(a.out/'pickscore-control.json', report)
    (a.out/'success').write_text(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())+'\n')
    log('complete', output=str(a.out))


if __name__ == '__main__':
    main()
