"""Post-hoc linear algebra on frozen concept vectors; no model fitting/inference.

Optional --prepare-from PROJECT extracts compact inputs from the existing caches.
Default execution reproduces the analysis from those bundled compact inputs.
"""
from pathlib import Path
import argparse, csv, hashlib, json, shutil
import numpy as np

OUT = Path(__file__).resolve().parent
E = OUT / 'evidence'
read = lambda p: json.loads(p.read_text())
write = lambda p, x: p.write_text(json.dumps(x, indent=2, allow_nan=False) + '\n')
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def prepare(project):
    base = project / 'output/preference/semantic-expanded'
    paths = dict(text=base/'run/full/pickscore-text.npz',
                 images=base/'pickscore/teacher-scores.npz',
                 projection=base/'pickscore/subspace/pooled-inputs.npz',
                 bases=E/'interpretability_arrays.npz')
    texts, images, cache, bases = [np.load(paths[k]) for k in paths]
    axes = unit((unit(texts['positive'].astype(float)) - unit(texts['negative'].astype(float))).mean(1))
    np.testing.assert_allclose(axes, texts['axes'], atol=1e-12)
    w = cache['visual_projection'].astype(float)
    names = read(E/'concept_alignment_bootstrap.json')['concepts']

    def projected_gram(basis):
        q, s, _ = np.linalg.svd(w @ basis, full_matrices=False)
        assert s[-1] > s[0]*1e-10
        projected = axes @ q
        return projected @ projected.T

    inputs = dict(axes=axes, concepts=np.array(names))
    for name, key in [('gradient', 'pooled_h_basis'), ('pca', 'pooled_pca_basis')]:
        inputs[name+'_projected_gram'] = projected_gram(bases[key][:, :64])
    random = []
    for seed in range(329, 349):
        # Match the original nested 256-column random bases exactly.
        rb, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(1280, 256)), mode='reduced')
        random.append(projected_gram(rb[:, :64]))
    inputs['random_projected_gram'] = np.array(random)
    np.savez_compressed(E/'concept_basis_inputs.npz', **inputs)

    # Replace the portrait with the archived, same-prompt mountain pair.
    records = read(E/'pickscore_image_provenance.json')
    records = [r for r in records if r['concept'] == 'color_saturation']
    source = next(r for r in read(base/'run/full/examples.json') if r['selection_id'] == 23)
    i = source['validation_index']
    assert str(images['pair_ids'][i]) == source['pair_id']
    np.testing.assert_array_equal(images['image_keys'][images['image_indices'][i]], source['image_keys'])
    scores = images['embeddings'][images['image_indices'][i]].astype(float) @ axes[names.index('contrast')]
    order = np.argsort(scores).tolist()
    verified = []
    for col, side in enumerate(order):
        original = base/'run/full'/source['images'][side]
        target = OUT/'examples'/f'contrast-{col}.jpg'
        shutil.copyfile(original, target)
        assert sha(original) == sha(target)
        verified.append(dict(file=str(target.relative_to(OUT)), sha256=sha(target)))
    records.append(dict(selection_id=23, concept='contrast', pair_id=source['pair_id'],
        prompt=source['prompt'], validation_index=i, image_paths=source['images'],
        image_keys=source['image_keys'], scores_original_order=scores.tolist(),
        lower_to_higher_order=order, encoder='PickScore',
        selection='Selected from archived exploratory pairs for visual clarity; not random, controlled edits, or evidence of a causal reward gain.',
        original_selection=source['selection'], verified_images=verified))
    write(E/'pickscore_image_provenance.json', records)
    write(E/'concept_basis_input_provenance.json', dict(
        source_files={k:dict(path=str(p), sha256=sha(p)) for k,p in paths.items()},
        compact_inputs_sha256=sha(E/'concept_basis_inputs.npz'),
        extraction='Frozen 40 text differences and their projected Gram matrices. No encoder inference, reward fitting, basis refitting, or generator training.',
        random='Original 20 Gaussian QR pooled bases, seeds 329..348, shape (1280,256), first 64 columns transported through W.',
        image_example='Unmodified archived pair 23; coordinates independently recomputed from cached PickScore embeddings.'))

def analyze():
    data = np.load(E/'concept_basis_inputs.npz')
    names = data['concepts'].tolist()
    t = data['axes'].T  # Each column is a named unit probe.
    l, singular, rt = np.linalg.svd(t, full_matrices=False)
    assert singular[-1] > singular[0]*1e-10
    gram = t.T @ t
    inverse_sqrt = (rt.T / singular) @ rt
    frame = t @ inverse_sqrt  # Closest orthonormal frame, with mixed concept labels.
    np.testing.assert_allclose(frame, l @ rt, atol=1e-12)
    np.testing.assert_allclose(frame.T @ frame, np.eye(40), atol=1e-12)
    np.testing.assert_allclose(l.T @ l, np.eye(40), atol=1e-12)
    np.testing.assert_allclose((l * singular) @ rt, t, atol=1e-12)
    # Rotation of the orthonormal frame leaves the projector unchanged.
    np.testing.assert_allclose(frame @ frame.T, l @ l.T, atol=1e-12)
    archived = read(E/'concept_alignment_bootstrap.json')
    results = {}
    for name in ['gradient', 'pca', 'random']:
        p = data[name+'_projected_gram']
        if p.ndim == 2: p = p[None]
        per_probe = np.diagonal(p, axis1=-2, axis2=-1)
        np.testing.assert_allclose(per_probe.mean(0), archived[name]['estimate'], atol=1e-10)
        projected_frame = inverse_sqrt @ p @ inverse_sqrt
        per_axis = np.diagonal(projected_frame, axis1=-2, axis2=-1)
        assert per_axis.min() > -1e-10 and per_axis.max() < 1+1e-10
        span = per_axis.mean(1)
        # Independent SVD-coordinate calculation of the same span mean.
        coordinates = rt.T / singular
        alternate = np.trace(coordinates.T @ p @ coordinates, axis1=-2, axis2=-1)/40
        np.testing.assert_allclose(span, alternate, atol=1e-12)
        results[name] = dict(named_probe_mean=float(per_probe.mean()),
            orthogonal_span_mean=float(span.mean()), per_seed_span=span.tolist(),
            seed_range95=np.quantile(span,[.025,.975]).tolist() if name=='random' else None,
            symmetric_frame_axis_alignment=per_axis.mean(0).tolist())
    ij = np.triu_indices(40, 1); cos = gram[ij]
    strongest = np.argsort(-abs(cos))[:10]
    energy = singular**2; cumulative = np.cumsum(energy)/energy.sum()
    selected = ['photorealism','three_dimensional_render','color_warmth','contrast']
    quadrants=[]
    for n in selected:
        i=names.index(n); h=archived['gradient']['estimate'][i]; p=archived['pca']['estimate'][i]
        quadrants.append(dict(concept=n, gradient=h, pca=p, gradient_high=bool(h>.5), pca_high=bool(p>.5)))
    assert len({(r['gradient_high'],r['pca_high']) for r in quadrants}) == 4
    result=dict(status='completed', concept_count=40, algebraic_rank=40,
        median_absolute_cosine=float(np.median(abs(cos))), max_absolute_cosine=float(max(abs(cos))),
        strongest_pairs=[dict(a=names[ij[0][i]],b=names[ij[1][i]],cosine=float(cos[i])) for i in strongest],
        participation_ratio=float(energy.sum()**2/(energy**2).sum()),
        components_for_90_percent=int(np.searchsorted(cumulative,.9)+1),
        singular_values=singular.tolist(), cumulative_probe_energy=cumulative.tolist(),
        condition_number=float(singular[0]/singular[-1]), results=results,
        selected_quadrants=quadrants, threshold=.5,
        checks=dict(original_alignment_reproduced=True, orthonormal_to_1e_12=True,
            original_span_preserved=True, svd_and_symmetric_span_scores_agree=True),
        interpretation=['Pairwise cosine measures geometric overlap, not empirical score correlation.',
            'Individual named-probe alignment remains meaningful; averages weight repeated directions more heavily.',
            'The orthogonal frame preserves the full 40-dimensional span but mixes named attributes.',
            'Orthogonal embedding axes need not yield uncorrelated scores on non-isotropic image data.',
            'Span values are descriptive fixed-basis results; no new confidence interval or causal claim.',
            'The 50% cutoff describes selected original point estimates, not significant categories; refit ranges can cross it.'])
    write(E/'concept_basis_analysis.json',result)
    np.savez_compressed(E/'concept_orthogonal_basis.npz', concepts=np.array(names),
        named_axes=t, svd_basis=l, singular_values=singular, right_rotation=rt,
        symmetric_orthogonal_basis=frame, mixing_matrix=inverse_sqrt, cosine_gram=gram)
    with (E/'selected_concept_cases.csv').open('w') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(quadrants[0]))
        writer.writeheader();writer.writerows(quadrants)
    with (E/'concept_basis_mixing.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['source_concept']+['orthogonalized_'+name for name in names])
        writer.writerows([[name]+row.tolist() for name,row in zip(names,inverse_sqrt)])
    print(json.dumps(dict(median_absolute_cosine=result['median_absolute_cosine'],
        participation_ratio=result['participation_ratio'],
        orthogonal_span_means={name:v['orthogonal_span_mean'] for name,v in results.items()}),indent=2))

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-from',type=Path)
    args=parser.parse_args()
    if args.prepare_from: prepare(args.prepare_from)
    analyze()
