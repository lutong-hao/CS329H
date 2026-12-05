"""Frozen-checkpoint controls: gradient coverage, margins and concept alignment.

No reward-model fitting or inference. All learned bases use archived fit
prompts only. Confidence intervals resample evaluation prompts with bases fixed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from semantic_statistics import grouped, unit
from analyze_pickscore_subspace import reward_gradient, mapped_basis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    base = root/'output/preference/semantic-expanded'
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    run = base/'run/full'; teacher = base/'pickscore'
    cached = np.load(teacher/'subspace/pooled-inputs.npz')
    scores = np.load(teacher/'teacher-scores.npz')
    texts = np.load(run/'pickscore-text.npz')
    saved = np.load(teacher/'subspace/subspace-arrays.npz')
    prior = json.loads((teacher/'subspace/analysis.json').read_text())
    rows = [json.loads(s) for s in (run/'validation-rows.jsonl').read_text().splitlines()]
    fit = np.array([r['explanation_fit'] for r in rows]); held = ~fit
    ids = scores['prompt_ids']; indices = scores['image_indices']
    np.testing.assert_array_equal(scores['pair_ids'], [r['pair_id'] for r in rows])
    np.testing.assert_array_equal(cached['image_keys'], scores['image_keys'])
    assert not set(ids[fit]) & set(ids[held])
    _, first = np.unique(ids, return_index=True)
    first = first[np.argsort(ids[first])]
    anchors = indices[first].reshape(-1)
    anchor_fit = np.repeat(fit[first], 2); anchor_ids = np.repeat(ids[first], 2)
    np.testing.assert_array_equal(anchor_fit, saved['anchor_fit'])
    np.testing.assert_array_equal(cached['image_keys'][anchors], saved['anchor_images'])
    lookup = {s:i for i,s in enumerate(texts['prompt_ids'])}
    prompt_embeddings = texts['prompt_embeddings']
    prompt = np.stack([prompt_embeddings[lookup[s]] for s in ids]).astype(float)
    v = cached['pooled'].astype(float); w = cached['visual_projection'].astype(float)
    tau = float(texts['logit_scale']); z = unit(v@w.T)
    np.testing.assert_allclose(z, scores['embeddings'], atol=1e-6)
    g = reward_gradient(v[anchors], w, np.repeat(prompt[first], 2, axis=0), tau)
    gf, ge = g[anchor_fit], g[~anchor_fit]
    gids = anchor_ids[~anchor_fit]
    h = gf.T@gf/len(gf)
    vals, u = np.linalg.eigh(h); vals = vals[::-1]; u = u[:, ::-1]
    np.testing.assert_allclose(vals, saved['eigenvalues'], rtol=1e-8, atol=1e-12)
    xf = v[anchors[anchor_fit]]; centered = xf-xf.mean(0)
    pvals, pca = np.linalg.eigh(centered.T@centered/len(centered))
    pca = pca[:, ::-1]
    print('Fitted gradient and centered feature PCA bases', flush=True)
    ranks = np.arange(1, 257)
    total = grouped(np.sum(ge**2, axis=1)[:, None], gids)[:, 0]
    rng = np.random.default_rng(20261205)
    boot = rng.multinomial(len(total), np.full(len(total), 1/len(total)), size=2500)/len(total)

    def interval(point, draws):
        return dict(estimate=np.asarray(point).tolist(), ci95=np.quantile(draws, [.025,.975], axis=0).T.tolist())

    def energy(basis):
        per = grouped(np.cumsum((ge@basis[:, :256])**2, axis=1), gids)
        return per.mean(0)/total.mean(), (boot@per)/(boot@total)[:, None]

    henergy, hboot = energy(u); penergy, pboot = energy(pca)
    random_curves = []; random_align = {64:[],128:[]}
    concepts = prior['concepts']; axes = unit((unit(texts['positive'])-unit(texts['negative'])).mean(1))
    for seed in range(329, 349):
        rb, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(1280,256)), mode='reduced')
        random_curves.append(np.cumsum(np.sum((ge@rb)**2, axis=0))/np.sum(ge**2))
        for k in [64,128]:
            qb = mapped_basis(w, rb[:, :k])
            random_align[k].append(np.sum((axes@qb)**2, axis=1))
    random_curves = np.array(random_curves)
    print('Computed 20 nested random-subspace controls', flush=True)
    image_diff = z[indices[:,0]]-z[indices[:,1]]
    margin = tau*np.sum(prompt*image_diff, axis=1)
    archived_margin = scores['scores'][:,0]-scores['scores'][:,1]
    score_error = float(np.max(abs(margin-archived_margin)))
    assert score_error < 5e-5
    labels = scores['labels']
    correct = lambda x: np.where(x==0, .5, (x>0)==labels)
    margin_results = {}; align_results = {}
    for k in [64,128]:
        q = mapped_basis(w, u[:, :k])
        # This is an exact additive decomposition in the shared embedding.
        # It is not a normalized projected-image reward or compressed model.
        parallel = tau*np.sum((prompt@q)*(image_diff@q), axis=1)
        residual = margin-parallel
        # Group evaluation comparisons only; each prompt has equal weight.
        vals_m = grouped(np.column_stack([correct(margin), correct(parallel), correct(residual),
            (np.sign(parallel)==np.sign(margin)).astype(float), margin**2,
            parallel**2, residual**2, parallel*residual])[held], ids[held])
        means = vals_m.mean(0); boots = boot@vals_m
        np.testing.assert_allclose(means[4], means[5]+means[6]+2*means[7], atol=1e-12)
        margin_results[str(k)] = dict(
            full_accuracy=interval(means[0], boots[:,0]),
            parallel_accuracy=interval(means[1], boots[:,1]),
            residual_accuracy=interval(means[2], boots[:,2]),
            parallel_minus_full_accuracy=interval(means[1]-means[0], boots[:,1]-boots[:,0]),
            full_choice_agreement=interval(means[3], boots[:,3]),
            relative_margin_mse=interval(means[6]/means[4], boots[:,6]/boots[:,4]),
            second_moment_terms=dict(full=float(means[4]),parallel=float(means[5]),residual=float(means[6]),twice_cross=float(2*means[7])))
        ah = np.sum((axes@q)**2, axis=1)
        ap = np.sum((axes@mapped_basis(w,pca[:,:k]))**2, axis=1)
        rnd = np.array(random_align[k])
        align_results[str(k)] = dict(h=ah.tolist(),pca=ap.tolist(),
            transported_random_mean=rnd.mean(0).tolist(),transported_random_q025_q975=np.quantile(rnd,[.025,.975],axis=0).T.tolist(),
            isotropic_shared_expectation=k/1024)
        np.testing.assert_allclose(henergy[k-1],prior['conditions'][str(k)]['geometry']['held_gradient_energy_captured']['estimate'],atol=1e-10)
    transfer_dir = root/'output/preference/hpdv3-geometry/results/pickscore-pooled'
    transfer = json.loads((transfer_dir/'dataset-comparison.json').read_text())['matched_holdout_transfer']
    # Audit split identity and independently recover the archived within-HPD result.
    anchor_sets = [[json.loads(s) for s in (transfer_dir/n).read_text().splitlines()]
                   for n in ['pickapic-anchors.jsonl','anchors.jsonl']]
    for aset in anchor_sets:
        assert len(aset)==512 and len(set(r['prompt'] for r in aset))==256
        assert not set(r['prompt'] for r in aset[:256]) & set(r['prompt'] for r in aset[256:])
    ga = np.load(transfer_dir/'gram.npy')
    ev, uv = np.linalg.eigh(ga[:256,:256]); ev=ev[::-1]; uv=uv[:,::-1]
    rec = np.cumsum(np.sum((uv.T@ga[:256,256:])**2,axis=1)/ev)/np.trace(ga[256:,256:])
    for k in [64,128]: np.testing.assert_allclose(rec[k-1],transfer['hpdv3_to_hpdv3'][str(k)],atol=1e-8)
    cross_overlap = len(set(r['prompt'] for r in anchor_sets[0]) & set(r['prompt'] for r in anchor_sets[1]))
    result = dict(status='complete',fit_prompts=int(len(set(ids[fit]))),evaluation_prompts=int(len(set(ids[held]))),
        evaluation_pairs=int(held.sum()),coordinates='1280-dimensional PickScore post-LN pooled features',
        methodology=dict(h='Uncentered mean of raw reward-gradient outer products; no per-gradient normalization',
            pca='Centered pooled-feature covariance on the same 2060 fit images; no feature standardization',
            random='20 Gaussian QR bases, seeds 329 through 348, nested ranks; Haar-uniform in pooled coordinates',
            bootstrap='2500 whole-prompt draws, equal prompt weighting, bases/checkpoints fixed',
            margin='Exact tau t^T Q Q^T (z_A-z_B) plus complementary term, Q=orth(W U_k); no renormalization or refitting',
            alignment='Squared norm of projected unit concept vector; also compare PCA and random pooled bases transported through W',
            transfer='Reuse archived matched 256-image source fits and 256-image target evaluations; both directions; source prefix and target sample are not exchangeable'),
        ranks=ranks.tolist(),fit_cumulative=(np.cumsum(vals)/vals.sum())[:256].tolist(),
        held_h=interval(henergy,hboot),held_pca=interval(penergy,pboot),
        h_minus_pca=interval(henergy-penergy,hboot-pboot),
        random_expected=(ranks/1280).tolist(),random_mean=random_curves.mean(0).tolist(),
        random_q025_q975=np.quantile(random_curves,[.025,.975],axis=0).T.tolist(),
        margins=margin_results,concepts=concepts,alignment=align_results,transfer=transfer,
        checks=dict(archived_gradient_spectrum_replicated=True,archived_rank64_128_energy_replicated=True,
            max_archived_margin_difference=score_error,within_hpd_transfer_recomputed=True,cross_dataset_identical_prompt_strings=cross_overlap),
        limitations=['Evaluation split was previously used for checkpoint/analysis selection; possible PickScore training overlap.',
            'Conditional bootstrap does not include basis-estimation uncertainty.',
            'Random seed ranges describe control variability, not data confidence intervals.',
            'Concept directions are correlated authored probes; projection norm is unsigned geometric alignment, not importance or causal effect.',
            'Orthogonal margin terms may covary across examples; squared norms are not additive variance contributions.',
            'Cross-dataset cross-Gram/raw gradients are not locally retained; transfer numbers are archived outputs, not a fresh rerun.'])
    (out/'interpretability_analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'interpretability_arrays.npz',pooled_h_basis=u[:,:256],pooled_pca_basis=pca[:,:256],random_energy=random_curves,
                        random_alignment64=np.array(random_align[64]),random_alignment128=np.array(random_align[128]))
    for k in [64,128]:
        print('rank',k,'H',henergy[k-1],'PCA',penergy[k-1],'random',random_curves.mean(0)[k-1], 'margins',margin_results[str(k)],flush=True)
    print('Wrote', out/'interpretability_analysis.json',flush=True)


if __name__=='__main__': main()
