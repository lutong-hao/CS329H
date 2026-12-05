"""Prompt-balanced exploratory semantic statistics; no model dependencies."""
import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norm < 1e-12):
        raise ValueError("Degenerate or nonfinite semantic embedding")
    return x / norm


def grouped(values, ids):
    values = np.asarray(values, dtype=np.float64)
    _, inv = np.unique(ids, return_inverse=True)
    counts = np.bincount(inv)
    total = np.zeros((len(counts),) + values.shape[1:], dtype=np.float64)
    np.add.at(total, inv, values)
    return total / counts.reshape((-1,) + (1,)*(values.ndim-1))


def mean_interval(values, ids, seed=329, draws=500):
    values = grouped(values, ids)
    rng = np.random.default_rng(seed)
    estimates = np.stack([values[rng.integers(len(values), size=len(values))].mean(0)
                          for _ in range(draws)])
    return values.mean(0), np.quantile(estimates, [.025, .975], axis=0).T


def weighted_correlation(x, y, ids, draws=500, seed=329):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.shape != (len(x),):
        raise ValueError("Expected X [rows, concepts] and y [rows]")
    stats = grouped(np.stack([x, np.broadcast_to(y[:, None], x.shape), x*x,
                              np.broadcast_to((y*y)[:, None], x.shape), x*y[:, None]], -1), ids)

    def corr(s):
        vx = np.maximum(s[..., 2] - s[..., 0]**2, 0)
        vy = np.maximum(s[..., 3] - s[..., 1]**2, 0)
        denom = np.sqrt(vx*vy)
        return np.divide(s[..., 4] - s[..., 0]*s[..., 1], denom,
                         out=np.zeros_like(denom), where=denom > 1e-15)

    rng = np.random.default_rng(seed)
    boot = np.stack([corr(stats[rng.integers(len(stats), size=len(stats))].mean(0))
                     for _ in range(draws)])
    return corr(stats.mean(0)), np.quantile(boot, [.025, .975], axis=0).T


def prompt_weights(ids):
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weights = 1/counts[inv]
    return weights * len(ids) / weights.sum()


def ridge_predict(x, y, train, ids, alpha=10.):
    """Fit scaling and ridge exclusively on development prompts."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    w = prompt_weights(np.asarray(ids)[train])
    mu = np.average(x[train], axis=0, weights=w)
    sd = np.sqrt(np.average((x[train]-mu)**2, axis=0, weights=w)).clip(1e-10)
    target_mean = np.average(y[train], weights=w)
    design = (x-mu)/sd
    a = design[train]
    coef = np.linalg.solve(a.T@(a*w[:, None]) + alpha*np.eye(x.shape[1]),
                           a.T@(w*(y[train]-target_mean)))
    return target_mean + design@coef, coef


def predictive_comparison(concepts, random_features, native, target, train, ids):
    held = ~train
    predictions, coefficients = {}, {}
    for name, x in [('native_only', native[:, None]),
                    ('native_plus_concepts', np.column_stack([native, concepts])),
                    ('native_plus_random', np.column_stack([native, random_features]))]:
        predictions[name], coefficients[name] = ridge_predict(x, target, train, ids)
    held_ids = np.asarray(ids)[held]
    moments = grouped(np.column_stack([target[held], target[held]**2]), held_ids)
    errors = grouped(np.column_stack([(target[held]-p[held])**2 for p in predictions.values()]), held_ids)
    denom = moments[:, 1].mean()-moments[:, 0].mean()**2
    if denom <= 1e-12:
        raise ValueError('Constant held-out target')
    r2 = 1-errors.mean(0)/denom
    rng = np.random.default_rng(329)
    gains = []
    for _ in range(500):
        ix = rng.integers(len(errors), size=len(errors))
        var = moments[ix, 1].mean()-moments[ix, 0].mean()**2
        gains.append((errors[ix, 0].mean()-errors[ix, 1].mean())/max(var, 1e-12))
    return dict(heldout_r2=dict(zip(predictions, r2.tolist())),
                concept_gain_over_native=float(r2[1]-r2[0]),
                concept_gain_prompt_bootstrap_95=np.quantile(gains, [.025, .975]).tolist(),
                coefficients_standardized=coefficients['native_plus_concepts'].tolist(),
                ridge_alpha=10., fit_prompts=len(set(np.asarray(ids)[train])),
                evaluation_prompts=len(set(held_ids)),
                warning='Coefficients of correlated probes are descriptive, not causal contributions.')


def family_stability(positive, negative, families):
    diff = unit(positive)-unit(negative)
    axes = unit(diff.mean(1))
    stability = []
    for a, family_ids in enumerate(families):
        sims = []
        for family in sorted(set(family_ids)):
            held = np.array(family_ids) == family
            sims.append(float(unit(diff[a, held].mean(0)) @ unit(diff[a, ~held].mean(0))))
        stability.append(dict(minimum=float(min(sims)), mean=float(np.mean(sims)), by_family=sims))
    return axes, stability


def local_probe_projections(pool, visual, concept_axes, reward_gradients, chunk=4):
    """Exact Euclidean steepest-ascent directions for s_a(v)=pool(v).dot(t_a).

    pool must return normalized shared embeddings; visual is one anchor with
    requires_grad. This is an explicitly local metric, not a global t^T H t.
    """
    import torch
    z = pool(visual)
    projections, norms = [], []
    for start in range(0, len(concept_axes), chunk):
        cotangents = concept_axes[start:start+chunk, None, :]
        gradients = torch.autograd.grad(z, visual, grad_outputs=cotangents,
            is_grads_batched=True, retain_graph=True)[0].reshape(len(cotangents), -1)
        norm = gradients.norm(dim=1)
        if not torch.isfinite(norm).all() or (norm < 1e-12).any():
            raise ValueError('Degenerate semantic gradient')
        directions = gradients/norm[:, None]
        projections.append(reward_gradients @ directions.T)
        norms.append(norm)
    return torch.cat(projections, dim=1), torch.cat(norms)
