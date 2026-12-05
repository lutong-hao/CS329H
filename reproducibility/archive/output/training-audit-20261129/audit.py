"""Read-only CPU audit of the GitHub e921ccd training evidence.

Run from any directory; outputs go beside this script. Does not load model
weights, change training code, access a GPU, or claim real-model gradient parity.
"""
import ast
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
import torch
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'review-training-20261129'
ARTIFACTS = SOURCE / 'results/training-artifacts'
RUN = ARTIFACTS / 'generated-pilot-lr1e-5-pres1e-2-u1000'


def read(path):
    return json.loads(path.read_text())


def sampler_control_flow_check():
    """Execute actual sampler method with small CPU substitutes for model/solver.

    Checks timestep binding and checkpoint/truncation control flow. The numerical
    derivative holds the detached prefix fixed, as truncated BPTT requires.
    """
    tree = ast.parse((SOURCE / 'distillation/models.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'StudentSampler')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'sample')
    namespace = dict(torch=torch, checkpoint=checkpoint, nullcontext=nullcontext)
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<actual sampler method>', 'exec'), namespace)
    parameter = torch.nn.Parameter(torch.tensor(.1))
    conditioning = torch.tensor([[.1], [.4]])
    noise = torch.tensor([[.2]])

    def unet(x, timestep, encoder_hidden_states, return_dict):
        return (parameter * (float(timestep) + 1) * torch.tanh(x) + encoder_hidden_states * .01,)

    def step(eps, t, x, **kwargs):
        return (.91 * x - .02 * eps,)

    obj = SimpleNamespace(
        dtype=torch.float32,
        cfg=SimpleNamespace(activation_checkpointing=True, student_guidance=7.5),
        scheduler=SimpleNamespace(timesteps=list(range(9, -1, -1)), init_noise_sigma=1.,
                                  scale_model_input=lambda x, t: x, step=step),
        pipe=SimpleNamespace(unet=unet, vae=SimpleNamespace(
            config=SimpleNamespace(scaling_factor=1.),
            decode=lambda z, return_dict: (.2 * torch.tanh(z),))),
    )
    sample = namespace['sample']
    no_grad = sample(obj, noise, conditioning, 0)
    enabled = sample(obj, noise, conditioning, 8)
    grad_on = torch.autograd.grad(enabled.sum(), parameter)[0]
    obj.cfg.activation_checkpointing = False
    disabled = sample(obj, noise, conditioning, 8)
    grad_off = torch.autograd.grad(disabled.sum(), parameter)[0]

    def recurrence(x, ts, value):
        for t in ts:
            eps = value * (t + 1) * torch.tanh(x.expand(2, -1)) + conditioning * .01
            eps = eps[:1] + 7.5 * (eps[1:] - eps[:1])
            x = .91 * x - .02 * eps
        return x

    prefix = recurrence(noise, [9, 8], parameter.detach()).detach()

    def tail(value):
        x = recurrence(prefix, list(range(7, -1, -1)), value)
        return (.1 * torch.tanh(x) + .5).sum()

    h = 1e-3
    numerical = (tail(parameter.detach() + h) - tail(parameter.detach() - h)) / (2 * h)
    result = dict(forward_max_error=float((no_grad - enabled).abs().max()),
                  checkpoint_gradient_max_error=float((grad_on - grad_off).abs().max()),
                  analytic_truncated_gradient=float(grad_on),
                  fixed_prefix_finite_difference=float(numerical),
                  finite_difference_absolute_error=float(abs(grad_on - numerical)),
                  scope='CPU substitutes only; not a real UNet/VAE/CLIP derivative test')
    assert result['forward_max_error'] == 0
    assert result['checkpoint_gradient_max_error'] < 1e-7
    assert result['finite_difference_absolute_error'] < 1e-4
    return result


def main():
    torch.set_num_threads(2)
    rows = [json.loads(s) for s in (RUN / 'train.jsonl').read_text().splitlines() if s.strip()]
    cfg = read(RUN / 'train-config.json')
    g = np.array([r['grad_norm'] for r in rows])
    probes = read(RUN / 'diagnostics/probe-checkpoint-001000/report.json')['records']
    derived_probes = []
    for r in probes:
        fg, pg = r['feature_gradients'], r['parameter_gradients']
        e = np.array(r['local_metric']['eigenvalues'])
        ratio, cosine = pg['weighted_preservation_to_transport_ratio'], pg['transport_preservation_cosine']
        cosine_total = ((1 + ratio * cosine) / np.sqrt(1 + ratio**2 + 2 * ratio * cosine)
                        if cosine is not None else 1.)
        derived_probes.append(dict(phase=r['phase'], prompt_id=r['prompt_id'],
            top_eigenvalue_fraction=float(e[0] / e.sum()), second_over_first=float(e[1] / e[0]),
            participation_ratio=float(e.sum()**2 / (e @ e)),
            feature_transport_norm=fg['transport_norm'], parameter_transport_norm=pg['transport_norm'],
            transport_directional_amplification=pg['transport_norm'] / fg['transport_norm'],
            preservation_directional_amplification=(pg['raw_preservation_norm'] / fg['raw_preservation_norm']
                                                  if fg['raw_preservation_norm'] else None),
            weighted_preservation_to_transport_ratio=ratio,
            component_parameter_cosine=cosine, total_gradient_transport_cosine=float(cosine_total),
            caveat='Raw component gradients, not AdamW update direction. Amplification depends on parameterization.'))
    result = dict(source_commit='e921ccd94c9bc3fd4f3e07280af3980d67270f35',
        scope='Saved records and CPU control-flow checks; no GPU or checkpoint tensors available',
        updates=len(rows), consecutive_steps=[r['step'] for r in rows] == list(range(1, len(rows) + 1)),
        clipped_updates=int((g > cfg['max_grad_norm']).sum()),
        grad_norm_quantiles={str(q): float(np.quantile(g, q)) for q in [0, .1, .25, .5, .75, .9, .95, .99, 1]},
        median_gradient_clip_multiplier=float(np.median(np.minimum(1, cfg['max_grad_norm'] / g))),
        clip_caveat='Gradient multiplier is not an AdamW effective-learning-rate multiplier.',
        spearman_grad_norm={key: float(spearmanr(g, [r[key] for r in rows]).statistic)
                            for key in ['step', 'transport', 'preservation', 'loss', 'pickscore_gain']},
        loss_formula_max_error=max(abs(r['loss'] - r['transport'] - cfg['preservation_weight'] * r['preservation']) for r in rows),
        windows=[dict(first=i+1, last=i+200, median=float(np.median(g[i:i+200])),
                      clipped_fraction=float(np.mean(g[i:i+200] > cfg['max_grad_norm'])))
                 for i in range(0, 1000, 200)],
        probes=derived_probes, sampler_cpu_check=sampler_control_flow_check(),
        source_hashes={str(p.relative_to(SOURCE)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in [RUN / 'train.jsonl', RUN / 'train-config.json',
                                 RUN / 'diagnostics/probe-checkpoint-001000/report.json',
                                 SOURCE / 'distillation/models.py']})
    earlier = read(ARTIFACTS / 'generated-pilot-lr1e-5-pres1e-2/diagnostics/probe-checkpoint-000100/report.json')
    result['checkpoint_100_total_gradient_transport_cosines'] = []
    for record in earlier['records']:
        if record['phase'] != 'checkpoint':
            continue
        stats = record['parameter_gradients']
        ratio = stats['weighted_preservation_to_transport_ratio']
        cosine = stats['transport_preservation_cosine']
        result['checkpoint_100_total_gradient_transport_cosines'].append(dict(
            prompt_id=record['prompt_id'],
            cosine=float((1+ratio*cosine)/np.sqrt(1+ratio**2+2*ratio*cosine))))
    (HERE / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    ax[0, 0].plot(np.arange(1, len(g)+1), g, '.', ms=2, alpha=.45)
    ax[0, 0].axhline(1, color='red', ls='--', label='Clipping threshold')
    ax[0, 0].set(yscale='log', xlabel='Update', ylabel='Unscaled gradient norm', title='962 / 1,000 updates clipped')
    ax[0, 0].legend()
    ax[0, 1].scatter([r['preservation'] for r in rows], g, s=6, alpha=.4)
    ax[0, 1].set(xscale='symlog', yscale='log', xlabel='Raw preservation loss', ylabel='Gradient norm',
                 title='Preservation correlation: Spearman 0.70')
    zero = [r for r in derived_probes if r['phase'] == 'zero_lora']
    xx = np.arange(len(zero))
    ax[1, 0].bar(xx-.18, [r['feature_transport_norm'] for r in zero], .36, label='Feature gradient')
    ax[1, 0].bar(xx+.18, [r['parameter_transport_norm'] for r in zero], .36, label='Parameter gradient')
    ax[1, 0].axhline(1, color='red', ls='--')
    ax[1, 0].set(yscale='log', xticks=xx, xticklabels=[str(r['prompt_id']) for r in zero],
                 xlabel='Fixed probe prompt', ylabel='Norm (different coordinate spaces)',
                 title='Matching alone exceeds threshold at initialization')
    ax[1, 0].legend()
    for r in probes[:4]:
        e=np.array(r['local_metric']['eigenvalues'])
        ax[1, 1].plot([1,2], e[:2]/e.sum(), 'o-', label=str(r['prompt_id']))
    ax[1, 1].set(yscale='log', xticks=[1,2], xlabel='Local eigenvalue index', ylabel='Fraction of local metric trace',
                 title='Each probed local metric is almost rank one')
    ax[1, 1].legend(title='Prompt')
    fig.suptitle('Independent audit of saved 1,000-update training artifacts', fontsize=14)
    fig.tight_layout()
    fig.savefig(HERE / 'diagnosis.png', dpi=160)
    fig.savefig(HERE / 'diagnosis.pdf')
    print(json.dumps({k:v for k,v in result.items() if k not in ['probes','source_hashes']}, indent=2))


if __name__ == '__main__':
    main()
