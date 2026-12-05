"""Fresh neural-gradient SPOT runs and Diffusion-DPO on identical comparisons."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import time

import torch

from .closeness import directions, sorted_projections
from .dpo import train as train_dpo
from .focused import preference_pool, train_reward, geometry_diagnostics
from .models import Denoiser, freeze
from .run import Log, adapt, checkpoint, draw_model, fingerprint, load_state, save_json
from .transport import preservation
from .world import World


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class Evaluator:
    """Oracle information is confined to evaluation after model fitting/selection."""
    def __init__(self, world, original, teacher, cfg, learned_u, n=256, projections=256, reference_bank=None):
        self.world, self.cfg, self.n = world, cfg, n
        self.c, self.u = world.contexts['test'], learned_u
        self.active_directions = directions(cfg['rank'], projections)
        self.null_directions = directions(cfg['dim']-cfg['rank'], projections)
        with torch.no_grad():
            if reference_bank is None:
                torch.manual_seed(cfg['seed']+1601)
                self.noise = torch.randn(len(self.c), n, cfg['dim'])
                self.original = draw_model(original, self.c, n, cfg, self.noise)
                self.teacher = draw_model(teacher, self.c, n, cfg)
                self.teacher_fresh = draw_model(teacher, self.c, n, cfg)
                self.original_fresh = draw_model(original, self.c, n, cfg)
            else:
                self.noise = reference_bank['noise']
                self.original = reference_bank['original']
                self.teacher = reference_bank['teacher']
                self.teacher_fresh = reference_bank['teacher_fresh']
                self.original_fresh = reference_bank['original_fresh']
            self.teacher_content = self.content(self.teacher)
            self.original_other = self.other(self.original)
            self.independent_other = self.other(self.original_fresh)
            self.teacher_scores = world.utility(self.teacher, self.c[:, None]).sort(dim=1).values
            self.content_denominator = (self.content(self.original)-self.teacher_content).square().mean().item()
            self.preservation_denominator = (self.other(self.teacher)-self.original_other).square().mean().item()
            self.independent_denominator = (self.other(self.teacher)-self.independent_other).square().mean().item()
            self.original_stats = world.stats(self.original, self.c)
            self.teacher_stats = world.stats(self.teacher, self.c)

    def content(self, x):
        return sorted_projections((x @ self.world.U)*self.world.eigenvalues.sqrt(), self.active_directions)

    def other(self, x):
        return sorted_projections(x @ self.world.V, self.null_directions)

    @torch.no_grad()
    def measure(self, x):
        w, c = self.world, self.c
        stats = w.stats(x, c)
        delta = x-self.original
        teacher_error = (self.content(x)-self.teacher_content).square().mean().item()
        preservation_error = (self.other(x)-self.original_other).square().mean().item()
        independent_error = (self.other(x)-self.independent_other).square().mean().item()
        scores = w.utility(x, c[:, None])
        gap = self.teacher_stats['true_utility']-self.original_stats['true_utility']
        direction = c @ w.A
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        parallel = (delta*direction[:, None]).sum(-1).square().mean().item()
        tangent = (delta @ w.U).square().sum(-1).mean().item()-parallel
        null_drift = (delta @ w.V).square().sum(-1).mean().item()
        return {**stats, 'normalized_teacher_error': teacher_error/self.content_denominator,
                'normalized_preservation_error': preservation_error/self.preservation_denominator,
                'independent_preservation_error': independent_error/self.independent_denominator,
                'teacher_content_sw2_squared': teacher_error, 'original_other_sw2_squared': preservation_error,
                'true_complement_drift': null_drift,
                'prompt_neutral_paired_drift': null_drift+max(0., tangent),
                'learned_complement_drift': preservation(x, self.original, self.u).item(),
                'utility_w2_squared': (scores.sort(dim=1).values-self.teacher_scores).square().mean().item(),
                'teacher_gap_closed': (stats['true_utility']-self.original_stats['true_utility'])/gap,
                'content_variance_ratio_to_teacher': stats['content_variance']/self.teacher_stats['content_variance'],
                'style_tv_from_original': .5*sum(abs(a-b) for a,b in zip(stats['style_frequencies'], self.original_stats['style_frequencies']))}

    @torch.no_grad()
    def model(self, model):
        return self.measure(draw_model(model, self.c, self.n, self.cfg, self.noise))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default='configs/benchmark.json')
    p.add_argument('--output', default='results/benchmark')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--smoke', action='store_true')
    args = p.parse_args()
    protocol = json.loads(Path(args.config).read_text())
    source = Path(protocol['source_directory']) / f'seed{args.seed}'
    locked = json.loads((source/'protocol.json').read_text())
    cfg = dict(locked['base_config'])
    if args.smoke:
        protocol['dpo'].update(steps=[2, 4], validation_draws=1)
        protocol['spot_conditions'] = [protocol['spot_conditions'][1], protocol['spot_conditions'][-1]]
        for entry in protocol['spot_conditions']:
            entry['steps'] = 2
        protocol.update(eval_samples=32, eval_projections=32)
        cfg.update(reward_steps=20, eval_pairs=128, log_every=20)
    out = Path(args.output) / f'seed{args.seed}'
    out.mkdir(parents=True, exist_ok=True)
    settings = {'protocol': protocol, 'base_config': cfg, 'smoke': args.smoke}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text()) != settings:
        raise ValueError('Protocol changed; use a fresh output directory')
    save_json(out/'protocol.json', settings)
    if (out/'summary.json').exists():
        print('Already complete:', out)
        return
    torch.set_num_threads(cfg['threads'])
    log, start = Log(out), time.monotonic()
    world = World(cfg)
    generator_dir = Path(locked['protocol'].get('generator_sources', {}).get(str(args.seed), str(source/'generators')))

    def load_model(kind, path):
        model = Denoiser(cfg['dim'], cfg[kind+'_hidden'], cfg[kind+'_depth'])
        model.load_state_dict(load_state(path, 'cpu'))
        return freeze(model)

    teacher = load_model('teacher', generator_dir/'checkpoints/teacher.pt')
    original = load_model('student', generator_dir/'checkpoints/student.pt')
    frozen = {'teacher': fingerprint(teacher), 'original': fingerprint(original)}
    pools, uniforms = preference_pool(world, cfg, protocol['preference_pool_size'])
    train_data = tuple(t[:protocol['preference_pairs']] for t in pools['train'][:4])
    save_json(out/'data.json', {'train_pairs': len(train_data[0]), 'observed_data_sha256': tensor_hash(train_data),
                              'same_data_for_neural_reward_and_dpo': True, 'train_contexts': len(world.contexts['train']),
                              'validation_contexts': len(world.contexts['val']), 'test_contexts': len(world.contexts['test']),
                              'pair_source': 'Uniform catalog content and style, with stochastic Bradley-Terry labels; not teacher/student source labels'})
    # Fresh nonlinear reward fitting. Neither A nor U/V enters this optimizer.
    reward_start = time.monotonic()
    reward, reward_metrics = train_reward(world, cfg, {'kind': 'mlp', 'pairs': protocol['preference_pairs']},
                                         pools, uniforms, out/'reward', log)
    reward_seconds = time.monotonic()-reward_start
    frozen['reward'] = fingerprint(reward)
    torch.manual_seed(cfg['seed']+401)
    with torch.no_grad():
        c = world.contexts['train']
        bank = draw_model(teacher, c, cfg['teacher_bank'], cfg)
        student_anchors = draw_model(original, c, cfg['anchors']//2, cfg)
    anchors = torch.cat([bank[:, :cfg['anchors']//2], student_anchors], dim=1)
    geometry, diagnostics = geometry_diagnostics(world, reward, anchors, c, cfg['k'])
    # diagnostics uses truth only to score the geometry; fit_geometry itself uses reward gradients.
    checkpoint(out/'geometry.pt', geometry)
    save_json(out/'geometry.json', diagnostics)
    geometry_hash = tensor_hash([geometry[k] for k in ['U', 'H', 'Hc', 'root']])
    endpoints = []
    for entry in protocol['spot_conditions']:
        name = entry['name']
        directory = out/'conditions'/name
        (directory/'checkpoints').mkdir(parents=True, exist_ok=True)
        local_cfg = dict(cfg, adapt_steps=entry['steps'])
        method = {k: entry[k] for k in ['name', 'geometry', 'lambda']}
        started = time.monotonic()
        _, trace = adapt(world, original, bank, geometry, local_cfg, method, directory, log)
        save_json(directory/'traces.json', {name: trace})
        endpoints.append({'name': name, 'family': 'spot' if entry['geometry']=='preference' else 'euclidean',
                          'steps': entry['steps'], 'lambda': entry['lambda'],
                          'checkpoint': str(directory/f'checkpoints/{name}.pt'),
                          'adaptation_seconds': time.monotonic()-started})
    dpo = protocol['dpo']
    for beta in dpo['betas']:
        for lr in dpo['learning_rates']:
            name = f'dpo_b{beta:g}_lr{lr:g}'
            recipe = {k: dpo[k] for k in ['steps', 'batch_pairs', 'timesteps', 'validation_draws']}
            recipe.update(beta_dpo=beta, lr=lr)
            result = train_dpo(original, train_data, pools['val'][:4], recipe, cfg['seed'], out/'conditions'/name, log)
            for endpoint in result['endpoints']:
                endpoints.append({'name': name+f"_s{endpoint['step']}", 'family': 'dpo',
                                  'steps': endpoint['step'], 'beta_dpo': beta, 'lr': lr,
                                  'checkpoint': endpoint['checkpoint'], 'validation': endpoint['validation'],
                                  'adaptation_seconds': endpoint['wall_seconds']})
    # Lock selection BEFORE generating student test outputs or their test metrics.
    selection = {}
    for steps in dpo['steps']:
        candidates = [e for e in endpoints if e['family']=='dpo' and e['steps']==steps]
        selected = min(candidates, key=lambda e: e['validation']['expected_noisy_nll'])
        selection[str(steps)] = {'name': selected['name'], 'validation': selected['validation']}
    save_json(out/'selection.json', {'criterion': dpo['selection'], 'selected': selection})
    evaluator = Evaluator(world, original, teacher, cfg, geometry['U'], protocol['eval_samples'], protocol['eval_projections'])
    rows = []
    for name, samples in [('original', evaluator.original), ('teacher_reference', evaluator.teacher),
                          ('teacher_fresh', evaluator.teacher_fresh), ('original_fresh', evaluator.original_fresh)]:
        rows.append({'name': name, 'family': 'reference', 'steps': 0, 'seed': args.seed, 'metrics': evaluator.measure(samples)})
    for entry in endpoints:
        model = load_model('student', entry['checkpoint'])
        metrics = evaluator.model(model)
        row = {**entry, 'seed': args.seed, 'metrics': metrics,
               'selected_on_validation': entry['family']=='dpo' and selection[str(entry['steps'])]['name']==entry['name']}
        rows.append(row)
        log('benchmark_evaluation', name=entry['name'], teacher_error=metrics['normalized_teacher_error'],
            preservation_error=metrics['normalized_preservation_error'], gap_closed=metrics['teacher_gap_closed'])
    assert frozen == {'teacher': fingerprint(teacher), 'original': fingerprint(original), 'reward': fingerprint(reward)}
    assert geometry_hash == tensor_hash([geometry[k] for k in ['U', 'H', 'Hc', 'root']])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if platform.system()=='Darwin' else 1024)
    save_json(out/'summary.json', {'status': 'complete', 'seed': args.seed, 'results': rows,
                                  'selection': selection, 'reward': reward_metrics, 'geometry': diagnostics,
                                  'frozen_hashes': frozen, 'geometry_hash': geometry_hash,
                                  'reward_training_seconds': reward_seconds, 'wall_seconds': time.monotonic()-start,
                                  'peak_process_memory_mib': peak})
    log('complete', endpoints=len(endpoints), wall_seconds=time.monotonic()-start, peak_process_memory_mib=peak)


if __name__ == '__main__':
    main()
