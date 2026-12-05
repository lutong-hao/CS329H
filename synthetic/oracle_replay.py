"""Matched oracle-geometry control for a previously evaluated learned run."""
import argparse
import json
from pathlib import Path

import torch

from .benchmark import Evaluator, tensor_hash
from .efficiency import fit_trajectory
from .highdim import MemoryBoundWorld
from .models import Denoiser, freeze
from .run import draw_model, fingerprint, load_state, Log, save_json


def paired_worlds(cfg, source_dim):
    big = MemoryBoundWorld(dict(cfg, dim=source_dim))
    small = MemoryBoundWorld(cfg)
    # Preserve latent content and style axes but rotate them into the smaller ambient space.
    p = big.Q[:, :cfg['dim']] @ small.Q.T
    small.content, small.styles = big.content @ p, big.styles @ p
    small.contexts = {k: v @ p for k, v in big.contexts.items()}
    for k in big.contexts:
        logits = big.contexts[k] @ big.A @ big.content.T
        torch.testing.assert_close(small.contexts[k] @ small.A @ small.content.T,
                                   logits, rtol=1e-5, atol=1e-5)
    return big, small, p


def oracle_geometry(w):
    z = (w.contexts['train'] @ w.A) @ w.U
    outer = z.unsqueeze(2) * z.unsqueeze(1)
    root = outer / z.norm(dim=1)[:, None, None].clamp_min(1e-30)
    torch.testing.assert_close(root @ root, outer, rtol=1e-5, atol=1e-6)
    return {'U': w.U, 'Hc': outer, 'root': root}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--seed', type=int, required=True)
    a = ap.parse_args()
    src, out = a.source / f'seed{a.seed}', a.output / f'seed{a.seed}'
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads((src / 'protocol.json').read_text())
    summary = json.loads((src / 'summary.json').read_text())
    assert summary['status'] == 'complete' and not summary['smoke']
    cfg, protocol = doc['base_config'], doc['protocol']
    assert cfg['seed'] == a.seed and cfg['rank'] == cfg['k'] == 8
    assert 400 in protocol['ot_steps']
    torch.set_num_threads(cfg['threads'])
    w = paired_worlds(cfg, protocol['project_world_from_dim'])[1] if protocol.get('project_world_from_dim') else MemoryBoundWorld(cfg)
    def model(kind, path):
        m = Denoiser(cfg['dim'], cfg[kind+'_hidden'], cfg[kind+'_depth'])
        m.load_state_dict(load_state(path, 'cpu'))
        return freeze(m)
    teacher, student = [model(k, src/'checkpoints'/f'{k}.pt') for k in ['teacher','student']]
    for k, m in [('teacher',teacher),('original',student)]:
        assert fingerprint(m) == summary['frozen_hashes'][k]
    log = Log(out)
    c = w.contexts['train']
    nmax = max(protocol['teacher_budgets'])
    noise = torch.randn(len(c), nmax, cfg['dim'], generator=torch.Generator().manual_seed(a.seed+3101))
    with torch.no_grad():
        bank = draw_model(teacher, c, nmax, cfg, noise)
    truth = oracle_geometry(w)
    def learned(n):
        return load_state(src/f'teacher_{n}'/'geometry.pt','cpu')
    ev = Evaluator(w, student, teacher, cfg, learned(nmax)['U'], cfg['eval_samples'], protocol['eval_projections'])
    rows = []
    state = {'seed':a.seed, 'dim':cfg['dim'], 'source':str(src), 'hashes':summary['frozen_hashes'],
             'teacher_bank_sha256':tensor_hash([bank]), 'batch_rng_seed':a.seed+501,
             'geometry':'known U for preservation; prompt-specific (U.T Ac)(U.T Ac).T for preference OT',
             'results':rows}
    def train(n, fam, lam, geo, tag):
        directory = out/tag/f'teacher_{n}'/f'{fam}_l{lam:g}'
        tr = fit_trajectory(w, student, bank[:,:n], geo, cfg, fam, lam, [400], directory, log)
        return model('student',tr['endpoints'][0]['checkpoint'])
    def prior(n,fam,lam):
        return next(r for r in summary['results'] if r['family']==fam and r['step']==400 and
                    r['lambda']==lam and r['teacher_samples']==n)
    # The historical path can be relative to the original campaign cwd.
    def original_endpoint(r):
        rel = Path(r['checkpoint'])
        suffix = rel.parts[rel.parts.index(src.name)+1:]
        return model('student',src.joinpath(*suffix))
    for n in sorted(protocol['teacher_budgets'],reverse=True):
        control = train(n,'preference',.1,learned(n),'replay')
        expected = original_endpoint(prior(n,'preference',.1))
        h = fingerprint(control)
        assert h == fingerprint(expected), ('learned replay differs', a.seed,n)
        log('replay_verified',seed=a.seed, teacher_samples=n, checkpoint_hash=h)
        state.setdefault('verified_controls',{})[n] = h
        for fam in ['preference','euclidean']:
            for lam in protocol['penalties']:
                m = train(n,fam,lam,truth,'oracle')
                met = ev.model(m)
                r = prior(n,fam,lam)
                rows.append({'family':fam,'lambda':lam,'teacher_samples':n,'step':400,
                             'oracle':met,'learned':r['metrics']})
                save_json(out/'paired_so_far.json',state)
                log('oracle_evaluated',family=fam,penalty=lam,teacher_samples=n,
                    reward_pct=100*met['teacher_gap_closed'],style=met['normalized_preservation_error'])
    save_json(out/'summary.json',dict(state,status='complete'))

if __name__ == '__main__':
    main()
