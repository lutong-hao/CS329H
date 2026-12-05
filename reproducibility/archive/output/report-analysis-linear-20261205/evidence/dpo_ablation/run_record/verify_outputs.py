"""Independent scalar reconstruction of the two displayed metrics on the VM."""
from pathlib import Path
import concurrent.futures,json,hashlib,multiprocessing,time,math
import torch
from synthetic.run import load_state,save_json
from synthetic.closeness import directions
ROOT=Path('/mnt/synthetic-archive/home/gabrielvisotsky')
OUT=Path('/home/gabrielvisotsky/dpo-ablation/results')

def one(task):
    styles,seed=task;torch.set_num_threads(1)
    folder=OUT/f'styles{styles}_rank8'/f'seed{seed}'
    refs=load_state(ROOT/f'style-reward-rank64-20261128/results/styles{styles}_rank8/seed{seed}/references.pt','cpu')['test']
    frozen=load_state(ROOT/f'overnight64/frozen/seed{seed}.pt','cpu')['world']
    c=frozen['contexts']['test'];A=frozen['A'];V=frozen['V']
    null_dirs=directions(56,128)
    def projected(x):return (x@V@null_dirs).sort(dim=1).values
    original=refs['original'];teacher=refs['teacher']
    orig_projection=projected(original)
    denominator=(projected(teacher)-orig_projection).square().mean().item()
    orig_utility=((c@A)[:,None,:]*original).sum(-1).mean().item()
    teacher_utility=((c@A)[:,None,:]*teacher).sum(-1).mean().item()
    checked=[]
    for p in sorted(folder.glob('runs/*/step*/metrics.json')):
        row=json.loads(p.read_text());x=load_state(p.parent/'outputs.pt','cpu')['test']
        assert x.shape==original.shape and torch.isfinite(x).all()
        g=(((c@A)[:,None,:]*x).sum(-1).mean().item()-orig_utility)/(teacher_utility-orig_utility)
        e=(projected(x)-orig_projection).square().mean().item()/denominator
        differences={'teacher_gap_closed':abs(g-row['test']['teacher_gap_closed']),
          'normalized_preservation_error':abs(e-row['test']['normalized_preservation_error'])}
        for key,value in [('teacher_gap_closed',g),('normalized_preservation_error',e)]:
            assert math.isclose(value,row['test'][key],rel_tol=2e-6,abs_tol=1e-6),(p,differences)
        state=load_state(p.parent/'state.pt','cpu')
        assert (state['seed'],state['step'],state['spec'])==(row['seed'],row['step'],row['spec'])
        assert all(torch.isfinite(v).all() for v in state['model'].values())
        checked.append({'source':str(p.relative_to(OUT)), 'metric_differences':differences,
          'outputs_sha256':hashlib.sha256((p.parent/'outputs.pt').read_bytes()).hexdigest(),
          'state_sha256':hashlib.sha256((p.parent/'state.pt').read_bytes()).hexdigest(),
          'metrics_sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    assert len(checked)==38
    return checked

if __name__=='__main__':
    started=time.monotonic()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        chunks=list(pool.map(one,[(m,s) for m in [3,8,16,32] for s in range(4)]))
    rows=[row for chunk in chunks for row in chunk]
    assert len(rows)==608
    historical=[]
    for seed in range(4):
        for step in [400,8000]:
            relative=Path(f'seed{seed}/dpo_lr0.0003_beta10/step{step}/metrics.json')
            old=ROOT/'overnight64/results'/relative
            new=OUT/f'styles3_rank8/seed{seed}/runs/dpo_lr0.0003_beta10/step{step}/metrics.json'
            if old.exists():
                prior=json.loads(old.read_text());current=json.loads(new.read_text())
                historical.append({'seed':seed,'step':step,'absolute_differences':{k:abs(prior['test'][k]-current['test'][k]) for k in ['normalized_preservation_error','teacher_gap_closed']}})
    save_json(OUT/'output-verification.json',{'status':'passed','endpoints_recomputed':len(rows),
      'historical_baseline_replays':historical,
      'method':'Recompute true utility and normalized true-complement sliced-Wasserstein error directly from saved test outputs; verify checkpoint identity and finite parameters.',
      'maximum_absolute_difference':max(max(r['metric_differences'].values()) for r in rows),
      'numeric_tolerance':{'rtol':2e-6,'atol':1e-6},'seconds':time.monotonic()-started,'rows':rows})
    print('OUTPUT VERIFICATION PASSED',len(rows),flush=True)
