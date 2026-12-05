from pathlib import Path
import concurrent.futures,json,multiprocessing,hashlib
from synthetic.dpo_style_ablation import one_world,read,save_json

def extra_world(task):
    archive,legacy,out,plan,styles,seed,settings=task
    results=[]
    for lr in sorted({s['lr'] for s in settings}):
        group=dict(plan,learning_rates=[lr],betas=[s['beta'] for s in settings if s['lr']==lr])
        results.append(one_world((archive,legacy,out,group,styles,seed,False)))
    return results

if __name__=='__main__':
    root=Path('/mnt/synthetic-archive/home/gabrielvisotsky');out=Path('results')
    plan=read(out/'protocol.json');extra=read('configs/dpo_style_ablation_extra_20261205.json')
    assert read(out/'metrics.json')['status']=='completed'
    assert read(out/'metrics.json')['completed_endpoints']==448
    if (out/'additional-protocol.json').exists():assert read(out/'additional-protocol.json')==extra
    else:save_json(out/'additional-protocol.json',extra)
    save_json(out/'additional-source-sha256.json',{'run_extra.py':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    tasks=[(root/'style-reward-rank64-20261128/results',root/'overnight64',out,plan,m,s,extra['settings']) for m in extra['styles'] for s in extra['seeds']]
    with concurrent.futures.ProcessPoolExecutor(max_workers=extra['workers'],mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(extra_world,tasks):print(json.dumps(result),flush=True)
    rows=[]
    for p in sorted(out.glob('styles*_rank8/seed*/runs/*/step*/metrics.json')):
        row=read(p);row['world']=p.relative_to(out).parts[0];row['source']=str(p.relative_to(out));rows.append(row)
    assert len(rows)==608
    save_json(out/'metrics.json',dict(status='completed',expected_endpoints=608,completed_endpoints=len(rows),rows=rows))
    print('ALL DPO ABLATIONS COMPLETE',len(rows),flush=True)
