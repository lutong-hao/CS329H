"""Compare saved feature cotangents with actual tail2 parameter VJP norms at each step."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics


def read(path):return json.loads(path.read_text())


def summary(rows,key):
    norms=[r[key] for r in rows];squares=sorted((v*v for v in norms),reverse=True)
    return {'minimum':min(norms),'median':statistics.median(norms),'maximum':max(norms),
            'top1_squared_norm_fraction':squares[0]/sum(squares),
            'top5_squared_norm_fraction':sum(squares[:5])/sum(squares)}


def summarize(source,primary):
    import torch
    load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    provenance=read(primary/'provenance.json')
    ids=[r['prompt_id'] for r in provenance['teacher_manifest']['prompts']]
    fixed=load(primary/'fixed-inputs.pt');key=lambda r:(r['prompt_id'],r['sample'],r['seed'])
    original_full={key(r):r['norm'] for r in read(primary/'gradients/common-step1.json')['per_image']}
    reports=[];initial_vectors={};by_step={}
    for step in (1,2,3):
        label=f'tail2-lambda0.01-step{step}'
        paths=[source/f'{label}-before-features.pt',source/f'gradients/{label}.json']
        if not all(p.exists() for p in paths):continue
        features=load(paths[0]);grad=read(paths[1]);rows=[]
        for record in grad['per_image']:
            pid,j,seed=key(record);i=ids.index(pid)
            if fixed['train_seeds'][i][j]!=seed:raise ValueError('Cotangent and parameter VJP identities differ')
            total=features['total_cotangents'][i][j].double()
            t=features['transport_cotangents'][i][j].double()
            p=.01*features['preservation_cotangents'][i][j].double()
            combination_error=float((total-t-p).abs().max())
            if combination_error>2e-10:raise ValueError('Total cotangent is not T plus .01P')
            norm=float(total.norm());tn=float(t.norm());pn=float(p.norm())
            row={'prompt_id':pid,'sample':j,'seed':seed,'parameter_vjp_norm':record['norm'],
                 'feature_total_norm':norm,'feature_transport_norm':tn,'feature_lambda_0_01_preservation_norm':pn,
                 'weighted_preservation_over_transport_feature_norm':pn/tn if tn else None,
                 'directional_tail_amplification':record['norm']/norm if norm else None,
                 'total_cotangent_combination_roundoff':combination_error,
                 'feature_displacement_from_original_norm':float((features['features'][i][j]-fixed['original_train_features'][i][j]).double().norm()),
                 'original_full10_parameter_vjp_norm':original_full[key(record)]}
            if step==1:initial_vectors[key(record)]=total
            if key(record) in initial_vectors:
                initial=initial_vectors[key(record)]
                row['initial_vs_current_total_cotangent_cosine']=float((initial@total)/(initial.norm()*total.norm())) if initial.norm()>0 and total.norm()>0 else None
            rows.append(row)
        if len(rows)!=100 or len({key(r) for r in rows})!=100:raise ValueError('Expected100 unique image identities')
        by_step[step]={key(r):r for r in rows}
        reports.append({'step':step,'feature_total':summary(rows,'feature_total_norm'),
                        'parameter_vjp':summary(rows,'parameter_vjp_norm'),
                        'directional_tail_amplification':{k:v for k,v in summary(rows,'directional_tail_amplification').items() if k in ('minimum','median','maximum')},
                        'largest_parameter_vjps':sorted(rows,key=lambda r:r['parameter_vjp_norm'],reverse=True)[:5],
                        'per_image':rows})
    trajectory=[]
    if 3 in by_step:
        largest=max(by_step[3].values(),key=lambda r:r['parameter_vjp_norm'])
        k=key(largest)
        for step in sorted(by_step):trajectory.append({'step':step,**by_step[step][k]})
    return {'scope':__doc__,'steps':reports,'step3_largest_image_matched_trajectory':trajectory,
            'normalization':'The stored total feature cotangent includes transport plus.01 times preservation and equal prompt weighting1/4 exactly once.',
            'interpretation':'Concentration of per-image VJP norms can greatly exceed concentration of feature-cotangent norms. Directional gain is ||J_tail^T v||/||v||, not an operator norm.',
            'limits':'Changes in directional gain can reflect the backward map, cotangent direction, or both. Saved total VJPs do not separate transport and preservation parameter gradients. Earlier detached forward steps can still change the inputs and images on which the tail/decoder/encoder Jacobian is evaluated.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('primary',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(summarize(a.source,a.primary),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
