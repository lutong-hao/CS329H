"""Concentration of feature cotangents versus FULL10 VJPs in the small-step OT control."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import statistics


def read(path):return json.loads(path.read_text())


def distribution(values):
    squares=sorted((v*v for v in values),reverse=True)
    return {'minimum':min(values),'median':statistics.median(values),'maximum':max(values),
            'top1_squared_norm_fraction':squares[0]/sum(squares),
            'top5_squared_norm_fraction':sum(squares[:5])/sum(squares)}


def summarize(source,primary):
    import torch
    load=lambda p:torch.load(p,map_location='cpu',weights_only=True)
    provenance=read(primary/'provenance.json');ids=[r['prompt_id'] for r in provenance['teacher_manifest']['prompts']]
    fixed=load(primary/'fixed-inputs.pt');key=lambda r:(r['prompt_id'],r['sample'],r['seed'])
    initial={key(r):r for r in read(primary/'gradients/common-step1.json')['per_image']}
    initial_top5={key(r) for r in sorted(initial.values(),key=lambda r:r['norm'],reverse=True)[:5]}
    reports=[];trajectories={};initial_cotangents={}
    for step in (1,2,3):
        label=f'full10-lr1e-8-lambda0.01-step{step}'
        feature_path=source/f'resume-artifacts/{label}-before-features.pt'
        if not feature_path.exists():feature_path=source/f'{label}-before-features.pt'
        gradient_path=source/f'gradients/{label}.json'
        if not feature_path.exists() or not gradient_path.exists():continue
        features=load(feature_path);gradient=read(gradient_path);rows=[]
        for record in gradient['per_image']:
            pid,j,seed=key(record);i=ids.index(pid)
            if fixed['train_seeds'][i][j]!=seed:raise ValueError('Image identities differ')
            g=features['total_cotangents'][i][j].double();t=features['transport_cotangents'][i][j].double();p=.01*features['preservation_cotangents'][i][j].double()
            if float((g-t-p).abs().max())>2e-10:raise ValueError('Feature cotangent weighting differs')
            if step==1:
                if record['norm']!=initial[key(record)]['norm']:raise ValueError('Initial reused per-image full gradient differs')
                initial_cotangents[key(record)]=g
            original=initial_cotangents.get(key(record))
            row={'prompt_id':pid,'sample':j,'seed':seed,'parameter_vjp_norm':record['norm'],
                 'feature_total_norm':float(g.norm()),'feature_transport_norm':float(t.norm()),
                 'feature_lambda_0_01_preservation_norm':float(p.norm()),
                 'weighted_preservation_over_transport_feature_norm':float(p.norm()/t.norm()),
                 'directional_full10_amplification':record['norm']/float(g.norm()),
                 'parameter_norm_over_original_initial':record['norm']/initial[key(record)]['norm'],
                 'initial_vs_current_total_cotangent_cosine':float(original@g/(original.norm()*g.norm())) if original is not None else None,
                 'feature_displacement_from_original_norm':float((features['features'][i][j]-fixed['original_train_features'][i][j]).double().norm())}
            rows.append(row);trajectories.setdefault(key(record),[]).append({'step':step,**row})
        if len(rows)!=100 or {key(r) for r in rows}!=set(initial):raise ValueError('Expected same100 original image identities')
        largest=sorted(rows,key=lambda r:r['parameter_vjp_norm'],reverse=True)[:5]
        amps=[r['directional_full10_amplification'] for r in rows]
        reports.append({'step':step,'source_before_features':str(feature_path.resolve()),
            'global_gradient_norm':gradient['global']['norm'],'coherence':gradient['coherence'],
            'feature_total':distribution([r['feature_total_norm'] for r in rows]),
            'parameter_vjp':distribution([r['parameter_vjp_norm'] for r in rows]),
            'directional_amplification':{'minimum':min(amps),'median':statistics.median(amps),'maximum':max(amps)},
            'largest_parameter_vjps':largest,'top5_overlap_with_original_initial':len(initial_top5 & {key(r) for r in largest}),
            'maximum_feature_replay_error':gradient['max_feature_replay_error'],'per_image':rows})
    selected=set(initial_top5)
    if reports:selected|={key(r) for r in reports[-1]['largest_parameter_vjps']}
    return {'scope':__doc__,'steps':reports,
            'selected_matched_trajectories':[trajectories[k] for k in sorted(selected) if k in trajectories],
            'meaning':'Feature cotangents already include1/4 equal prompt weight and lambda.01 preservation. Parameter VJPs use all10 differentiated steps.',
            'caveat':'Directional amplification is ||J_full^T v||/||v||, not an operator norm. Differences can reflect changing Jacobians, feature cotangent direction, or both. Smaller parameter movement does not by itself resolve gradient concentration.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('primary',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.write_text(json.dumps(summarize(a.source,a.primary),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':main()
