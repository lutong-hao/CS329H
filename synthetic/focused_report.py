"""Paired summaries and plots for the controlled local experiment suite."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LABELS = {
    'baseline':'MLP 20k', 'data_2k':'MLP 2k', 'data_80k':'MLP 80k',
    'flip_15':'15% label flips','flip_30':'30% label flips','jitter_015':'Input noise σ=.15',
    'bilinear':'Bilinear 20k','bilinear_2k':'Bilinear 2k',
    'lambda_0':'SPOT λ=0','lambda_1':'SPOT λ=1',
    'rank_1':'Retain k=1','rank_4':'Retain k=4',
    'epsilon_001':'ε=.01','epsilon_020':'ε=.20',
    'scale_half':'Reward scale .5','scale_double':'Reward scale 2',
    'euclidean_0':'Euclidean λ=0','euclidean_01':'Euclidean λ=.1','euclidean_1':'Euclidean λ=1',
    'steps_100':'MLP, 100 updates','steps_1200':'MLP, 1200 updates',
    'bilinear_1200':'Bilinear, 1200 updates',
    'oracle_400':'Oracle control, 400 updates','oracle_1200':'Oracle control, 1200 updates',
}
METRICS = ['true_utility','teacher_gap_closed','style_tv_from_original','true_complement_drift',
           'content_distance_to_catalog','content_distance_increase','style_distance_to_catalog',
           'content_tangent_drift','content_parallel_drift','utility_w2_squared','content_variance']
GEO = ['subspace_recall','subspace_precision','gradient_cosine','gradient_style_fraction',
       'H_trace','conditional_effective_rank']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--directory',default='results/focused')
    args=p.parse_args()
    root=Path(args.directory)
    runs=[json.loads(p.read_text()) for p in sorted(root.glob('seed*/summary.json'))]
    if not runs:
        raise ValueError('No complete runs')
    protocols=[json.loads((root/f'seed{r["seed"]}'/'protocol.json').read_text()) for r in runs]
    protocol=protocols[0]['protocol']
    assert all(p['protocol']==protocol for p in protocols), 'Protocols differ'
    bases=[{k:v for k,v in p['base_config'].items() if k!='seed'} for p in protocols]
    assert all(b==bases[0] for b in bases), 'Base experiment configurations differ'
    assert all(r['status']=='complete' for r in runs), 'Incomplete run'
    assert sorted(r['seed'] for r in runs)==sorted(protocol['seeds']), 'Missing or duplicate seeds'
    expected={c['name'] for c in protocol['conditions']}
    assert all({v['name'] for v in r['results']}==expected for r in runs), 'Missing conditions'
    raw=[]
    for run in runs:
        for r in run['results']:
            row={'seed':run['seed'],'condition':r['name'],'diagnostic_oracle':r['diagnostic_oracle']}
            row.update({m:r['metrics'][m] for m in METRICS})
            row.update({m:r['geometry'][m] for m in GEO})
            row['reward_test_nll']=r['reward']['test_clean']['nll']
            row['reward_test_accuracy']=r['reward']['test_clean']['accuracy']
            row['reward_selected_step']=r['reward']['selected_step']
            raw.append(row)
    with (root/'raw_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    names=[c['name'] for c in protocol['conditions']]
    metrics=METRICS+GEO+['reward_test_nll','reward_test_accuracy','reward_selected_step']
    lookup={}
    summary=[]
    for name in names:
        for metric in metrics:
            values=np.array([r[metric] for r in raw if r['condition']==name],dtype=float)
            differences=[]
            for seed in protocol['seeds']:
                a=next(r for r in raw if r['condition']==name and r['seed']==seed)
                b=next(r for r in raw if r['condition']=='baseline' and r['seed']==seed)
                differences.append(a[metric]-b[metric])
            row={'condition':name,'metric':metric,'n':len(values),'mean':float(values.mean()),
                 'std':float(values.std(ddof=1)) if len(values)>1 else 0,
                 'paired_delta_mean':float(np.mean(differences)),
                 'paired_delta_std':float(np.std(differences,ddof=1)) if len(values)>1 else 0}
            lookup[name,metric]=row
            summary.append(row)
    with (root/'summary_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    data={'seeds':protocol['seeds'],'statistics':summary,
          'resources':[{'seed':r['seed'],'seconds':r['wall_seconds'],'peak_mib':r['peak_process_memory_mib']} for r in runs],
          'interpretation':'Paired seeds; sample standard deviations, not confidence intervals. No seed or condition excluded.'}
    data['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          [Path('synthetic')/name for name in ['focused.py','run.py','transport.py','models.py','world.py']]}
    (root/'summary.json').write_text(json.dumps(data,indent=2)+'\n')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    def mean(name,metric): return lookup[name,metric]['mean']
    def std(name,metric): return lookup[name,metric]['std']
    def bars(ax,names,metric,title,ylabel,scale=1,labels=None):
        x=np.arange(len(names))
        colors=['#3a8eaa' if not n.startswith('bilinear') else '#8a5da2' for n in names]
        ax.bar(x,[scale*mean(n,metric) for n in names],yerr=[scale*std(n,metric) for n in names],color=colors,capsize=3)
        ax.set_xticks(x,labels or [LABELS[n] for n in names],rotation=35,ha='right')
        ax.set_title(title);ax.set_ylabel(ylabel);ax.axhline(0,color='#999999',lw=.6)
    rewards=names[:8]
    fig,axes=plt.subplots(3,2,figsize=(13,12),constrained_layout=True)
    for ax,args_ in zip(axes.flat,[
        ('reward_test_nll','Preference prediction on clean test labels','Log loss (lower is better)',1),
        ('gradient_cosine','Reward-gradient direction accuracy','Mean cosine with true gradient',1),
        ('teacher_gap_closed','Transfer of teacher utility','Percent of gap closed',100),
        ('true_complement_drift','Change in reward-irrelevant features','Paired squared displacement',1),
        ('content_distance_increase','Change in content prototype distance','Increase over original student',1),
        ('H_trace','Magnitude of learned preference geometry','Trace of H',1)]):
        bars(ax,rewards,*args_)
    fig.suptitle('Reward training: 8D world, 3 paired seeds, unchanged OT + λ=.1 penalty\n400 adaptation updates; bars show means ± seed standard deviation',fontsize=13)
    fig.savefig(root/'reward_training.png',dpi=150);plt.close(fig)

    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    groups=[(['rank_1','baseline','rank_4'],['k=1','k=2','k=4'],'Retained rank'),
            (['epsilon_001','baseline','epsilon_020'],['ε=.01','ε=.05','ε=.20'],'Sinkhorn regularization'),
            (['scale_half','baseline','scale_double'],['Scale .5','Scale 1','Scale 2'],'Reward output scale')]
    for col,(ns,labels,title) in enumerate(groups):
        bars(axes[0,col],ns,'teacher_gap_closed',title,'Percent of gap closed',100,labels)
        bars(axes[1,col],ns,'true_complement_drift','Preservation under '+title.lower(),'Paired squared displacement',1,labels)
    fig.suptitle('One-factor changes to the same MLP reward and initial student\n3 paired seeds; means ± seed standard deviation',fontsize=13)
    fig.savefig(root/'parameters.png',dpi=150);plt.close(fig)

    fig,axes=plt.subplots(3,2,figsize=(12,12),constrained_layout=True)
    lines=[('MLP',[100,400,1200],['steps_100','baseline','steps_1200'],'#3a8eaa'),
           ('Learned bilinear',[400,1200],['bilinear','bilinear_1200'],'#8a5da2'),
           ('Oracle diagnostic',[400,1200],['oracle_400','oracle_1200'],'#c98c35')]
    for ax,metric,title in [(axes[0,0],'teacher_gap_closed','Teacher utility gap closed'),
                            (axes[0,1],'utility_w2_squared','Mismatch with teacher utility distribution'),
                            (axes[1,0],'content_distance_increase','Increase in content prototype distance'),
                            (axes[1,1],'content_tangent_drift','Drift along utility-neutral content directions'),
                            (axes[2,0],'true_complement_drift','Drift in reward-irrelevant features')]:
        for label,x,ns,color in lines:
            scale=100 if metric=='teacher_gap_closed' else 1
            ax.errorbar(x,[scale*mean(n,metric) for n in ns],yerr=[scale*std(n,metric) for n in ns],
                        marker='o',capsize=3,label=label,color=color)
        ax.set_title(title);ax.set_xlabel('Adaptation updates');ax.legend(fontsize=8)
        ax.set_ylabel('Percent' if metric=='teacher_gap_closed' else 'Mean squared distance')
        ax.axhline(0,color='#999999',lw=.6)
    ax=axes[2,1]
    for ns,label,color in [(['lambda_0','baseline','lambda_1'],'SPOT','#3a8eaa'),
                           (['euclidean_0','euclidean_01','euclidean_1'],'Euclidean','#a76c8a')]:
        x=[mean(n,'true_complement_drift') for n in ns]
        y=[100*mean(n,'teacher_gap_closed') for n in ns]
        ax.plot(x,y,'o-',label=label,color=color)
        for xx,yy,lam in zip(x,y,[0,.1,1]): ax.annotate('λ='+str(lam),(xx,yy),xytext=(4,5),textcoords='offset points',fontsize=8)
    ax.set_xscale('log');ax.set_xlabel('True complement drift (log scale)')
    ax.set_ylabel('Percent of utility gap closed');ax.set_title('Preservation/utility tradeoff, 400 updates');ax.legend(fontsize=8)
    fig.suptitle('Longer training and penalty sweep\n3 paired seeds; error bars show seed standard deviation',fontsize=13)
    fig.savefig(root/'training_and_tradeoff.png',dpi=150);plt.close(fig)

    def fmt(n,m,scale=1,digits=3):
        return f'{scale*mean(n,m):.{digits}f} ± {scale*std(n,m):.{digits}f}'
    lines=['# Focused experiment measurements','',
           'Three paired seeds, 24 conditions per seed. All values are mean ± sample standard deviation, not confidence intervals.',
           '', '| Condition | Utility gap closed (%) | Style TV | True complement drift | Content distance increase | Gradient cosine |',
           '|---|---:|---:|---:|---:|---:|']
    for n in names:
        lines.append('| '+LABELS[n]+' | '+fmt(n,'teacher_gap_closed',100,1)+' | '+fmt(n,'style_tv_from_original',1,4)+
                     ' | '+fmt(n,'true_complement_drift')+' | '+fmt(n,'content_distance_increase')+' | '+fmt(n,'gradient_cosine')+' |')
    lines.extend(['','Raw per-seed data: `raw_metrics.csv`. Aggregates and paired differences from MLP 20k: `summary_metrics.csv`.',
                  'The NLL fields for output-scale conditions describe the underlying trained reward before rescaling.',
                  'Oracle rows use known truth only as a diagnostic control. They are not learned-method results.',''])
    (root/'MEASUREMENTS.md').write_text('\n'.join(lines))
    print(json.dumps({'seeds':protocol['seeds'],'conditions':len(names),'output':str(root)}))


if __name__=='__main__':
    main()
