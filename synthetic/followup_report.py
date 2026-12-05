from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',default='results/focused');args=p.parse_args()
    root=Path(args.directory)
    protocol=json.loads((root/'seed0/protocol.json').read_text())['protocol']
    seeds=protocol['seeds']
    general=[]
    coverage=[]
    for s in seeds:
        general.extend(json.loads((root/f'generalization/seed{s}.json').read_text())['rows'])
        main_rows=json.loads((root/f'seed{s}/summary.json').read_text())['results']
        extra=json.loads((root/f'context_coverage/seed{s}/summary.json').read_text())['results']
        for label,old,new in [('MLP','steps_1200','mlp_256'),('Oracle','oracle_1200','oracle_256')]:
            a=next(r for r in main_rows if r['name']==old)
            b=next(r for r in extra if r['name']==new)
            for key in ['true_utility','content_distance_to_catalog']:
                assert abs(a['original'][key]-b['original'][key])<1e-6
                assert abs(a['teacher'][key]-b['teacher'][key])<1e-6
            for count,r in [(64,a),(256,b)]:
                coverage.append({'seed':s,'reward':label,'adaptation_contexts':count,
                    **{m:r['metrics'][m] for m in ['teacher_gap_closed','utility_w2_squared','true_complement_drift',
                                                  'content_distance_increase','content_tangent_drift']}})
    write_csv(root/'generalization/metrics.csv',general)
    write_csv(root/'context_coverage/metrics.csv',coverage)
    def stats(values):
        return float(np.mean(values)),float(np.std(values,ddof=1))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(13,8),constrained_layout=True)
    heads=[('MLP','baseline','steps_1200'),('Learned bilinear','bilinear','bilinear_1200'),('Oracle diagnostic','oracle_400','oracle_1200')]
    for col,(label,early,late) in enumerate(heads):
        for split,color in [('train','#3a8eaa'),('test','#c87c52')]:
            for row,metric,title in [(0,'utility_w2_squared','Teacher utility mismatch'),(1,'content_distance_to_catalog','Increase in content prototype distance')]:
                means,errors=[],[]
                for name in [early,late]:
                    values=[]
                    for s in seeds:
                        v=next(r for r in general if r['condition']==name and r['seed']==s and r['split']==split)[metric]
                        if row==1:
                            v-=next(r for r in general if r['condition']=='original' and r['seed']==s and r['split']==split)[metric]
                        values.append(v)
                    m,sd=stats(values);means.append(m);errors.append(sd)
                ax=axes[row,col]
                ax.errorbar([400,1200],means,yerr=errors,marker='o',capsize=3,label=split,color=color)
                ax.set_title(label+'\n'+title);ax.set_xlabel('Adaptation updates')
                ax.set_ylabel('Mean squared distance');ax.legend(fontsize=8)
                ax.axhline(0,color='#999999',lw=.5)
    fig.suptitle('Fresh teacher samples: seen versus held-out contexts\nThree seeds, 256 samples/context; means ± seed standard deviation',fontsize=13)
    fig.savefig(root/'generalization/results.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4.6),constrained_layout=True)
    groups=[('MLP',64),('MLP',256),('Oracle',64),('Oracle',256)]
    summary=[]
    for ax,metric,title,scale in zip(axes,
        ['teacher_gap_closed','utility_w2_squared','content_distance_increase'],
        ['Teacher utility gap closed','Held-out teacher utility mismatch','Increase in content prototype distance'],[100,1,1]):
        means,errors=[],[]
        for label,count in groups:
            mean,sd=stats([r[metric] for r in coverage if r['reward']==label and r['adaptation_contexts']==count])
            means.append(mean*scale);errors.append(sd*scale)
            summary.append({'reward':label,'adaptation_contexts':count,'metric':metric,'mean':mean,'std':sd})
        ax.bar(np.arange(4),means,yerr=errors,capsize=4,color=['#88b8c9','#3a8eaa','#dfba86','#c98c35'])
        ax.set_xticks(np.arange(4),[f'{label}, {count} contexts' for label,count in groups],rotation=30,ha='right')
        ax.set_title(title);ax.set_ylabel('Percent' if scale==100 else 'Mean squared distance')
        ax.axhline(0,color='#999999',lw=.5)
    fig.suptitle('Adaptation context coverage: 64 → 256\nSame models, reward and 1,200 updates; three paired seeds',fontsize=13)
    fig.savefig(root/'context_coverage/results.png',dpi=150);plt.close(fig)
    write_csv(root/'context_coverage/summary.csv',summary)
    lines=['# Follow-up diagnostics','',
           'These checks were added after the primary suite exposed a seen/held-out context mismatch. All three seeds and fixed endpoints are included.',
           '', '## Context coverage at 1,200 updates','',
           '| Reward | Adaptation contexts | Gap closed (%) | Utility W2² | Content distance increase |',
           '|---|---:|---:|---:|---:|']
    for label,count in groups:
        vals=[]
        for m,scale,digits in [('teacher_gap_closed',100,1),('utility_w2_squared',1,3),('content_distance_increase',1,3)]:
            v=next(r for r in summary if r['reward']==label and r['adaptation_contexts']==count and r['metric']==m)
            vals.append(f'{v["mean"]*scale:.{digits}f} ± {v["std"]*scale:.{digits}f}')
        lines.append('| '+label+' | '+str(count)+' | '+' | '.join(vals)+' |')
    lines+=['','The extra 192 contexts are newly sampled and exclude validation/test contexts. Only adaptation data and its anchor/teacher banks expand; reward training and generator pretraining stay fixed. For the learned reward, recomputing geometry on the expanded anchor set is part of the intervention.',
            '', '## Fresh-sample generalization check','',
            'Uses 256 new teacher/student samples per context. Raw CSV includes teacher-versus-independent-teacher sampling error and the squared error of context-specific mean scores. No checkpoint is selected using this check.','']
    (root/'FOLLOWUP_MEASUREMENTS.md').write_text('\n'.join(lines))
    print('Wrote follow-up reports; identical original/teacher evaluation references verified.')


if __name__=='__main__':
    main()
