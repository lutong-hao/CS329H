from pathlib import Path
import base64
import hashlib
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from artifact_followup import ROOT, read

HERE=Path(__file__).resolve().parent
d=json.loads((HERE/'artifact-followup.json').read_text())
graph=json.loads((HERE/'pair-graph-followup.json').read_text())
rows={name:read(ROOT/path/'evaluation.jsonl.gz') for name,path in [('DPO','evaluation-dpo-250'),('OT','reference-ot-250-a6000')]}
gains={name:np.array([[s['adapted_pickscore']-s['original_pickscore'] for s in row['samples']] for row in rr]) for name,rr in rows.items()}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(2,3,figsize=(15,8.4),constrained_layout=True)
colors={'DPO':'#3267ad','OT':'#c36b31'}
all_gains=np.concatenate([x.ravel() for x in gains.values()])
bins=np.linspace(np.floor(all_gains.min()*10)/10,np.ceil(all_gains.max()*10)/10,80)
for name in ['DPO','OT']:
    ax[0,0].hist(gains[name].ravel(),bins=bins,histtype='step',density=True,lw=1.8,label=name,color=colors[name])
ax[0,0].axvline(0,color='black',lw=.7);ax[0,0].legend()
ax[0,0].set(title='Changes mostly cancel',xlabel='Per-image PickScore change',ylabel='Density')
items=[('DPO',d['DPO']['gain']),('OT',d['OT']['gain']),('Base: best of 2',d['DPO']['reranking']['2']['base_vs_random']),('Base: best of 4',d['DPO']['reranking']['4']['base_vs_random'])]
means=[v['mean'] for _,v in items]
err=np.array([[v['mean']-v['ci95'][0],v['ci95'][1]-v['mean']] for _,v in items]).T
ax[0,1].barh(range(4),means,xerr=err,color=['#3267ad','#c36b31','#5d8d6b','#5d8d6b'],capsize=3)
ax[0,1].set(yticks=range(4),yticklabels=[k for k,_ in items],xlabel='Gain over one random baseline image',title='Headroom exists in baseline samples')
g=gains['DPO'];ax[0,2].scatter(g[:,:2].mean(1),g[:,2:].mean(1),s=13,alpha=.6,color=colors['DPO'])
ax[0,2].axhline(0,c='gray',lw=.7);ax[0,2].axvline(0,c='gray',lw=.7)
ax[0,2].set(title='Prompt gains do not repeat across seed halves',xlabel='DPO gain: first two seeds',ylabel='DPO gain: other two seeds')
ax[1,0].scatter([r['transport_improvement'] for r in rows['OT']],gains['OT'].mean(1),s=13,alpha=.6,color=colors['OT'])
ax[1,0].set(title='Reward tracks OT improvement (rank r=0.82)',xlabel='Per-prompt OT improvement',ylabel='Per-prompt PickScore gain')
pred=np.array([r['teacher_axis_predicted_gain'] for r in d['DPO']['geometry_records']])
ax[1,1].scatter(pred.ravel(),g.ravel(),s=9,alpha=.35,color=colors['DPO'])
ax[1,1].plot([-1,1],[-1,1],c='gray',lw=.8)
ax[1,1].set(title='Teacher-fitted metric axis predicts changes',xlabel='Predicted score change',ylabel='Actual DPO score change')
epochs=[1,2,4,8];connected=[100*graph['epochs'][str(e)]['fully_connected_prompt_fraction'] for e in epochs]
ax[1,2].plot(epochs,connected,'o-',color='#5d8d6b',label='New pairs each pass')
ax[1,2].plot(epochs,[0]*4,'--',color='gray',label='Repeat original pairs')
ax[1,2].set(title='Data-design simulation; no model training',xlabel='Passes through teacher images',ylabel='Connected prompt graphs (%)',xticks=epochs,ylim=(-4,104));ax[1,2].legend(fontsize=9)
fig.suptitle('Preference learning: diagnostics from saved artifacts',fontsize=17)
fig.savefig(HERE/'artifact-followup.png',dpi=180)
fig.savefig(HERE/'artifact-followup.pdf')
png=base64.b64encode((HERE/'artifact-followup.png').read_bytes()).decode()
body='''<h1>What the existing artifacts tell us</h1>
<p>CPU analysis of the final DPO and OT adapters’ saved evaluations: 200 development prompts, four identical seeds per prompt, matched A6000 hardware. The baseline scores match exactly across all 800 samples. No adapter weights or paid cloud compute were used.</p>
<h2>Conclusions supported by the records</h2>
<ol><li><b>The adapters changed outputs, but improvements and regressions mostly cancel.</b> DPO’s mean absolute score change is 0.114, against a net +0.01382. OT is 0.122 versus +0.01254. DPO improves 51.375% of samples. This is inconsistent with an entirely inactive adapter in the saved evaluations; it does not verify its present loading path.</li>
<li><b>The small effect is not a score ceiling.</b> The teacher–baseline gap is 3.399; DPO closes 0.407% and OT 0.369%. Baseline best-of-two reranking gives +0.356 [0.325, 0.388], and best-of-four +0.674 [0.610, 0.741]. Reranking uses extra inference and the same scorer as the reported outcome, so it is a reward headroom control, not independent human-quality validation.</li>
<li><b>The saved evaluation geometry contains reward information.</b> Per-prompt OT improvement and reward gain have Spearman correlations 0.80 (DPO) and 0.82 (OT). A one-dimensional axis fitted only to teacher rewards predicts the sign of generated-student score changes 83.75% (DPO) and 82.75% (OT) of the time. Correlation of predicted and actual sample changes is 0.84–0.85. The metric is imperfect: mean within-teacher fit R² is 0.70. This does not validate training-time gradients or establish causality.</li>
<li><b>Four seeds do not support reliable prompt-specific diagnoses.</b> DPO prompt gains correlate −0.096 between the first and second seed halves, with 48.5% sign agreement. OT is similarly unstable. This does not establish that true prompt effects are zero; four samples cannot resolve them. Avoid choosing “good prompt categories” from these results.</li>
<li><b>Pair diversity deserves an ablation alongside longer exposure.</b> Original DPO uses one cover-pair pass: roughly 14.8 disconnected comparison groups per prompt. In a deterministic resampling experiment on all 1,000 training banks, four passes with new pairs connect 100% of prompt graphs. Repeating the original pairs never connects them. Neural parameters couple images, so this graph result is not proof that diffusion DPO is unidentifiable or that re-pairing improves images.</li></ol>
<h2>What to test next</h2>
<p><b>First, real-model fitting controls:</b> identical fresh adapters, a small repeated pair panel, fixed versus fresh diffusion corruptions, original learning rate versus a modest increase. Measure loss on both fitted and fresh corruptions, frozen-reference drift, and generated-image reward. The prepared GPU control can run without the old weights.</p>
<p><b>Then isolate data exposure and pair coverage:</b> equal-budget four-pass runs with original pairs versus newly shuffled pairs each pass. Keep prompts, total pair presentations, optimizer, and initialization fixed. Separately compare teacher-only preferences with mixed teacher/student and student/student pairs, using real scores to set labels.</p>
<p><b>For OT:</b> compare the full objective with its mean-matching term and with direct PickScore optimization using the same fresh generations. Measure actual parameter-gradient alignment and held-out generated rewards. These saved endpoints cannot supply the generator Jacobian or Adam update direction.</p>
<p><b>Evaluation:</b> use 32 prompts × 4 seeds only to screen large failures. The estimated DPO standard error for that panel is 0.0166, larger than the observed 0.0138 gain. A planning calculation for this effect gives roughly 363 prompts × 4 seeds or 182 × 8 for 80% power, but it uses a noisy observed effect, a boundary-truncated variance estimate, and one training seed. It is not a guaranteed sample-size prescription. Confirm promising choices on independent prompts and training seeds.</p>
<h2>Robustness and limits</h2>
<p>DPO’s positive mean remains small after symmetric trimming: +0.0074 after dropping the lowest and highest 10% of prompt gains. Dropping only the ten best prompts yields +0.00091; that is an intentionally biased sensitivity check, not a replacement effect estimate. Full-sample DPO CI from this 10,000-resample prompt bootstrap is [0.00145, 0.02597]; the published 2,000-resample result is [0.00119, 0.02588]. Neither accounts for variation across trained adapters.</p>
<p>DPO and OT sample gains correlate only 0.36 and disagree in sign on 40% of samples. Their similar means do not establish the same underlying failure. No strong mean feature-diversity collapse is evident in either method, but the available metrics are not a visual-quality audit.</p>
<p>Metric coordinates were recovered from complete pairwise distances, with numerical reconstruction checks. They are not recovered pixels, original feature vectors, model parameters, or optimizer gradients. The separate 6.9 GB image/geometry archive and trained weights were not available locally. Development prompts were already reused; all findings are exploratory.</p>
<p>Reproduce with <code>artifact_followup.py</code>, <code>pair_graph_followup.py</code>, and <code>build_artifact_followup.py</code>. Raw source hashes and per-prompt results are in <code>artifact-followup.json</code>. Mathematical controls are in <code>test_artifact_followup.py</code>.</p>'''
doc='<!doctype html><html><meta charset="utf-8"><title>Preference-learning artifact diagnostics</title><style>body{max-width:1080px;margin:40px auto;padding:0 24px;font:17px/1.6 system-ui;color:#233044}h1,h2{line-height:1.25}li{margin:14px 0}img{width:100%}code{font-size:.88em}</style>'+body+f'<img src="data:image/png;base64,{png}" alt="Six diagnostic plots comparing saved DPO and OT evaluations"></html>'
(HERE/'artifact-followup.html').write_text(doc)
names=['artifact_followup.py','pair_graph_followup.py','build_artifact_followup.py','test_artifact_followup.py','artifact-followup.json','pair-graph-followup.json','artifact-followup.png','artifact-followup.pdf','artifact-followup.html']
(HERE/'artifact-followup-manifest.json').write_text(json.dumps({n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names},indent=2)+'\n')
print(HERE/'artifact-followup.html')
