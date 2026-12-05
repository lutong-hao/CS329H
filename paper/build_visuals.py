"""Reproduce report visuals from saved numerical outputs and unaltered images."""
from pathlib import Path
import hashlib
import json
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
RUN = REPO / 'output/preference/semantic-expanded/run/full'
PICK = REPO / 'output/preference/semantic-expanded/pickscore/subspace/analysis.json'
CONF = REPO / 'output/preference/semantic-expanded/uncertainty/confidence-bounds.json'
read = lambda p: json.loads(p.read_text())
sub = read(PICK)
unc = read(CONF)
concepts = read(RUN / 'associations.json')['concepts']
arrays = np.load(RUN / 'image-scores.npz', allow_pickle=False)
records = [json.loads(l) for l in (RUN / 'validation-rows.jsonl').read_text().splitlines()]
examples = read(RUN / 'examples.json')

# Paired differences, not differences between independently bootstrapped bounds.
contrast = [unc['models']['scratch-lr3e-5']['r2_concept_gain_over_random']]
contrast += [sub['conditions'][k]['regression']['PickScore']['concept_gain_over_random']
             for k in ['full', '64', '128']]
labels = ['SigLIP scratch\nfull shared space', 'PickScore\nfull shared space',
          'PickScore\nrank 64', 'PickScore\nrank 128']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
fig = plt.figure(figsize=(7.6, 4.4), facecolor='white')
ax = fig.add_axes([.19, .19, .30, .66])
ax.axvline(0, color='#707b84', lw=1, linestyle='--', zorder=0)
values = np.array([c['estimate'] for c in contrast])
bounds = np.array([c['ci95'] for c in contrast])
y = np.arange(4)[::-1]
ax.errorbar(values, y, xerr=np.vstack([values-bounds[:,0],bounds[:,1]-values]),
            fmt='o', color='#236b86', ecolor='#236b86', capsize=3, ms=5, lw=1.5)
ax.set(yticks=y, yticklabels=labels, ylim=(-.45,3.5), xlim=(-.08,.14),
       xticks=[-.05,0,.05,.10], xlabel=r'Concept $R^2$ minus random $R^2$')
ax.tick_params(axis='y', length=0, pad=7)
ax.grid(axis='x', alpha=.15)
ax.set_axisbelow(True)
fig.text(.025,.96,'(a) Do named concepts beat random axes?',fontsize=10.5,weight='bold',va='top')
fig.text(.55,.96,'(b) Images ordered by direction score',fontsize=10.5,weight='bold',va='top')

evidence=[]
for row,(selection_id,concept,title) in enumerate([
    (15,'color_saturation','Color saturation'), (13,'photorealism','Photorealism')]):
    item=next(e for e in examples if e['selection_id']==selection_id)
    idx=item['validation_index']; rec=records[idx]
    assert rec['pair_id']==item['pair_id'] and rec['images']==item['image_keys']
    assert rec['prompt']==item['prompt'] and not rec['explanation_fit']
    assert arrays['prompt_ids'][idx]==item['prompt']
    scores=arrays['semantic'][idx,:,concepts.index(concept)]
    assert abs((scores[0]-scores[1])-item['largest_concept_gaps'][concept])<1e-12
    order=np.argsort(scores)
    top=.89 if row==0 else .465
    fig.text(.55,top,title+'  (lower → higher)',fontsize=9.7,weight='bold',va='top')
    info={'selection_id':selection_id,'concept':concept,'prompt':item['prompt'],
          'pair_id':item['pair_id'],'original_validation_index':idx,
          'space':'unit SigLIP pooled shared embedding',
          'formula':'s_a(image) = normalized_pooled_image_embedding dot normalized_mean_text_difference',
          'selection':'Selected from archived large-absolute-gap examples, then visually reviewed for this report; not representative.',
          'original_human_preferred_side':item['human_preferred_side'],'ordered_images':[]}
    for col,side in enumerate(order):
        src=RUN/item['images'][int(side)]
        dst=OUT/'examples'/f'{concept}-{col}.jpg'
        shutil.copyfile(src,dst)
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        assert sha(src)==sha(dst)
        box=fig.add_axes([.55+col*.225,top-.365,.205,.33])
        box.imshow(Image.open(dst));box.set_axis_off()
        box.text(.5,-.035,f'$s_a={scores[side]:+.3f}$',ha='center',va='top',transform=box.transAxes,fontsize=9)
        info['ordered_images'].append({'file':str(dst.relative_to(OUT)),
                                      'source':str(src.relative_to(REPO)),
                                      'original_side':int(side),'score':float(scores[side]),
                                      'sha256':sha(src)})
    evidence.append(info)
for ext in ['png','pdf']:
    fig.savefig(OUT/'plots'/f'semantic_evidence.{ext}',dpi=250)
plt.close(fig)

# Export the actual numbers behind the forest plot and example ordering.
readout={'concept_minus_random':dict(zip(labels,contrast)),'image_examples':evidence,
         'bootstrap_draws':2500,'source_json':[str(PICK.relative_to(REPO)),str(CONF.relative_to(REPO))],
         'limits':'Intervals condition on checkpoints, concept bank, fitted regression and subspace; no causal image edits or preference guarantee.'}
(OUT/'visual_evidence.json').write_text(json.dumps(readout,indent=2)+'\n')

# Retained-energy table: differing coordinate/split protocols are explicit.
small=read(REPO/'output/preference/attention-geometry/2048-anchors/report.json')
large=read(REPO/'output/preference/large-frozen-v1/geometry-step700/report.json')
hpd=read(REPO/'output/preference/hpdv3-geometry/results/pickscore-pooled/report.json')
rows=[]
for name,nfit,neval,obj in [('SigLIP 3.16M, patch tokens',1024,1024,small),
                           ('SigLIP 55.77M, patch tokens',1024,1024,large),
                           ('PickScore pooled, HPDv3',256,256,hpd)]:
    rho=obj['cross_anchor_subspace_check']['captured_energy']
    rows.append((name,nfit,neval,100*rho['64'],100*rho['128']))
body=r'''\begin{table}[htbp]
\centering\small
\caption{\textbf{Reward-gradient energy retained on disjoint prompts.}
Intervals for PickScore/Pick-a-Pic use 2,500 prompt-bootstrap draws with
the fitted basis fixed. Rows use different coordinates and anchor protocols;
they do not rank preference-prediction accuracy.}
\label{tab:subspace-coverage}
\begin{tabular}{@{}lrrr@{}}
\toprule
Reward model / coordinates & Fit/eval. images & $k=64$ (\%) & $k=128$ (\%) \\
\midrule
PickScore pooled, Pick-a-Pic & 2,060/884 & 77.99 & 83.41 \\
\quad 95\% interval & & [77.17, 78.75] & [82.78, 83.99] \\
'''
for name,nfit,neval,r64,r128 in rows:
    body+=f'{name} & {nfit:,}/{neval:,} & {r64:.1f} & {r128:.1f} '+r'\\'+'\n'
body+='\\bottomrule\n\\end{tabular}\n\\end{table}\n'
(OUT/'subspace_table.tex').write_text(body)
print('Wrote semantic figure, subspace table, and verified example provenance.')
