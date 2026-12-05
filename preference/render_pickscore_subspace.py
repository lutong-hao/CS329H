"""Render the completed 64/128-dimensional reward-subspace experiment."""
import argparse,json,html
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def fmt(x):
    return f"{x['estimate']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();out=a.folder
    r=json.loads((out/'analysis.json').read_text());assert r['status']=='completed'
    keys=['full','64','128'];labels=['Full shared space','Top 64 of H','Top 128 of H'];names=r['models'];conds=r['conditions'];concepts=r['concepts']
    fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
    for ax,key,label in zip(axes,keys,labels):
        for j,(tag,color) in enumerate([('40 concepts','#14877f'),('40 random directions','#bc8439')]):
            points=np.array([conds[key]['regression'][n]['r2']['estimate'][j+1] for n in names])
            ci=np.array([conds[key]['regression'][n]['r2']['ci95'][j+1] for n in names]);xx=np.arange(4)+(j-.5)*.34
            ax.bar(xx,points,.34,label=tag,color=color);ax.vlines(xx,ci[:,0],ci[:,1],color='#333')
        ax.set_xticks(range(4),names,rotation=30,ha='right');ax.set_title(label);ax.axhline(0,color='#555',lw=.5)
    axes[0].set_ylabel('Held-prompt reward-margin R²');axes[-1].legend(fontsize=9)
    fig.suptitle('Do named concepts outperform random directions inside the reward subspace?',fontsize=14)
    fig.text(.02,.02,'All designs include native SigLIP. Same 40 concepts and 442 evaluation prompts; H fitted on 1,030 separate prompts.',fontsize=9)
    fig.tight_layout(rect=[0,.05,1,.94]);fig.savefig(out/'regression.png',dpi=170);fig.savefig(out/'regression.pdf');plt.close(fig)
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.5))
    for i,key in enumerate(keys[1:]):
        g=conds[key]['geometry'];held=g['held_gradient_energy_captured'];ax.bar(i-.15,g['fit_gradient_energy_captured']*100,.3,color='#8a9bac',label='Fit gradients' if i==0 else None)
        ax.bar(i+.15,held['estimate']*100,.3,color='#14877f',label='Evaluation gradients' if i==0 else None);ax.vlines(i+.15,*np.array(held['ci95'])*100,color='black')
        s=r['split_half_basis_stability'][key]['mean_squared_principal_cosine'];bx.bar(i,s,color='#bc8439');bx.text(i,s+.02,f'{s:.3f}',ha='center')
    ax.set_xticks([0,1],['64 dimensions','128 dimensions']);ax.set_ylim(0,105);ax.set_ylabel('Reward-gradient energy captured (%)');ax.legend(fontsize=9);ax.set_title('Does the fitted subspace transfer?')
    bx.set_xticks([0,1],['64 dimensions','128 dimensions']);bx.set_ylim(0,1.1);bx.set_ylabel('Mean squared principal-angle cosine');bx.set_title('Agreement between independent fit-prompt halves')
    fig.tight_layout();fig.savefig(out/'subspace-quality.png',dpi=160);fig.savefig(out/'subspace-quality.pdf');plt.close(fig)
    xx=np.arange(len(concepts));fig,ax=plt.subplots(figsize=(12,12));ordering=np.argsort([v['across_wording_mean_cosine'] for v in conds['full']['wording_agreement']])
    for key,label,color in zip(keys,labels,['#8a9bac','#14877f','#bc8439']):
        vals=np.array([v['across_wording_mean_cosine'] for v in conds[key]['wording_agreement']]);ax.scatter(vals[ordering],xx,label=label,color=color,s=22)
    ax.axvline(0,color='#555',lw=.7);ax.set_yticks(xx,[concepts[i].replace('_',' ') for i in ordering],fontsize=9);ax.set_xlabel('Mean cosine across wording families');ax.legend();ax.set_title('Does restricting to the reward subspace make language directions agree?')
    fig.tight_layout();fig.savefig(out/'wording.png',dpi=160);fig.savefig(out/'wording.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,11),sharey=True)
    ordering=np.argsort(conds['full']['geometry']['sensitivity']['estimate'])
    for ax,key,label in zip(axes,keys,labels):
        geom=conds[key]['geometry'];baseline=geom['isotropic_expectation']
        values=np.array(geom['sensitivity']['estimate'])[ordering]/baseline;ci=np.array(geom['sensitivity']['ci95'])[ordering]/baseline
        ax.hlines(range(40),ci[:,0],ci[:,1],color='#9caaa9');ax.scatter(values,range(40),color='#14877f',s=18);ax.axvline(1,color='#b98340',ls='--')
        ax.set_title(label if key!='full' else 'Full pooled space');ax.set_xlabel('Sensitivity / isotropic expectation');ax.set_yticks(range(40),[concepts[i].replace('_',' ') for i in ordering],fontsize=8)
    fig.suptitle('Local concept sensitivity within the actual pooled-coordinate subspace',fontsize=14)
    fig.text(.02,.015,'95% prompt-bootstrap intervals; unit projected local directions. Dashed line: mean squared sensitivity of isotropic unit directions.',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,.96]);fig.savefig(out/'local-sensitivity.png',dpi=160);fig.savefig(out/'local-sensitivity.pdf');plt.close(fig)
    rows='';energyrows='';conceptrows='';changes=''
    for key,label in zip(keys,labels):
        for name in names:
            z=conds[key]['regression'][name];rows+=f'<tr><td>{label}</td><td>{name}</td><td>{fmt(dict(estimate=z["r2"]["estimate"][1],ci95=z["r2"]["ci95"][1]))}</td><td>{fmt(dict(estimate=z["r2"]["estimate"][2],ci95=z["r2"]["ci95"][2]))}</td><td>{fmt(z["concept_gain_over_random"])}</td></tr>'
        if key!='full':
            g=conds[key]['geometry'];energyrows+=f'<tr><td>{key}</td><td>{100*g["fit_gradient_energy_captured"]:.2f}%</td><td>{fmt(g["held_gradient_energy_captured"])}</td></tr>'
            for name in names:
                z=conds[key]['paired_changes_from_full'][name];changes+=f'<tr><td>{key}</td><td>{name}</td><td>{fmt(z["concept_r2"])}</td><td>{fmt(z["concept_minus_random_gain"])}</td></tr>'
    for i,c in enumerate(concepts):
        row=f'<tr><td>{c.replace("_"," ")}</td>'
        for key in keys:row+=f'<td>{conds[key]["wording_agreement"][i]["across_wording_mean_cosine"]:.3f}</td>'
        for key in keys[1:]:row+=f'<td>{100*conds[key]["concept_shared_norm_squared_retained"][i]:.1f}%</td>'
        conceptrows+=row+'</tr>'
    significant=[]
    for key in keys[1:]:
        for name in names[:3]:
            s=conds[key]['advantage_correlations'][name]['simultaneous_240_ci95'];significant.append((key,name,[concepts[i] for i,(lo,hi) in enumerate(s) if lo>0 or hi<0]))
    sigtext='; '.join(f'{key}D / {name}: '+(', '.join(cs) if cs else 'none') for key,name,cs in significant)
    randomtext='; '.join(f'{key}: {np.min(np.array(conds[key]["additional_random_r2"])[:,3]):.3f}–{np.max(np.array(conds[key]["additional_random_r2"])[:,3]):.3f}' for key in keys)
    limitations=''.join('<li>'+html.escape(t)+'</li>' for t in r['limitations'])
    doc=f'''<!doctype html><html><head><meta charset="utf-8"><title>64 and 128 reward-sensitive dimensions</title><style>body{{font:16px/1.55 system-ui;max-width:1150px;margin:30px auto;padding:20px;color:#182027}}img{{max-width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,td:nth-child(2){{text-align:left}}.note{{background:#f2eee5;padding:18px}}code{{font-size:14px}}</style></head><body>
<a href="../report.html">Back to the PickScore comparison</a><h1>64 and 128 reward-sensitive dimensions</h1>
<p>Same 6,000 image pairs, 40 concepts, 24 contrasting descriptions per concept, and frozen reward models. Both ranks are reported; neither is selected using evaluation results.</p>
<p class="note"><b>40 concepts and 64/128 dimensions mean different things.</b> Forty is the size of the named concept bank. The subspace dimensions come from the leading eigenvectors of PickScore’s reward-gradient second moment H. A 40-direction bank cannot span either subspace. Concepts and random controls each get 40 directions inside the same space.</p>
<p class="note"><b>Result:</b> Restricting to H improves concept-based prediction of PickScore rewards, especially at 64 dimensions, but does not establish superiority over random directions. PickScore concept R² is 0.456 → 0.540 (64D) / 0.503 (128D); seed-329 random controls give 0.462 → 0.559 / 0.490. Both concept-minus-random confidence intervals include zero. No concept association with teacher correctness advantage survives the joint 240-test bands. Photorealism and text wording agreement improve; depth/perspective remains inconsistent.</p><h2>What was computed</h2><p>PickScore’s H is estimated in its actual 1,280-dimensional pooled image coordinates, using {r['fit_gradient_anchors']:,} anchors from {r['fit_prompts']:,} fit prompts. Its leading 64/128 eigenvectors form U. Evaluation uses {r['evaluation_gradient_anchors']} anchors from {r['evaluation_prompts']} separate prompts. H is uncentered, with raw reward gradients.</p>
<p>Text directions live in 1,024-dimensional shared image/text coordinates. For the same image-pair experiment we transport the subspace through PickScore’s learned visual projection W: <code>Q = orth(WU)</code>, then use <code>(z_left − z_right) Q normalize(t_a Q)</code>. We normalize projected concept directions but do not renormalize projected images. This mapping retains the transported span, not the pooled eigenvalue metric. Local sensitivity is evaluated directly in the original pooled space using <code>normalize(UUᵀ grad(s_a))</code>.</p>
<p><b>Student models are reward targets in this common teacher subspace.</b> This experiment does not estimate their separate token-space H matrices. Original model scores, accuracies, and teacher-correct/student-wrong examples are unchanged.</p>
<h2>Concepts versus random directions</h2><img src="regression.png" alt="Reward-margin prediction across full, 64 and 128 dimensions"><p>R² predicts actual reward margins on the unchanged 442 evaluation prompts. All regressions include native SigLIP; scaling and ridge fits use fit prompts only. Brackets are paired 95% whole-prompt bootstrap intervals with the subspace fixed.</p><table><tr><th>Space</th><th>Reward target</th><th>+ 40 concepts R²</th><th>+ 40 random R² (seed 329)</th><th>Concept − random</th></tr>{rows}</table>
<p>Twenty additional random bases: PickScore R² ranges {randomtext}. Ranges measure random-basis variability, not confidence intervals.</p>
<h2>Did the subspace change the conclusion?</h2><p>Positive values below indicate improvement relative to full shared space. The final column tests whether concepts became more competitive against the same-budget random control, rather than merely becoming better reward predictors.</p><table><tr><th>Rank</th><th>Target</th><th>Change in concept R²</th><th>Change in concept-minus-random gain</th></tr>{changes}</table>
<h2>Do particular concepts track teacher advantage?</h2><p>Concept readouts are oriented human-preferred minus rejected image and correlated with teacher correctness minus student correctness. Associations whose approximate simultaneous 95% bands exclude zero across all 240 tests (40 concepts × 3 students × 2 ranks): {sigtext}. These are associations, not causal attributions.</p>
<h2>Subspace quality and local sensitivity</h2><img src="subspace-quality.png" alt="Gradient energy retained and split-half basis stability"><table><tr><th>Rank</th><th>Fit gradient energy</th><th>Evaluation energy fraction [95% CI]</th></tr>{energyrows}</table>
<p>Local sensitivity remains concentrated along some named probes even inside H: reflection consistency is about 15.5× / 22.5× the isotropic expectation at 64D / 128D; contrast is 13.5× / 15.6×. Photorealism is 0.82× / 1.48×. These are squared local responses, without a preference sign; high sensitivity does not establish that a concept explains teacher correctness.</p><img src="local-sensitivity.png" alt="Local concept sensitivity against subspace-matched isotropic directions"><p>Per-concept local squared sensitivity, retained local-direction norm, confidence bounds, and isotropic random controls are in <a href="analysis.json">analysis.json</a>. Sensitivity after renormalization can rise simply because the projection discards insensitive components. It is therefore accompanied by retained-norm measurements and subspace-matched random controls. Bootstrap bounds condition on the fitted basis; the split-half check is a separate stability diagnostic.</p>
<h2>Do the contrast descriptions agree more?</h2><img src="wording.png" alt="Across-wording cosine agreement by concept and subspace"><p>Project the original positive-minus-negative differences before averaging. Angular resampling diagnostics retain the three-wording by eight-scene structure. Agreement measures direction consistency, not concept validity.</p><table><tr><th>Concept</th><th>Full cosine</th><th>64D cosine</th><th>128D cosine</th><th>64D axis norm² retained</th><th>128D axis norm² retained</th></tr>{conceptrows}</table>
<h2>Examples and reproducibility</h2><p>The <a href="../report.html#examples">23 inspected examples</a> remain the same because no reward model was modified. The <a href="subspace-arrays.npz">saved bases and pair readouts</a> allow tracing projected concept values for each pair. <a href="inputs-provenance.json">Input hashes</a> · <a href="execution.json">Execution receipt</a> · <a href="verification.json">Numerical checks</a>.</p><ul>{limitations}</ul></body></html>'''
    (out/'report.html').write_text(doc);print(out/'report.html')

if __name__=='__main__':main()
