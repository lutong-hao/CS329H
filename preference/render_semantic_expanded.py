"""Render downloaded semantic-analysis artifacts without loading model checkpoints."""
import argparse
import html
import json
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    def read(name):
        return json.loads((a.run/name).read_text())
    assoc = read('associations.json'); geo = read('local-geometry.json')
    sem = read('siglip-concepts.json'); examples = read('examples.json')
    names = assoc['concepts']; models = list(assoc['models'])
    labels = ['Continuation', 'Scratch', 'Regularized']
    uncertainty_path=a.out/'uncertainty/confidence-bounds.json'
    uncertainty=json.loads(uncertainty_path.read_text()) if uncertainty_path.exists() else None
    from render_semantic_uncertainty import render_section
    uncertainty_section=render_section(a.out)
    comparison_path=a.out/'head-comparison/report-section.html'
    comparison_section=comparison_path.read_text() if comparison_path.exists() else ''
    teacher_path=a.out/'pickscore/report-section.html'
    teacher_section=teacher_path.read_text() if teacher_path.exists() else ''
    execution_note=''
    if (a.out/'execution.json').exists():
        execution=json.loads((a.out/'execution.json').read_text())
        if execution.get('status')=='completed_and_vm_stopped':
            execution_note='<p>Cloud execution completed successfully and shutdown was verified. The confidence and direction-agreement extension was computed locally from saved artifacts; no VM restart was needed. Execution receipts are retained in <a href="execution.json">execution.json</a>.</p>'
            if teacher_section:
                execution_note='<p>The original three-head study completed with shutdown verified; its uncertainty extension ran locally. The later PickScore evaluation reused an already-running VM and leaves it available for another job at the user’s request. See the <a href="execution.json">original receipt</a> and <a href="pickscore/execution.json">PickScore execution receipt</a>.</p>'
    display = [n.replace('_', ' ').capitalize() for n in names]
    corr = np.array([assoc['models'][m]['heldout_learned_correlation'] for m in models]).T
    strength = np.mean(abs(corr), axis=1)
    order = np.argsort(strength)[::-1]
    fig, (ax, stab) = plt.subplots(1, 2, figsize=(10, 13), gridspec_kw={'width_ratios':[3, 1]}, sharey=True)
    bound = max(abs(corr).max(), .1)
    im = ax.imshow(corr[order], cmap='RdBu_r', vmin=-bound, vmax=bound, aspect='auto')
    ax.set_xticks(range(3), labels); ax.set_yticks(range(len(names)), np.array(display)[order])
    for y, row in enumerate(corr[order]):
        for x, val in enumerate(row):
            mark=''
            if uncertainty:
                ci=uncertainty['models'][models[x]]['heldout_learned_correlation']['simultaneous_ci95'][order[y]]
                if ci[0]>0 or ci[1]<0:mark='*'
            ax.text(x, y, f'{val:.2f}{mark}', ha='center', va='center', fontsize=8, color='white' if abs(val) > bound*.65 else '#222')
    ax.set_title('Learned branch vs. image concept gaps\nPearson r on held-out explanatory prompts', fontsize=11)
    stability = np.array([s['minimum'] for s in sem['stability']])
    stab.barh(range(len(names)), stability[order], color=['#558b87' if v>=.4 else '#bf845a' for v in stability[order]])
    stab.set_xlim(min(-.2, stability.min()-.02), 1); stab.set_title('Wording stability\nminimum cosine', fontsize=11)
    stab.tick_params(axis='y', left=False); stab.grid(axis='x', alpha=.2)
    fig.colorbar(im, ax=ax, fraction=.025, pad=.03, label='Prompt-balanced correlation')
    fig.suptitle('40 semantic probes across three trained reward heads', fontsize=16)
    fig.text(.02, .015, '* Approx. simultaneous 95% band excludes zero across 40 concepts within a head. Conditional on the bank; proxies remain unvalidated.' if uncertainty else 'Positive axis orientation is not necessarily better. Exploratory validation analysis; correlated, unvalidated concept proxies.', fontsize=9)
    fig.subplots_adjust(left=.31, right=.97, top=.91, bottom=.06, wspace=.35)
    fig.savefig(a.out/'concept-associations.png', dpi=180); fig.savefig(a.out/'concept-associations.pdf'); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    keys = ['native_only', 'native_plus_concepts', 'native_plus_random']
    colors = ['#a5b1bd', '#168b82', '#c18b44']
    for j, key in enumerate(keys):
        vals = [assoc['models'][m]['explanatory_regression']['heldout_r2'][key] for m in models]
        legend=key.replace('_', ' ')
        if uncertainty:
            vals=[uncertainty['models'][m]['r2']['estimate'][j] for m in models]
            ci=np.array([uncertainty['models'][m]['r2']['ci95'][j] for m in models])
            axes[0].vlines(np.arange(3)+(j-1)*.24,ci[:,0],ci[:,1],color='#333',lw=1.5,zorder=4)
            if j==2:legend='native + random (seed 329)'
        elif key=='native_plus_random' and (a.run/'random-subspace-robustness.json').exists():
            random=read('random-subspace-robustness.json')['models']
            vals=[random[m]['random_r2_mean'] for m in models]
            errors=np.array([[vals[i]-random[m]['random_r2_min'],random[m]['random_r2_max']-vals[i]] for i,m in enumerate(models)]).T
            axes[0].errorbar(np.arange(3)+(j-1)*.24,vals,yerr=errors,fmt='none',color='#5f441e',capsize=3,zorder=4)
            legend='native + random (20-seed mean/range)'
        bars = axes[0].bar(np.arange(3)+(j-1)*.24, vals, .23, color=colors[j], label=legend)
        axes[0].bar_label(bars, fmt='%.2f', fontsize=8)
    axes[0].set_xticks(range(3), labels); axes[0].set_ylabel('Held-out R² of full reward margin')
    axes[0].legend(fontsize=8); axes[0].set_title('Do named concepts add explanatory value?')
    g = geo['models'][models[1]]
    ix = np.argsort(g['learned_sensitivity'])[-12:]
    axes[1].barh(np.arange(12), np.array(g['learned_sensitivity'])[ix], color='#168b82')
    if uncertainty:
        ci=np.array(uncertainty['models'][models[1]]['geometry']['learned']['ci95'])[ix]
        axes[1].hlines(np.arange(12),ci[:,0],ci[:,1],color='#333',lw=1.5)
    axes[1].set_yticks(range(12), np.array(display)[ix], fontsize=9)
    axes[1].set_xlabel('Mean squared directional derivative')
    axes[1].set_title('Scratch head: strongest local learned probes')
    fig.suptitle('Explanation and local sensitivity measure different things', fontsize=15)
    fig.text(.02, .015, 'Whiskers: 95% prompt-cluster bootstrap intervals (fixed bank and fits). Local gradients act on features, not actual image edits.' if uncertainty else 'Prompt-disjoint explanatory fit/evaluation within validation. Local gradients act on image features, not actual image edits.', fontsize=9)
    fig.tight_layout(rect=[0, .04, 1, .94]); fig.savefig(a.out/'explanation-and-geometry.png', dpi=180)
    fig.savefig(a.out/'explanation-and-geometry.pdf'); plt.close(fig)

    selections = [
        (2, 'Roman centurions: trained correction',
         'The left image shows a marching group; the right has three stiff, distorted figures.\nHuman and all trained heads choose left; native SigLIP chooses right.'),
        (4, '“Big QBS” sign: a useful trained-model failure',
         'The left image contains the requested lettering on its top line.\nHuman and native SigLIP choose left; all three trained heads choose right.'),
        (20, 'Portrait: a plausible anatomy-related correction',
         'The right portrait has visibly distorted teeth; the left face is more coherent.\nHuman and both scratch heads choose left; native SigLIP chooses right.')]
    selected = {e.get('selection_id',i):e for i,e in enumerate(examples)}
    fig, axs = plt.subplots(3, 2, figsize=(10, 15))
    for row,(sid,title,caption) in enumerate(selections):
        e=selected[sid]
        for side,ax in enumerate(axs[row]):
            ax.imshow(Image.open(a.run/e['images'][side]));ax.axis('off')
            ax.set_title('Left' if side==0 else 'Right',fontsize=10)
        ypos=1-row/3
        fig.text(.5,ypos-.015,title,ha='center',va='top',fontsize=14,weight='bold')
        fig.text(.5,ypos-.29,caption,ha='center',va='top',fontsize=10)
    fig.subplots_adjust(top=.945,bottom=.065,left=.06,right=.94,hspace=.45,wspace=.09)
    fig.text(.5,.012,'Selected diagnostic examples, not representative samples. Visual observations do not establish causal attribution.',ha='center',fontsize=9)
    fig.savefig(a.out/'selected-examples.png',dpi=170);fig.savefig(a.out/'selected-examples.pdf');plt.close(fig)
    for sid,title,caption in selections:
        e=selected[sid];fig,axs=plt.subplots(1,2,figsize=(9,5.5))
        for side,ax in enumerate(axs):
            ax.imshow(Image.open(a.run/e['images'][side]));ax.axis('off')
            ax.set_title('Left' if side==0 else 'Right',fontsize=10)
        fig.suptitle(title,fontsize=14,weight='bold')
        fig.text(.5,.025,caption,ha='center',fontsize=10)
        fig.subplots_adjust(left=.04,right=.96,top=.88,bottom=.15,wspace=.1)
        fig.savefig(a.out/f'example-{sid:02d}.png',dpi=150);plt.close(fig)

    # Contact sheets are for visual screening before choosing examples to discuss.
    fontpath = '/System/Library/Fonts/Supplemental/Arial.ttf'
    font = ImageFont.truetype(fontpath, 17) if Path(fontpath).exists() else ImageFont.load_default()
    small = ImageFont.truetype(fontpath, 14) if Path(fontpath).exists() else font
    for start in range(0, len(examples), 6):
        sheet = Image.new('RGB', (1000, 6*365), '#f4f5f6'); draw = ImageDraw.Draw(sheet)
        for local, e in enumerate(examples[start:start+6]):
            y = local*365
            draw.text((12, y+5), f"{e.get('selection_id',start+local):02d} · {e['category']} · Human: {e['human_preferred_side']}", fill='#111', font=font)
            prompt = textwrap.shorten(e['prompt'], width=160, placeholder='…')
            for line, text in enumerate(textwrap.wrap(prompt, width=115)):
                draw.text((12, y+28+line*18), text, fill='#333', font=small)
            for side, name in enumerate(e['images']):
                im = Image.open(a.run/name); im.thumbnail((470, 265))
                sheet.paste(im, (side*500+(500-im.width)//2, y+70))
            margins = e['model_left_minus_right']
            s = 'L−R: native %.2f | continuation %.2f | scratch %.2f | regularized %.2f' % (e['native_left_minus_right'], *[margins[m] for m in models])
            draw.text((12, y+342), s, fill='#222', font=small)
        sheet.save(a.out/f'example-contact-{start//6+1}.jpg', quality=90)

    esc = html.escape
    control_section=''
    if (a.run/'pickscore-control.json').exists():
        control=read('pickscore-control.json');items=sorted(control['concepts'],key=lambda c:c['isotropic_enrichment'])[-12:]
        fig,ax=plt.subplots(figsize=(9,6))
        ax.barh([c['concept'].replace('_',' ') for c in items],[c['isotropic_enrichment'] for c in items],color='#5879a5')
        for i,c in enumerate(items):
            lo,hi=np.array(c['sensitivity_prompt_bootstrap_95'])/(control['trace']/control['dimension'])
            ax.hlines(i,lo,hi,color='#333',lw=1.5)
        ax.axvline(1,color='#777',ls='--',lw=1)
        ax.set_xlabel('Squared sensitivity / isotropic mean squared sensitivity')
        ax.set_title('PickScore: 4,096-prompt shared-space control')
        fig.text(.02,.015,'Whiskers: 95% prompt bootstrap (500 draws), fixed bank. Zero images evaluated; unsigned sensitivity is not preference alignment.',fontsize=8)
        fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(a.out/'pickscore-control.png',dpi=180);plt.close(fig)
        control_section=f'<h2>Expanded PickScore text control</h2><p>40 concepts, 24 pairs each, and 4,096 unique prompts (1,472 validation and 2,624 training prompts). {control["truncated_prompts"]} anchor prompts exceeded the 77-token context and were truncated; no concept descriptions were truncated. This is a normalized shared-embedding ambient control: its gradient depends only on the prompt, and zero images were evaluated. It must not be interpreted as trained-head image sensitivity or teacher advantage.</p><img src="pickscore-control.png">'
    summaryrows=''
    for label,name in zip(labels,models):
        m=assoc['models'][name];r=m['explanatory_regression']['heldout_r2']
        if uncertainty:
            ci=uncertainty['accuracy']['pair_weighted']['ci95'][models.index(name)+1]
            accuracy=f'{m["pairwise_accuracy"]:.1%} [{ci[0]:.1%}, {ci[1]:.1%}]'
            rci=uncertainty['models'][name]['r2']['ci95']
            cells=''.join(f'<td>{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]</td>' for v,ci in zip(r.values(),rci))
        else:
            accuracy=f'{m["pairwise_accuracy"]:.1%}';cells=''.join(f'<td>{v:.3f}</td>' for v in r.values())
        summaryrows+=f'<tr><td>{label}</td><td>{accuracy}</td>{cells}</tr>'
    rows=''
    for i in order:
        cells=''
        for j,v in enumerate(corr[i]):
            if uncertainty:
                ci=uncertainty['models'][models[j]]['heldout_learned_correlation']['ci95'][i]
                cells+=f'<td>{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]</td>'
            else:cells+=f'<td>{v:.3f}</td>'
        rows+='<tr><td>'+esc(display[i])+'</td>'+cells+f'<td>{stability[i]:.3f}</td></tr>'
    cards = []
    for i, e in enumerate(examples):
        images = ''.join(f'<img src="{esc(str((a.run/n).relative_to(a.out)))}">' for n in e['images'])
        margins = {k: round(v, 3) for k, v in e['model_left_minus_right'].items()}
        cards.append(f'<article><h3>{e.get("selection_id",i):02d}: {esc(e["category"])}</h3><p>{esc(e["prompt"])}</p><div class="pair">{images}</div><p>Human preference: <b>{e["human_preferred_side"]}</b>. Native left−right: {e["native_left_minus_right"]:.3f}. Trained left−right: {esc(str(margins))}.</p></article>')
    body = f'''<!doctype html><meta charset="utf-8"><title>Expanded semantic preference analysis</title>
<style>body{{font:16px/1.5 system-ui;max-width:1100px;margin:40px auto;color:#182027;padding:20px}}img{{max-width:100%}}.pair{{display:flex;gap:16px}}.pair img{{width:48%;object-fit:contain;max-height:450px}}td,th{{padding:6px 12px;border-bottom:1px solid #ddd;text-align:right}}td:first-child{{text-align:left}}article{{border-top:1px solid #bbb;padding:20px 0}}.note{{background:#edf4f3;padding:20px}}</style>
<h1>Expanded semantic preference analysis</h1>
<p>40 concepts × 24 contrast pairs; {assoc['pairs']:,} validation comparisons; {assoc['prompts']:,} unique validation prompts; three frozen trained reward heads.</p>
{execution_note}
<p class="note">Exploratory results, not causal attribution. These validation data were used previously for checkpoint selection. Explanatory regressions use a separate prompt-disjoint 70/30 partition. Text-derived image readouts are unvalidated concept proxies. Local feature directions need not correspond to realizable image edits. Intervals are pointwise unless marked as simultaneous; all condition on the selected models and concept bank. Selected examples are extremes and disagreements, not representative samples.</p>
<p><a href="#uncertainty">Confidence bounds and agreement between the original description directions</a></p>
<p><a href="#trained-comparison">Direct comparison of the three trained reward models</a></p>
<h2>What the experiment found</h2>
{teacher_section}
<p>Named semantic probes add explanatory value beyond the native score and a same-size seeded random-direction control. The explanatory fit used 1,030 prompt clusters and evaluation used 442. R² below predicts model reward differences, not human preference accuracy.</p>
<table><tr><th>Head</th><th>Validation accuracy</th><th>Native-only R²</th><th>Native + concepts R²</th><th>Native + random R²</th></tr>{summaryrows}</table>
<p>Bracketed bounds are 95% whole-prompt bootstrap confidence intervals. R² fits are held fixed; the evaluation prompts are resampled. The paired differences below are the relevant intervals for gains.</p>
<p>The table's random comparator is the preselected seed 329. In a supplementary check, concepts beat all 20 additional random bases (seeds 330–349) for every head. For the scratch head, random-basis R² averaged .350 and ranged .308–.389, below the concept R² of .421. This range measures variability across bases, not uncertainty over the dataset; the supplementary check was added after observing the primary result.</p>
<p>Native SigLIP accuracy was {assoc['native_pairwise_accuracy']:.1%}. The scratch head corrects 1,311 native errors but introduces 735 errors on pairs native got right. Scratch and regularized heads disagree on 219 of 6,000 pairs (3.65%). The regularized model is slightly lower on pair-weighted accuracy and slightly higher on prompt-balanced accuracy; these results do not establish a decisive improvement.</p>
<p>The learned branches associate positively with anatomical-coherence, object-integrity and legible-text probes, and negatively with dramatic lighting. Anatomy and text associations persist across all three original wording families. However, visual examples show that a legible-text probe can also distinguish images without readable text; its name is not a validated measurement of reading ability. The “Big QBS” failure is a concrete counterexample.</p>
<p>Full local sensitivity is dominated by the additive native SigLIP branch. Across 40 probes, the median ratio of learned-branch squared sensitivity to full sensitivity is about 1.3% for the scratch head. This ratio is not a fraction of explained reward variance: native/learned cross terms and correlated probes prevent that interpretation. A small local learned derivative can coexist with substantial changes in pairwise choices.</p>
<p>Prompt intent matters: for the scratch head, learned photorealism correlation is approximately 0.00 among 84 photo-requesting evaluation prompts and −0.19 among 54 illustration-requesting prompts. These small, potentially overlapping keyword-defined subgroups are exploratory.</p>
<p>The current study compares trained heads with their native SigLIP branch. It does not establish a PickScore teacher–student feature attribution: that requires paired teacher/student representations in a justified common coordinate system.</p>
{uncertainty_section}
{comparison_section}
<h2>Three concrete diagnostic examples</h2><img src="selected-examples.png">
<h2>Concept associations</h2><img src="concept-associations.png"><h2>Explanation and geometry</h2><img src="explanation-and-geometry.png">
{control_section}
<h2>Full correlation table</h2><p>Held-out explanatory prompt correlation with learned reward branch, after subtracting each head's native residual. Brackets show pointwise 95% prompt-cluster intervals; simultaneous bands are shown in the uncertainty figure above.</p><table><tr><th>Concept</th><th>Continuation</th><th>Scratch</th><th>Regularized</th><th>Min. wording cosine</th></tr>{rows}</table>
<h2>Selected matched comparisons</h2><p>Each pair shares the same user prompt. Positive score margins prefer the left image. Raw reward scales differ across models.</p>{''.join(cards)}
<p>Machine-readable artifacts, checkpoint hashes, gradient checks, and full uncertainty intervals are retained in the run folder.</p>'''
    (a.out/'report.html').write_text(body)


if __name__ == '__main__':
    main()
