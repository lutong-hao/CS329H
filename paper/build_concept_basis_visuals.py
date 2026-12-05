"""Supplementary plots from cached probe geometry, using the report's style."""
from pathlib import Path
import json
import numpy as np
from plot_style import plt, COLORS as C, grid

OUT=Path(__file__).resolve().parent
d=json.loads((OUT/'evidence/concept_basis_analysis.json').read_text())
data=np.load(OUT/'evidence/concept_orthogonal_basis.npz')
fig=plt.figure(figsize=(8.3,8.3))
fig.suptitle('Correlated concepts and an orthogonal span check',y=.97,fontsize=13,weight='bold')
ax=fig.add_axes([.08,.54,.35,.34])
im=ax.imshow(data['cosine_gram'],vmin=-1,vmax=1,cmap='RdBu_r',interpolation='nearest')
ax.set_title('(a) Pairwise cosine of 40 named probes',loc='left')
ticks=np.array([0,9,19,29,39]);ax.set(xticks=ticks,yticks=ticks,
    xticklabels=ticks+1,yticklabels=ticks+1,xlabel='Probe index',ylabel='Probe index')
fig.colorbar(im,ax=ax,fraction=.046,pad=.03,label='Cosine similarity')
ax=fig.add_axes([.58,.57,.35,.28])
ax.plot(np.arange(1,41),np.array(d['cumulative_probe_energy'])*100,'o-',color=C['gradient'],ms=2)
ax.axhline(90,color=C['teacher'],ls=':',lw=.8)
ax.axvline(d['components_for_90_percent'],color=C['teacher'],ls=':',lw=.8)
ax.text(25,18,'26 axes retain 90%',ha='center',fontsize=8)
ax.set(xlim=(1,40),ylim=(0,102),xticks=[1,10,20,30,40],yticks=[0,25,50,75,100],
    xlabel='Number of orthogonal SVD axes',ylabel='Squared probe energy retained (%)')
ax.set_title('(b) Redundancy in the probe bank',loc='left');grid(ax)
ax=fig.add_axes([.09,.22,.38,.23])
x=np.arange(3)
for i,(key,label,alpha) in enumerate([('named_probe_mean','Named-probe mean',.38),('orthogonal_span_mean','Orthogonal-span mean',1)]):
    values=[100*d['results'][n][key] for n in ['gradient','pca','random']]
    pos=x+(-.19 if i==0 else .19)
    ax.bar(pos,values,width=.36,color=[C[n] for n in ['gradient','pca','random']],alpha=alpha,label=label)
    for xx,yy in zip(pos,values):ax.text(xx,yy+.6,f'{yy:.1f}',ha='center',fontsize=7)
ax.set(xticks=x,xticklabels=['Gradient','PCA','Random'],ylim=(0,43),ylabel='Mean alignment retained (%)')
ax.set_title('(c) Equal weight per independent axis',loc='left');grid(ax,axis='y')
ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.17),fontsize=7,ncol=2)
fig.text(.55,.45,'What changes?',fontsize=10,weight='bold')
fig.text(.55,.42,'The named average counts correlated directions\nmore than once. The orthogonal span weights its\n40 independent axes equally. Gradient alignment\nremains higher than PCA descriptively.\n\nOrthonormality mixes the named concepts; it does\nnot establish independent causes, or uncorrelated\nimage scores. No models were retrained.',fontsize=9,va='top',linespacing=1.45)
random_span=np.array(d['results']['random']['per_seed_span'])*100
seed_halfwidth=1.96*random_span.std(ddof=1)
seed_low,seed_high=random_span.mean()+np.array([-1,1])*seed_halfwidth
fig.text(.08,.11,'Largest overlap: photorealism / cartoon style, cosine −0.827. Median absolute cosine: 0.093.\nAll 40 probes are linearly independent; participation-ratio effective rank is 17.45.\nPanels (b–c) hold text probes and fitted gradient/PCA bases fixed. Random averages 20 mapped bases;\n'
    +f'its span mean +/- 1.96 seed SD is {seed_low:.2f}–{seed_high:.2f}%. No data confidence interval is claimed.',
    fontsize=8.5,va='top',linespacing=1.45)
for ext in ['pdf','png']:fig.savefig(OUT/'plots'/f'concept_basis_support.{ext}',dpi=180)
plt.close(fig)
print('Wrote concept_basis_support.pdf/png from cached probe geometry.')
