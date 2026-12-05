"""Report figures from frozen-analysis outputs and unchanged archived images."""
from pathlib import Path
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

OUT=Path(__file__).resolve().parent
d=json.loads((OUT/'evidence/interpretability_analysis.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
    'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ranks=np.array(d['ranks'])
fig,axs=plt.subplots(1,2,figsize=(7.2,2.65),gridspec_kw={'width_ratios':[1.1,1]})
fig.subplots_adjust(left=.085,right=.985,bottom=.22,top=.83,wspace=.40)
ax=axs[0]
for key,label,color in [('held_h','Reward-gradient basis','#16718b'),('held_pca','Feature PCA','#ae5a28')]:
    values=np.array(d[key]['estimate'])*100;ci=np.array(d[key]['ci95'])*100
    ax.plot(ranks,values,color=color,label=label,lw=1.8)
    ax.fill_between(ranks,ci[:,0],ci[:,1],color=color,alpha=.15,lw=0)
ax.plot(ranks,np.array(d['fit_cumulative'])*100,color='#16718b',ls=':',lw=1,label='Gradient basis, fit')
ax.plot(ranks,np.array(d['random_expected'])*100,color='#666666',ls='--',label='Random expectation')
ci=np.array(d['random_q025_q975'])*100
ax.fill_between(ranks,ci[:,0],ci[:,1],color='#666666',alpha=.18,lw=0)
ax.set(xlabel='Subspace rank k',ylabel='Gradient energy retained (%)',xlim=(1,256),ylim=(0,100),xticks=[1,64,128,256])
ax.legend(loc='center right',fontsize=7.1,frameon=False,labelspacing=.3)
ax.set_title('(a) Does the basis capture reward sensitivity?',fontsize=9.2,pad=12,loc='left')
ax.grid(alpha=.12)
ax=axs[1];t=d['transfer']
data=np.array([[t[s+'_to_'+target]['64'],t[s+'_to_'+target]['128']]
               for s,target in [('pickapic','pickapic'),('hpdv3','pickapic'),('pickapic','hpdv3'),('hpdv3','hpdv3')]])*100
ax.imshow(data,cmap='Blues',vmin=45,vmax=90,aspect='auto')
for i in range(4):
    for j in range(2):ax.text(j,i,f'{data[i,j]:.1f}%',ha='center',va='center',color='white' if data[i,j]>72 else '#172e40',fontsize=10)
ax.set(xticks=[0,1],xticklabels=['Rank 64','Rank 128'],yticks=range(4),
    yticklabels=['PaP → PaP','HPD → PaP','PaP → HPD','HPD → HPD'])
ax.tick_params(length=0)
ax.set_title('(b) Does the geometry transfer?',fontsize=9.2,pad=12,loc='left')
ax.set_xlabel('Basis source → evaluation dataset',fontsize=8)
for spine in ax.spines.values():spine.set_visible(False)
for ext in ['pdf','png']:fig.savefig(OUT/'plots'/f'subspace_controls.{ext}',dpi=250)
plt.close(fig)

fig=plt.figure(figsize=(7.2,3.5),facecolor='white')
fig.text(.02,.98,'(a) Concept alignment (rank 64)',weight='bold',fontsize=9,va='top')
fig.text(.56,.98,'(b) Images ordered by direction',weight='bold',fontsize=9,va='top')
ax=fig.add_axes([.17,.29,.34,.55])
selected=['photorealism','color_saturation','legible_text','depth_perspective']
idx=[d['concepts'].index(x) for x in selected];y=np.arange(4)[::-1]
a=d['alignment']['64']
ax.barh(y+.23,np.array(a['h'])[idx]*100,height=.20,label='Reward-gradient basis',color='#16718b')
ax.barh(y,np.array(a['pca'])[idx]*100,height=.20,label='Feature PCA',color='#ae5a28')
means=np.array(a['transported_random_mean'])[idx]*100
ci=np.array(a['transported_random_q025_q975'])[idx]*100
ax.errorbar(means,y-.23,xerr=[means-ci[:,0],ci[:,1]-means],fmt='o',ms=3,color='#666666',capsize=2,label='Random pooled bases')
ax.set(yticks=y,yticklabels=['Photorealism','Saturation','Legible text','Depth / perspective'],
       xlabel='Concept squared norm retained (%)',xlim=(0,85),xticks=[0,25,50,75],ylim=(-.55,3.55))
ax.tick_params(axis='y',length=0,labelsize=8)
fig.legend(*ax.get_legend_handles_labels(),loc='lower left',bbox_to_anchor=(.08,.005),fontsize=7.5,frameon=False,ncol=1)
ax.grid(axis='x',alpha=.12);ax.set_axisbelow(True)
evidence=json.loads((OUT/'visual_evidence.json').read_text())
for row,record in enumerate(evidence['image_examples']):
    top=.89-row*.43
    title={'color_saturation':'Color saturation','photorealism':'Photorealism'}[record['concept']]
    fig.text(.56,top,title+'  (lower → higher)',fontsize=9,weight='bold',va='top')
    for col,item in enumerate(record['ordered_images']):
        box=fig.add_axes([.56+col*.22,top-.335,.20,.29])
        box.imshow(Image.open(OUT/item['file']));box.set_axis_off()
        box.text(.5,-.04,f"$s_a={item['score']:+.3f}$",ha='center',va='top',transform=box.transAxes,fontsize=8)
for ext in ['pdf','png']:fig.savefig(OUT/'plots'/f'semantic_alignment.{ext}',dpi=250)
plt.close(fig)

with (OUT/'evidence/concept_alignment.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow(['concept','rank','gradient_basis','pca','transported_random_mean','random_q025','random_q975'])
    for rank in ['64','128']:
        a=d['alignment'][rank]
        for i,name in enumerate(d['concepts']):writer.writerow([name,rank,a['h'][i],a['pca'][i],a['transported_random_mean'][i],*a['transported_random_q025_q975'][i]])
print('Wrote gradient controls, transfer, and semantic alignment figures.')
