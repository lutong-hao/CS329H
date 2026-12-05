"""Current report figures: all charts and image layouts are Matplotlib output.

Reads measured artifacts; never synthesizes observations or changes image pixels.
"""
from pathlib import Path
import hashlib, json
import numpy as np
from PIL import Image
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from plot_style import plt, COLORS as C, grid, range_markers

OUT=Path(__file__).resolve().parent
read=lambda name:json.loads((OUT/'evidence'/name).read_text())
concept=read('centered_plot_statistics.json')['concept']
assert concept['status']=='completed'

def save(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(OUT/'plots'/f'{name}.{ext}',dpi=240)
    plt.close(fig)

# Restore the previously used zoomed plot, with the same data and display grid.
rows=read('synthetic_plot_means.json')
rows=[r for r in rows if not (r['method']=='dpo' and r['step']==8000 and
    r['lr']==.0003 and r['parameter'] in [1,100])]
series=[('preference',400,'Preference OT (ours)',C['gradient'],'o'),
    ('projected_isotropic',400,'Isotropic projected OT',C['isotropic'],'s'),
    ('euclidean',400,'Euclidean OT: shared penalty',C['pca'],'^'),
    ('dpo',8000,'Diffusion DPO: 8,000 updates',C['dpo'],'>')]
fig,ax=plt.subplots(figsize=(5.0,2.45))
fig.subplots_adjust(left=.12,right=.98,bottom=.32,top=.94)
handles=[]
for method,step,label,color,marker in series:
    rr=[r for r in rows if r['method']==method and r['step']==step and r['lr']==.0003]
    points=np.array([[r['style_error'],r['reward_pct']] for r in rr])
    frontier=[];best=-np.inf
    for point in sorted(points,key=lambda p:(p[0],-p[1])):
        if point[1]>best:frontier.append(point);best=point[1]
    f=np.array(frontier)
    ax.scatter(*points.T,color=color,marker=marker,s=14,alpha=.35)
    ax.plot(*f.T,color=color,marker=marker,ms=3,lw=1.5)
    if method=='dpo':
        for r in rr:
            if r['parameter'] in [20,50,75]:
                ax.annotate(r'$\beta='+f"{r['parameter']:g}"+'$',
                    (r['style_error'],r['reward_pct']),xytext=(4,4),
                    textcoords='offset points',fontsize=7,color=color)
    handles.append(Line2D([],[],color=color,marker=marker,label=label,lw=1.5,ms=3))
ax.axhline(100,color=C['teacher'],lw=.8,ls=':')
ax.scatter([1],[100],marker='D',s=23,color=C['teacher'],zorder=6)
ax.annotate('Teacher model',(1,100),xytext=(.97,.94),textcoords='axes fraction',
    ha='right',va='top',fontsize=8,color=C['teacher'],
    arrowprops={'arrowstyle':'-','color':C['teacher'],'lw':.7})
ax.set(xscale='log',xlim=(.05,1.2),ylim=(35,125),
    xlabel='Normalized preservation error (log scale)',ylabel='Teacher utility gap closed (%)')
ax.xaxis.set_major_locator(FixedLocator([.05,.1,.2,.5,1]))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
ax.xaxis.set_minor_formatter(NullFormatter());grid(ax)
fig.legend(handles=handles,loc='lower center',ncol=2,frameon=False,
    bbox_to_anchor=(.5,-.005),columnspacing=1.2,handlelength=1.5,fontsize=6.6)
save(fig,'synthetic_revision')

# Plot verified, unchanged images and cached coordinates; no encoder inference.
provenance=read('pickscore_image_provenance.json')
for record in provenance:
    for image in record['verified_images']:
        assert hashlib.sha256((OUT/image['file']).read_bytes()).hexdigest()==image['sha256']

def alignment_plot(ax,names):
    indices=[concept['concepts'].index(n) for n in names];x=np.arange(len(names))
    for model,offset,marker,label in [('gradient',-.22,'o','Gradient'),('pca',0,'s','PCA'),('random',.22,'D','Random')]:
        result=concept[model];point=np.array(result['estimate'])[indices]*100
        interval=np.array(result['seed_range95' if model=='random' else 'refit_range95'])[indices]*100
        range_markers(ax,x+offset,point,interval,C[model],marker,label)
    ax.set(xlim=(-.55,len(names)-.45),ylim=(0,82),yticks=[0,20,40,60,80],xticks=x,
        xticklabels=['Photo-realism\nHigh / high','3D rendering\n~50% / low',
                     'Color warmth\nLow / high','Contrast\nLow / low'],
        ylabel='Concept alignment retained (%)')
    ax.axhline(50,color=C['teacher'],ls=':',lw=.8,zorder=1)
    ax.tick_params(axis='both',direction='out',length=3,width=.7,labelsize=7)
    grid(ax,axis='y')

fig=plt.figure(figsize=(7.2,3.0))
fig.text(.02,.98,'(a) Concept alignment, rank 64',weight='bold',fontsize=9,va='top')
fig.text(.56,.98,'(b) Images along concept directions',weight='bold',fontsize=9,va='top')
ax=fig.add_axes([.09,.27,.42,.59])
alignment_plot(ax,['photorealism','three_dimensional_render','color_warmth','contrast'])
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=6.5,frameon=False,
          columnspacing=1.0,handletextpad=.3)
for row,record in enumerate(provenance):
    top=.89-row*.44;attribute=record['concept'];order=record['lower_to_higher_order']
    label={'color_saturation':'Saturation','contrast':'Contrast'}[attribute]
    fig.text(.56,top,label+'  (lower → higher)',fontsize=8,weight='bold',va='top')
    for col,side in enumerate(order):
        ax=fig.add_axes([.56+col*.22,top-.34,.20,.29])
        ax.imshow(Image.open(OUT/record['verified_images'][col]['file']));ax.set_axis_off()
        ax.text(.5,-.04,f"$s_a={record['scores_original_order'][side]:+.3f}$",ha='center',va='top',
            transform=ax.transAxes,fontsize=7.5)
save(fig,'semantic_revision')

print('Wrote synthetic and semantic Matplotlib figures from bundled measurements.')
