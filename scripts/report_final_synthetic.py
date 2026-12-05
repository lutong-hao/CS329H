"""Rebuild final, audited Pareto report from the immutable downloaded results."""
import json, math, hashlib, bisect, textwrap
from pathlib import Path
from itertools import product
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output/synthetic-final';OUT.mkdir(exist_ok=True)
SRC=ROOT/'output/style-reward-rank64-20261128/final-results.json'
d=json.loads(SRC.read_text());rows=d['rows'];plan=json.loads((ROOT/'configs/style_reward_rank64.json').read_text())
M=['preference','projected_isotropic'];C=['#0072B2','#009E73'];N=['Our preference OT','Isotropic projected OT (green)'];K=['normalized_preservation_error','teacher_gap_closed']
base=('styles3_rank8','learned')
styles=[(f'styles{n}_rank8','learned') for n in [3,8,16,32]]
ranks=[(f'styles3_rank{r}','learned') for r in [2,4,8,16]]
noise=[base]+[('styles3_rank8',f'oracle_noise{x:g}') for x in plan['noise_levels']]
cells=list(dict.fromkeys(styles+ranks+noise));seeds=range(4)
def title(key):
 w,c=key
 if c!='learned':return 'Exact reward' if c=='oracle_noise0' else 'Reward noise '+c.replace('oracle_noise','')
 return w.replace('styles','').replace('_rank',' styles / rank ')
def select(key,m,seed=None):return [r for r in rows if (r['world'],r['condition'])==key and r['spec']['method']==m and (seed is None or r['seed']==seed)]
expected=set((w,c,s,m,l) for (w,c),s,m,l in product(cells,seeds,M,plan['lambdas']))
actual=[(r['world'],r['condition'],r['seed'],r['spec']['method'],r['spec']['lambda']) for r in rows]
assert set(actual)==expected and len(actual)==len(set(actual))==1824
assert d['status']['status']=='finished' and all(r['step']==400 and r['spec']['lr']==.0003 for r in rows)
assert all(math.isfinite(v) for r in rows for v in r['test'].values() if isinstance(v,(float,int)))
means={};raw={};summary=[]
for key,m in product(cells,M):
 data=[]
 for l in plan['lambdas']:
  rr=sorted([r for r in select(key,m) if r['spec']['lambda']==l],key=lambda r:r['seed']);assert len(rr)==4
  xy=np.array([[r['test'][k] for k in K] for r in rr]);av=xy.mean(0);sd=xy.std(0,ddof=1)
  data.append([*av,l,*sd]);summary.append(dict(world=key[0],condition=key[1],method=m,penalty=l,error=av[0],gap_closed=av[1],error_sd=sd[0],gap_sd=sd[1]))
 means[key,m]=np.array(data)
 for s in seeds:raw[key,m,s]=np.array([[r['test'][K[0]],r['test'][K[1]],r['spec']['lambda']] for r in select(key,m,s)])
def frontier(a):
 # Nondominated points within this method; higher reward, lower error.
 order=sorted(a,key=lambda p:(p[0],-p[1]));best=-float('inf');result=[]
 for p in order:
  if p[1]>best:result.append(p);best=p[1]
 return np.array(result)
def interp(a,t):
 a=a[np.argsort(a[:,0])];i=np.searchsorted(a[:,0],t)
 if i==0 or i==len(a):return None
 lo,hi=a[i-1:i+1];w=(t-lo[0])/(hi[0]-lo[0]);return float(lo[1]+w*(hi[1]-lo[1]))
matched=[];caps=[];validation=[]
for key in cells:
 for t in [.02,.05,.1,.2]:
  vv=[[interp(raw[key,m,s],t) for m in M] for s in seeds]
  matched.append(dict(world=key[0],condition=key[1],target=t,per_seed=vv,means=[float(np.mean([v[i] for v in vv])) for i in [0,1]] if all(None not in v for v in vv) else None))
  vv=[]
  for s in seeds:
   v=[]
   for m in M:
    a=raw[key,m,s];a=a[a[:,0]<=t];v.append(float(a[:,1].max()) if len(a) else None)
   vv.append(v)
  caps.append(dict(world=key[0],condition=key[1],cap=t,per_seed=vv,means=[float(np.mean([v[i] for v in vv])) for i in [0,1]] if all(None not in v for v in vv) else None))
 for m in M:
  for cap in plan['validation_style_caps']:
   chosen=[]
   for s in seeds:
    rr=[r for r in select(key,m,s) if r['validation']['preservation_error']<=cap]
    chosen.append(max(rr,key=lambda r:(r['validation']['learned_utility'],-r['spec']['lambda'])) if rr else None)
   validation.append(dict(world=key[0],condition=key[1],method=m,cap=cap,selected=chosen))
for name,data in [('mean-points',summary),('matched-error-interpolation',matched),('empirical-budget-frontiers',caps),('validation-selected',validation)]:
 (OUT/(name+'.json')).write_text(json.dumps(data,indent=2)+'\n')
(OUT/'audit.json').write_text(json.dumps(dict(source=str(SRC),sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(),runs=1824,cells=12,seeds=4,methods=2,lambdas=19,all_steps=400,learning_rate=.0003,checks='Exact grid, uniqueness, finite test metrics and completion verified'),indent=2))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#A9B3C0','axes.labelcolor':'#253449','text.color':'#17283D','pdf.fonttype':42})
handles=[Line2D([],[],color=c,marker=mk,label=n,lw=2) for c,mk,n in zip(C,['o','h'],N)]
XMAX=max(a[:,0].max() for a in means.values())*1.12
YMIN=min(-5,min(a[:,1].min()*100 for a in means.values())-3);YMAX=max(100,max(a[:,1].max()*100 for a in means.values())+3)
def page(title_,sub):
 f=plt.figure(figsize=(11.7,8.3));f.text(.065,.945,title_,size=23,weight='bold');f.text(.065,.905,sub,size=10.5,color='#526277');return f
def foot(f,msg,num):
 f.text(.065,.045,msg,size=8,color='#526277');f.text(.94,.045,str(num),ha='right',size=9)
def axes_style(ax):
 ax.set(xscale='log',xlim=(.003,XMAX),ylim=(YMIN,YMAX));ax.set_xticks([.005,.01,.02,.05,.1,.2,.5]);ax.set_xticklabels(['.005','.01','.02','.05','.1','.2','.5']);ax.xaxis.set_minor_formatter(NullFormatter());ax.grid(alpha=.17);ax.axhline(0,c='#999999',lw=.6);ax.axhline(100,c='#999999',lw=.6,ls=':');ax.axvline(.1,c='#8493A3',ls=':',lw=.8)
 ax.set_xlabel('Normalized preservation error (log; lower is better)',size=9);ax.set_ylabel('Teacher utility gap closed (%)',size=9);ax.tick_params(labelsize=9)
def plot(ax,key,seed=None,labels=False):
 for m,c,mk in zip(M,C,['o','h']):
  a=means[key,m] if seed is None else raw[key,m,seed]
  ax.scatter(a[:,0],a[:,1]*100,c=c,marker=mk,s=23,alpha=.28,zorder=2)
  p=frontier(a);ax.plot(p[:,0],p[:,1]*100,c=c,lw=2,marker=mk,ms=4,zorder=3)
  if labels:
   for l in [.001,.1,1.,10.]:
    p=a[np.isclose(a[:,2],l)][0];ax.annotate(f'{l:g}',(p[0],p[1]*100),xytext=(4,7 if m==M[0] else -12),textcoords='offset points',size=8,color=c)
 axes_style(ax);passed=sum(v['passed'] for p,v in d['readiness'].items() if p.startswith(key[0]+'/'));ax.set_title(title(key)+f'  |  quality {passed}/4',loc='left',size=11,weight='bold',pad=9)
def save(f,name,pdf):
 pdf.savefig(f);f.savefig(OUT/(name+'.png'),dpi=180);f.savefig(OUT/(name+'.pdf'));plt.close(f)
def table(f,headers,body,box,widths=None,fontsize=10):
 ax=f.add_axes(box);ax.axis('off');t=ax.table(cellText=body,colLabels=headers,cellLoc='left',colLoc='left',loc='upper left',bbox=[0,0,1,1],colWidths=widths);t.auto_set_font_size(False);t.set_fontsize(fontsize)
 for (r,c),cell in t.get_celld().items():
  cell.set_edgecolor('white');cell.PAD=.12
  if r==0:cell.set_facecolor('#172D46');cell.set_text_props(color='white',weight='bold')
  else:cell.set_facecolor('#EFF4F8' if r%2 else '#FFFFFF')
 return t
report=ROOT/'output/pdf/synthetic_ablation_final_report.pdf'
with PdfPages(report) as pdf:
 f=page('Final synthetic ablations','1,824 runs complete  /  4 paired seeds  /  19 penalties  /  400 updates per run  /  November 2026')
 ax=f.add_axes([.08,.32,.53,.49]);plot(ax,base,labels=True);ax.legend(handles=handles,loc='lower right',fontsize=8,frameon=False)
 f.text(.67,.79,'What the sweep supports',size=14,weight='bold')
 blocks=[('Rank 8: a consistent advantage','At preservation error 0.10, our method closes 7.6-10.1 percentage points more of the utility gap across 3-32 styles. Each seed favors ours at this target.'),('The advantage is conditional','Tight preservation can favor green. Ranks 2 and 4 are near ties. At rank 16, green wins at error 0.10; ours wins at 0.20.'),('Reward quality matters','Exact reward gives the clearest separation. The highest corruption level removes the matched-error advantage.')]
 for y,(h,b) in zip([.73,.57,.41],blocks):
  f.text(.67,y,h,size=11,weight='bold');f.text(.67,y-.035,textwrap.fill(b,39),size=9.5,va='top',linespacing=1.5)
 f.text(.08,.215,'Reading the frontier',size=12,weight='bold')
 f.text(.08,.18,'Upper-left is better. Blue = our method; green = isotropic projected OT. Each dot is one lambda, averaged over four seeds.\nBold lines join nondominated measured points within each method; faint dots retain dominated settings.\nLines are visual guides, not additional trained models. Labels on this overview are selected lambda values.',size=10,linespacing=1.7,va='top')
 foot(f,'Baseline teacher misses a fidelity check. Interpret the clean 8- and 16-style experiments alongside this baseline.',1);save(f,'01-overview',pdf)
 for num,keys,heading,sub,name in [(2,styles,'Style count ablation','Learned reward, true rank 8; style modes increase within the same two-dimensional nuisance plane.','02-style-frontiers'),(3,ranks,'True reward rank ablation','Learned reward, three styles; retained rank k = true rank r. The transport cost retains its 1/k normalization.','03-rank-frontiers'),(4,noise,'Reward accuracy ablation','Baseline world: 64 dimensions, three styles, rank 8. Data and test utility always use the clean reward.','04-reward-frontiers')]:
  f=page(heading,sub);nrow=3 if len(keys)==6 else 2
  grid=f.add_gridspec(nrow,2,left=.08,right=.95,bottom=.14,top=.81,hspace=.62 if nrow==3 else .43,wspace=.23)
  for i,key in enumerate(keys):
   ax=f.add_subplot(grid[i//2,i%2]);plot(ax,key);old=ax.get_title(loc='left');ax.set_title(chr(65+i)+'  '+('Learned reward  |  quality 0/4' if len(keys)==6 and key==base else old),loc='left',size=11,weight='bold')
  f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=2,frameon=False)
  foot(f,'Same axes in all panels. Quality = seeds passing all generator checks; failures are retained. All 19 penalties shown.',num);save(f,name,pdf)
 f=page('Matched preservation comparisons','Interpolate within each seed, then average. Different methods and seeds may use different lambda brackets.')
 body=[]
 for key in cells:
  rr=[next(r for r in matched if (r['world'],r['condition'])==key and r['target']==t) for t in [.05,.1]]
  v=[x['means'] for x in rr];delta=[100*(x['per_seed'][i][0]-x['per_seed'][i][1]) for i in seeds for x in rr[1:]]
  body.append([title(key),f'{100*v[0][0]:.1f} / {100*v[0][1]:.1f}',f'{100*v[1][0]:.1f} / {100*v[1][1]:.1f}',f'{np.mean(delta):+.1f} ± {np.std(delta,ddof=1):.1f}',f'{sum(x>0 for x in delta)}/4'])
 table(f,['Condition','Error .05\nOurs / green (%)','Error .10\nOurs / green (%)','At .10: difference\nMean ± SD (pp)','Seeds\nours wins'],body,[.065,.29,.88,.52],[.29,.19,.19,.23,.1],9)
 f.text(.07,.235,'What these estimates mean',size=12,weight='bold')
 f.text(.07,.195,'Interpolation uses adjacent measured points sorted by test preservation error, including non-frontier points.\nIt does not interpolate weights or create an achievable model. SD is the sample SD of four paired seed differences,\nnot a confidence interval. This is an exploratory comparison of test curves, not a deployment selection rule.\nAt rank 16 and error .20, ours closes 76.4% vs 63.7% for green; all four seed differences favor ours.',size=10,linespacing=1.7,va='top')
 foot(f,'Earlier two-seed estimates are superseded. No extrapolation: unsupported targets are null in the accompanying data.',5);save(f,'05-matched-error',pdf)
 f=page('Measured budgets and validation selection','Keep the empirical test frontier separate from a penalty chosen without using test outcomes.')
 body=[]
 for key in cells:
  budget=next(x for x in caps if (x['world'],x['condition'])==key and x['cap']==.1)
  vals=[]
  for m in M:
   ch=next(x for x in validation if (x['world'],x['condition'])==key and x['method']==m and x['cap']==.1)['selected'];assert all(ch)
   vals.append([np.mean([r['test'][k] for r in ch]) for k in K])
  body.append([title(key),f"{100*budget['means'][0]:.1f} / {100*budget['means'][1]:.1f}",f'{100*vals[0][1]:.1f} / {100*vals[1][1]:.1f}',f'{vals[0][0]:.3f} / {vals[1][0]:.3f}'])
 table(f,['Condition','Test error ≤ .10\nBest measured gap (%)','Validation cap .10\nTest gap (%)','Validation cap .10\nTest error'],body,[.065,.29,.88,.52],[.31,.23,.23,.23],9)
 f.text(.07,.225,'All pairs are ours / green.',size=11,weight='bold')
 f.text(.07,.185,'Left: best measured utility under the true test error budget, separately per seed; descriptive and optimistically\nselected on test data, with no interpolation. Right: maximize condition-reward validation utility subject to\nvalidation error ≤ .10 in the estimated complement, then report test metrics. True test error can exceed .10.\nOracle/noisy reward selections are diagnostics. Choices for all declared caps (.05, .10, .20) are exported.',size=10,linespacing=1.7,va='top')
 foot(f,'A higher utility at a validation cap is not automatically a matched-test-preservation win.',6);save(f,'06-budget-and-selection',pdf)
 f=page('Design, quality and reproducibility','Interpretation limits belong alongside the final results, including worlds that did not pass the generator checks.')
 body=[]
 for w in dict.fromkeys(k[0] for k in cells):
  q=[v for p,v in d['readiness'].items() if p.startswith(w+'/')];tv=[v['teacher']['style_distance_ratio'] for v in q];sv=[v['student']['style_tv'] for v in q]
  body.append([w.replace('styles','').replace('_rank',' styles / rank '),f"{sum(v['passed'] for v in q)}/4",f'{min(tv):.2f}-{max(tv):.2f}',f'{min(sv):.3f}-{max(sv):.3f}'])
 table(f,['World','All checks\npassed','Teacher style-distance\nratio (limit 2.0)','Student style-frequency\nTV (limit .15)'],body,[.065,.49,.88,.31],[.29,.13,.29,.29],9)
 paragraphs=[('Controlled design','64 ambient dimensions. One factor at a time: style counts 3/8/16/32; ranks 2/4/8/16; learned, exact, and four corrupted rewards. Shared baseline yields 12 unique cells. Both methods use the same frozen teacher outputs, estimated subspace, initial student, and paired adaptation draws.'),('Noise and generators','A_sigma = (A + sigma B)/sqrt(1 + sigma^2); fixed B is Frobenius-orthogonal to A with equal norm. This preserves isotropic-context expected gradient energy, not empirical score variance. New worlds retrain generators/rewards; baseline inputs were hash-verified and reused.'),('Scope of the conclusion','These experiments isolate our metric against its closest projected-OT competitor. They do not rerun every historical baseline. Four seeds support descriptive comparisons; no formal significance or universal dominance claim is made. Rank16 and 32-style fidelity failures limit population-level conclusions.'),('Reproduction','Source: final-results.json (1,824 unique endpoints, 400 steps each). Build: scripts/report_final_synthetic.py. Exports: numerical summaries, validation choices, source hash, vector figures, and per-seed appendix. Runtime: 24h 29m; estimated usage $3.60 before credits.')]
 for y,(h,b) in zip([.43,.33,.23,.13],paragraphs):
  f.text(.07,y,h,size=10,weight='bold');f.text(.07,y-.023,textwrap.fill(b,143),size=8.8,va='top',linespacing=1.45)
 foot(f,'Quality failures were retained; they did not exclude seeds, choose lambda, or stop training.',7);save(f,'07-design-and-quality',pdf)
 f=page('Metric definitions and analysis rules','Precisely what is being compared, and how to reproduce each view.')
 blocks=[('Vertical axis: utility gap closed','100 x (adapted mean true utility - original student mean true utility) / (teacher mean true utility - original student mean true utility). Zero is the original student; 100 reaches teacher mean utility. This is reward quality, not content-distribution fidelity.'),('Horizontal axis: preservation error','Squared sliced Wasserstein distance between adapted and original-student outputs, projected into the true reward complement, divided by the corresponding teacher-to-original distance. Lower is better. A value of 0.10 is a normalized distance ratio, not 10% of samples changing. Normalization is world- and seed-specific; compare methods within the same world.'),('Pareto plots','Each point averages four seeds at one common lambda. A point is dominated if another setting of the same method has no greater preservation error and no smaller utility, with at least one strict improvement. No convex hull or synthetic mixtures are used. The separate appendix reveals all four seeds rather than masking variation with a band.'),('Matched error and measured budgets','Equal-error estimates linearly interpolate adjacent points within each seed, then average the four seed values. They are not the same as interpolating a mean frontier. Best-measured budget summaries instead choose the greatest observed utility with error at or below the cap; they never interpolate. Both use test curves descriptively, and neither is a test-independent model-selection result.'),('Penalty grid and available artifacts','Lambda = 0, .001, .00199526, .00398107, .00794328, .01, .0158489, .03, .0316228, .0630957, .1, .125893, .251189, .3, .501187, 1, 3, 10, 30. Full-precision values are in the configuration and JSON exports. Figure PDFs retain vector text and paths; PNG copies support quick viewing. The original 1,824 metrics are included in the complete results bundle.')]
 for y,(h,b) in zip([.81,.67,.51,.35,.19],blocks):
  f.text(.07,y,h,size=12,weight='bold');f.text(.07,y-.035,textwrap.fill(b,125),size=10,va='top',linespacing=1.5)
 foot(f,'Original results are immutable; the report build reads metrics and never changes training outputs.',8);save(f,'08-metrics-and-rules',pdf)
with PdfPages(OUT/'seed_frontiers_appendix.pdf') as pdf:
 for i,key in enumerate(cells,1):
  f=page('Per-seed frontiers: '+title(key),'Each point is a measured run. Consistent axes across seed panels; no averaging or interpolation.')
  grid=f.add_gridspec(2,2,left=.08,right=.95,bottom=.14,top=.81,hspace=.43,wspace=.23)
  for s in seeds:
   ax=f.add_subplot(grid[s//2,s%2]);plot(ax,key,s);ax.set_title(f'Seed {s}',loc='left',weight='bold');ax.set_xlim(.001, max(r['test'][K[0]] for r in rows)*1.1);ax.set_ylim(min(-5,min(r['test'][K[1]]*100 for r in rows)-3),max(100,max(r['test'][K[1]]*100 for r in rows)+3))
  f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.88),ncol=2,frameon=False);foot(f,'Bold = method-specific nondominated measured points; faint = dominated points. Lines are guides.',i);pdf.savefig(f);plt.close(f)
(OUT/'README.txt').write_text('Final synthetic ablation results\n\nMain report: ../pdf/synthetic_ablation_final_report.pdf\nFigures 01-08: PNG and vector PDF. Per-seed appendix: seed_frontiers_appendix.pdf.\nRaw results: ../style-reward-rank64-20261128/final-results.json\nBuild from repository root: bash scripts/python.sh scripts/report_final_synthetic.py\n\nBlue: our preference OT. Green: trace-matched isotropic projected OT.\nFrontiers are nondominated measured points within each method, not convex hulls.\nAverage plots share one lambda across seeds. Interpolated comparisons permit separate brackets per seed.\nAll numerical summaries and validation selections are provided as JSON; no settings or seeds are dropped.\n')
print('REPORT',report,'XMAX',XMAX,'Yrange',YMIN,YMAX)
