import json,statistics as s,bisect,collections
p='output/style-reward-rank64-20261128/final-results.json';d=json.load(open(p));rs=d['rows'];print(d['status'])
for key in sorted(set((r['world'],r['condition']) for r in rs)):
 rows=[r for r in rs if (r['world'],r['condition'])==key]
 if len(rows)!=152:continue
 print('\n',key)
 for target in [.02,.05,.1,.2]:
  vv=[]
  for seed in range(4):
   v=[]
   for method in ['preference','projected_isotropic']:
    rr=sorted([r for r in rows if r['seed']==seed and r['spec']['method']==method],key=lambda r:r['test']['normalized_preservation_error'])
    xx=[r['test']['normalized_preservation_error'] for r in rr];i=bisect.bisect_left(xx,target)
    if i==0 or i==len(rr): v.append(None);continue
    lo,hi=rr[i-1]['test'],rr[i]['test'];w=(target-xx[i-1])/(xx[i]-xx[i-1]);v.append(lo['teacher_gap_closed']+w*(hi['teacher_gap_closed']-lo['teacher_gap_closed']))
   vv.append(v)
  if all(None not in v for v in vv):
   diff=[v[0]-v[1] for v in vv];print(target,'means',*[round(s.mean(v[i] for v in vv),3) for i in [0,1]],'diffs',[round(x,3) for x in diff])
  else: print(target,'OUT_OF_RANGE',vv)
 print('val cap .1',end=' ')
 for method in ['preference','projected_isotropic']:
  chosen=[]
  for seed in range(4):
   cc=[r for r in rows if r['seed']==seed and r['spec']['method']==method and r['validation']['preservation_error']<=.1]
   if cc:chosen.append(max(cc,key=lambda r:(r['validation']['learned_utility'],-r['spec']['lambda'])))
  print(method,len(chosen),[(round(s.mean(r['test'][k] for r in chosen),3)) for k in ['teacher_gap_closed','normalized_preservation_error']],end='; ')
 print()
print('\nREADINESS')
for world in sorted(set(p.split('/')[0] for p in d['readiness'])):
 qq=[v for k,v in d['readiness'].items() if k.startswith(world+'/')];print(world,'passed',sum(v['passed'] for v in qq),'of',len(qq),'teacher style ratios',[round(v['teacher']['style_distance_ratio'],2) for v in qq])
