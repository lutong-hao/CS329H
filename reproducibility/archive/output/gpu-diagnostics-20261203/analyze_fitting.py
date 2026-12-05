"""Descriptive tiny-bank diagnostics; four dev prompts cannot establish quality gain."""
import json, statistics
from pathlib import Path
P=Path(__file__).resolve().parent;R=P/'collected/results'
progress=[json.loads(l) for l in (R/'progress.jsonl').read_text().splitlines() if l.strip()]
out={'scope':__doc__,'arms':{}}
base_gen={(r['pid'],r['seed']):r['score'] for r in json.loads((R/'base-generated-scores.json').read_text())} if (R/'base-generated-scores.json').exists() else {}
for arm in ['fixed','fresh','fresh-lr1e-4']:
 a={};steps=[r for r in progress if r.get('stage')=='train' and r.get('arm')==arm]
 if steps:a['train']={'steps':len(steps),'first':steps[0],'last':steps[-1],'median_update_seconds':statistics.median(r['seconds'] for r in steps)}
 f=R/f'{arm}-step64-noise-evaluation.json'
 if f.exists():
  rows=json.loads(f.read_text());a['heldout_corruption']={}
  for label,predicate in [('train_prompts',lambda r:r['pid']<4),('dev_prompts',lambda r:r['pid']>=4)]:
   rs=[r for r in rows if predicate(r)];a['heldout_corruption'][label]={'pair_draws':len(rs),'mean_loss':statistics.mean(r['loss'] for r in rs),'strict_positive_fraction':statistics.mean(r['logit']>0 for r in rs),'tie_fraction':statistics.mean(r['logit']==0 for r in rs),'accuracy_half_credit_ties':statistics.mean(float(r['logit']>0)+0.5*float(r['logit']==0) for r in rs)}
 f=R/f'{arm}-generated-scores.json'
 if f.exists() and base_gen:
  rows=json.loads(f.read_text());a['paired_generation']={}
  for label,pids in [('train_prompts',range(4)),('dev_prompts',range(4,8))]:
   ds=[r['score']-base_gen[r['pid'],r['seed']] for r in rows if r['pid'] in pids]
   means={pid:statistics.mean(r['score']-base_gen[r['pid'],r['seed']] for r in rows if r['pid']==pid) for pid in pids}
   a['paired_generation'][label]={'images':len(ds),'mean_delta':statistics.mean(ds),'mean_absolute_delta':statistics.mean(abs(x) for x in ds),'win_fraction':statistics.mean(x>0 for x in ds),'per_prompt_mean_delta':means,'caveat':'Only 4 prompts, one trained adapter per arm; descriptive diagnostic, not a significance claim.'}
 out['arms'][arm]=a
(P/'fitting-summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
