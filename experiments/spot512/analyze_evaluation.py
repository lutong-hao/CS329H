"""Paired prompt-cluster evaluation; never treat seeds as independent prompts."""
import argparse,collections,json
from pathlib import Path
import numpy as np

def summarize(rows,replicates=20000,scope='heldout-development'):
 groups=collections.defaultdict(list)
 seen=set()
 for r in rows:
  key=(r['prompt_id'],r['seed']);assert key not in seen;seen.add(key)
  groups[r['prompt_id']].append(r)
 assert groups
 prompt=[]
 for pid,rs in sorted(groups.items()):
  delta=np.array([r['score']-r['base_score'] for r in rs])
  prompt.append({'prompt_id':pid,'samples':len(rs),'base_mean':float(np.mean([r['base_score'] for r in rs])),
      'trained_mean':float(np.mean([r['score'] for r in rs])),'mean_delta':float(delta.mean()),
      'mean_feature_drift_squared':float(np.mean([r['feature_drift_squared'] for r in rs])),
      'positive_seed_fraction':float((delta>0).mean())})
 deltas=np.array([r['mean_delta'] for r in prompt]);rng=np.random.default_rng(329512)
 boot=deltas[rng.integers(0,len(deltas),size=(replicates,len(deltas)))].mean(1)
 scope_notes={
   'heldout-development':'These prompts come from the original development split used in earlier comparisons; they are held out from this run, not an untouched final benchmark.',
   'training-seen':'These prompts and image seeds were used in gradient updates; this measures training-sample fit, not generalization.',
   'training-geometry-only':'These prompts were trained, but these image seeds were excluded from gradient updates. Their original features were used in geometry, so this is not a fully held-out procedure.'}
 assert scope in scope_notes
 return {'prompts':len(prompt),'images':len(rows),'samples_per_prompt':sorted(set(r['samples'] for r in prompt)),
     'scope':scope,
     'mean_pickscore_change':float(deltas.mean()),'prompt_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),
     'median_prompt_change':float(np.median(deltas)),'fraction_prompts_improved':float((deltas>0).mean()),
     'prompt_change_sd':float(deltas.std(ddof=1)) if len(deltas)>1 else None,
     'paired_image_win_fraction':float(np.mean([r['score']>r['base_score'] for r in rows])),
     'base_mean':float(np.mean([r['base_mean'] for r in prompt])),
     'trained_mean':float(np.mean([r['trained_mean'] for r in prompt])),
     'mean_feature_drift_squared':float(np.mean([r['mean_feature_drift_squared'] for r in prompt])),
     'prompt_results':prompt,
     'method':'Equal prompt weight; paired fixed noise; percentile95% bootstrap resamples prompts with all their seeds together;20000 replicates.',
     'limitations':['PickScore is the training preference model, so this does not establish independent human preference improvement.',
         scope_notes[scope],
         'A confidence interval excluding zero establishes a mean change on this held-out prompt pool, not a practically large change.',
         'Intermediate checkpoints are descriptive learning curves; the final checkpoint is predeclared, not selected using held-out scores.']}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--scores',required=True);ap.add_argument('--output',required=True)
 ap.add_argument('--scope',choices=['heldout-development','training-seen','training-geometry-only'],default='heldout-development');a=ap.parse_args()
 result=summarize(json.loads(Path(a.scores).read_text()),scope=a.scope);Path(a.output).write_text(json.dumps(result,indent=2))
 print(json.dumps({k:v for k,v in result.items() if k!='prompt_results'},indent=2))
if __name__=='__main__':main()
