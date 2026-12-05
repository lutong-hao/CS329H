"""Same-prompt historical baseline comparison; not a paired-noise resolution ablation."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def main():
 source=ROOT/'github-publish/results/public1k-debug-2026-12-03/public1k64-pres1e-2-256-min14-dev200-fp32-benchmark-evaluation/checkpoint-000010/evaluation.jsonl.gz'
 config=ROOT/'github-publish/results/public1k-debug-2026-12-03/public1k64-pres1e-2-256-min14-dev200-fp32/resolved-config.json'
 selection=json.loads((HERE/'selection.json').read_text());ids=selection['heldout_ids'];old={}
 with gzip.open(source,'rt') as stream:
  for line in stream:
   r=json.loads(line)
   if r['prompt_id'] in ids:old[r['prompt_id']]={k:r[k] for k in ['prompt_id','original_pickscore','samples']}
 assert set(old)==set(ids)
 load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
 bank=load(HERE/'collected/spot512/conditioning.pt');old_config=json.loads(config.read_text());new_config=bank['config']
 keys=['student_model','student_revision','pickscore_model','pickscore_revision','processor_revision','precision','strict_numerics','student_steps','student_guidance']
 matches={key:{'old':old_config[key],'new':new_config[key]} for key in keys}
 assert all(r['old']==r['new'] for r in matches.values())
 rows=[]
 for pid in ids:
  new=[load(HERE/f'collected/spot512/cache/{pid}/{j:03d}.pt') for j in range(4)]
  previous=old[pid];assert len(previous['samples'])==4
  a=float(np.mean([r['original_pickscore'] for r in previous['samples']]));b=float(np.mean([r['score'] for r in new]))
  assert abs(a-previous['original_pickscore'])<1e-5
  rows.append({'prompt_id':pid,'historical_256_mean':a,'current_512_mean':b,'difference':b-a,
       'identical_seed_sets':{r['seed'] for r in previous['samples']}=={r['seed'] for r in new}})
 delta=np.array([r['difference'] for r in rows]);rng=np.random.default_rng(329512)
 boot=delta[rng.integers(0,len(rows),size=(20000,len(rows)))].mean(1)
 result={'prompts':len(rows),'images_per_prompt_per_run':4,'historical_256_mean':float(np.mean([r['historical_256_mean'] for r in rows])),
    'current_512_mean':float(np.mean([r['current_512_mean'] for r in rows])),'mean_difference':float(delta.mean()),
    'prompt_bootstrap_95_ci':np.quantile(boot,[.025,.975]).tolist(),'fraction_prompts_with_higher_current_512_mean':float((delta>0).mean()),
    'prompts_with_identical_seed_sets':sum(r['identical_seed_sets'] for r in rows),'matched_model_and_sampling_settings':matches,
    'historical_source':str(source.relative_to(ROOT)),'historical_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
    'per_prompt':rows,'limitations':['Both sides are unadapted SD1.5. This compares original baselines, not training gains.',
       'Prompts and named model revisions/settings match, but noise seeds, compute environment and implementation versions are not controlled.',
       'Therefore the difference is a historical same-prompt comparison, not an isolated causal effect of resolution.',
       'PickScore is not independent human visual-quality evidence.']}
 (HERE/'resolution-baseline-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k not in ['per_prompt','matched_model_and_sampling_settings']},indent=2))
if __name__=='__main__':main()
