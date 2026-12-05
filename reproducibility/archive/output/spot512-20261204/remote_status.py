"""Read-only compact status for the current diagnostics job."""
import json,subprocess
from pathlib import Path
ROOT=Path('/opt/cs329h/results')
def read(path,default=None):
 p=ROOT/path
 try:return json.loads(p.read_text()) if p.exists() else default
 except json.JSONDecodeError:return default
def main():
 history=read('main512/gated_local/history.json',[])
 cachelog=ROOT/'spot512/cache-progress.jsonl';last=None
 if cachelog.exists():
  for line in cachelog.read_text().splitlines()[::-1]:
   try:last=json.loads(line);break
   except json.JSONDecodeError:continue
 result={'cache':last,'cache_complete':read('spot512/cache.complete.json'),'train_data_ready':Path('/opt/cs329h/spot-data/train.ready.json').exists(),
   'geometry_ready':(ROOT/'main512/geometry.pt').exists(),'main_updates':len(history),
   'last_update':{k:v for k,v in history[-1].items() if k not in ['gradient_images','gradient_agreement','trials','before','after']} if history else None,
   'main_complete':read('main512/complete.json'),'main_failure':read('main512/failure.json'),'eval_complete':read('heldout512/complete.json'),
   'eval_failure':read('heldout512/failure.json'),'roundtrip':read('main512/adapter-roundtrip.json'),
   'eval_images':len(read('heldout512/primary-final/scores.json',[])),
   'services':subprocess.run(['systemctl','is-active','spot512-cache-v7.service','spot512-main-phase.service','spot512-target-phase.service','spot512-late-phase.service'],text=True,capture_output=True).stdout.splitlines(),
   'target_complete':read('target-probe512/complete.json'),'target_failure':read('target-probe512/failure.json'),
   'target_process':read('target-probe512-process.json'),'late_process':read('late-gradient-process.json'),
   'late_gradient':read('main512/late-gradient.json')}
 if history:
  row=history[-1];accepted=next((t for t in row['trials'] if t['scale']==row['accepted_scale']),None)
  result['last_update_diagnostics']={'objective_before':row['before']['total'],'objective_after':row['after']['total'] if row['after'] else None,
    'candidate_scales':[t['scale'] for t in row['trials']],
    'score_change_from_base':accepted['mean_score_change'] if accepted else None,
    'max_batch_mean_drift_ratio':accepted['max_normalized_drift'] if accepted else None,
    'max_guard_mean_drift_ratio':accepted['max_guard_normalized_drift'] if accepted else None,
    'image_half_gradient_cosine':row.get('gradient_agreement',{}).get('within_prompt_sample_halves_cosine')}
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
