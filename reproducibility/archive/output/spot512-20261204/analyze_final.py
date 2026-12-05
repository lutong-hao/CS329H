"""Run local analyses only after the complete paired primary evaluation is collected."""
import json,os,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 complete=json.loads((HERE/'collected/heldout512/complete.json').read_text())
 scores=HERE/'collected/heldout512/primary-final/scores.json'
 rows=json.loads(scores.read_text());selection=json.loads((HERE/'selection.json').read_text())
 assert len(rows)==384
 assert {r['prompt_id'] for r in rows}==set(selection['heldout_ids'])
 assert all(sum(r['prompt_id']==pid for r in rows)==4 for pid in selection['heldout_ids'])
 assert complete['jobs'][0]['label']=='primary-final'
 env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR='/private/tmp/spot512-mpl')
 def run(script,*args):subprocess.run([sys.executable,str(HERE/script),*map(str,args)],env=env,check=True)
 run('audit_training_artifacts.py')
 run('analyze_optimizer_concentration.py')
 run('analyze_evaluation.py','--scores',scores,'--output',HERE/'heldout-evaluation.json')
 run('analyze_drift.py','--geometry',HERE/'collected/main512/geometry.pt',
   '--conditioning',HERE/'collected/spot512/conditioning.pt','--head',HERE/'collected/spot512/reward-head.pt',
   '--cache',HERE/'collected/spot512/cache','--features',HERE/'collected/heldout512/primary-final/features.pt',
   '--scores',scores,'--output',HERE/'heldout-drift.json')
 run('make_paired_gallery.py');run('build_report.py')
 print('Complete paired evaluation, feature-score consistency, drift decomposition, optimizer audit, and report built.',flush=True)
if __name__=='__main__':main()
