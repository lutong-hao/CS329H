"""Training-bank quality diagnostics; source human labels are not new SD1.5 comparisons."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(4)
def winner_tilt(winners):
    n=len(winners);uniform=torch.full((n,),1/n,dtype=torch.double)
    if not winners.any():return uniform,0.
    selected=winners.double()/winners.sum();low,high=0.,.8
    for _ in range(60):
        mix=(low+high)/2;w=(1-mix)*uniform+mix*selected
        if float(1/w.square().sum())>=n/2:low=mix
        else:high=mix
    return (1-low)*uniform+low*selected,low
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--geometry',required=True);ap.add_argument('--conditioning',required=True)
    ap.add_argument('--head',required=True);ap.add_argument('--manifest',required=True);ap.add_argument('--labels',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    load=lambda p:torch.load(p,map_location='cpu',weights_only=False)
    g,b,head=map(load,[a.geometry,a.conditioning,a.head]);manifest={r['prompt_id']:r for r in json.loads(Path(a.manifest).read_text())['prompts']}
    labels=json.loads(Path(a.labels).read_text());index={r['prompt_id']:i for i,r in enumerate(b['prompts'])};rows=[]
    w=head['visual_projection'].double();scale=head['logit_scale'].double().exp()
    for pid in g['prompt_ids']:
        assert b['prompts'][index[pid]]['split']=='train'
        items=manifest[pid]['teacher_images'];features=g['teacher_features'][pid].double();assert len(items)==len(features)
        assert [r['index'] for r in items]==list(range(len(items)))
        text=b['texts'][index[pid]].double()
        score=lambda f:scale*(torch.nn.functional.normalize(f@w.T,dim=-1)*text).sum(-1)
        teacher=score(features);student=score(g['original_features'][pid][:16].double())
        human=torch.tensor([labels[r['uid']]['wins']>0 for r in items]);weights,mix=winner_tilt(human)
        assert float(1/weights.square().sum())>=len(items)/2-1e-9
        rows.append({'prompt_id':pid,'teachers':len(items),'unique_teachers_with_observed_human_win':int(human.sum()),
            'student_mean':float(student.mean()),'uniform_teacher_mean':float(teacher.mean()),
            'uniform_teacher_gap':float(teacher.mean()-student.mean()),
            'human_winner_only_teacher_mean':float(teacher[human].mean()) if human.any() else None,
            'human_winner_vs_other_pickscore_gap':float(teacher[human].mean()-teacher[~human].mean()) if human.any() and (~human).any() else None,
            'illustrative_tilt_teacher_gap':float(weights@teacher-student.mean()),'illustrative_tilt_mixture':mix,
            'illustrative_tilt_effective_sample_size':float(1/weights.square().sum()),
            'teacher_scores':teacher.tolist(),'teacher_uids':[r['uid'] for r in items],'source_ever_won':human.tolist()})
    result={'training_prompts':len(rows),'teacher_images':sum(r['teachers'] for r in rows),
        'uniform_mean_teacher_gap':float(np.mean([r['uniform_teacher_gap'] for r in rows])),
        'uniform_fraction_prompts_with_positive_gap':float(np.mean([r['uniform_teacher_gap']>0 for r in rows])),
        'illustrative_tilt_mean_teacher_gap':float(np.mean([r['illustrative_tilt_teacher_gap'] for r in rows])),
        'prompts_without_observed_human_winner':sum(r['unique_teachers_with_observed_human_win']==0 for r in rows),
        'per_prompt':rows,'limitations':['Original human source comparisons use other dataset images as opponents; they do not label our generated SD1.5 images.',
            'Ever winning a comparison is a quality indicator, not a context-free absolute quality label.',
            'The bounded-ESS teacher tilt is an illustrative target-quality analysis only; it is not a GPU-trained result.',
            'Teacher tilting retains all images, limits its winner-mixture fraction to0.8 and enforces effective sample size at least half the bank; zero-winner banks stay uniform.']}
    Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='per_prompt'},indent=2))
if __name__=='__main__':main()
