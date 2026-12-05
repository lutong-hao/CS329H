"""CPU check of frozen PickScore against cached source-pair human choices.

Only comparisons with both teacher UIDs present in the scored banks are used.
This is descriptive training-source agreement, never an independent benchmark.
"""
import argparse,collections,json,unicodedata
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
HERE=Path(__file__).resolve().parent
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s).split()).casefold()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--teacher-quality',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
 q=json.loads(Path(a.teacher_quality).read_text());selection=json.loads((HERE/'selection.json').read_text())
 captions={r['prompt_id']:norm(r['prompt']) for r in selection['prompts']};scores={}
 for r in q['per_prompt']:
  for uid,score in zip(r['teacher_uids'],r['teacher_scores']):
   assert uid not in scores;scores[uid]=(r['prompt_id'],score)
 pairs=collections.defaultdict(lambda:[0,0]);prompt=collections.defaultdict(list);ties=0;duplicate_self=0
 columns=['caption','image_0_uid','image_1_uid','has_label','label_0','label_1','best_image_uid']
 for file in sorted((HERE/'metadata-audit').glob('*.parquet')):
  for row in pq.read_table(file,columns=columns).to_pylist():
   ua,ub=row['image_0_uid'],row['image_1_uid']
   if ua not in scores or ub not in scores:continue
   pa,sa=scores[ua];pb,sb=scores[ub]
   assert pa==pb and norm(row['caption'])==captions[pa]
   if ua==ub:duplicate_self+=1;continue
   if not row['has_label'] or row['label_0']==row['label_1']:ties+=1;continue
   positive=row['label_0']>row['label_1'];winner=ua if positive else ub
   assert winner==row['best_image_uid']
   signed=(sa-sb)*(1 if positive else -1);accuracy=1. if signed>0 else (0. if signed<0 else .5)
   prompt[pa].append((accuracy,signed))
   key=(pa,*sorted([ua,ub]));pairs[key][int(winner==key[2])]+=1
 majority=collections.defaultdict(list);split_votes=0
 for (pid,ua,ub),(va,vb) in pairs.items():
  if va==vb:split_votes+=1;continue
  signed=(scores[ua][1]-scores[ub][1])*(1 if va>vb else -1)
  majority[pid].append(1. if signed>0 else (0. if signed<0 else .5))
 per=[{'prompt_id':pid,'source_comparisons':len(values),'pickscore_agreement':float(np.mean([v[0] for v in values])),
      'mean_human_winner_minus_loser_pickscore':float(np.mean([v[1] for v in values])),
      'unique_majority_pairs':len(majority[pid]),'unique_pair_majority_agreement':float(np.mean(majority[pid])) if majority[pid] else None} for pid,values in sorted(prompt.items())]
 result={'scored_prompts':len(q['per_prompt']),'scored_teacher_images':len(scores),'prompts_with_eligible_comparisons':len(per),
     'source_comparisons':sum(len(v) for v in prompt.values()),'unique_unordered_pairs':len(pairs),'split_vote_pairs':split_votes,
     'tied_or_unlabeled_source_rows':ties,'self_pairs_excluded':duplicate_self,
     'comparison_weighted_pickscore_agreement':float(np.mean([x[0] for v in prompt.values() for x in v])) if prompt else None,
     'equal_prompt_pickscore_agreement':float(np.mean([r['pickscore_agreement'] for r in per])) if per else None,
     'unique_pair_majority_agreement':float(np.mean([v for values in majority.values() for v in values])) if any(majority.values()) else None,
     'per_prompt':per,
     'limitations':['Both source images must be included in a scored teacher bank; this selects a subset of original comparisons.',
       'The frozen PickScore model may have been trained on related Pick-a-Pic data. This is descriptive source agreement, not an independent human evaluation.',
       'Repeated source comparisons are dependent; both raw comparison weighting and de-duplicated majority-pair summaries are reported.',
       'No generated SD1.5 image is labeled by these original source comparisons.']}
 Path(a.output).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='per_prompt'},indent=2))
if __name__=='__main__':main()
