"""Audit source-pair labels without treating them as labels for new SD1.5 pairs."""
import collections,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def main():
 path=HERE/'data/source-pair-labels.jsonl';unique={}
 for line in path.read_text().splitlines():
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  unique[(r['viewer_offset'],r['selected_uid'])]=r
 groups={};per_prompt={}
 for r in unique.values():
  side=int(r['selected_side']);other=1-side
  key=(r['selected_generator'],r.get(f'model_{other}'))
  group=groups.setdefault(key,collections.Counter());group['selected_images']+=1
  if not r.get('has_label') or r.get('label_0') is None or r.get('label_1') is None:
   group['unlabeled']+=1;continue
  a,b=float(r[f'label_{side}']),float(r[f'label_{other}']);outcome='win' if a>b else ('loss' if a<b else 'tie')
  group[outcome]+=1;per_prompt.setdefault(r['prompt_id'],collections.Counter())[outcome]+=1
 rows=[]
 for (selected,other),counts in groups.items():
  decisive=counts['win']+counts['loss'];rows.append({'teacher_generator':selected,'comparison_generator':other,**dict(counts),
    'win_fraction_among_decisive_source_pairs':counts['win']/decisive if decisive else None})
 result={'observed_selected_images':len(unique),'observed_prompts':len(per_prompt),'groups':sorted(rows,key=lambda r:-r['selected_images']),
  'scope':'Labels from the original provenance pair for downloaded teacher images. These are not human labels for our freshly generated SD1.5 images.',
  'limitations':['Metadata capture started partway through the download; earlier cached files have no metadata here.','Images can win or lose depending on their comparator.','Pairs with two selected teachers contribute one selected-image record for each side.']}
 (HERE/'teacher-source-label-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
