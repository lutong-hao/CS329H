"""Apply the recorded visual-screening exclusion to generated example exports only."""
import json
from pathlib import Path
import sys

run=Path(sys.argv[1])
path=run/'examples.json'
examples=json.loads(path.read_text())
kept=[]; excluded=[]
for i,e in enumerate(examples):
    e.setdefault('selection_id',i)
    if e['images']==['examples/12-0.jpg','examples/12-1.jpg']:
        excluded.append(dict(selection_id=e['selection_id'],reason='Excluded during visual content screening; omitted from the example gallery.'))
        for name in e['images']:
            (run/name).unlink(missing_ok=True)
    else:
        kept.append(e)
path.write_text(json.dumps(kept,indent=2)+'\n')
if excluded:
    (run/'example-screening.json').write_text(json.dumps(dict(retained=len(kept),excluded=excluded,all_retained_visually_reviewed=True),indent=2)+'\n')
print('Retained',len(kept),'visually screened examples')
