"""Recompute the shared-holdout table and a matched primary comparison."""
import hashlib
import json
from pathlib import Path

import numpy as np

root=Path('output/preference/shared-judge-holdout')
selection=json.loads((root/'selection.json').read_text())
data=(root/'manifest.jsonl').read_bytes()
assert hashlib.sha256(data).hexdigest()==selection['manifest_sha256']
cases=[json.loads(line) for line in data.splitlines()]
count=len(cases)
assert count==selection['rows']==800
assert len({r['ranking_id'] for r in cases})==len({r['prompt_key'] for r in cases})==count
assert len({r['hash_'+slot] for r in cases for slot in ('a','b')})==2*count
manifest_order=[(r['ranking_id'],r['label']) for r in cases]
accuracies={}
outcomes={}
for group in ('frozen','lora','rae'):
    rows=[json.loads(line) for line in (root/(group+'-predictions.jsonl')).read_text().splitlines()]
    report=json.loads((root/(group+'-report.json')).read_text())
    assert report['selection']==selection
    assert [(r['ranking_id'],r['label']) for r in rows]==manifest_order
    assert all(set(r['margins'])==set(report['models']) for r in rows)
    assert len(rows)==count
    for name,record in report['models'].items():
        scores=np.array([r['margins'][name] for r in rows])
        assert np.isfinite(scores).all()
        right=(scores>0)==np.array([r['label'] for r in rows])
        assert int(right.sum())==record['correct']
        assert float(right.mean())==record['accuracy']
        assert name not in outcomes
        outcomes[name]=right
        accuracies[name]=dict(record,group=group)
indices=np.random.default_rng(3291205).integers(count,size=(20000,count),dtype=np.int32)
def compare(rae_name, cloud_name):
    a=outcomes[rae_name]
    b=outcomes[cloud_name]
    delta=a.astype(np.int8)-b
    ci=np.quantile(delta[indices].mean(axis=1),[.025,.975]).tolist()
    return dict(rae_checkpoint=rae_name,cloud_checkpoint=cloud_name,rae_minus_cloud=float(delta.mean()),
                paired_95pct_interval=ci,rae_only=int((a&~b).sum()),cloud_only=int((b&~a).sum()))

comparisons={name:compare('heads_80k/bilinear_r64.pt',name) for name in
             ('9.93M transformer (60k sweep winner)','9.93M transformer (360k scratch)')}
best_rae=max((name for name in accuracies if name.endswith('.pt')),key=lambda name:accuracies[name]['accuracy'])
best_cloud=max((name for name in accuracies if accuracies[name]['group'] in ('frozen','lora') and name!='SigLIP similarity'),
               key=lambda name:accuracies[name]['accuracy'])
comparisons['observed_leaders']=compare(best_rae,best_cloud)
asset=(root/'candidate-provenance.json')
independent=json.loads((root/'local-membership-check.json').read_text())
assert all(not any(check.values()) for check in independent['checks'].values())
summary=dict(selection=selection,candidate_provenance=json.loads(asset.read_text()),models=accuracies,
             paired_comparisons=comparisons,comparison_method='Paired bootstrap over unique holdout prompts, 20,000 replicates',
             independent_local_checks=independent,
             exclusions_limit='Rae membership is reconstructed; pixel hashing checked cloud data, while prompt and UID checks covered Rae and the official splits.')
stage=root/'report.tmp'
stage.write_text(json.dumps(summary,indent=2)+'\n')
stage.replace(root/'report.json')
for name,record in sorted(accuracies.items(),key=lambda x:-x[1]['accuracy']):
    print(f'{name:59s} {record["correct"]:3d}/{count} {100*record["accuracy"]:.2f}% ties {record["tied_scores"]}')
print(comparisons)
