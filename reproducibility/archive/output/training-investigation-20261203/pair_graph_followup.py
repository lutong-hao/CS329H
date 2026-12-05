"""Data-design diagnostic: graph connectivity, not simulated diffusion training."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'gpu-diagnostics-20261203/code/results/dpo-final-2026-12-03/training/preferences.jsonl.gz'

def graph_stats(bank,edges):
    parent={i:i for i in bank}
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in edges:parent[find(a)]=find(b)
    counts=defaultdict(int)
    for i in parent:counts[find(i)]+=1
    return len(counts),max(counts.values())/len(parent)

def main():
    banks=defaultdict(dict);groups=defaultdict(list)
    with gzip.open(SOURCE,'rt') as f:
        for line in f:
            row=json.loads(line);pid=row['prompt_id']
            for i,s in zip(row['image_indices'],row['scores']):banks[pid][i]=s
            groups[pid].append(tuple(row['image_indices']))
    result={'scope':__doc__,'prompts':len(banks),'epochs':{}}
    for epochs in [1,2,4,8]:
        outcomes=[]
        for pid,bank in banks.items():
            edges=list(groups[pid]);rng=np.random.default_rng(329+pid)
            for epoch in range(1,epochs):
                indices=rng.permutation(sorted(bank)).tolist()
                if len(indices)%2:indices.append(indices[0])
                edges.extend((a,b) for a,b in zip(indices[::2],indices[1::2]) if bank[a]!=bank[b])
            n,largest=graph_stats(bank,edges)
            outcomes.append((n,largest,len(edges)))
        result['epochs'][str(epochs)]={'fully_connected_prompt_fraction':float(np.mean([r[0]==1 for r in outcomes])),
            'mean_components':float(np.mean([r[0] for r in outcomes])),
            'mean_largest_component_image_fraction':float(np.mean([r[1] for r in outcomes])),
            'pair_presentations':sum(r[2] for r in outcomes)}
    result['unchanged_pair_reuse']='Repeating exactly the original edges leaves connectivity unchanged at every epoch count.'
    result['interpretation']='For unconstrained categorical DPO, each disconnected comparison component has an unconstrained common log-ratio offset. Diffusion parameters couple images, so this graph is not a proof of non-identifiability or a causal diagnosis of the real LoRA model. Re-pairing is a data-design ablation to test, not a demonstrated quality gain.'
    (HERE/'pair-graph-followup.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
