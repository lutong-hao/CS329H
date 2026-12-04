"""Strict continuation of the same experiment, including Adam state and history."""
import hashlib,json
from pathlib import Path
import torch

def fingerprint(settings,tensors):
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True,allow_nan=False).encode())
    for tensor in tensors:
        tensor=tensor.detach().cpu().contiguous()
        digest.update(str((tuple(tensor.shape),str(tensor.dtype))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()

def restore_checkpoint(path,identity,variant,params,optimizer):
    path=Path(path);state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('objective_fingerprint')!=identity:raise ValueError('Resume objective/data fingerprint differs')
    if state.get('variant')!=variant:raise ValueError('Resume variant differs')
    if 'optimizer' not in state:raise ValueError('Checkpoint lacks optimizer state; exact continuation is unavailable')
    if len(params)!=len(state['parameters']):raise ValueError('Resume parameter count differs')
    if any(p.shape!=q.shape or not torch.isfinite(q).all() for p,q in zip(params,state['parameters'])):
        raise ValueError('Resume parameter shape/nonfinite values')
    history=json.loads((path.parent/'history.json').read_text())
    start=int(state['step'])+1;history=[row for row in history if row['step']<start]
    if [row['step'] for row in history]!=list(range(start)):raise ValueError('Resume history is incomplete or misordered')
    if sum(row['accepted_scale'] is not None for row in history)!=state['accepted']:raise ValueError('Resume acceptance count differs')
    optimizer.load_state_dict(state['optimizer'])
    with torch.no_grad():
        for p,q in zip(params,state['parameters']):p.copy_(q)
    return start,int(state['accepted']),history
