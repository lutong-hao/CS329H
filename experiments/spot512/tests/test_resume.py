import json
import pytest
import torch
from experiments.spot512.resume_utils import fingerprint,restore_checkpoint

def test_resume_preserves_adam_trajectory_and_ignores_history_newer_than_checkpoint(tmp_path):
    p=torch.nn.Parameter(torch.tensor([.3,-.7],dtype=torch.double));opt=torch.optim.AdamW([p],lr=.01,weight_decay=0)
    def step(p,opt,g):p.grad=torch.tensor(g,dtype=p.dtype);opt.step();opt.zero_grad(set_to_none=True)
    step(p,opt,[.2,-.1]);identity=fingerprint({'samples':16},[torch.ones(2)])
    state={'parameters':[p.detach().clone()],'optimizer':opt.state_dict(),'objective_fingerprint':identity,'variant':'gated_local','step':0,'accepted':1}
    path=tmp_path/'checkpoint.pt';torch.save(state,path)
    (tmp_path/'history.json').write_text(json.dumps([{'step':0,'accepted_scale':1.},{'step':1,'accepted_scale':None}]))
    step(p,opt,[-.3,.4]);expected=p.detach().clone()
    q=torch.nn.Parameter(torch.zeros_like(p));resumed=torch.optim.AdamW([q],lr=.9)
    start,accepted,history=restore_checkpoint(path,identity,'gated_local',[q],resumed)
    assert (start,accepted,len(history))==(1,1,1)
    step(q,resumed,[-.3,.4]);assert torch.equal(q,expected)

def test_changed_data_cannot_silently_resume(tmp_path):
    identity=fingerprint({'samples':16},[torch.ones(2)]);changed=fingerprint({'samples':16},[torch.tensor([1.,2.])])
    path=tmp_path/'checkpoint.pt';torch.save({'objective_fingerprint':identity},path)
    p=torch.nn.Parameter(torch.ones(2));opt=torch.optim.AdamW([p])
    with pytest.raises(ValueError,match='fingerprint'):restore_checkpoint(path,changed,'gated_local',[p],opt)
