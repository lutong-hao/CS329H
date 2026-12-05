"""Standard zero-initialized low-rank updates to late SigLIP attention layers.

W_eff = W + (alpha/r) B A. Base weights are frozen; adapters stay FP32.
Late-layer adaptation lets autograd omit the frozen encoder prefix on CPU.
"""
import math
import re
import torch
from torch import nn
from torch.nn import functional as F

CONFIG=dict(rank=16,alpha=32,dropout=.05,last_layers=4,projections=['q_proj','v_proj'],
            encoders=['vision_model','text_model'])

class LoRALinear(nn.Module):
    def __init__(self,base,rank,alpha,dropout):
        super().__init__();assert isinstance(base,nn.Linear)
        self.base=base.requires_grad_(False);self.scale=alpha/rank
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,dtype=torch.float32,device=base.weight.device))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,dtype=torch.float32,device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5));self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        update=F.linear(F.linear(self.dropout(x).to(self.lora_A.dtype),self.lora_A),self.lora_B)
        base=self.base(x)
        return base+update.to(base.dtype)*self.scale

def install(model,config=None):
    c=dict(CONFIG if config is None else config);model.requires_grad_(False);targets=[]
    for name,module in list(model.named_modules()):
        match=re.fullmatch(r'(vision_model|text_model)\.encoder\.layers\.(\d+)\.self_attn\.(q_proj|v_proj)',name)
        if not match:continue
        encoder,idx,projection=match.groups();total=getattr(model,encoder).config.num_hidden_layers
        if encoder not in c['encoders'] or projection not in c['projections'] or int(idx)<total-c['last_layers']:continue
        parent,leaf=name.rsplit('.',1)
        setattr(model.get_submodule(parent),leaf,LoRALinear(module,c['rank'],c['alpha'],c['dropout']))
        targets.append(name)
    assert len(targets)==len(c['encoders'])*c['last_layers']*len(c['projections'])
    assert all(('lora_' in name)==p.requires_grad for name,p in model.named_parameters())
    return dict(config=c,target_modules=targets,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))

def adapter_state(model):return {k:v.detach().cpu() for k,v in model.state_dict().items() if '.lora_' in k}
