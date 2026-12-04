from contextlib import contextmanager
from types import SimpleNamespace
import torch
from experiments.spot512.gated_sampling import sample_gated
from experiments.spot512.analyze_geometry_stability import head_gradients

class ToySampler:
    def __init__(self,trainable):
        self.adapter=torch.nn.Parameter(torch.tensor(.1),requires_grad=trainable)
        self.pipe=SimpleNamespace(unet=SimpleNamespace(parameters=lambda:[self.adapter]))
        self.scheduler=SimpleNamespace(timesteps=list(range(10)));self.enabled=True
    @contextmanager
    def original(self):
        self.enabled=False;self.adapter.requires_grad_(False)
        try:yield
        finally:self.enabled=True;self.adapter.requires_grad_(True)
    @torch.no_grad()
    def freeze_prefix(self,noise,conditioning,steps):
        assert not self.enabled
        return noise*2**(10-steps)
    def sample(self,noise,conditioning,steps,checkpointing,prefix):
        assert self.enabled
        for _ in range(steps):prefix=prefix*2+self.adapter
        return prefix

def test_gated_derivative_excludes_early_adapter_updates():
    model=ToySampler(True);value=sample_gated(model,torch.tensor(1.),None,2)
    grad=torch.autograd.grad(value,model.adapter)[0]
    assert torch.equal(grad,torch.tensor(3.))
    assert model.adapter.requires_grad

def test_gated_inference_does_not_reenable_parameter_gradients():
    model=ToySampler(False);value=sample_gated(model,torch.tensor(1.),None,2)
    assert not value.requires_grad and not model.adapter.requires_grad

def test_closed_form_reward_head_gradient_matches_autograd():
    torch.manual_seed(25);f=torch.randn(7,8,dtype=torch.double,requires_grad=True);t=torch.randn(5,dtype=torch.double)
    head={'visual_projection':torch.randn(5,8,dtype=torch.double),'logit_scale':torch.tensor(2.,dtype=torch.double)}
    score=head['logit_scale'].exp()*(torch.nn.functional.normalize(f@head['visual_projection'].T,dim=-1)*t).sum(-1)
    expected=torch.autograd.grad(score.sum(),f)[0]
    assert torch.allclose(head_gradients(f.detach(),t,head),expected,atol=1e-12,rtol=1e-12)
