"""Exact serialized continuation of the small full-gradient control on CPU."""
import copy
import io

import pytest
import torch

from gpu_ot_comparison import snapshot
from gpu_ot_small_step_control import apply_adam_update
from gpu_ot_small_step_resume import require_exact_saved_features,restore_small_step_optimizer


def setup():
    generator=torch.Generator().manual_seed(329)
    params=[torch.nn.Parameter(torch.randn(2,3,generator=generator)*.2),
            torch.nn.Parameter(torch.zeros(3,2))]
    optimizer=torch.optim.AdamW(params,lr=1e-8,weight_decay=0)
    gradients=[torch.randn(12,generator=generator)*(i+1) for i in range(3)]
    return params,optimizer,gradients


def equal_nested(a,b):
    if isinstance(a,torch.Tensor):assert torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for key in a:equal_nested(a[key],b[key])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal_nested(x,y)
    else:assert a==b


def first_checkpoint():
    params,optimizer,gradients=setup()
    apply_adam_update(params,optimizer,gradients[0])
    return params,optimizer,gradients,snapshot(params,optimizer)


def test_serialized_step1_resumes_steps2_and3_bitwise_with_real_low_lr_adam():
    params,optimizer,gradients,saved=first_checkpoint()
    buffer=io.BytesIO();torch.save(saved,buffer);buffer.seek(0)
    serialized=torch.load(buffer,map_location='cpu',weights_only=True)
    expected=[]
    for gradient in gradients[1:]:
        delta,_=apply_adam_update(params,optimizer,gradient)
        expected.append((delta.clone(),snapshot(params,optimizer)))
    resumed=[torch.nn.Parameter(torch.full_like(p,9.)) for p in params]
    restored_optimizer=torch.optim.AdamW(resumed,lr=1e-8,weight_decay=0)
    restore_small_step_optimizer(resumed,restored_optimizer,serialized,expected_step=1)
    equal_nested(snapshot(resumed,restored_optimizer),serialized)
    for index,(gradient,(expected_delta,expected_state)) in enumerate(zip(gradients[1:],expected),start=2):
        delta,_=apply_adam_update(resumed,restored_optimizer,gradient)
        assert torch.equal(delta,expected_delta)
        equal_nested(snapshot(resumed,restored_optimizer),expected_state)
        assert {float(s['step']) for s in restored_optimizer.state.values()}=={float(index)}
    equal_nested(saved,serialized)  # The saved moment tensors were not aliased.


@pytest.mark.parametrize('key,bad_value',[
    ('lr',1e-5),('weight_decay',.01),('betas',(.8,.999)),
    ('eps',1e-6),('amsgrad',True),('maximize',True),
])
def test_resume_rejects_changed_optimizer_hyperparameters(key,bad_value):
    params,optimizer,_,saved=first_checkpoint()
    bad=copy.deepcopy(saved);bad['optimizer']['param_groups'][0][key]=bad_value
    with pytest.raises(ValueError):
        restore_small_step_optimizer(params,optimizer,bad,expected_step=1)


def test_resume_rejects_mixed_counters_and_missing_parameter_state():
    params,optimizer,_,saved=first_checkpoint()
    mixed=copy.deepcopy(saved)
    mixed['optimizer']['state'][0]['step']=torch.tensor(2.)
    with pytest.raises(ValueError):
        restore_small_step_optimizer(params,optimizer,mixed,expected_step=1)
    missing=copy.deepcopy(saved);del missing['optimizer']['state'][1]
    with pytest.raises(ValueError):
        restore_small_step_optimizer(params,optimizer,missing,expected_step=1)


def test_full_ragged_saved_feature_bank_requires_bitwise_equality():
    saved=[torch.ones(n,5) for n in [24,32,17,27]]
    exact=[v.clone() for v in saved]
    result=require_exact_saved_features(exact,saved)
    assert result['saved_features_bitwise_equal']
    assert result['saved_feature_max_abs_error']==0
    assert result['per_prompt_feature_max_abs']==[0.,0.,0.,0.]
    # A single FP32 neighboring value is well below the former1e-4 tolerance,
    # but changes the point where this sensitive small-step gradient is taken.
    exact[1][0,0]=torch.nextafter(exact[1][0,0],torch.tensor(float('inf')))
    assert float((exact[1]-saved[1]).abs().max())<1e-4
    with pytest.raises(ValueError,match='exact equality'):
        require_exact_saved_features(exact,saved)


def test_exact_feature_gate_rejects_dtype_shape_and_nonfinite_values():
    saved=[torch.ones(3,5)]
    for current in ([saved[0].double()],[torch.ones(2,5)],[torch.full((3,5),float('nan'))]):
        with pytest.raises(ValueError):
            require_exact_saved_features(current,saved)
