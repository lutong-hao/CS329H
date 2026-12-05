"""Contracts for reusing only the initial gradient in real small-lr Adam training."""
import copy

import pytest
import torch

from gpu_ot_small_step_control import apply_adam_update, validate_saved_initial_gradient


def gradient_fixture():
    params=[torch.nn.Parameter(torch.zeros(2,3)),torch.nn.Parameter(torch.zeros(3,2))]
    counts=[24,32,17,27]
    prompts=[{'prompt_id':pid} for pid in [70,275,511,999]]
    seeds=[list(range(1000*i,1000*i+n)) for i,n in enumerate(counts)]
    generator=torch.Generator().manual_seed(329)
    vectors=[[torch.randn(12,generator=generator)] for _ in counts]
    total=torch.zeros(12)
    for row in vectors:total.add_(row[0])
    saved={'components':False,'vectors':[total],'per_prompt_vectors':vectors}
    report={'label':'common-step1','components':False,'global':{'norm':float(total.double().norm())},
            'per_prompt':[{'prompt_id':p['prompt_id'],'norm':float(v[0].double().norm())} for p,v in zip(prompts,vectors)],
            'per_image':[{'prompt_id':p['prompt_id'],'sample':j,'seed':s,'feature_replay_max_abs':0.}
                         for p,ss in zip(prompts,seeds) for j,s in enumerate(ss)]}
    return params,prompts,seeds,saved,report


def test_saved_full_gradient_validates_exact_ragged_bank_and_prompt_sum():
    params,prompts,seeds,saved,report=gradient_fixture()
    before=saved['vectors'][0].clone()
    result=validate_saved_initial_gradient(saved,report,prompts,seeds,params)
    assert result['images']==100 and result['prompts']==4
    assert result['exact_prompt_vector_sum'] and result['exact_original_feature_replay']
    assert torch.equal(before,saved['vectors'][0])


@pytest.mark.parametrize('corruption',['seed','replay','sum','shape','nonfinite','report_norm'])
def test_saved_gradient_rejects_wrong_inputs_or_corrupt_vectors(corruption):
    params,prompts,seeds,saved,report=gradient_fixture()
    if corruption=='seed':report['per_image'][3]['seed']+=1
    elif corruption=='replay':report['per_image'][3]['feature_replay_max_abs']=1e-7
    elif corruption=='sum':saved['per_prompt_vectors'][0][0][0]+=.5
    elif corruption=='shape':saved['vectors'][0]=saved['vectors'][0][None]
    elif corruption=='nonfinite':saved['vectors'][0][0]=float('nan')
    elif corruption=='report_norm':report['global']['norm']*=2
    with pytest.raises(ValueError):
        validate_saved_initial_gradient(saved,report,prompts,seeds,params)


def test_real_fresh_low_lr_adam_matches_first_step_formula_and_scaled_old_update():
    initial=[torch.tensor([[.1,.2,.3],[.4,.5,.6]]),torch.zeros(3,2)]
    gradient=torch.tensor([0.,0.,0.,0.,0.,0.,-.7,.3,-.01,1.2,0.,1e-9])
    low=[torch.nn.Parameter(v.clone()) for v in initial]
    high=[torch.nn.Parameter(v.clone()) for v in initial]
    low_optimizer=torch.optim.AdamW(low,lr=1e-8,weight_decay=0)
    high_optimizer=torch.optim.AdamW(high,lr=1e-5,weight_decay=0)
    assert not low_optimizer.state and not high_optimizer.state
    low_delta,raw=apply_adam_update(low,low_optimizer,gradient)
    high_delta,_=apply_adam_update(high,high_optimizer,gradient)
    clipped=gradient*min(1.,1./(raw+1e-6))
    expected=-1e-8*clipped/(clipped.abs()+1e-8)
    torch.testing.assert_close(low_delta,expected,rtol=3e-7,atol=3e-15)
    torch.testing.assert_close(low_delta,.001*high_delta,rtol=3e-7,atol=3e-15)
    assert torch.equal(low[0],initial[0])
    for lp,hp in zip(low,high):
        ls,hs=low_optimizer.state[lp],high_optimizer.state[hp]
        assert float(ls['step'])==float(hs['step'])==1
        assert torch.equal(ls['exp_avg'],hs['exp_avg'])
        assert torch.equal(ls['exp_avg_sq'],hs['exp_avg_sq'])


def test_low_lr_optimizer_advances_actual_moments_for_new_second_and_third_gradients():
    initial=[torch.zeros(2,3),torch.zeros(3,2)]
    actual=[torch.nn.Parameter(v.clone()) for v in initial]
    expected=[torch.nn.Parameter(v.clone()) for v in initial]
    ao=torch.optim.AdamW(actual,lr=1e-8,weight_decay=0)
    eo=torch.optim.AdamW(expected,lr=1e-8,weight_decay=0)
    generator=torch.Generator().manual_seed(50)
    for step in range(1,4):
        gradient=torch.randn(12,generator=generator)*step
        apply_adam_update(actual,ao,gradient)
        eo.zero_grad(set_to_none=True)
        for p,g in zip(expected,gradient.split(6)):p.grad=g.reshape(p.shape).clone()
        torch.nn.utils.clip_grad_norm_(expected,1.,error_if_nonfinite=True)
        eo.step()
        for ap,ep in zip(actual,expected):
            assert torch.equal(ap,ep)
            assert float(ao.state[ap]['step'])==float(eo.state[ep]['step'])==step
            assert torch.equal(ao.state[ap]['exp_avg'],eo.state[ep]['exp_avg'])
            assert torch.equal(ao.state[ap]['exp_avg_sq'],eo.state[ep]['exp_avg_sq'])


def test_nonfinite_update_is_rejected_without_creating_optimizer_state():
    params=[torch.nn.Parameter(torch.zeros(2))]
    optimizer=torch.optim.AdamW(params,lr=1e-8,weight_decay=0)
    with pytest.raises(ValueError):
        apply_adam_update(params,optimizer,torch.tensor([1.,float('nan')]))
    assert torch.count_nonzero(params[0])==0
    assert not optimizer.state
