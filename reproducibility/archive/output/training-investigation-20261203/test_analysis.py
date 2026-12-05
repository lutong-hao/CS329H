"""Numerical checks for the evidence reconstruction and its stated boundaries."""
import json,math
import numpy as np
import torch
from geomloss import SamplesLoss
from investigate import HERE,recover

def test_mds_recovers_arbitrary_metric_distances_and_sinkhorn():
    rng=np.random.default_rng(904)
    z=rng.normal(size=(12,5));rank=64
    pairs=[dict(left=i,right=j,quadratic_metric=float(((z[i]-z[j])**2).sum()),
                left_label=('teacher' if i<6 else 'original')+'-'+str(i if i<6 else i-6),
                right_label=('teacher' if j<6 else 'original')+'-'+str(j if j<6 else j-6),
                reward_difference=float(i-j)) for i in range(12) for j in range(i+1,12)]
    row=dict(local_metric_reward_check=dict(samples=12,rank=rank,records=pairs))
    q,ids,scores,check=recover(row)
    assert check['max_distance_error']<1e-11
    assert np.allclose(scores,np.arange(12))
    solver=SamplesLoss('sinkhorn',p=2,blur=math.sqrt(.05),scaling=.99,backend='tensorized')
    true=torch.tensor(z*math.sqrt(2/rank),dtype=torch.float64)
    assert abs(float(solver(q[6:],q[:6])-solver(true[6:],true[:6])))<1e-7

def test_all_published_original_and_adapted_costs_reproduced():
    result=json.loads((HERE/'mds-analysis.json').read_text())
    assert result['prompts']==200
    assert result['reconstruction_error']['max']<1e-10
    assert result['ot_reproduction_absolute_error']['max']<1e-6
    assert len(result['records'])==200

def test_mean_decomposition_and_combined_loss_bookkeeping():
    result=json.loads((HERE/'mds-analysis.json').read_text())
    alpha=np.array(result['line_alphas'])
    for row in result['records']:
        assert np.allclose(np.array(row['line_transport'])+.01*row['preservation']*alpha**2,row['line_combined'])
    assert np.isclose(result['mean_only_fraction_original'],
        sum(r['original_mean_term'] for r in result['records'])/sum(r['original_ot'] for r in result['records']))

def test_feature_preservation_and_matching_gradients_are_orthogonal():
    gen=torch.Generator().manual_seed(42)
    u=torch.linalg.qr(torch.randn(12,4,generator=gen,dtype=torch.float64))[0]
    x0=torch.randn(8,12,generator=gen,dtype=torch.float64)
    x=(x0+torch.randn(8,12,generator=gen,dtype=torch.float64)).requires_grad_(True)
    target=torch.randn(5,4,generator=gen,dtype=torch.float64)
    solver=SamplesLoss('sinkhorn',p=2,blur=.2,backend='tensorized')
    gt=torch.autograd.grad(solver(x@u,target),x)[0]
    d=x-x0;outside=d-(d@u)@u.T
    gp=torch.autograd.grad(outside.square().sum(),x)[0]
    assert abs(float((gt*gp).sum()))<1e-12

def test_cost_and_entropy_rescale_together():
    result=json.loads((HERE/'mechanisms.json').read_text())
    check=result['entropy_and_counts']['normalization_check']
    assert check['max_loss_error']<1e-12
    assert check['max_gradient_relative_error']<1e-12

def test_cpu_adam_control_distinguishes_policy_from_state_switch():
    a=json.loads((HERE/'mechanisms.json').read_text())['adam']
    assert a['all_observed_norms_exceed_10']
    assert a['full_history']['0.0']['10.0']['relative_difference_vs_clip1']<1e-12
    assert a['full_history']['1e-08']['10.0']['relative_difference_vs_clip1']<1e-5
    assert a['same_saved_clip1_history_next_step_displacement']['10.0']>a['same_saved_clip1_history_next_step_displacement']['1.0']
