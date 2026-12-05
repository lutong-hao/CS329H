"""Actual GeomLoss evaluation must not break the next parameter interpolation."""
import torch
import pytest
from distillation.transport import Transport
from gpu_ot_step_scale import copy_candidate_parameters,interpolate_parameters,transport_for_evaluation


def fixture():
    gen=torch.Generator().manual_seed(631)
    x=torch.randn(1,4,7,generator=gen)
    y=torch.randn(1,5,7,generator=gen)
    u=torch.linalg.qr(torch.randn(7,3,generator=gen)).Q
    geometry={'U':u,'root':torch.eye(3)[None]}
    return Transport(.05),x,y,geometry,torch.tensor([0])


def test_actual_transport_cannot_leak_into_next_scale_parameter_copy():
    transport,x,y,geometry,ids=fixture()
    parameter=torch.nn.Parameter(x.clone())
    initial=[x.clone()];endpoint=[x+.125]
    before=torch.is_grad_enabled()
    with torch.no_grad():
        values=[]
        for alpha in [0.,1e-4,.001,.01,.1,.25,.5,1.]:
            candidate=interpolate_parameters(initial,endpoint,alpha)
            copy_candidate_parameters([parameter],candidate)
            assert torch.equal(parameter.detach(),candidate[0])
            value=transport_for_evaluation(transport,parameter.detach(),y,geometry,ids)
            assert not torch.is_grad_enabled(), 'Sinkhorn leaked enabled-grad mode into next scale'
            assert isinstance(value,float)
            values.append(value)
        assert torch.equal(parameter.detach(),endpoint[0])
        assert values[0]!=values[-1]
    assert torch.is_grad_enabled()==before


def test_parameter_copy_is_safe_after_an_external_grad_mode_change():
    transport,x,y,geometry,ids=fixture()
    parameter=torch.nn.Parameter(torch.zeros(2))
    before=torch.is_grad_enabled()
    try:
        with torch.no_grad():
            # The installed GeomLoss currently changes this to True; the
            # regression also remains valid if a future release fixes that.
            transport(x,y,geometry,ids)
            torch.set_grad_enabled(True)
            copy_candidate_parameters([parameter],[torch.ones(2)])
            assert torch.equal(parameter.detach(),torch.ones(2))
            assert torch.is_grad_enabled(), 'The copy helper must preserve caller mode'
            torch.set_grad_enabled(False)
    finally:
        torch.set_grad_enabled(before)


def test_actual_transport_preserves_both_caller_modes_and_scalar_value():
    transport,x,y,geometry,ids=fixture()
    with torch.enable_grad():
        expected=float(transport(x,y,geometry,ids).detach())
    for enabled in (False,True):
        with torch.set_grad_enabled(enabled):
            actual=transport_for_evaluation(transport,x,y,geometry,ids)
            assert torch.is_grad_enabled()==enabled
            assert actual==expected


def test_transport_evaluation_restores_mode_if_sinkhorn_raises_after_enabling_grad():
    def failing_transport():
        torch.set_grad_enabled(True)
        raise RuntimeError('simulated failure after Sinkhorn enables gradients')
    for enabled in (False,True):
        with torch.set_grad_enabled(enabled):
            with pytest.raises(RuntimeError,match='simulated failure'):
                transport_for_evaluation(failing_transport)
            assert torch.is_grad_enabled()==enabled
