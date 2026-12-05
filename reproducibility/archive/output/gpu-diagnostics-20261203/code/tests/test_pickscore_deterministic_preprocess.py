"""CPU contract checks; GPU repeatability is validated by the separate GPU control."""
from contextlib import contextmanager
import unittest

import torch

from distillation.models import PickScoreFeatures


@contextmanager
def deterministic(enabled):
    previous=torch.are_deterministic_algorithms_enabled()
    warn=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(enabled)
        yield
    finally:
        torch.use_deterministic_algorithms(previous,warn_only=warn)


def preprocessor():
    # Exercise actual tensor preprocessing without downloading model weights.
    obj=PickScoreFeatures.__new__(PickScoreFeatures)
    obj.resize=8;obj.crop=(8,8)
    obj.mean=torch.tensor([.2,.4,.6])[None,:,None,None]
    obj.std=torch.tensor([.25,.5,.75])[None,:,None,None]
    return obj


class PickScorePreprocessTests(unittest.TestCase):
    def test_constant_rgb_keeps_normalization_and_batch_shape(self):
        obj=preprocessor()
        rgb=torch.tensor([0.,.5,1.])[None,:,None,None]
        image=rgb.expand(2,3,16,32).clone()
        actual=obj.preprocess(image)
        expected=((rgb-obj.mean)/obj.std).expand(2,3,8,8)
        self.assertEqual(actual.shape,(2,3,8,8))
        torch.testing.assert_close(actual,expected,rtol=0,atol=1e-6)

    def test_wide_and_tall_coordinate_ramps_preserve_aspect_and_center(self):
        obj=preprocessor();obj.mean.zero_();obj.std.fill_(1)
        coordinate=torch.arange(32,dtype=torch.float32)/31
        wide=coordinate[None,None,None,:].expand(1,3,16,32).clone()
        tall=coordinate[None,None,:,None].expand(1,3,32,16).clone()
        # With 2x reduction, centered output samples hit original pixel centers
        # 8.5,10.5,...22.5; all are away from interpolation boundary effects.
        expected=(torch.arange(8,dtype=torch.float32)*2+8.5)/31
        torch.testing.assert_close(obj.preprocess(wide),expected[None,None,None,:].expand(1,3,8,8),rtol=0,atol=1e-6)
        torch.testing.assert_close(obj.preprocess(tall),expected[None,None,:,None].expand(1,3,8,8),rtol=0,atol=1e-6)

    def test_cpu_output_and_input_gradient_unchanged_by_deterministic_policy(self):
        obj=preprocessor();gen=torch.Generator().manual_seed(41)
        image=torch.rand(2,3,17,29,generator=gen)
        weight=torch.randn(2,3,8,8,generator=gen)
        values=[]
        for enabled in [False,True]:
            with deterministic(enabled):
                x=image.clone().requires_grad_(True)
                y=obj.preprocess(x)
                grad,=torch.autograd.grad((y*weight).sum(),x)
                values.append((y.detach(),grad))
        self.assertTrue(torch.equal(values[0][0],values[1][0]))
        self.assertTrue(torch.equal(values[0][1],values[1][1]))
        self.assertTrue(torch.isfinite(values[1][1]).all())
        self.assertGreater(float(values[1][1].norm()),0.)

    def test_differentiable_resize_matches_directional_difference(self):
        obj=preprocessor();gen=torch.Generator().manual_seed(62)
        x=torch.rand(1,3,19,31,generator=gen).requires_grad_(True)
        direction=torch.randn(x.shape,generator=gen);direction/=direction.norm()
        weights=torch.randn(1,3,8,8,generator=gen)
        with deterministic(True):
            loss=(obj.preprocess(x)*weights).sum()
            grad,=torch.autograd.grad(loss,x)
            analytic=float((grad*direction).sum())
            with torch.no_grad():
                eps=1e-3
                numerical=float(((obj.preprocess(x+eps*direction)-obj.preprocess(x-eps*direction))*weights).sum())/(2*eps)
        self.assertGreater(abs(analytic),1e-3)
        self.assertAlmostEqual(numerical,analytic,delta=2e-3*abs(analytic))


if __name__=='__main__':unittest.main()
