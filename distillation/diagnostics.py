"""Small diagnostics shared by CPU checks and real-model GPU probes."""
import math
import torch


class GradientTrace:
    """Record VJP norms without retaining activation tensors or altering gradients.

    The caller supplies an unscaled scalar VJP. Each backward call is a separate
    component; clear() separates components. Nonfinite values fail loudly.
    """
    def __init__(self):
        self.values = {}
        self.leaves = []

    def watch(self, name, tensor):
        if tensor.requires_grad:
            if tensor.is_leaf:
                self.leaves.append(tensor)
            def record(gradient):
                value = gradient.detach().double()
                if not torch.isfinite(value).all():
                    raise FloatingPointError(f'Nonfinite gradient at {name}')
                self.values.setdefault(name, []).append(dict(
                    l2=float(value.norm()), max_abs=float(value.abs().max()),
                    elements=value.numel()))
            tensor.register_hook(record)
        return tensor

    def clear(self):
        self.values.clear()


def diversity(features):
    """Mean distinct-pair squared feature distance, without dimension scaling."""
    if features.ndim != 2 or len(features) < 2:
        raise ValueError('Diversity requires at least two feature rows')
    return float(torch.pdist(features.detach().float()).square().mean())


def module_gradient_norms(names, gradients):
    result = {}
    for name, gradient in zip(names, gradients):
        module = name.split('.lora_')[0]
        result[module] = result.get(module, 0.) + float(gradient.double().square().sum())
    return {name: math.sqrt(value) for name, value in result.items()}


def metric_reward_agreement(features, scores, u, root):
    """Compare frozen quadratic costs to actual squared reward differences."""
    a, b = torch.triu_indices(len(features), len(features), offset=1)
    delta = (features[a] - features[b]) @ u @ root
    prediction = delta.square().sum(-1).double()
    actual = (scores[a] - scores[b]).square().double()
    p, q = prediction - prediction.mean(), actual - actual.mean()
    denominator = p.norm() * q.norm()
    return dict(pairs=len(a), metric_cost_mean=float(prediction.mean()),
                reward_difference_squared_mean=float(actual.mean()),
                correlation=float((p @ q) / denominator) if denominator > 0 else None)
