"""Within-prompt spread; descriptive statistics, never changes to the loss."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def diversity(features, images=None, U=None):
    features = features.detach().double()
    if features.ndim != 2 or len(features) < 2 or not torch.isfinite(features).all():
        raise ValueError('Diversity requires at least two finite feature vectors')
    a, b = torch.triu_indices(len(features), len(features), offset=1, device=features.device)
    difference = features[a] - features[b]
    normalized = F.normalize(features, dim=-1)
    result = {
        'feature_pairwise_squared_l2': float(difference.square().sum(-1).mean()),
        'feature_pairwise_cosine_distance': float((1 - (normalized[a] * normalized[b]).sum(-1)).mean()),
    }
    if U is not None:
        U = U.to(device=features.device, dtype=features.dtype)
        projected = difference @ U
        outside = difference - projected @ U.T
        result.update(projected_pairwise_squared_l2=float(projected.square().sum(-1).mean()),
                      complement_pairwise_squared_l2=float(outside.square().sum(-1).mean()))
    if images is not None:
        images = torch.cat(images) if isinstance(images, (list, tuple)) else images
        if len(images) != len(features) or images.ndim != 4 or not torch.isfinite(images).all():
            raise ValueError('Images must match the feature sample count and have shape NCHW')
        # Pairwise pixel MSE is sensitive to pose/composition; it is not a quality score.
        distances = [(images[i].float() - images[j].float()).square().mean()
                     for i, j in zip(a.tolist(), b.tolist())]
        result['pixel_pairwise_mse'] = float(torch.stack(distances).mean())
    return result


@torch.no_grad()
def metric_reward_calibration(features, scores, U, root, *, labels=None):
    """Compare a fixed prompt's quadratic metric with finite reward differences.

    All rows must use the SAME prompt. Rows may concatenate teacher, original,
    and current-student samples; optional labels make those sources explicit.
    ``root`` follows Transport's convention H_c = root @ root.T. The quadratic
    is deliberately NOT divided by k: it has the scale of squared directional
    reward changes under the anchor-gradient second moment. Such a local
    approximation need not predict finite nonlinear reward differences.
    """
    features = torch.as_tensor(features).detach().double()
    if features.ndim != 2 or features.shape[0] < 2 or features.shape[1] < 1:
        raise ValueError('Calibration requires at least two feature rows from the same prompt')
    scores = torch.as_tensor(scores, device=features.device).detach().double()
    U = torch.as_tensor(U, device=features.device).detach().double()
    root = torch.as_tensor(root, device=features.device).detach().double()
    if scores.shape != (len(features),):
        raise ValueError('Calibration requires one scalar reward per feature row')
    if U.ndim != 2 or U.shape[0] != features.shape[1] or U.shape[1] < 1:
        raise ValueError('Subspace U must have shape [feature_dimension, rank]')
    if root.shape != (U.shape[1], U.shape[1]):
        raise ValueError('Metric root must have shape [rank, rank]')
    if not all(bool(torch.isfinite(value).all()) for value in (features, scores, U, root)):
        raise ValueError('Calibration inputs must be finite')
    if labels is not None and (len(labels) != len(features) or not all(isinstance(label, str) for label in labels)):
        raise ValueError('Optional labels must contain one string per feature row')

    left, right = torch.triu_indices(len(features), len(features), offset=1, device=features.device)
    difference = features[left] - features[right]
    quadratic = ((difference @ U) @ root).square().sum(-1)
    signed_reward = scores[left] - scores[right]
    squared_reward = signed_reward.square()
    if not all(bool(torch.isfinite(value).all()) for value in (quadratic, signed_reward, squared_reward)):
        raise ValueError('Calibration pairwise quantities overflowed')

    metric_scale, reward_scale = quadratic.max(), squared_reward.max()
    metric_unit = quadratic / metric_scale if metric_scale > 0 else quadratic
    reward_unit = squared_reward / reward_scale if reward_scale > 0 else squared_reward
    correlation = None
    if len(quadratic) >= 2:
        x, y = metric_unit - metric_unit.mean(), reward_unit - reward_unit.mean()
        xscale, yscale = x.abs().max(), y.abs().max()
        if xscale > 0 and yscale > 0:
            # Rescaling avoids overflow in the norm reduction and leaves
            # Pearson correlation unchanged; no uncertainty claim is made.
            x, y = x / xscale, y / yscale
            correlation = float(((x * y).sum() / (x.norm() * y.norm())).clamp(-1, 1))
    records = []
    for i, j, metric, signed, squared in zip(left.tolist(), right.tolist(), quadratic.tolist(),
                                             signed_reward.tolist(), squared_reward.tolist()):
        row = dict(left=i, right=j, quadratic_metric=metric,
                   reward_difference=signed, squared_reward_difference=squared)
        if labels is not None:
            row.update(left_label=labels[i], right_label=labels[j])
        records.append(row)
    return dict(samples=len(features), pairs=len(records), rank=U.shape[1], records=records,
                pearson_quadratic_vs_squared_reward=correlation,
                mean_quadratic_metric=float(metric_unit.mean() * metric_scale),
                mean_squared_reward_difference=float(reward_unit.mean() * reward_scale),
                metric_definition='||(f_i - f_j) U root||^2 = delta_z H_c delta_z^T; no division by rank.',
                reward_difference_orientation='score[left] - score[right]',
                interpretation='Descriptive within-prompt calibration of finite reward-difference magnitudes. The quadratic metric cannot predict preference sign. Pairwise observations share images and are not independent; this alone establishes neither independent image quality nor generalization. Correlation is null for fewer than two pairs or zero variance in either quantity.')
