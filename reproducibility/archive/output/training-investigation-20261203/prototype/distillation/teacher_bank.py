"""Validated real-image prefixes in fixed-capacity cached teacher banks."""
import torch


def counts(bank, *, feature_key='features', required=False):
    """Return CPU int64 counts; padded features never constitute observations."""
    features = bank[feature_key]
    if features.ndim != 3 or features.shape[1] < 2:
        raise ValueError('Teacher feature bank must have shape [prompts, capacity>=2, features]')
    value = bank.get('teacher_counts')
    if value is None:
        if required:
            raise ValueError('Variable teacher bank requires teacher_counts')
        return torch.full((len(features),), features.shape[1], dtype=torch.long)
    if (not isinstance(value, torch.Tensor) or value.ndim != 1 or len(value) != len(features)
            or value.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
        raise ValueError('teacher_counts must contain one integer per prompt')
    value = value.detach().cpu().long()
    if bool(((value < 2) | (value > features.shape[1])).any()):
        raise ValueError('teacher_counts must be between two and the feature capacity')
    if 'teacher_mask' in bank:
        mask = bank['teacher_mask']
        expected = torch.arange(features.shape[1])[None] < value[:, None]
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or not torch.equal(mask.cpu(), expected):
            raise ValueError('Teacher mask must select exactly the valid prefix for each prompt')
    return value


def training_samples(cfg, count, rng):
    """Return student count and selected teacher indices for one OT problem."""
    policy = getattr(cfg, 'ot_sample_policy', 'fixed')
    if policy in {'match_teacher', 'all_teachers'}:
        # Every valid SDXL target is used once; original-student geometry
        # anchors never enter this empirical teacher target distribution.
        if not getattr(cfg, 'variable_teacher_samples', False):
            raise ValueError(f'{policy} requires a variable teacher bank')
        if not 2 <= count <= cfg.teacher_samples:
            raise ValueError('Teacher count exceeds the configured capacity')
        # Balanced OT permits different empirical sample counts. Cached teacher
        # features are cheap; fresh student generation/backprop determines cost.
        student_count = count if policy == 'match_teacher' else cfg.student_batch
        return student_count, torch.arange(count)
    if policy != 'fixed':
        raise ValueError('Unknown OT sample policy')
    if count != cfg.teacher_samples or cfg.teacher_batch > count:
        raise ValueError('Fixed OT sampling requires the configured teacher count')
    return cfg.student_batch, torch.randperm(count, generator=rng)[:cfg.teacher_batch]
