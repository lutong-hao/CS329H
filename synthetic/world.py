from __future__ import annotations

import torch


class World:
    """Oracle data source. Its hidden factors are never passed to training losses."""

    def __init__(self, cfg, device="cpu"):
        self.cfg, self.device = cfg, device
        d, r = cfg["dim"], cfg["rank"]
        assert 0 < r <= d - 2
        gen = torch.Generator().manual_seed(cfg["seed"])
        q = torch.linalg.qr(torch.randn(d, d, generator=gen)).Q
        lam = torch.arange(1, r + 1, dtype=torch.float32).pow(-cfg.get("spectrum_power", 0.0))
        lam = lam / lam.sum()
        self.Q = q.to(device)
        self.U = self.Q[:, :r]
        self.V = self.Q[:, r:]
        self.A = (self.U * lam.sqrt().to(device)) @ self.U.T
        self.eigenvalues = lam.to(device)
        a = torch.randn(cfg["catalog_size"], r, generator=gen)
        # Retain a genuinely multimodal content catalog with moderate score scale.
        a = a / a.square().mean().sqrt()
        self.content = a.to(device) @ self.U.T
        style_count = len(cfg['student_style'])
        if style_count < 2 or len(cfg['teacher_style']) != style_count:
            raise ValueError('Teacher and student need the same number of styles (at least two)')
        for name in ('student_style', 'teacher_style'):
            p = torch.tensor(cfg[name])
            if not torch.isfinite(p).all() or (p < 0).any() or abs(p.sum().item() - 1) > 1e-6:
                raise ValueError(f'{name} must be a probability distribution')
        angles = torch.arange(style_count) * (2 * torch.pi / style_count)
        s = torch.stack([angles.cos(), angles.sin()], dim=1) * cfg["style_radius"]
        self.styles = s.to(device) @ self.Q[:, r:r + 2].T
        self.student_style = torch.tensor(cfg["student_style"], device=device)
        self.teacher_style = torch.tensor(cfg["teacher_style"], device=device)
        counts = [cfg["train_contexts"], cfg["val_contexts"], cfg["test_contexts"]]
        contexts = torch.randn(sum(counts), d, generator=gen).to(device)
        self.contexts = dict(zip(["train", "val", "test"], contexts.split(counts)))

    def utility(self, x, c):
        return ((c @ self.A) * x).sum(-1)

    def sample(self, c, source, n=1):
        """Independent draws conditional on each context; returns (contexts,n,dim)."""
        beta = self.cfg["beta_teacher"] if source == "teacher" else self.cfg["beta_student"]
        pi = self.teacher_style if source == "teacher" else self.student_style
        if source == "uniform":
            beta = 0.0
            pi = torch.ones_like(pi) / len(pi)
        logits = beta * (c @ self.A @ self.content.T)
        ci = torch.multinomial(logits.softmax(-1), n, replacement=True)
        si = torch.multinomial(pi.expand(len(c), -1), n, replacement=True)
        x = self.content[ci] + self.styles[si]
        return x + self.cfg["item_noise"] * torch.randn_like(x)

    def pairs(self, split, count):
        contexts = self.contexts[split]
        c = contexts[torch.randint(len(contexts), (count,), device=self.device)]
        # Content and style are independent. Labels cannot use source/style shortcuts.
        x = self.sample(c, "uniform", 2)
        p = (self.utility(x[:, 0], c) - self.utility(x[:, 1], c)).sigmoid()
        return c, x[:, 0], x[:, 1], torch.bernoulli(p), p

    def stats(self, x, c):
        """Ground-truth evaluation only; never used to optimize any model."""
        u = self.utility(x, c[:, None, :])
        style_x = (x @ self.V) @ self.V.T
        ds = (style_x[..., None, :] - self.styles).square().sum(-1)
        style_id = ds.argmin(-1)
        freq = torch.stack([(style_id == j).float().mean() for j in range(len(self.styles))])
        content_x = (x @ self.U) @ self.U.T
        dc = (content_x[..., None, :] - self.content).square().sum(-1)
        return {
            "true_utility": u.mean().item(),
            "utility_std": u.std().item(),
            "style_frequencies": freq.tolist(),
            "style_distance_to_catalog": ds.min(-1).values.mean().item(),
            "content_distance_to_catalog": dc.min(-1).values.mean().item(),
            "content_variance": (x @ self.U).var(1).mean().item(),
        }
