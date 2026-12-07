import torch

from spot.reward.model import bt_loss, build_head


def synthetic(n=4000, d=32, seed=0):
    """Preferences driven by a hidden direction in image-feature space."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(d, generator=g)
    f_a, f_b, f_t = (torch.randn(n, d, generator=g) for _ in range(3))
    y = (torch.nn.functional.normalize(f_a, dim=-1) @ w > torch.nn.functional.normalize(f_b, dim=-1) @ w).float()
    return f_a, f_b, f_t, y


def fit(model, data, steps=300, lr=1e-2):
    f_a, f_b, f_t, y = data
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = bt_loss(model(f_a, f_t), model(f_b, f_t), y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return ((model(f_a, f_t) > model(f_b, f_t)).float() == y).float().mean().item()


def test_linear_and_mlp_learn_a_hidden_preference():
    data = synthetic()
    torch.manual_seed(0)
    assert fit(build_head("linear", 32), data) > 0.9
    torch.manual_seed(0)
    assert fit(build_head("mlp", 32, hidden=[64]), data) > 0.9


def test_bt_loss_is_antisymmetric():
    r_a, r_b = torch.tensor([2.0, -1.0]), torch.tensor([0.5, 0.3])
    y = torch.tensor([1.0, 0.0])
    assert torch.allclose(bt_loss(r_a, r_b, y), bt_loss(r_b, r_a, 1 - y))


def test_reward_gradient_wrt_raw_feature_exists():
    # TODO 0.5 needs d r / d f(x); make sure it is finite and nonzero.
    model = build_head("mlp", 16, hidden=[32])
    f = torch.randn(4, 16, requires_grad=True)
    model(f, torch.randn(4, 16)).sum().backward()
    assert torch.isfinite(f.grad).all() and f.grad.abs().sum() > 0
