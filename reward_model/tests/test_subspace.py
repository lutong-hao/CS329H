import torch

from spot.geometry.subspace import (
    ProjectedReward, eig_desc, k_for_energy, pca_basis, preference_matrix, random_basis, reward_gradients)


class HiddenDirectionReward(torch.nn.Module):
    """r = (v · w)^2-ish nonlinear reward that depends on only 2 directions."""

    def __init__(self, d):
        super().__init__()
        q, _ = torch.linalg.qr(torch.randn(d, 2, generator=torch.Generator().manual_seed(1)))
        self.register_buffer("W", q)

    def forward(self, f, c):
        z = torch.nn.functional.normalize(f, dim=-1) @ self.W
        return torch.tanh(3 * z[:, 0]) + 0.5 * z[:, 1]


def test_top_eigenvectors_recover_the_reward_directions():
    d = 24
    model = HiddenDirectionReward(d)
    f = torch.randn(3000, d)
    g = reward_gradients(model, f, torch.zeros(3000, d))
    evals, evecs = eig_desc(preference_matrix(g))
    assert k_for_energy(evals, 0.9) <= 3
    # span of top-2 eigenvectors should contain the hidden directions
    proj = evecs[:, :2].float() @ (evecs[:, :2].float().T @ model.W)
    assert torch.allclose(proj, model.W, atol=0.1)


def test_bases_are_orthonormal():
    for b in (random_basis(32, 8, 0), pca_basis(torch.randn(500, 32), 8)):
        assert torch.allclose(b.T @ b, torch.eye(8), atol=1e-4)


def test_projected_reward_shapes_and_grads():
    m = ProjectedReward(random_basis(16, 4, 0), hidden=8)
    f = torch.randn(5, 16, requires_grad=True)
    r = m(f, torch.randn(5, 16))
    assert r.shape == (5,)
    r.sum().backward()
    assert torch.isfinite(f.grad).all()
