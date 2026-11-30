"""Small CPU feature-level checks of the repository's actual transport objective.

Run from any directory:
  python /absolute/path/to/scripts/synthetic_transport_probe.py

Requires CPU PyTorch and GeomLoss 0.2.6; no model weights or network access.

These deliberately constructed features are not CLIP-generated images. The cosine
case tests whether the objective guarantees reward improvement; it does not claim
to explain an observed image-level failure. No model weights or training code are
changed. The repository's unmodified fit_geometry, Transport, and preservation
functions are imported below.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distillation.transport import Transport, fit_geometry, preservation  # noqa: E402


def linear_reward(features, text):
    return (features * text).sum(-1)


def cosine_reward(features, text):
    # PickScore's head has this form after its linear visual projection:
    # exp(logit_scale) * normalized(W @ features) dot normalized(text).
    # Here W=I, logit_scale=0, and text already has unit norm.
    return (F.normalize(features, dim=-1) * text).sum(-1)


def finite(tensor, name):
    if not torch.isfinite(tensor).all():
        raise AssertionError(f"Nonfinite {name}")


def run_case(name, reward, teachers, original, *, euclidean=False,
             include_student_anchors=False, steps=200, learning_rate=0.2):
    text = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    anchors = torch.cat((teachers, original), dim=1) if include_student_anchors else teachers
    geometry = fit_geometry(reward, anchors, text, k=1)
    transport = Transport(epsilon=0.05)
    ids = torch.tensor([0])
    preservation_weight = 0.01
    features = original.clone().requires_grad_(True)

    def terms():
        ot = transport(features, teachers, geometry, ids, euclidean=euclidean)
        pres = preservation(features, original, geometry["U"])
        total = ot + preservation_weight * pres
        finite(total, "loss")
        return ot, pres, total

    def record(step):
        ot, pres, total = terms()
        gradient, = torch.autograd.grad(total, features)
        finite(gradient, "feature gradient")
        return {
            "step": step,
            "transport": ot.item(),
            "preservation_raw": pres.item(),
            "objective": total.item(),
            "mean_reward": reward(features, text[:, None]).mean().item(),
            "feature_gradient_norm": gradient.norm().item(),
        }

    trace = [record(0)]
    for step in range(1, steps + 1):
        _, _, total = terms()
        gradient, = torch.autograd.grad(total, features)
        finite(gradient, "feature gradient")
        with torch.no_grad():
            features -= learning_rate * gradient
        if step in {1, 5, 10, 25, 50, 100, steps}:
            trace.append(record(step))

    transformed_original = (original @ geometry["U"]) @ geometry["root"][0]
    transformed_teachers = (teachers @ geometry["U"]) @ geometry["root"][0]
    return {
        "name": name,
        "metric": "full-feature Euclidean" if euclidean else "fixed reward-gradient subspace",
        "geometry_anchors": "teacher plus original student" if include_student_anchors else "teacher only",
        "teacher_features": teachers.tolist(),
        "original_features": original.tolist(),
        "final_features": features.detach().tolist(),
        "teacher_mean_reward": reward(teachers, text[:, None]).mean().item(),
        "mean_reward_gain": trace[-1]["mean_reward"] - trace[0]["mean_reward"],
        "max_feature_change": (features.detach() - original).abs().max().item(),
        "initial_transformed_pair_difference_maxabs": (transformed_original - transformed_teachers).abs().max().item(),
        "geometry": {
            "U": geometry["U"].tolist(),
            "H": geometry["H"].tolist(),
            "Hc": geometry["Hc"].tolist(),
            "root": geometry["root"].tolist(),
        },
        "trace": trace,
    }


def generator_coupling_control():
    """An exact one-parameter generator exposes feature/parameter distinctions."""
    original = torch.zeros((1, 2, 2), dtype=torch.float64)
    teacher = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float64)
    geometry = {"U": torch.tensor([[1.0], [0.0]], dtype=torch.float64),
                "root": torch.ones((1, 1, 1), dtype=torch.float64)}
    transport, ids = Transport(0.05), torch.tensor([0])
    theta = torch.tensor(1 / 101, dtype=torch.float64, requires_grad=True)
    features = torch.stack((theta, 100 * theta)).expand(1, 2, 2)
    alignment = transport(features, teacher, geometry, ids)
    reg = preservation(features, original, geometry["U"])
    loss = alignment + 0.01 * reg
    parameter_gradient, = torch.autograd.grad(loss, theta, retain_graph=True)
    ot_feature_gradient, = torch.autograd.grad(alignment, features, retain_graph=True)
    pres_feature_gradient, = torch.autograd.grad(0.01 * reg, features, retain_graph=True)
    ot_parameter_gradient, = torch.autograd.grad(alignment, theta, retain_graph=True)
    pres_parameter_gradient, = torch.autograd.grad(0.01 * reg, theta)
    feature_gradient_dot = (ot_feature_gradient * pres_feature_gradient).sum().item()
    assert abs(loss.item() - 100 / 101) < 1e-10
    assert abs(parameter_gradient.item()) < 1e-10
    assert abs(feature_gradient_dot) < 1e-14
    assert ot_parameter_gradient.item() < 0 < pres_parameter_gradient.item()
    # An independent feature update can reach (1,0), giving reward one and
    # zero preservation. A coupled generator with lambda=0 reaches theta=1.
    assert preservation(teacher, original, geometry["U"]).item() == 0
    coupled_without_preservation = torch.tensor([[[1., 100.], [1., 100.]]], dtype=torch.float64)
    # Coincident transformed distributions imply zero Sinkhorn divergence;
    # check this directly without a zero-diameter automatic schedule.
    assert torch.equal(coupled_without_preservation @ geometry["U"], teacher @ geometry["U"])
    return {
        "scope": "Constructed differentiable feature generator, not a measured real-model mechanism",
        "generator": "f(theta)=(theta,100*theta), repeated for two samples",
        "original_theta": 0, "teacher_features": [1, 0],
        "reward": "first feature coordinate", "U": [[1], [0]], "Hc": [[1]],
        "preservation_weight": 0.01,
        "exact_objective": "(theta-1)^2 + 100*theta^2",
        "optimal_theta_and_reward": theta.item(),
        "actual_transport_at_optimum": alignment.item(),
        "actual_preservation_raw_at_optimum": reg.item(),
        "actual_objective_at_optimum": loss.item(),
        "actual_parameter_gradient_at_optimum": parameter_gradient.item(),
        "actual_feature_gradient_dot": feature_gradient_dot,
        "actual_transport_parameter_gradient": ot_parameter_gradient.item(),
        "actual_weighted_preservation_parameter_gradient": pres_parameter_gradient.item(),
        "without_preservation_optimal_reward": 1,
        "independent_features_optimal_reward": 1,
        "independent_features_optimal_preservation": 0,
        "conclusion": "Orthogonal feature-space losses can oppose each other through a coupled generator Jacobian. Here preservation limits the best attainable reward to 1/101 even with a perfectly linear reward and its exact active direction.",
        "limitation": "The coupling factor 100 is constructed, not estimated from the real generator; this is not a claim about gradient clipping or the cause of a particular pilot result.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "output" / "review-reproduced" / "synthetic",
                        help="New or empty directory for synthetic-results.json")
    args = parser.parse_args()
    destination = args.output.resolve()
    if destination.is_relative_to(ROOT / "results"):
        parser.error("Output must be outside the archived results directory")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        parser.error("Refusing to overwrite a nonempty destination; choose a new --output")
    destination.mkdir(parents=True, exist_ok=True)
    output_file = destination / "synthetic-results.json"
    torch.set_num_threads(1)
    torch.manual_seed(329)
    linear_teachers = torch.tensor([[[1.0, 0.2], [1.2, -0.2]]], dtype=torch.float64)
    linear_original = linear_teachers - torch.tensor([1.5, 0.0], dtype=torch.float64)
    v = torch.tensor([0.8, 0.6], dtype=torch.float64)
    cosine_teachers = torch.stack((v, 2 * v))[None]
    cosine_original = -cosine_teachers
    cases = [
        run_case("linear_positive_control", linear_reward, linear_teachers, linear_original),
        run_case("cosine_radial_blind_spot", cosine_reward, cosine_teachers, cosine_original),
        run_case("cosine_balanced_anchors", cosine_reward, cosine_teachers, cosine_original,
                 include_student_anchors=True),
        run_case("cosine_euclidean_ablation", cosine_reward, cosine_teachers, cosine_original,
                 euclidean=True),
    ]
    linear, cosine, balanced, euclidean = cases
    # These checks make the intended mathematical conclusions machine-verifiable.
    assert linear["mean_reward_gain"] > 1.49
    assert linear["trace"][-1]["transport"] < 1e-8
    assert linear["trace"][-1]["preservation_raw"] < 1e-20
    assert abs(cosine["trace"][0]["objective"]) < 1e-12
    assert cosine["trace"][0]["feature_gradient_norm"] < 1e-12
    assert abs(cosine["mean_reward_gain"]) < 1e-12
    assert cosine["max_feature_change"] < 1e-12
    assert cosine["teacher_mean_reward"] - cosine["trace"][-1]["mean_reward"] > 1.59
    assert abs(balanced["mean_reward_gain"]) < 1e-12
    assert euclidean["mean_reward_gain"] > 1.59
    source = ROOT / "distillation" / "transport.py"
    report = {
        "status": "passed",
        "scope": "Constructed feature-level examples, not real CLIP features or image training",
        "implementation": {
            "transport_source": "distillation/transport.py",
            "transport_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "torch": torch.__version__,
            "geomloss": importlib.metadata.version("geomloss"),
            "device": "cpu", "dtype": "float64",
        },
        "shared_settings": {
            "feature_dimension": 2, "subspace_rank": 1, "prompts": 1,
            "teacher_samples": 2, "student_samples": 2,
            "epsilon": 0.05, "preservation_weight": 0.01,
            "optimizer": "unclipped feature-space gradient descent",
            "learning_rate": 0.2, "updates": 200,
        },
        "mathematical_explanation": {
            "cosine_head": "r(f)=t^T f/||f|| with t=(1,0), W=I and positive scale=1",
            "gradient": "g(f)=(t-(t^T u)u)/||f||, u=f/||f||; hence g(f)^T f=0",
            "construction": "Teacher features are v and 2v, original features -v and -2v, v=(0.8,0.6). Teacher gradients span the tangent direction (0.6,-0.8). Both distributions project to zero in that direction, but their rewards are +0.8 and -0.8.",
            "preservation": "At the original features preservation is zero. Moving radially toward the teacher leaves the fixed gradient metric unchanged and incurs preservation outside U.",
            "balanced_anchors": "The cosine gradients at v and -v are equal. Adding the original anchors does not fix this particular blind spot.",
            "euclidean_ablation": "Changing only the transport metric to the existing full-feature Euclidean option removes this example's nullspace; preservation still uses the original U and weight.",
            "conclusion": "The implemented surrogate can attain zero at low-reward original features even when teacher reward is much higher. There is no general monotonic reward-improvement guarantee.",
            "limitations": "Arbitrary feature vectors need not be attainable by the frozen CLIP encoder or generator. This disproves a general objective-level guarantee and checks implementation behavior; it does not establish the cause of the real pilot's small gain. Learning rate and direct feature optimization are toy choices, not cluster recommendations.",
        },
        "cases": cases,
        "generator_coupling_control": generator_coupling_control(),
    }
    output_file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": report["status"], "output": output_file.name,
                      "cases": [{"name": row["name"], "initial_reward": row["trace"][0]["mean_reward"],
                                 "final_reward": row["trace"][-1]["mean_reward"],
                                 "initial_objective": row["trace"][0]["objective"],
                                 "final_objective": row["trace"][-1]["objective"]}
                                for row in cases]}, indent=2))


if __name__ == "__main__":
    main()
