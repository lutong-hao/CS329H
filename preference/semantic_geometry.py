"""Semantic probes in a shared projected image/text space; NumPy-only analysis.

The optional PickScore encoder is a prompt-only ambient-gradient CONTROL, not
an interpretation of the pooled/token-coordinate geometries elsewhere here.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


COORDINATES = "l2_normalized_projected_shared_embedding"


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norms < 1e-12):
        raise ValueError("Nonfinite or zero direction/embedding")
    return x / norms


def directions(positive, negative):
    if positive.shape != negative.shape or positive.ndim != 3:
        raise ValueError("Expected matching [concept, description_pair, dimension] arrays")
    if positive.shape[1] < 4:
        raise ValueError("At least four contrasting pairs per concept are required")
    differences = unit(positive) - unit(negative)
    return unit(differences.mean(axis=1)), differences


def cluster_means(values, ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or len(ids) != len(values):
        raise ValueError("Prompt IDs must align with rows")
    return np.stack([values[ids == key].mean(axis=0) for key in np.unique(ids)])


def intervals(values, rng, draws):
    estimates = np.stack([
        values[rng.integers(len(values), size=len(values))].mean(axis=0)
        for _ in range(draws)
    ])
    return np.quantile(estimates, [0.025, 0.975], axis=0).T.tolist()


def analyze(data, draws=500, seed=329):
    if draws < 20:
        raise ValueError("Use at least 20 bootstrap replicates")
    # Equal dimensionality alone does not establish a common coordinate system.
    for key in ("direction_coordinates", "gradient_coordinates"):
        if str(data[key].item()) != COORDINATES:
            raise ValueError("Requires shared normalized projected coordinates; no pooled/token mixing")
    for key in ("direction_encoder", "gradient_encoder"):
        if not str(data[key].item()).strip():
            raise ValueError("Encoder provenance cannot be empty")
    if str(data["direction_encoder"].item()) != str(data["gradient_encoder"].item()):
        raise ValueError("Text and gradient encoder checkpoint identities differ")
    u, differences = directions(data["positive"], data["negative"])
    names = data["concept_names"].tolist()
    if len(names) != len(u) or len(set(names)) != len(names):
        raise ValueError("Concept names must be unique and align with embeddings")
    g = np.asarray(data["gradients"], dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != u.shape[1] or not np.isfinite(g).all():
        raise ValueError("Gradient coordinates/dimensions invalid")
    ids = data["anchor_prompt_ids"]
    projected = g @ u.T
    energy = cluster_means(projected ** 2, ids)
    signed = cluster_means(projected, ids)
    if len(energy) < 2:
        raise ValueError("Need at least two distinct anchor prompts")
    sensitivity = energy.mean(axis=0)
    trace = float(cluster_means(np.sum(g*g, axis=1)[:, None], ids).mean())
    if trace <= 0:
        raise ValueError("Zero gradient energy")
    rng = np.random.default_rng(seed)
    ci = intervals(energy, rng, draws)
    signed_ci = intervals(signed, rng, draws)
    random_u = unit(rng.normal(size=(256, u.shape[1])))
    null = cluster_means((g @ random_u.T)**2, ids).mean(axis=0)
    # Independent random partitions test robustness to the supplied wording bank.
    stability = []
    for _ in range(100):
        order = rng.permutation(differences.shape[1])
        halves = np.array_split(order, 2)
        left = unit(differences[:, halves[0]].mean(axis=1))
        right = unit(differences[:, halves[1]].mean(axis=1))
        stability.append(np.sum(left*right, axis=1))
    stability = np.asarray(stability)
    concepts = []
    for i, name in enumerate(names):
        concepts.append(dict(
            concept=name, sensitivity=float(sensitivity[i]),
            sensitivity_prompt_bootstrap_95=ci[i],
            signed_derivative=float(signed[:, i].mean()),
            signed_derivative_prompt_bootstrap_95=signed_ci[i],
            isotropic_enrichment=float(sensitivity[i] / (trace / u.shape[1])),
            random_direction_percentile=float(np.mean(null <= sensitivity[i])),
            split_half_cosine_median=float(np.median(stability[:, i])),
            split_half_cosine_05=float(np.quantile(stability[:, i], .05)),
            mean_difference_norm=float(np.linalg.norm(differences[i].mean(axis=0))),
        ))
    report = dict(
        status="computed_from_supplied_embeddings_and_gradients",
        coordinates=COORDINATES, encoder=str(data["direction_encoder"].item()),
        anchor_prompts=len(energy), gradient_rows=len(g), dimension=g.shape[1],
        pairs_per_concept=differences.shape[1], seed=seed, bootstrap_replicates=draws,
        estimator="H = mean_prompt mean_anchor g g^T; I = u^T H u; u = mean_difference / norm",
        trace=trace, concepts=concepts, concept_cosines=(u @ u.T).tolist(),
        limitations=[
            "Sensitivity has no preference sign and is not causal attribution.",
            "Bootstrap intervals condition on the fixed concept bank and reward checkpoint.",
            "Random-direction percentiles are descriptive controls, not corrected p-values.",
            "Concept axes can overlap; per-axis energies are not additive contributions.",
            "Text-to-image semantic transfer requires visual validation.",
        ],
    )
    pair_keys = {"teacher", "student", "pair_prompt_ids", "pair_encoder", "pair_coordinates"}
    if pair_keys.intersection(data.keys()):
        if not pair_keys.issubset(data.keys()):
            raise ValueError("Teacher/student analysis requires all paired arrays and provenance")
        if str(data["pair_encoder"].item()) != report["encoder"] or str(data["pair_coordinates"].item()) != COORDINATES:
            raise ValueError("Teacher/student coordinate provenance mismatch")
        teacher, student = np.asarray(data["teacher"]), np.asarray(data["student"])
        if teacher.shape != student.shape or teacher.ndim != 2 or teacher.shape[1] != u.shape[1]:
            raise ValueError("Expected aligned teacher/student [pair, dimension] arrays")
        for features in (teacher, student):
            if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
                raise ValueError("Paired features must already be unit projected embeddings")
        delta = (teacher - student) @ u.T
        pair_means = cluster_means(delta, data["pair_prompt_ids"])
        if len(pair_means) < 2:
            raise ValueError("Need at least two paired prompts")
        pair_ci = intervals(pair_means, rng, draws)
        for i, concept in enumerate(concepts):
            concept["teacher_minus_student_projection"] = float(pair_means[:, i].mean())
            concept["projection_prompt_bootstrap_95"] = pair_ci[i]
        report["paired_prompts"] = len(pair_means)
    return report


def encode_control(args):
    """Extract real embeddings from a local PickScore checkpoint; no downloads."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    bank = json.loads(args.bank.read_text())
    model = CLIPModel.from_pretrained(args.model, local_files_only=True).float().eval()
    model.requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(args.model, local_files_only=True)
    # Hash actual local weights, not merely a user-supplied model name.
    weight_files = sorted(args.model.glob("*.safetensors")) or sorted(args.model.glob("pytorch_model*.bin"))
    if not weight_files:
        raise ValueError("No local checkpoint weight files")
    h = hashlib.sha256()
    for path in weight_files:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024*1024), b""):
                h.update(chunk)
    identity = "sha256:" + h.hexdigest()

    @torch.no_grad()
    def embed(texts, truncate=False):
        chunks = []
        for start in range(0, len(texts), 16):
            inputs = processor(text=texts[start:start+16], padding=True,
                               truncation=truncate, max_length=77, return_tensors="pt")
            if inputs["input_ids"].shape[1] > model.config.text_config.max_position_embeddings:
                raise ValueError("Description exceeds context window; revise rather than truncate")
            features = model.get_text_features(**inputs)
            # Transformers versions can return a tensor or a model output.
            if not torch.is_tensor(features):
                features = features.pooler_output
            chunks.append(torch.nn.functional.normalize(features, dim=-1).cpu().numpy())
        return np.concatenate(chunks)

    concepts = bank["concepts"]
    k = len(concepts[0]["pairs"])
    if any(len(c["pairs"]) != k for c in concepts):
        raise ValueError("All concepts must have equal K")
    positive = embed([p["positive"] for c in concepts for p in c["pairs"]]).reshape(len(concepts), k, -1)
    negative = embed([p["negative"] for c in concepts for p in c["pairs"]]).reshape(len(concepts), k, -1)
    anchors = [json.loads(line) for line in args.anchors.read_text().splitlines() if line.strip()]
    prompts = sorted({row["prompt"] for row in anchors})
    prompt_lengths = [len(tokens) for tokens in processor.tokenizer(
        prompts, truncation=False, padding=False)["input_ids"]]
    text = embed(prompts, truncate=True)
    # r(z,c)=exp(s)*z.dot(t(c)): ambient g_z is exactly exp(s)*t(c).
    gradients = float(model.logit_scale.exp()) * text
    args.output.mkdir(parents=True, exist_ok=False)
    artifact = args.output / "inputs.npz"
    np.savez_compressed(artifact, positive=positive, negative=negative,
        concept_names=np.array([c["name"] for c in concepts]), gradients=gradients,
        anchor_prompt_ids=np.array(prompts), direction_coordinates=COORDINATES,
        gradient_coordinates=COORDINATES, direction_encoder=identity, gradient_encoder=identity)
    with np.load(artifact, allow_pickle=False) as data:
        report = analyze(data)
    report["control"] = "PickScore ambient normalized-coordinate prompt-only control; no image evidence"
    report["images_evaluated"] = 0
    report["source_anchor_records"] = len(anchors)
    report["bank_sha256"] = hashlib.sha256(args.bank.read_bytes()).hexdigest()
    report["anchors_sha256"] = hashlib.sha256(args.anchors.read_bytes()).hexdigest()
    report["anchor_tokenization"] = dict(max_length=77,
        truncated_prompts=sum(length > 77 for length in prompt_lengths),
        longest_untruncated_prompt_tokens=max(prompt_lengths),
        policy="Match existing PickScore protocol: truncate anchor prompts at 77 tokens; concept descriptions must fit without truncation")
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    control = sub.add_parser("pickscore-control")
    control.add_argument("--model", type=Path, required=True, help="Local weights AND processor directory")
    control.add_argument("--bank", type=Path, default=Path("preference/semantic_concepts.json"))
    control.add_argument("--anchors", type=Path, required=True)
    control.add_argument("--output", type=Path, required=True)
    analysis = sub.add_parser("analyze")
    analysis.add_argument("inputs", type=Path)
    analysis.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "pickscore-control":
        encode_control(args)
    else:
        with np.load(args.inputs, allow_pickle=False) as data:
            report = analyze(data)
        report["inputs_sha256"] = hashlib.sha256(args.inputs.read_bytes()).hexdigest()
        with args.output.open("x") as stream:
            stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
