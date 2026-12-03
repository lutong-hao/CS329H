import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from distillation.config import fingerprint
from distillation.integrity import digest
from distillation.plot_trajectories import (
    CHECKPOINT_FILES, EVALUATION_FILES, FROZEN_FILES, METHODS, basis_information,
    bootstrap_summary, export_report, load_trajectories, prompt_metrics)


def write(path, value):
    path.write_text(json.dumps(value) + "\n")


def seed(prompt, sample):
    key = f"329:heldout-evaluation:{prompt}:{sample}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % (2**63 - 1)


def seal(root, filename, names, **extra):
    write(root / filename, dict(sha256={name: digest(root / name) for name in names}, **extra))


class PlotTrajectoriesTests(unittest.TestCase):
    def fixture(self, root):
        root = root.resolve()
        source = root / "inputs"
        (source / "data").mkdir(parents=True)
        comparisons = [dict(prompt_id=i, prompt_key=f"key-{i}", split="train" if i < 2 else "heldout",
                            images=[{"uid": f"{i}-{j}"} for j in range(2)]) for i in range(4)]
        (source / "data/comparisons.jsonl").write_text("".join(json.dumps(r) + "\n" for r in comparisons))
        torch.save({"U": torch.eye(4)[:, :1]}, source / "geometry.pt")
        (source / "comparison-features.pt").write_bytes(b"frozen feature bank")
        (source / "train-prompts.jsonl").write_text("training prompts\n")
        seal(source, "geometry-integrity.json", FROZEN_FILES[:3])
        frozen = {name: digest(source / name) for name in FROZEN_FILES}
        generation = dict(student_model="stable-diffusion-v1-5/stable-diffusion-v1-5", student_revision="a"*40,
                          student_resolution=256, student_steps=10, student_guidance=7.5, precision="fp32",
                          strict_numerics=True, seed=329)
        paths = {}
        for k, method in enumerate(METHODS):
            training = root / f"train-{method}"
            training.mkdir()
            config = dict(generation, preservation_weight={"pres001": .01, "pres0005": .005, "dpo": 0.}[method],
                          comparison_manifest_sha256=frozen["data/comparisons.jsonl"],
                          updates=400, accumulation_steps=8, prompt_sampling="shuffled_epochs",
                          teacher_image_policy="student_resolution")
            dpo_record = dict(schema_version=3, pairing_policy="bank_cover", preference_source="pickscore",
                              config=config, source_files=frozen, train_prompts=2, unique_training_images=4)
            if method == "dpo":
                write(training / "dpo-config.json", dpo_record)
            trajectory = root / f"trajectory-{method}"
            trajectory.mkdir()
            paths[method] = trajectory
            evaluations = []
            for step in (200, 400):
                adapter = training / f"checkpoint-{step:06d}"
                adapter.mkdir()
                (adapter / "pytorch_lora_weights.safetensors").write_text(f"adapter {method} {step}")
                (adapter / "training-state.pt").write_bytes(b"training state")
                write(adapter / "config.json", config)
                seal(adapter, "checkpoint-integrity.json", CHECKPOINT_FILES,
                     step=step, geometry_sha256=frozen["geometry.pt"])
                if method == "dpo":
                    write(adapter / "dpo-checkpoint.json", dict(step=step, training_fingerprint=fingerprint(dpo_record),
                          adapter_sha256=digest(adapter / "pytorch_lora_weights.safetensors"),
                          training_state_sha256=digest(adapter / "training-state.pt")))
                files = [source / name for name in FROZEN_FILES]
                files += [source / "geometry-integrity.json"]
                files += [adapter / name for name in (*CHECKPOINT_FILES, "checkpoint-integrity.json")]
                if method == "dpo":
                    files += [adapter / "dpo-checkpoint.json", training / "dpo-config.json"]
                contract = dict(source=str(source), adapter=str(adapter), source_sha256={str(p): digest(p) for p in files},
                                heldout_prompts=2, samples_per_prompt=2, generation=generation,
                                numerical_policy_version=1, sampler="DDIM-eta0", noise_seed_namespace="heldout-evaluation",
                                noise_generation="CPU float32 normal", vae_precision="float32", transport_epsilon=.05,
                                scorer={"pickscore_revision": "b"*40}, preprocess="shared preprocessing",
                                evaluation_implementation="distillation.experiment.evaluate",
                                geometry_integrity_receipt_verified=True, checkpoint_integrity_receipt_verified=True,
                                dpo_training_receipt_verified=method == "dpo")
                rows = [dict(prompt_id=i, samples=[dict(seed=seed(i, j), original_pickscore=10.,
                             adapted_pickscore=10. + .1*k + .001*step + .05*i + .02*j) for j in range(2)],
                             preservation_squared=float((i + 1) * step / 100),
                             projected_drift_squared=float((i + 1) * step / 200)) for i in (2, 3)]
                for row in rows:
                    row["pickscore_gain"] = float(np.mean([s["adapted_pickscore"] - s["original_pickscore"] for s in row["samples"]]))
                indices = np.random.default_rng(329).integers(0, 2, (2000, 2))
                metrics = {name: bootstrap_summary([r[name] for r in rows], indices)
                           for name in ("pickscore_gain", "preservation_squared", "projected_drift_squared")}
                evaluation = trajectory / adapter.name
                evaluation.mkdir()
                write(evaluation / "status.json", {"status": "complete"})
                write(evaluation / "evaluation-contract.json", contract)
                write(evaluation / "evaluation-report.json", dict(heldout_prompts=2, samples_per_prompt=2,
                                                                  checkpoint=str(adapter), metrics=metrics))
                (evaluation / "evaluation.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                seal(evaluation, "evaluation-integrity.json", EVALUATION_FILES)
                evaluations.append(dict(step=step, checkpoint=str(adapter), output=str(evaluation), metrics=metrics))
            write(trajectory / "trajectory.json", dict(status="complete", evaluations=evaluations))
        return paths, source

    def reseal(self, evaluation):
        seal(evaluation, "evaluation-integrity.json", EVALUATION_FILES)

    def test_full_and_outside_feature_drift_arithmetic(self):
        row = dict(samples=[dict(adapted_pickscore=12., original_pickscore=10.),
                            dict(adapted_pickscore=9., original_pickscore=10.)],
                   pickscore_gain=.5, preservation_squared=12., projected_drift_squared=8.)
        result = prompt_metrics([row], 10, 2)
        self.assertEqual(result["pickscore_gain"][0], .5)
        self.assertEqual(result["full_feature_drift_per_dimension"][0], 2.)
        self.assertEqual(result["complement_feature_drift_per_dimension"][0], 1.5)
        self.assertEqual(result["projected_feature_drift_per_dimension"][0], 4.)
        for d, r in ((None, 2), (2, 2), (10, 0)):
            with self.assertRaises(ValueError):
                prompt_metrics([row], d, r)

    def test_verified_three_method_smoke_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, _ = self.fixture(root)
            report = export_report(paths, root / "plots", replicates=100)
            self.assertEqual(len(report["points"]), 6)
            self.assertEqual(report["geometry"]["feature_dimension"], 4)
            self.assertEqual(report["points"][0]["metrics"]["full_feature_drift_per_dimension"]["mean"], 2.625)
            for name in ("tradeoff.png", "tradeoff.pdf", "complement-tradeoff.png", "complement-tradeoff.pdf",
                         "progress.png", "progress.pdf", "report.json", "trajectories.csv"):
                self.assertGreater((root / "plots" / name).stat().st_size, 100)
            self.assertNotIn(str(root), (root / "plots/report.json").read_text())
            with self.assertRaises(FileExistsError):
                export_report(paths, root / "plots")

    def test_reject_contract_and_pairing_changes_even_if_resealed(self):
        for change in ("resolution", "split", "seed", "baseline", "nonfinite", "negative_drift", "wrong_weight"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                paths, source = self.fixture(Path(tmp))
                evaluation = paths["pres0005"] / "checkpoint-000200"
                contract = read(evaluation / "evaluation-contract.json")
                if change == "resolution":
                    contract["generation"]["student_resolution"] = 512
                elif change == "wrong_weight":
                    adapter = Path(contract["adapter"])
                    config = read(adapter / "config.json")
                    config["preservation_weight"] = .01
                    write(adapter / "config.json", config)
                    seal(adapter, "checkpoint-integrity.json", CHECKPOINT_FILES, step=200,
                         geometry_sha256=digest(source / "geometry.pt"))
                    for name in ("config.json", "checkpoint-integrity.json"):
                        contract["source_sha256"][str(adapter / name)] = digest(adapter / name)
                else:
                    path = evaluation / "evaluation.jsonl"
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                    if change == "split":
                        rows[0]["prompt_id"] = 0
                    elif change == "seed":
                        rows[0]["samples"][0]["seed"] += 1
                    elif change == "baseline":
                        rows[0]["samples"][0]["original_pickscore"] += 1.
                    elif change == "nonfinite":
                        rows[0]["projected_drift_squared"] = float("nan")
                    elif change == "negative_drift":
                        rows[0]["preservation_squared"] = -1.
                    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                write(evaluation / "evaluation-contract.json", contract)
                self.reseal(evaluation)
                with self.assertRaises(ValueError):
                    load_trajectories(paths, replicates=100)

    def test_reject_unsealed_changed_and_stale_outputs(self):
        for change in ("missing_seal", "changed_row", "stale_report", "stale_trajectory", "wrong_step", "unfinished"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as tmp:
                paths, _ = self.fixture(Path(tmp))
                evaluation = paths["pres001"] / "checkpoint-000200"
                if change == "missing_seal":
                    (evaluation / "evaluation-integrity.json").unlink()
                elif change == "changed_row":
                    with (evaluation / "evaluation.jsonl").open("a") as stream:
                        stream.write("\n")
                elif change == "stale_report":
                    report = read(evaluation / "evaluation-report.json")
                    report["metrics"]["pickscore_gain"]["mean"] += 1
                    write(evaluation / "evaluation-report.json", report)
                    trajectory = read(paths["pres001"] / "trajectory.json")
                    trajectory["evaluations"][0]["metrics"] = report["metrics"]
                    write(paths["pres001"] / "trajectory.json", trajectory)
                    self.reseal(evaluation)
                else:
                    trajectory = read(paths["pres001"] / "trajectory.json")
                    if change == "stale_trajectory":
                        trajectory["evaluations"][0]["metrics"]["pickscore_gain"]["mean"] += 1
                    elif change == "wrong_step":
                        trajectory["evaluations"][0]["step"] = 201
                    else:
                        trajectory["status"] = "running"
                    write(paths["pres001"] / "trajectory.json", trajectory)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    load_trajectories(paths, replicates=100)

    def test_geometry_dimension_requires_orthonormal_verified_basis(self):
        for value in ({}, {"U": torch.ones(4, 2)}, {"U": torch.eye(4)}, {"U": torch.tensor([[float("nan")], [0.]])}):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "geometry.pt"
                torch.save(value, path)
                with self.assertRaises(ValueError):
                    basis_information(path)

    def test_reject_frozen_source_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, source = self.fixture(Path(tmp))
            (source / "comparison-features.pt").write_bytes(b"different teacher bank")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_trajectories(paths, replicates=100)


def read(path):
    return json.loads(path.read_text())


if __name__ == "__main__":
    unittest.main()
