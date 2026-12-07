"""Grouped SDXL-bank DPO coverage, weighting, and reproducible CPU checks."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from distillation import dpo
from distillation.config import Config, fingerprint, protocol
from distillation.prompt_sampling import PromptSampler


def fixture(source, **settings):
    (source / "data/images").mkdir(parents=True)
    cfg = Config(student_resolution=256, student_steps=10, precision="fp32",
        prompt_sampling="shuffled_epochs", student_revision="1" * 40,
        pickscore_revision="2" * 40, processor_revision="3" * 40,
        teacher_source="cached_comparisons", variable_teacher_samples=True,
        geometry_anchors="balanced_fill", teacher_samples=32, teacher_batch=32,
        min_teacher_samples=16, ot_sample_policy="match_teacher")
    for key, value in settings.items():
        setattr(cfg, key, value)
    sizes = [23, 24, 32, 25]
    rows = []
    for index, size in enumerate(sizes):
        row = {"prompt_id": index, "prompt": f"Prompt {index}",
            "split": "heldout" if index == 1 else "train", "images": [], "image_sha256": [],
            "winner": "deliberately-not-a-label"}
        for image in range(size):
            name = f"images/{index}-{image}.png"
            data = f"{index}-{image}".encode()
            (source / "data" / name).write_bytes(data)
            row["images"].append(name)
            row["image_sha256"].append(hashlib.sha256(data).hexdigest())
        rows.append(row)
    manifest = source / "data/comparisons.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg.comparison_manifest_sha256 = dpo.sha(manifest)
    dpo.write_json(source / "resolved-config.json", cfg.to_dict())
    request = {"train_pairs": 3, "eval_pairs": 1, "dataset": "local manifest"}
    dpo.write_json(source / "request.json", request)
    dpo.write_json(source / "data/selection.json", {"manifest_sha256": cfg.comparison_manifest_sha256,
        "request": request, "counts": {"train": 3, "heldout": 1}})
    dpo.write_json(source / "prepared-models.json", [
        {"model": getattr(cfg, model), "revision": getattr(cfg, revision)} for model, revision in (
            ("student_model", "student_revision"), ("pickscore_model", "pickscore_revision"),
            ("pickscore_processor", "processor_revision"))])
    train = [row for row in rows if row["split"] == "train"]
    (source / "train-prompts.jsonl").write_text("".join(json.dumps({"prompt": r["prompt"]}) + "\n" for r in train))
    spec = protocol(cfg, [row["prompt"] for row in train])
    dpo.write_json(source / "protocol.json", spec)
    mask = torch.tensor([row["split"] == "train" for row in rows])
    counts = torch.tensor(sizes)
    scores = torch.zeros(4, 32)
    for index, size in enumerate(sizes):
        scores[index, :size] = torch.arange(size) / 3
    scores[~mask] = float("nan")
    bank = {"scores": scores, "train_mask": mask, "features": torch.zeros(4, 32, 3),
            "teacher_counts": counts, "teacher_mask": torch.arange(32)[None] < counts[:, None]}
    geometry = {"protocol": spec, "protocol_hash": fingerprint(spec),
        "teacher_scores": scores[mask].clone(), "teacher_features": bank["features"][mask],
        "teacher_counts": counts[mask], "teacher_mask": bank["teacher_mask"][mask]}
    torch.save(bank, source / "comparison-features.pt")
    torch.save(geometry, source / "geometry.pt")
    if cfg.strict_numerics:
        strict_receipts(source, cfg)
    return cfg, rows, bank, geometry, spec


def strict_receipts(source, cfg):
    dpo.write_json(source / "geometry-integrity.json", {"sha256": {
        name: dpo.sha(source / name) for name in (
            "geometry.pt", "comparison-features.pt", "data/comparisons.jsonl")}})
    dpo.write_json(source / "numerics-geometry.json", {
        "stage": "geometry", "requested": True, "precision": cfg.precision,
        "policy_version": 1, "status": "complete", "effective_at_exit": {
            "float32_matmul_precision": "highest", "cuda_matmul_allow_tf32": False,
            "cudnn_allow_tf32": False, "cudnn_benchmark": False, "cudnn_deterministic": True,
            "deterministic_algorithms": True, "deterministic_warn_only": True,
            "sdpa_backends": {"math": True, "flash": False, "efficient": False, "cudnn": False}}})


class GroupedDpoTests(unittest.TestCase):
    def test_fresh_512_preparation_uses_new_scores_and_keeps_untied_pair_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cfg256, rows256, bank256, geometry256, spec256 = fixture(root / "source256")
            previous = dpo.cached_bank_preferences(rows256, bank256, geometry256, spec256, seed=cfg256.seed)
            source, output = root / "source512", root / "dpo512"
            cfg, rows, bank, geometry, _ = fixture(source, student_resolution=512, student_steps=20,
                gradient_steps=4, lora_active_steps=4, strict_numerics=True, teacher_image_policy="student_resolution")
            # The 512px scorer may change rankings; never copy previous winners.
            bank["scores"][bank["train_mask"]] *= -1
            geometry["teacher_scores"] = bank["scores"][bank["train_mask"]].clone()
            torch.save(bank, source / "comparison-features.pt")
            torch.save(geometry, source / "geometry.pt")
            strict_receipts(source, cfg)
            record = dpo.prepare(source, output, updates=250, accumulation_steps=4,
                checkpoint_every=200, pairing_policy="bank_cover")
            actual = dpo.read_rows(output / "preferences.jsonl")
            identity = lambda p: (p["prompt_id"], p["pair_index"], p["image_indices"], p["image_sha256"])
            self.assertEqual([identity(p) for p in actual], [identity(p) for p in previous])
            self.assertEqual([p["winner"] for p in actual], [1 - p["winner"] for p in previous])
            self.assertEqual(record["config"]["student_resolution"], 512)
            self.assertEqual(record["config"]["student_steps"], 20)
            self.assertIsNone(record["config"].get("lora_active_steps"))
            self.assertEqual(record["score_image_policy"], "student_resolution")
            self.assertIn("resize512", record["preprocessing"])
            self.assertEqual(record["source_files"]["comparison-features.pt"], dpo.sha(source / "comparison-features.pt"))
            self.assertEqual(record, dpo.prepare(source, output, updates=250, accumulation_steps=4,
                checkpoint_every=200, pairing_policy="bank_cover", resume=True))
            dpo.validate_source(source, "bank_cover", expected_config=Config(**record["config"]))

    def test_resolution_precision_policy_mismatches_and_unsupported_sizes_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, settings in enumerate((
                    {"student_resolution": 384}, {"student_resolution": 1024},
                    {"student_resolution": 512},
                    {"student_resolution": 512, "strict_numerics": True},
                    {"student_resolution": 512, "strict_numerics": True,
                     "teacher_image_policy": "student_resolution", "precision": "fp16"})):
                with self.subTest(settings=settings):
                    source = root / str(index)
                    fixture(source, **settings)
                    with self.assertRaisesRegex(ValueError, "resolution256or512|512px DPO requires"):
                        dpo.prepare(source, root / f"invalid-{index}", pairing_policy="bank_cover")
                    self.assertFalse((root / f"invalid-{index}").exists())
            source = root / "valid512"
            cfg, *_ = fixture(source, student_resolution=512, strict_numerics=True,
                teacher_image_policy="student_resolution")
            for key, value in (("student_resolution", 256), ("teacher_image_policy", "native"),
                               ("precision", "fp16"), ("strict_numerics", False)):
                changed = copy.deepcopy(cfg); setattr(changed, key, value)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    dpo.validate_source(source, "bank_cover", expected_config=changed)

    def test_512_rejects_stale_256_geometry_even_with_updated_file_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "dpo"
            cfg, _, _, geometry, _ = fixture(source, student_resolution=512,
                strict_numerics=True, teacher_image_policy="student_resolution")
            geometry["protocol"]["student_resolution"] = 256
            geometry["protocol"]["teacher_input_resolution"] = 256
            geometry["protocol_hash"] = fingerprint(geometry["protocol"])
            torch.save(geometry, source / "geometry.pt")
            strict_receipts(source, cfg)
            with self.assertRaisesRegex(ValueError, "Cached geometry protocol mismatch"):
                dpo.prepare(source, output, pairing_policy="bank_cover")
            self.assertFalse(output.exists())

    def test_train_and_probe_reject_cross_resolution_source_before_loading_models(self):
        from unittest.mock import patch
        from distillation import dpo_probe
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "dpo"
            fixture(source, student_resolution=512, strict_numerics=True,
                teacher_image_policy="student_resolution")
            record = dpo.prepare(source, output, updates=250, pairing_policy="bank_cover")
            output = output.resolve()
            record["config"]["student_resolution"] = 256
            dpo.write_json(output / "dpo-config.json", record)
            dpo.write_json(output / "resolved-config.json", record["config"])
            with patch("distillation.models.StudentSampler") as model:
                with self.assertRaisesRegex(ValueError, "differs from source: student_resolution"):
                    dpo._train_impl(output, record, resume=False)
                args = SimpleNamespace(run=output, output=Path(directory) / "probe", steps=None)
                with self.assertRaisesRegex(ValueError, "differs from source: student_resolution"):
                    dpo_probe.run(args)
                model.assert_not_called()
                self.assertFalse(args.output.exists())

    def test_odd_and_even_bank_covers_are_complete_reproducible_and_not_all_combinations(self):
        for size in range(2, 33):
            scores = list(range(size))
            pairs, retry = dpo.bank_cover_indices(scores, seed=329, prompt_id=17)
            self.assertEqual(dpo.bank_cover_indices(scores, seed=329, prompt_id=17), (pairs, retry))
            self.assertEqual(retry, 0)
            self.assertEqual(len(pairs), (size + 1) // 2)
            used = [i for pair in pairs for i in pair]
            self.assertEqual(set(used), set(range(size)))
            self.assertEqual(len(used) - len(set(used)), size % 2)
            self.assertTrue(all(a != b for a, b in pairs))

    def test_ties_retry_without_silent_image_drops_or_arbitrary_labels(self):
        initial, _ = dpo.bank_cover_indices([0, 1, 2, 3], seed=329, prompt_id=3)
        scores = [0.] * 4
        for i in initial[1]:
            scores[i] = 1.
        pairs, retries = dpo.bank_cover_indices(scores, seed=329, prompt_id=3)
        self.assertGreater(retries, 0)
        self.assertEqual(set(i for pair in pairs for i in pair), set(range(4)))
        self.assertTrue(all(scores[a] != scores[b] for a, b in pairs))
        with self.assertRaisesRegex(ValueError, "no images or prompts were silently dropped"):
            dpo.bank_cover_indices([1, 1, 1], seed=329, prompt_id=3)
        with self.assertRaises(FloatingPointError):
            dpo.bank_cover_indices([1, float("nan")], seed=329, prompt_id=3)

    def test_prepare_uses_all_training_images_and_ignores_heldout_scores_and_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "dpo"
            cfg, rows, bank, geometry, spec = fixture(source)
            record = dpo.prepare(source, output, updates=625, accumulation_steps=8,
                checkpoint_every=200, pairing_policy="bank_cover")
            self.assertEqual(record["schema_version"], 3)
            self.assertEqual(record["train_prompts"], 3)
            self.assertEqual(record["heldout_prompts"], 1)
            self.assertEqual(record["eligible_pairs"], 12 + 16 + 13)
            self.assertEqual(record["unique_training_images"], 23 + 32 + 25)
            self.assertEqual(record["repeated_image_appearances"], 2)
            self.assertEqual(record["image_appearances"], 82)
            preferences = dpo.read_rows(output / "preferences.jsonl")
            self.assertNotIn(1, {p["prompt_id"] for p in preferences})
            groups = dpo.preference_groups(preferences, rows, "bank_cover")
            self.assertEqual([group[0]["prompt_id"] for group in groups], [0, 2, 3])
            bank["scores"][1] = 1234567  # Nothing about development reward affects pairing.
            actual = dpo.cached_bank_preferences(rows, bank, geometry, spec, seed=cfg.seed)
            self.assertEqual(preferences, actual)
            self.assertEqual(record, dpo.prepare(source, output, updates=625, accumulation_steps=8,
                checkpoint_every=200, pairing_policy="bank_cover", resume=True))
            with self.assertRaisesRegex(ValueError, "original human pair"):
                dpo.prepare(source, output, pairing_policy="bank_cover", preference_source="human")
            with self.assertRaisesRegex(ValueError, "hashed images"):
                dpo.validate_source(source)
            changed = copy.deepcopy(bank); changed["teacher_counts"][0] -= 1
            with self.assertRaises(ValueError):
                dpo.cached_bank_preferences(rows, changed, geometry, spec, seed=cfg.seed)
            broken = copy.deepcopy(preferences); broken[0]["image_indices"][0] = 31
            with self.assertRaisesRegex(ValueError, "indices"):
                dpo.preference_groups(broken, rows, "bank_cover")

    def test_sequential_actual_dpo_backprop_matches_equal_prompt_mean_not_flat_pair_mean(self):
        sizes = [2, 5, 3]
        x = torch.nn.Parameter(torch.tensor(.2))
        expected_losses = []
        for group_index, size in enumerate(sizes):
            pair_losses = []
            for pair_index in range(size):
                mse = torch.stack([x * (group_index + 1) + pair_index / 10, x * x + 1])[None]
                loss, _ = dpo.diffusion_dpo_loss(mse, torch.zeros_like(mse), beta=2)
                pair_losses.append(loss)
            expected_losses.append(torch.stack(pair_losses).mean())
        torch.stack(expected_losses).mean().backward()
        expected = x.grad.clone()
        x.grad = None
        for group_index, size in enumerate(sizes):
            for pair_index in range(size):
                mse = torch.stack([x * (group_index + 1) + pair_index / 10, x * x + 1])[None]
                loss, _ = dpo.diffusion_dpo_loss(mse, torch.zeros_like(mse), beta=2)
                (loss * dpo.prompt_pair_weight(size, len(sizes))).backward()
        self.assertTrue(torch.allclose(x.grad, expected, atol=1e-7, rtol=1e-6))
        self.assertNotEqual(dpo.prompt_pair_weight(2, 3), dpo.prompt_pair_weight(5, 3))

    def test_bounded_encoding_cache_does_not_depend_on_training_rng(self):
        cache = dpo.BoundedCache(2)
        loaded = []
        def get(key):
            return cache.get(key, lambda: loaded.append(key) or key * 10)
        self.assertEqual(get(1), 10)
        self.assertEqual(get(2), 20)
        self.assertEqual(get(1), 10)
        self.assertEqual(get(3), 30)
        self.assertEqual(list(cache.values), [1, 3])
        self.assertEqual(get(2), 20)
        self.assertEqual(loaded, [1, 2, 3, 2])
        self.assertEqual(len(cache.values), 2)

    def test_group_prompt_order_and_pair_noise_resume_matches_uninterrupted_training(self):
        from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 2)
            def forward(self, x):
                return self.linear(x)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            cfg, rows, bank, geometry, spec = fixture(source)
            preferences = dpo.cached_bank_preferences(rows, bank, geometry, spec, seed=cfg.seed)
            groups = dpo.preference_groups(preferences, rows, "bank_cover")
            cfg.updates, cfg.accumulation_steps = 4, 2
            record = {"schema_version": 3, "config": cfg.to_dict(), "pairing_policy": "bank_cover"}
            def setup():
                torch.manual_seed(329)
                model = get_peft_model(TinyModel(), LoraConfig(r=2, target_modules=["linear"]))
                model.eval()
                student = SimpleNamespace(pipe=SimpleNamespace(unet=model))
                optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.001)
                scaler = torch.amp.GradScaler("cpu", enabled=False)
                rng = torch.Generator().manual_seed(329)
                sampler = PromptSampler(len(groups), 329, "shuffled_epochs")
                return student, optimizer, scaler, rng, sampler
            def update(parts, step):
                student, optimizer, scaler, rng, sampler = parts
                optimizer.zero_grad(set_to_none=True)
                trace = []
                for micro in range(2):
                    group = groups[sampler.draw(step * 2 + micro, rng)]
                    for pref in group:
                        noise, t = dpo.paired_noise(torch.zeros(2, 1, 1, 3), rng, 1000)
                        output = student.pipe.unet(noise[:, 0, 0] + torch.tensor(pref["image_indices"])[:, None] / 100)
                        mse = output.square().mean(1)[None]
                        # Add distinct image identities to the otherwise shared pair noise.
                        mse = mse + torch.tensor(pref["image_indices"])[None] / 100
                        loss, _ = dpo.diffusion_dpo_loss(mse, torch.zeros_like(mse), beta=2)
                        (loss * dpo.prompt_pair_weight(len(group), 2)).backward()
                        trace.append((pref["prompt_id"], pref["pair_index"], int(t[0]), float(loss.detach())))
                optimizer.step()
                return trace
            whole = setup()
            expected = [update(whole, step) for step in range(4)]
            parts = setup()
            first = [update(parts, step) for step in range(2)]
            state = copy.deepcopy(dpo.capture_training_state(*parts, record, 2))
            resumed = setup()
            start = dpo.restore_training_state(state, *resumed, record)
            actual = first + [update(resumed, step) for step in range(start, 4)]
            self.assertEqual(actual, expected)
            self.assertEqual(state["prompt_sampling_state"]["population"], 3)
            self.assertEqual(state["prompt_sampling_state"]["next_draw"], 4)
            for name, tensor in get_peft_model_state_dict(whole[0].pipe.unet).items():
                self.assertTrue(torch.equal(tensor, get_peft_model_state_dict(resumed[0].pipe.unet)[name]))


if __name__ == "__main__":
    unittest.main()
