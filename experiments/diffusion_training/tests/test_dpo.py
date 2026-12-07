"""CPU mathematical and provenance tests; no model downloads or GPU required."""
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import torch

from distillation.config import Config, fingerprint, protocol
from distillation import dpo


def pair(index, split="train"):
    return {"prompt_id": index, "prompt": f"Synthetic prompt {index}", "split": split,
            "images": [f"images/{index}-0.png", f"images/{index}-1.png"],
            "image_sha256": [hashlib.sha256(f"{index}-{j}".encode()).hexdigest() for j in range(2)],
            "winner": None}


def source_fixture(source, train_pairs=8, heldout_pairs=2):
    (source / "data/images").mkdir(parents=True)
    cfg = Config(student_resolution=256, student_steps=10, lora_rank=8,
                 prompt_sampling="shuffled_epochs", student_revision="1" * 40,
                 pickscore_revision="2" * 40, processor_revision="3" * 40)
    rows = [pair(i, "heldout" if i < heldout_pairs else "train")
            for i in range(train_pairs + heldout_pairs)]
    for row in rows:
        row["winner"] = 1 if row["split"] == "train" else "deliberately-invalid-heldout-label"
        for index, name in enumerate(row["images"]):
            (source / "data" / name).write_bytes(f'{row["prompt_id"]}-{index}'.encode())
    manifest = source / "data/comparisons.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg.comparison_manifest_sha256 = dpo.sha(manifest)
    dpo.write_json(source / "resolved-config.json", cfg.to_dict())
    request = {"train_pairs": train_pairs, "eval_pairs": heldout_pairs, "dataset": "public-fixture"}
    dpo.write_json(source / "request.json", request)
    dpo.write_json(source / "data/selection.json", {"manifest_sha256": cfg.comparison_manifest_sha256,
                   "request": request, "counts": {"train": train_pairs, "heldout": heldout_pairs}})
    dpo.write_json(source / "prepared-models.json", [
        {"model": getattr(cfg, model), "revision": getattr(cfg, revision)} for model, revision in (
            ("student_model", "student_revision"), ("pickscore_model", "pickscore_revision"),
            ("pickscore_processor", "processor_revision"))])
    train = [row for row in rows if row["split"] == "train"]
    (source / "train-prompts.jsonl").write_text("".join(json.dumps({"prompt": row["prompt"]}) + "\n" for row in train))
    spec = protocol(cfg, [row["prompt"] for row in train])
    dpo.write_json(source / "protocol.json", spec)
    scores = torch.tensor([[1., 0.]]).repeat(len(rows), 1)
    mask = torch.tensor([row["split"] == "train" for row in rows])
    scores[~mask] = float("nan")
    torch.save({"scores": scores, "train_mask": mask}, source / "comparison-features.pt")
    torch.save({"protocol": spec, "protocol_hash": fingerprint(spec), "teacher_scores": scores[mask]}, source / "geometry.pt")
    return cfg, rows


class DpoObjectiveTests(unittest.TestCase):
    def test_official_sign_scale_reference_identity_and_detached_reference(self):
        current = torch.tensor([[0.8, 1.2]], requires_grad=True)
        reference = torch.tensor([[1.0, 1.0]], requires_grad=True)
        loss, logits = dpo.diffusion_dpo_loss(current, reference, beta=10)
        self.assertAlmostEqual(logits.item(), 2.0, places=6)
        self.assertLess(loss.item(), math.log(2))
        loss.backward()
        self.assertGreater(current.grad[0, 0].item(), 0)
        self.assertLess(current.grad[0, 1].item(), 0)
        self.assertIsNone(reference.grad)
        same, same_logits = dpo.diffusion_dpo_loss(reference, reference)
        self.assertEqual(same_logits.item(), 0)
        self.assertAlmostEqual(same.item(), math.log(2), places=6)
        worse, _ = dpo.diffusion_dpo_loss(torch.tensor([[1.2, 0.8]]), reference, beta=10)
        self.assertGreater(worse.item(), math.log(2))

    def test_large_logits_are_stable_and_bad_losses_fail(self):
        loss, logits = dpo.diffusion_dpo_loss(torch.tensor([[100.0, 0.0], [0.0, 100.0]]), torch.zeros(2, 2))
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits).all())
        with self.assertRaises(FloatingPointError):
            dpo.diffusion_dpo_loss(torch.tensor([[float("nan"), 0.0]]), torch.zeros(1, 2))
        with self.assertRaises(ValueError):
            dpo.diffusion_dpo_loss(torch.zeros(2), torch.zeros(2))
        for beta in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(beta=beta), self.assertRaises(ValueError):
                dpo.diffusion_dpo_loss(torch.zeros(1, 2), torch.zeros(1, 2), beta)

    def test_paired_noise_and_timestep_are_equal_and_reproducible(self):
        latent = torch.zeros(2, 4, 8, 8)
        rng = torch.Generator().manual_seed(329)
        before = rng.get_state()
        noise, timestep = dpo.paired_noise(latent, rng, 1000)
        self.assertTrue(torch.equal(noise[0], noise[1]))
        self.assertTrue(torch.equal(timestep[0], timestep[1]))
        self.assertTrue(0 <= timestep[0].item() < 1000)
        rng.set_state(before)
        replay_noise, replay_timestep = dpo.paired_noise(latent, rng, 1000)
        self.assertTrue(torch.equal(noise, replay_noise))
        self.assertTrue(torch.equal(timestep, replay_timestep))
        subsequent, _ = dpo.paired_noise(latent, rng, 1000)
        self.assertFalse(torch.equal(noise, subsequent))

    def test_reference_and_policy_use_identical_inputs_with_checkpoint_gradients(self):
        class TinyStudent:
            dtype = torch.float32

            def __init__(self):
                self.adapter = torch.nn.Parameter(torch.tensor(0.1))
                self.enabled = True
                self.calls = []
                self.pipe = SimpleNamespace(unet=self.predict)

            @contextmanager
            def original(self):
                self.enabled = False
                try:
                    yield
                finally:
                    self.enabled = True

            def predict(self, x, timestep, encoder_hidden_states, return_dict):
                self.calls.append((self.enabled, x.detach().clone(), timestep.clone(), encoder_hidden_states.clone()))
                return (x + (self.adapter * x if self.enabled else 0),)

        for checkpointing in (False, True):
            with self.subTest(checkpointing=checkpointing):
                student = TinyStudent()
                noisy = torch.tensor([[[[1.0]]], [[[2.0]]]])
                timesteps = torch.tensor([42, 42])
                conditioning = torch.ones(2, 1, 1)
                current, reference = dpo.denoising_errors(student, noisy, timesteps, conditioning, torch.zeros_like(noisy),
                                                         checkpointing=checkpointing)
                self.assertTrue(torch.equal(reference, torch.tensor([[1.0, 4.0]])))
                self.assertFalse(reference.requires_grad)
                loss, _ = dpo.diffusion_dpo_loss(current, reference, beta=1)
                loss.backward()
                self.assertTrue(torch.isfinite(student.adapter.grad))
                self.assertNotEqual(student.adapter.grad.item(), 0)
                self.assertFalse(student.calls[0][0])
                self.assertTrue(all(call[0] for call in student.calls[1:]))
                for _, x, t, cond in student.calls:
                    self.assertTrue(torch.equal(x, noisy))
                    self.assertTrue(torch.equal(t, timesteps))
                    self.assertTrue(torch.equal(cond, conditioning))

    def test_real_tiny_diffusers_lora_overfits_fixed_pair_without_changing_reference(self):
        from diffusers import StableDiffusionPipeline, UNet2DConditionModel
        from peft import LoraConfig

        class TinyLoraStudent:
            dtype = torch.float32

            def __init__(self, unet):
                self.pipe = SimpleNamespace(unet=unet)

            @contextmanager
            def original(self):
                self.pipe.unet.disable_adapters()
                try:
                    yield
                finally:
                    self.pipe.unet.enable_adapters()

        torch.manual_seed(329)
        unet = UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4,
            layers_per_block=1, block_out_channels=(16, 32),
            down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
            cross_attention_dim=8, attention_head_dim=4, norm_num_groups=4)
        unet.eval().requires_grad_(False)
        unet.add_adapter(LoraConfig(r=8, lora_alpha=8, lora_dropout=0.0,
                                   target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        student = TinyLoraStudent(unet)
        params = [p for p in unet.parameters() if p.requires_grad]
        frozen_before = {name: p.detach().clone() for name, p in unet.named_parameters() if not p.requires_grad}
        noisy = torch.randn(2, 4, 8, 8)
        target = torch.randn(1, 4, 8, 8).repeat(2, 1, 1, 1)
        timesteps = torch.tensor([200, 200])
        conditioning = torch.randn(1, 6, 8).repeat(2, 1, 1)
        optimizer = torch.optim.AdamW(params, lr=0.01, weight_decay=0)
        initial_loss = None
        reference_before = None
        for _ in range(12):
            optimizer.zero_grad(set_to_none=True)
            current, reference = dpo.denoising_errors(student, noisy, timesteps, conditioning, target, checkpointing=True)
            loss, _ = dpo.diffusion_dpo_loss(current, reference, beta=10)
            if initial_loss is None:
                initial_loss = loss.item()
                reference_before = reference.detach().clone()
            self.assertTrue(torch.equal(reference, reference_before))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            dpo.require_finite_parameters(params)
        current, reference_after = dpo.denoising_errors(student, noisy, timesteps, conditioning, target, checkpointing=True)
        final_loss, _ = dpo.diffusion_dpo_loss(current, reference_after, beta=10)
        self.assertAlmostEqual(initial_loss, math.log(2), places=6)
        self.assertLess(final_loss.item(), initial_loss * 0.8)
        self.assertTrue(torch.equal(reference_after, reference_before))
        for name, value in frozen_before.items():
            self.assertTrue(torch.equal(dict(unet.named_parameters())[name], value), name)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            record = {"config": Config(output=str(root), updates=12).to_dict(), "beta": 10}
            saved = dpo.save_final(student, root, record)
            self.assertEqual(saved.name, "checkpoint-000012")
            self.assertEqual(dpo.final_checkpoint(root, record), saved)
            # Same explicit local filename as the common evaluation loader.
            state, _ = StableDiffusionPipeline.lora_state_dict(str(saved),
                weight_name="pytorch_lora_weights.safetensors", local_files_only=True)
            self.assertTrue(state)
            self.assertTrue(all("lora" in name.lower() for name in state))
            self.assertEqual(dpo.read_json(saved / "config.json"), record["config"])

    def test_nonfinite_updated_adapter_is_rejected(self):
        dpo.require_finite_parameters([torch.nn.Parameter(torch.zeros(2))])
        with self.assertRaisesRegex(FloatingPointError, "LoRA parameter"):
            dpo.require_finite_parameters([torch.nn.Parameter(torch.tensor([float("nan")]))])


class DpoDataTests(unittest.TestCase):
    def test_split_prompt_and_image_overlap_validation(self):
        rows = [pair(0), pair(1), pair(2, "heldout")]
        self.assertEqual([row["prompt_id"] for row in dpo.training_rows(rows, 2, 1)], [0, 1])
        for mutate in (lambda r: r[2].update(prompt=" SYNTHETIC   PROMPT 0 "),
                       lambda r: r[2].update(split="validation"),
                       lambda r: r[2].update(prompt_id=0),
                       lambda r: r[2]["image_sha256"].__setitem__(0, r[0]["image_sha256"][0])):
            broken = copy.deepcopy(rows)
            mutate(broken)
            with self.assertRaises(ValueError):
                dpo.training_rows(broken, 2, 1)
        with self.assertRaises(ValueError):
            dpo.training_rows(rows)

    def test_preferences_ignore_human_fields_and_heldout_scores_with_explicit_ties(self):
        rows = [pair(0), pair(1), pair(2), pair(3, "heldout")]
        rows[0]["winner"] = 1  # Deliberately contradict the frozen AI scores.
        spec = {"test": "frozen-protocol"}
        scores = torch.tensor([[2.0, 1.0], [3.0, 3.0], [0.0, 1.0], [float("nan"), float("nan")]])
        bank = {"scores": scores, "train_mask": torch.tensor([True, True, True, False])}
        geometry = {"protocol": spec, "protocol_hash": fingerprint(spec), "teacher_scores": scores[:3].clone()}
        records = dpo.cached_preferences(rows, bank, geometry, spec)
        self.assertEqual([r["prompt_id"] for r in records], [0, 1, 2])
        self.assertEqual([r["winner"] for r in records], [0, None, 1])
        self.assertTrue(all("not human" in r["preference_source"] for r in records))
        bank["scores"][-1] = torch.tensor([-100000.0, 100000.0])
        self.assertEqual(dpo.cached_preferences(rows, bank, geometry, spec), records)
        with self.assertRaises(ValueError):
            dpo.cached_preferences(rows, bank, geometry, {"changed": True})
        geometry["teacher_scores"][0, 0] += 1
        with self.assertRaisesRegex(ValueError, "scores differ"):
            dpo.cached_preferences(rows, bank, geometry, spec)

    def test_ties_and_nonfinite_scores_are_never_arbitrarily_labelled(self):
        self.assertIsNone(dpo.preference_winner([1, 1]))
        self.assertIsNone(dpo.preference_winner([1, 1.0001], tie_tolerance=0.001))
        for scores in ([float("inf"), 0], [0, float("nan")]):
            with self.assertRaises(FloatingPointError):
                dpo.preference_winner(scores)

    def test_invalid_settings_fail_before_destination_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for settings in ({"beta": 0}, {"learning_rate": float("nan")}, {"updates": True},
                             {"updates": 0}, {"accumulation_steps": -1}, {"tie_tolerance": -1}):
                with self.subTest(settings=settings), self.assertRaises(ValueError):
                    dpo.prepare(root / "missing-source", root / "new-output", **settings)
                self.assertFalse((root / "new-output").exists())

    def test_prepare_real_fixture_is_read_only_idempotent_and_binds_images(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            output = Path(directory) / "dpo-output"
            (source / "data/images").mkdir(parents=True)
            cfg = Config(student_resolution=256, student_steps=10, lora_rank=8,
                         student_revision="1" * 40, pickscore_revision="2" * 40, processor_revision="3" * 40)
            rows = [pair(i, "train" if i < 500 else "heldout") for i in range(550)]
            for row in rows:
                for index, name in enumerate(row["images"]):
                    (source / "data" / name).write_bytes(f'{row["prompt_id"]}-{index}'.encode())
            manifest = source / "data/comparisons.jsonl"
            manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
            cfg.comparison_manifest_sha256 = dpo.sha(manifest)
            dpo.write_json(source / "resolved-config.json", cfg.to_dict())
            dpo.write_json(source / "data/selection.json", {"manifest_sha256": cfg.comparison_manifest_sha256})
            pins = [{"model": getattr(cfg, model), "revision": getattr(cfg, rev)} for model, rev in (
                ("student_model", "student_revision"), ("pickscore_model", "pickscore_revision"),
                ("pickscore_processor", "processor_revision"))]
            dpo.write_json(source / "prepared-models.json", pins)
            spec = protocol(cfg, [r["prompt"] for r in rows[:500]])
            dpo.write_json(source / "protocol.json", spec)
            scores = torch.tensor([[1.0, 0.0]]).repeat(550, 1)
            torch.save({"scores": scores, "train_mask": torch.arange(550) < 500}, source / "comparison-features.pt")
            torch.save({"protocol": spec, "protocol_hash": fingerprint(spec), "teacher_scores": scores[:500]}, source / "geometry.pt")
            before = {str(p.relative_to(source)): dpo.sha(p) for p in source.rglob("*") if p.is_file()}
            record = dpo.prepare(source, output, updates=100, beta=5000)
            self.assertEqual(record["eligible_pairs"], 500)
            self.assertEqual(record["heldout_pairs"], 50)
            self.assertEqual(record["config"]["student_revision"], cfg.student_revision)
            self.assertEqual(record["config"]["output"], str(output.resolve()))
            self.assertFalse((output / "data").exists())
            self.assertEqual(len(dpo.read_rows(output / "preferences.jsonl")), 500)
            self.assertEqual(dpo.prepare(source, output, updates=100, resume=True), record)
            with self.assertRaises(ValueError):
                dpo.prepare(source, output, updates=101, resume=True)
            after = {str(p.relative_to(source)): dpo.sha(p) for p in source.rglob("*") if p.is_file()}
            self.assertEqual(before, after)
            (source / "data/images/0-0.png").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "image hash"):
                dpo.validate_source(source)

    def test_dynamic_public_quotas_pickscore_labels_and_bound_prompt_order(self):
        from distillation.prompt_sampling import PromptSampler
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "output"
            cfg, rows = source_fixture(source)
            record = dpo.prepare(source, output, updates=1250, accumulation_steps=8, checkpoint_every=50)
            self.assertEqual((record["train_pairs"], record["heldout_pairs"], record["eligible_pairs"]), (8, 2, 8))
            self.assertEqual(record["schema_version"], 2)
            self.assertEqual(record["preference_source"], "pickscore")
            self.assertEqual(record["config"]["checkpoint_every"], 50)
            self.assertEqual(record["config"]["student_resolution"], 256)
            self.assertIn("request.json", record["source_files"])
            self.assertIn("train-prompts.jsonl", record["source_files"])
            preferences = dpo.read_rows(output / "preferences.jsonl")
            self.assertEqual([p["prompt_id"] for p in preferences], list(range(2, 10)))
            self.assertEqual([p["winner"] for p in preferences], [0] * 8)  # contrary to human labels
            ot_sampler = PromptSampler(8, cfg.seed, cfg.prompt_sampling)
            dpo_sampler = PromptSampler(len(preferences), cfg.seed, record["config"]["prompt_sampling"])
            train = [row for row in rows if row["split"] == "train"]
            self.assertEqual([preferences[dpo_sampler.draw(i)]["prompt_id"] for i in range(8)],
                             [train[ot_sampler.draw(i)]["prompt_id"] for i in range(8)])
            self.assertEqual(record, dpo.prepare(source, output, updates=1250, accumulation_steps=8,
                                                checkpoint_every=50, resume=True))
            changed = dpo.read_json(source / "request.json"); changed["train_pairs"] += 1
            dpo.write_json(source / "request.json", changed)
            with self.assertRaisesRegex(ValueError, "quotas disagree"):
                dpo.validate_source(source)

    def test_source_quotas_and_prompt_manifest_cannot_silently_change(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source"
            source_fixture(source)
            selection = dpo.read_json(source / "data/selection.json")
            selection["counts"]["train"] = 7
            with self.assertRaisesRegex(ValueError, "selection counts"):
                dpo.split_quotas(source, selection)
            self.assertEqual(dpo.split_quotas(Path(directory) / "legacy", {}), (500, 50))
            (source / "train-prompts.jsonl").write_text('{"prompt": "different prompt"}\n')
            with self.assertRaisesRegex(ValueError, "prompt order"):
                dpo.validate_source(source)

    def test_human_mode_reads_training_labels_only_and_never_ai_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "human"
            _, rows = source_fixture(source)
            # Corrupt score tensors remain hash bound, but are never loaded to label human pairs.
            (source / "comparison-features.pt").write_bytes(b"human mode does not load scores")
            record = dpo.prepare(source, output, preference_source="human")
            self.assertEqual(record["preference_source"], "human")
            preferences = dpo.read_rows(output / "preferences.jsonl")
            self.assertEqual([p["winner"] for p in preferences], [1] * 8)
            self.assertTrue(all("scores" not in p for p in preferences))
            self.assertNotIn("no human labels", record["label_source"])
            with self.assertRaisesRegex(ValueError, "settings/preferences changed"):
                dpo.prepare(source, output, preference_source="human", updates=101, resume=True)
            for bad in (None, True, 2, -1):
                bad_rows = copy.deepcopy(rows); bad_rows[2]["winner"] = bad
                with self.assertRaisesRegex(ValueError, "explicit non-tied"):
                    dpo.human_preferences(bad_rows)

    def test_new_resume_hash_contract_does_not_allow_legacy_subset_verification(self):
        actual = {"geometry.pt": "a", "request.json": "b"}
        self.assertTrue(dpo.source_hashes_match(actual, {"geometry.pt": "a"}, 1))
        self.assertFalse(dpo.source_hashes_match(actual, {"geometry.pt": "a"}, 2))
        self.assertFalse(dpo.source_hashes_match(actual, {"geometry.pt": "changed"}, 1))

    def test_legacy_preparation_resume_retains_final_only_record_without_migration(self):
        with tempfile.TemporaryDirectory() as directory:
            source, output = Path(directory) / "source", Path(directory) / "legacy-output"
            source_fixture(source, 500, 50)
            # Emulate the exact schema-1 record produced before resumable DPO.
            record = dpo.prepare(source, output, updates=100)
            record["schema_version"] = 1
            for name in ("preference_source", "prompt_sampling", "pairing"):
                record.pop(name)
            record["checkpoint_policy"] = "Final adapter only; pre-final interruption restarts from base and archives logs"
            for name in ("request.json", "train-prompts.jsonl"):
                record["source_files"].pop(name)
            dpo.write_json(output / "dpo-config.json", record)
            before = dpo.sha(output / "dpo-config.json")
            self.assertEqual(dpo.prepare(source, output, updates=100, resume=True), record)
            self.assertEqual(dpo.sha(output / "dpo-config.json"), before)
            with self.assertRaisesRegex(ValueError, "final-only"):
                dpo.prepare(source, output, updates=100, checkpoint_every=50, resume=True)
            with self.assertRaisesRegex(ValueError, "Historical final-only"):
                dpo._train(output, record, resume=True, stop_after_updates=20)

    def test_help_runs_without_importing_gpu_libraries(self):
        # -S disables site packages entirely: --help must need stdlib only.
        result = subprocess.run([sys.executable, "-S", "-m", "distillation.dpo", "--help"],
                                capture_output=True, text=True, check=True)
        self.assertIn("prepare", result.stdout)
        self.assertIn("train", result.stdout)


class DpoResumeTests(unittest.TestCase):
    @staticmethod
    def setup_run(root):
        from peft import LoraConfig, get_peft_model
        from distillation.prompt_sampling import PromptSampler
        class TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(3, 2)
            def forward(self, x):
                return self.linear(x)
        torch.manual_seed(329)
        model = get_peft_model(TinyModel(), LoraConfig(r=2, lora_alpha=2, target_modules=["linear"]))
        model.eval()
        student = SimpleNamespace(pipe=SimpleNamespace(unet=model))
        cfg = Config(output=str(root), updates=6, checkpoint_every=2, accumulation_steps=2,
                     prompt_sampling="shuffled_epochs")
        record = {"schema_version": 2, "config": cfg.to_dict(), "beta": 10,
                  "source_files": {"geometry.pt": "frozen-geometry-hash"}}
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.01, weight_decay=0)
        scaler = torch.amp.GradScaler("cpu", init_scale=8)
        rng = torch.Generator().manual_seed(329)
        sampler = PromptSampler(7, 329, "shuffled_epochs")
        return student, optimizer, scaler, rng, sampler, record

    @staticmethod
    def update(parts, step):
        student, optimizer, scaler, rng, sampler, record = parts
        optimizer.zero_grad(set_to_none=True)
        ids = [sampler.draw(step * 2 + j, rng) for j in range(2)]
        x = torch.randn(2, 3, generator=rng) + torch.rand(2, 3)
        loss = (student.pipe.unet(x) - torch.tensor(ids)[:, None]).square().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in student.pipe.unet.parameters() if p.requires_grad], 1)
        scaler.step(optimizer); scaler.update()
        return ids, float(loss.detach())

    def test_saved_optimizer_scaler_rng_and_schedule_reproduce_uninterrupted_run(self):
        from peft import get_peft_model_state_dict
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            whole = self.setup_run(root)
            expected = [self.update(whole, step) for step in range(6)]
            expected_adapter = {k: v.detach().clone() for k, v in get_peft_model_state_dict(whole[0].pipe.unet).items()}
            expected_rng, expected_global = whole[3].get_state(), torch.get_rng_state()
            parts = self.setup_run(root)
            first = [self.update(parts, step) for step in range(2)]
            state = dpo.capture_training_state(*parts[:5], parts[5], 2)
            checkpoint = dpo.save_checkpoint(parts[0], root, parts[5], 2, state)
            self.assertEqual(dpo.latest_training_checkpoint(root, parts[5]), checkpoint)
            restored = self.setup_run(root)
            loaded = torch.load(checkpoint / "training-state.pt", map_location="cpu", weights_only=True)
            start = dpo.restore_training_state(loaded, *restored[:5], restored[5])
            self.assertEqual(start, 2)
            continued = [self.update(restored, step) for step in range(start, 6)]
            self.assertEqual(expected, first + continued)
            for name, value in get_peft_model_state_dict(restored[0].pipe.unet).items():
                self.assertTrue(torch.equal(value, expected_adapter[name]), name)
            self.assertTrue(torch.equal(restored[3].get_state(), expected_rng))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_global))
            self.assertEqual(restored[2].state_dict(), whole[2].state_dict())
            # Optimizer moments themselves must match, not only exported weights.
            for key, value in whole[1].state_dict()["state"].items():
                actual = restored[1].state_dict()["state"][key]
                for field in value:
                    self.assertTrue(torch.equal(value[field], actual[field]), field)
            (checkpoint / "training-state.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "changed"):
                dpo.latest_training_checkpoint(root, parts[5])

    def test_resume_rejects_changed_prompt_position_or_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            parts = self.setup_run(Path(directory))
            state = dpo.capture_training_state(*parts[:5], parts[5], 0)
            changed = copy.deepcopy(state); changed["prompt_sampling_state"]["next_draw"] = 1
            with self.assertRaisesRegex(ValueError, "prompt sampling state"):
                dpo.restore_training_state(changed, *parts[:5], parts[5])
            changed = copy.deepcopy(state); changed["config"]["updates"] += 1
            with self.assertRaisesRegex(ValueError, "immutable prepared"):
                dpo.restore_training_state(changed, *parts[:5], parts[5])

    def test_checkpoint_cannot_cross_training_resolutions(self):
        with tempfile.TemporaryDirectory() as directory:
            parts = self.setup_run(Path(directory))
            record = parts[5]
            record["config"]["student_resolution"] = 256
            state = dpo.capture_training_state(*parts[:5], record, 2)
            checkpoint = dpo.save_checkpoint(parts[0], Path(directory), record, 2, state)
            changed = copy.deepcopy(record)
            changed["config"]["student_resolution"] = 512
            with self.assertRaisesRegex(ValueError, "prepared settings"):
                dpo.verify_checkpoint(checkpoint, changed, require_state=True)
            # A checkpoint config must also agree with its immutable run record.
            dpo.write_json(checkpoint / "config.json", changed["config"])
            with self.assertRaisesRegex(ValueError, "config mismatch"):
                dpo.verify_checkpoint(checkpoint, record, require_state=True)

    def test_benchmark_stop_keeps_configured_budget_and_logs_resume_without_duplicates(self):
        cfg = Config(updates=1250)
        self.assertEqual(dpo.execution_stop_step(cfg, 20), 20)
        self.assertEqual(cfg.updates, 1250)
        self.assertEqual(dpo.execution_stop_step(cfg, None), 1250)
        for bad in (0, -1, 1251, True, 1.2):
            with self.assertRaises(ValueError):
                dpo.execution_stop_step(cfg, bad)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / "train.jsonl"
            log.write_text(''.join(json.dumps({"step": step}) + '\n' for step in range(1, 5)) + '{"step":5')
            dpo.reconcile_logs(root, 2)
            self.assertEqual([row["step"] for row in dpo.read_rows(log)], [1, 2])
            self.assertEqual(len(list(root.glob("train-interrupted-*.jsonl"))), 1)
            dpo.reconcile_logs(root, 2)
            self.assertEqual(len(list(root.glob("train-interrupted-*.jsonl"))), 1)
            log.write_text('{"step":2}\n')
            with self.assertRaisesRegex(ValueError, "every checkpointed update"):
                dpo.reconcile_logs(root, 2)


if __name__ == "__main__":
    unittest.main()
