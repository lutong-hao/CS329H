"""Plan, generate and collect additional SDXL pairs without changing old splits.

Preparation uses the trusted original project's prompt parser; generation uses
its unchanged resumable generator. Only Pillow is needed beyond the standard
library for preparation/collection. All paths and generated records stay local.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys

from .import_generated import MODEL, digest, prompt_key, read_run

REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
SEED = 329
TEACHER = dict(id=MODEL, revision=REVISION, height=1024, width=1024,
               num_inference_steps=30, guidance_scale=5.0)
GENERATION = dict(samples_per_prompt=2, scheduler="ddim", precision="fp16", batch_size=1)


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def jsonl(rows):
    return "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n" for r in rows).encode()


def read_json(path):
    return json.loads(Path(path).read_text())


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected nonempty JSON objects in {path}")
    return rows


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def pixels(path):
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def verify_pairs(rows, image_root=None):
    """Verify file and decoded-pixel identity, including cross-split duplicates."""
    texts, image_hashes, pixel_hashes, uids = set(), set(), set(), set()
    for row in rows:
        key = prompt_key(row.get("prompt", ""))
        if not key or key in texts or row.get("split") not in ("train", "heldout"):
            raise ValueError("Empty/duplicate prompt or invalid preserved split")
        texts.add(key)
        if len(row.get("images", [])) != 2 or len(row.get("image_sha256", [])) != 2:
            raise ValueError("Each preserved pair needs two images and hashes")
        pair_uids = row.get("uids", [])
        if len(pair_uids) != 2 or any(not isinstance(uid, str) or not uid or uid in uids for uid in pair_uids) or pair_uids[0] == pair_uids[1]:
            raise ValueError("Missing or duplicate image UID")
        uids.update(pair_uids)
        for name, expected in zip(row["images"], row["image_sha256"]):
            path = Path(name)
            if image_root is not None:
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Source image must be relative to source/data")
                path = (image_root / path).resolve()
                if not path.is_relative_to(image_root):
                    raise ValueError("Source image escapes source/data")
            elif not path.is_absolute():
                raise ValueError("Preserved image paths must be absolute")
            actual = digest(path)
            if actual != expected:
                raise ValueError(f"Image SHA256 mismatch: {path}")
            pixel_id = pixels(path)
            if actual in image_hashes or pixel_id in pixel_hashes:
                raise ValueError("Duplicate image bytes or decoded pixels")
            image_hashes.add(actual)
            pixel_hashes.add(pixel_id)
    return texts, pixel_hashes, uids


def source_pairs(source):
    data_root = (source / "data").resolve()
    rows = read_rows(data_root / "comparisons.jsonl")
    counts = {split: sum(r.get("split") == split for r in rows) for split in ("train", "heldout")}
    if counts != {"train": 500, "heldout": 50}:
        raise ValueError(f"Expected original 500 train/50 heldout pairs, got {counts}")
    verify_pairs(rows, data_root)
    for row in rows:
        provenance = row.get("provenance", {})
        model, generation = provenance.get("model", {}), provenance.get("generation", {})
        if (row.get("source") != "generated_sdxl_1.0" or model.get("id") != MODEL
                or model.get("role") != "teacher" or model.get("resolved_revision") != REVISION):
            raise ValueError("Original pairs must use the pinned SDXL teacher")
        expected = {k: TEACHER[k] for k in ("height", "width", "num_inference_steps", "guidance_scale")}
        expected.update(seed=SEED, scheduler="ddim", eta=0.0, precision="fp16", batch_size=1)
        if (any(generation.get(k) != value for k, value in expected.items())
                or type(generation.get("samples_per_prompt")) is not int
                or generation["samples_per_prompt"] < 2 or provenance.get("sample_indices") != [0, 1]):
            raise ValueError("Preserved teacher generation settings differ from the fixed recipe")
        if row.get("winner") is not None:
            raise ValueError("Expected unlabeled original teacher pairs")
        row["images"] = [str((data_root / name).resolve()) for name in row["images"]]
        row["label"] = None
    return [r for r in rows if r["split"] == "train"] + [r for r in rows if r["split"] == "heldout"]


def write_once(path, content):
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Refusing to overwrite differing artifact: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def prepare(original_project, source_run, output, target_pairs=5000, shard_prompts=500, exclude=()):
    original, source, root = (Path(p).resolve() for p in (original_project, source_run, output))
    if target_pairs <= 500 or shard_prompts < 1:
        raise ValueError("target-pairs must exceed 500 and shard-prompts must be positive")
    if root == source or root.is_relative_to(source) or source.is_relative_to(root):
        raise ValueError("Plan output and original source run must be separate")
    parser_path = original / "scripts/prepare_prompts.py"
    generator_path = original / "scripts/generate.py"
    config_path = original / "configs/pilot.json"
    config = read_json(config_path)
    if (config.get("seed") != SEED or config.get("models", {}).get("teacher") != TEACHER
            or {k: config.get("generation", {}).get(k) for k in ("scheduler", "precision", "batch_size")} != {k: GENERATION[k] for k in ("scheduler", "precision", "batch_size")}):
        raise ValueError("Original config must pin SDXL1024/DDIM30/CFG5/fp16/batch1/seed329")
    preserved = source_pairs(source)
    parser = module(parser_path, "expansion_prompt_parser")
    inputs = [parser_path, generator_path, config_path, source / "data/comparisons.jsonl"]
    train_path, test_path = original / "data/hpdv3/train.json", original / "data/hpdv3/test.json"
    train_pool, train_info = parser.read_source(train_path)
    test_pool, test_info = parser.read_source(test_path)
    if {prompt_key(r["prompt"]) for r in preserved if r["split"] == "train"} & set(test_pool):
        raise ValueError("Preserved training prompts overlap the official test pool")
    inputs.extend((train_path, test_path))
    excluded = {prompt_key(r["prompt"]) for r in preserved} | set(test_pool)
    for split in ("train", "validation", "test"):
        path = original / f"data/prompts/pilot/{split}.jsonl"
        records = read_rows(path)
        if any(r.get("split") != split or r.get("prompt_id") != parser.prompt_id(r.get("prompt", "")) for r in records):
            raise ValueError(f"Invalid original {split} prompt manifest")
        if split in ("train", "validation"):
            source_split = "train" if split == "train" else "heldout"
            if {prompt_key(r["prompt"]) for r in records} != {prompt_key(r["prompt"]) for r in preserved if r["split"] == source_split}:
                raise ValueError(f"Preserved {source_split} prompts differ from original pilot {split}")
        excluded.update(prompt_key(r["prompt"]) for r in records)
        inputs.append(path)
    for path in sorted({Path(p).resolve() for p in exclude}):
        pool, _ = parser.read_source(path)
        excluded.update(pool)
        inputs.append(path)
    eligible = sorted(set(train_pool) - excluded)
    random.Random(f"{SEED}:expand-pairs").shuffle(eligible)
    needed = target_pairs - 500
    if len(eligible) < needed:
        raise ValueError(f"Need {needed} new unique prompts; only {len(eligible)} remain after exclusions")
    new_rows = [dict(prompt_id=parser.prompt_id(train_pool[k]), prompt=train_pool[k], split="train") for k in eligible[:needed]]
    snapshot = dict(seed=SEED, models={"teacher": TEACHER}, generation=GENERATION)
    files = {"generation-config.json": encoded(snapshot), "preserved-comparisons.jsonl": jsonl(preserved)}
    shards = []
    for index, start in enumerate(range(0, needed, shard_prompts)):
        selected = new_rows[start:start + shard_prompts]
        name = f"prompt-shards/shard-{index:03d}.jsonl"
        files[name] = jsonl(selected)
        shards.append(dict(index=index, prompts=name, output=f"teacher-shards/shard-{index:03d}", prompt_count=len(selected)))
    plan = dict(schema_version=1, original_project=str(original), source_run=str(source), seed=SEED,
        target_pairs=target_pairs, preserved_train_pairs=500, heldout_pairs=50,
        new_train_pairs=needed, expected_new_images=needed * 2, shard_prompts=shard_prompts,
        generator=str(generator_path), source_files={str(p): digest(p) for p in inputs},
        inputs={"train": train_info, "official_test": test_info},
        selection="Sorted unique normalized prompts, seeded shuffle; exclude all original pairs/pilot splits and every official test prompt",
        files={name: hashlib.sha256(value).hexdigest() for name, value in files.items()}, shards=shards)
    files["plan.json"] = encoded(plan)
    files["plan.sha256"] = (hashlib.sha256(files["plan.json"]).hexdigest() + "\n").encode()
    if root.exists() and any(root.iterdir()):
        for name, content in files.items():
            if not (root / name).is_file() or (root / name).read_bytes() != content:
                raise ValueError("Existing plan differs or is incomplete; use a new output directory")
        load_plan(root)
    else:
        for name, content in files.items():
            write_once(root / name, content)
    print(json.dumps({"status": "prepared", "plan": str(root), "shards": len(shards), "new_images": needed * 2}), flush=True)
    return plan


def load_plan(directory):
    root = Path(directory).resolve()
    if digest(root / "plan.json") != (root / "plan.sha256").read_text().strip():
        raise ValueError("Plan SHA256 mismatch")
    plan = read_json(root / "plan.json")
    if plan.get("schema_version") != 1:
        raise ValueError("Unsupported expansion plan")
    for name, expected in plan["files"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or digest(path) != expected:
            raise ValueError(f"Planned artifact SHA256 mismatch: {name}")
    for name, expected in plan["source_files"].items():
        if digest(name) != expected:
            raise ValueError(f"Original source SHA256 mismatch: {name}")
    return root, plan


def get_shard(directory, index):
    root, plan = load_plan(directory)
    if not isinstance(index, int) or index < 0 or index >= len(plan["shards"]):
        raise ValueError("Shard index outside plan")
    shard = plan["shards"][index]
    return dict(index=index, prompt_count=shard["prompt_count"],
                prompts=root / shard["prompts"], output=root / shard["output"],
                config=root / "generation-config.json", generator=Path(plan["generator"]))


def generate(directory, index, dry_run=False):
    shard = get_shard(directory, index)
    command = [sys.executable, str(shard["generator"]), "--config", str(shard["config"]),
        "--model", "teacher", "--split", "train", "--prompts", str(shard["prompts"]),
        "--output-dir", str(shard["output"]), "--samples-per-prompt", "2"]
    if dry_run:
        command.append("--dry-run")
    subprocess.run(command, check=True)


def collect(directory):
    root, plan = load_plan(directory)
    preserved = read_rows(root / "preserved-comparisons.jsonl")
    texts, pixel_ids, uids = verify_pairs(preserved)
    generator = module(Path(plan["generator"]), "expansion_generator")
    new_pairs, sources, prompt_ids = [], [], set()
    for shard in plan["shards"]:
        prompt_path, output = root / shard["prompts"], root / shard["output"]
        planned = read_rows(prompt_path)
        args = generator.parse_args(["--config", str(root / "generation-config.json"), "--model", "teacher",
            "--split", "train", "--prompts", str(prompt_path), "--output-dir", str(output), "--samples-per-prompt", "2"])
        spec, prompts = generator.build_spec(args)
        run, complete = generator.inspect_run(spec, generator.sample_requests(spec, prompts), output)
        if run is None or run.get("status") != "complete" or len(complete) != 2 * shard["prompt_count"]:
            raise ValueError(f"Shard {shard['index']} is missing or incomplete")
        if run["model"]["resolved_revision"] != REVISION:
            raise ValueError("Shard resolved teacher revision differs from plan")
        imported, summary, ids, keys, decoded = read_run(output, "train")
        actual = {r["provenance"]["source_prompt_id"]: r["prompt"] for r in imported}
        if actual != {r["prompt_id"]: r["prompt"] for r in planned} or len(imported) != shard["prompt_count"]:
            raise ValueError("Shard prompt identities/text/count differ from plan")
        pair_uids = {uid for pair in imported for uid in pair["uids"]}
        if keys & texts or ids & prompt_ids or decoded & pixel_ids or pair_uids & uids:
            raise ValueError("Cross-shard/source prompt or image overlap")
        texts.update(keys)
        prompt_ids.update(ids)
        pixel_ids.update(decoded)
        uids.update(pair_uids)
        new_pairs.extend(imported)
        sources.append(summary)
    if len(new_pairs) != plan["new_train_pairs"]:
        raise ValueError("Collected count differs from plan")
    merged = [r for r in preserved if r["split"] == "train"] + new_pairs + [r for r in preserved if r["split"] == "heldout"]
    content = jsonl(merged)
    provenance = dict(schema_version=1, plan_sha256=digest(root / "plan.json"),
        manifest_sha256=hashlib.sha256(content).hexdigest(), train_pairs=plan["target_pairs"],
        heldout_pairs=50, new_train_pairs=len(new_pairs), preserved_sha256=digest(root / "preserved-comparisons.jsonl"),
        human_preference_labels=False, sources=sources,
        selection="Original pairs/splits preserved; only samples 0 and 1 of each new training prompt; no images copied")
    # Compare both outputs before publishing either, including an identical retry.
    artifacts = {"manifest.jsonl": content, "provenance.json": encoded(provenance)}
    for name, value in artifacts.items():
        if (root / name).exists() and (root / name).read_bytes() != value:
            raise ValueError(f"Refusing to overwrite differing artifact: {name}")
    for name, value in artifacts.items():
        write_once(root / name, value)
    print(json.dumps({"status": "complete", "manifest": str(root / "manifest.jsonl"),
                      "train_pairs": plan["target_pairs"], "heldout_pairs": 50}), flush=True)
    return root / "manifest.jsonl"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    for option in ("original-project", "source-run", "output"):
        prep.add_argument("--" + option, type=Path, required=True)
    prep.add_argument("--target-pairs", type=int, default=5000)
    prep.add_argument("--shard-prompts", type=int, default=500)
    prep.add_argument("--exclude", type=Path, action="append", default=[])
    gen = commands.add_parser("generate")
    gen.add_argument("--plan", type=Path, required=True)
    gen.add_argument("--shard", type=int, required=True)
    gen.add_argument("--dry-run", action="store_true")
    col = commands.add_parser("collect")
    col.add_argument("--plan", type=Path, required=True)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    try:
        if command == "prepare":
            prepare(**args)
        elif command == "generate":
            generate(args["plan"], args["shard"], args["dry_run"])
        else:
            collect(args["plan"])
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
