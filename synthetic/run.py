from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np
import torch
from torch import nn

from .world import World
from .models import Reward, Denoiser, diffusion_loss, sample, freeze
from .transport import fit_geometry, reward_gradients, Transport, preservation


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Log:
    def __init__(self, out):
        self.path = out / "progress.jsonl"
        self.started = time.monotonic()

    def __call__(self, phase, **values):
        row = {"phase": phase, "elapsed_s": round(time.monotonic() - self.started, 2), **values}
        print(json.dumps(row), flush=True)
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


def checkpoint(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def fingerprint(model):
    h = hashlib.sha256()
    for value in model.state_dict().values():
        h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_state(path, device):
    # Only project-generated checkpoints are loaded.
    return torch.load(path, map_location=device)


def reward_stats(model, data):
    c, a, b, y, p = data
    with torch.no_grad():
        logits = torch.cat([model(a[i:i+1024], c[i:i+1024]) - model(b[i:i+1024], c[i:i+1024])
                            for i in range(0, len(c), 1024)])
        return {
            "nll": nn.functional.binary_cross_entropy_with_logits(logits, y).item(),
            "accuracy": ((logits > 0) == (y > 0.5)).float().mean().item(),
            "oracle_nll": nn.functional.binary_cross_entropy(p.clamp(1e-6, 1-1e-6), y).item(),
            "oracle_accuracy": ((p > 0.5) == (y > 0.5)).float().mean().item(),
        }


def fit_reward(world, cfg, out, log):
    torch.manual_seed(cfg["seed"] + 101)
    train = world.pairs("train", cfg["preference_pairs"])
    val = world.pairs("val", cfg["eval_pairs"])
    test = world.pairs("test", cfg["eval_pairs"])
    model = Reward(cfg["dim"], cfg["reward_hidden"]).to(world.device)
    path = out / "checkpoints/reward.pt"
    if path.exists():
        model.load_state_dict(load_state(path, world.device))
        log("reward_loaded")
    else:
        opt = torch.optim.Adam(model.parameters(), lr=cfg["reward_lr"], weight_decay=1e-5)
        best = float("inf")
        best_state = None
        for step in range(cfg["reward_steps"]):
            ix = torch.randint(len(train[0]), (cfg["pretrain_batch"],), device=world.device)
            c, a, b, y = [v[ix] for v in train[:4]]
            loss = nn.functional.binary_cross_entropy_with_logits(model(a, c) - model(b, c), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            if (step + 1) % cfg["log_every"] == 0 or step + 1 == cfg["reward_steps"]:
                v = reward_stats(model, val)
                if v["nll"] < best:
                    best = v["nll"]
                    best_state = copy.deepcopy(model.state_dict())
                log("reward", step=step+1, train_loss=loss.item(), val=v)
        # Publish only a completed stage, so interruption cannot silently shorten training.
        if best_state is None:
            raise ValueError("reward_steps must be positive")
        model.load_state_dict(best_state)
        checkpoint(path, best_state)
    freeze(model)
    return model, {"validation": reward_stats(model, val), "test": reward_stats(model, test)}


def fit_diffusion(world, cfg, source, out, log):
    torch.manual_seed(cfg["seed"] + (201 if source == "teacher" else 301))
    hidden = cfg["teacher_hidden"] if source == "teacher" else cfg["student_hidden"]
    depth = cfg["teacher_depth"] if source == "teacher" else cfg["student_depth"]
    model = Denoiser(cfg["dim"], hidden, depth).to(world.device)
    path = out / ("checkpoints/" + source + ".pt")
    if path.exists():
        model.load_state_dict(load_state(path, world.device))
        log(source + "_loaded")
        return freeze(model)
    ema = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["pretrain_lr"])
    contexts = world.contexts["train"]
    steps = cfg[source + "_steps"]
    for step in range(steps):
        ids = torch.randint(len(contexts), (cfg["pretrain_batch"],), device=world.device)
        c = contexts[ids]
        x = world.sample(c, source).squeeze(1)
        loss = diffusion_loss(model, x, c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        with torch.no_grad():
            decay = min(0.995, (step + 1) / (step + 10))
            for p, ep in zip(model.parameters(), ema.parameters()):
                ep.lerp_(p, 1 - decay)
        if (step + 1) % cfg["log_every"] == 0 or step + 1 == steps:
            log(source + "_pretrain", step=step+1, loss=loss.item())
    checkpoint(path, ema.state_dict())
    return freeze(ema)


def draw_model(model, c, n, cfg, noise=None):
    if noise is None:
        noise = torch.randn(len(c), n, cfg["dim"], device=c.device)
    results = []
    # Bound peak memory, including on held-out evaluation.
    chunk = max(1, 2048 // n)
    for i in range(0, len(c), chunk):
        results.append(sample(model, c[i:i+chunk], noise[i:i+chunk], cfg["sample_steps"]))
    return torch.cat(results)


def prepare_geometry(world, reward, teacher, original, cfg, out, log):
    torch.manual_seed(cfg["seed"] + 401)
    c = world.contexts["train"]
    with torch.no_grad():
        ts = draw_model(teacher, c, cfg["teacher_bank"], cfg)
        ss = draw_model(original, c, cfg["anchors"] // 2, cfg)
    # Fixed anchors. Half teacher and half original-student outputs.
    anchors = torch.cat([ts[:, :cfg["anchors"] // 2], ss], dim=1)
    geo = fit_geometry(reward, anchors, c, cfg["k"])
    true_p = world.U @ world.U.T
    learned_p = geo["U"] @ geo["U"].T
    overlap = torch.trace(true_p @ learned_p)
    h_true = world.A @ (c.T @ c / len(c)) @ world.A.T
    g = reward_gradients(reward, anchors, c)
    true_g = (c @ world.A)[:, None, :].expand_as(g)
    diag = {
        "subspace_recall": (overlap / cfg["rank"]).item(),
        "subspace_precision": (overlap / cfg["k"]).item(),
        "captured_true_sensitivity": (torch.trace(learned_p @ h_true) / torch.trace(h_true)).item(),
        "gradient_cosine": nn.functional.cosine_similarity(g, true_g, dim=-1).mean().item(),
        "learned_eigenvalues": geo["eigenvalues"],
        "true_population_eigenvalues": world.eigenvalues.tolist(),
        "per_context_eigenvalues": torch.linalg.eigvalsh(geo["Hc"].cpu()).tolist(),
    }
    checkpoint(out / "checkpoints/geometry.pt", geo)
    save_json(out / "geometry.json", diag)
    log("geometry", **{k: v for k, v in diag.items() if "eigenvalues" not in k})
    return geo, ts, diag


def evaluate(world, model, original_samples, teacher_samples, c, noise, cfg, u=None):
    with torch.no_grad():
        x = draw_model(model, c, cfg["eval_samples"], cfg, noise)
        result = world.stats(x, c)
        difference = x - original_samples
        result["true_complement_drift"] = (difference @ world.V).square().sum(-1).mean().item()
        if u is not None:
            result["learned_complement_drift"] = preservation(x, original_samples, u).item()
        true_scores = world.utility(x, c[:, None, :])
        tscores = world.utility(teacher_samples, c[:, None, :])
        # Equal-size 1D empirical W2^2, independent of the learned reward.
        result["utility_w2_squared"] = (true_scores.sort(-1).values - tscores.sort(-1).values).square().mean().item()
        orig_stats = world.stats(original_samples, c)
        result["style_tv_from_original"] = 0.5 * sum(abs(a-b) for a,b in zip(result["style_frequencies"], orig_stats["style_frequencies"]))
        result["context_utilities"] = true_scores.mean(-1).tolist()
        return result, x


def ot_batch_loss(model, original, c_all, teacher_bank, geometry, cfg, method, transport):
    """One matched transport and preservation minibatch."""
    ids = torch.randint(len(c_all), (cfg["prompts_per_step"],), device=c_all.device)
    c = c_all[ids]
    noise = torch.randn(len(ids), cfg["samples_per_prompt"], cfg["dim"], device=c_all.device)
    bi = torch.randint(teacher_bank.shape[1], (len(ids), cfg["samples_per_prompt"]), device=c_all.device)
    target = teacher_bank[ids[:, None], bi]
    with torch.no_grad():
        reference = sample(original, c, noise, cfg["sample_steps"])
    generated = sample(model, c, noise, cfg["sample_steps"])
    alignment = transport(generated, target, geometry, ids, method["geometry"] == "euclidean")
    reg = preservation(generated, reference, geometry["U"])
    loss = alignment + method["lambda"] * reg
    return loss, alignment, reg


def adapt(world, original, teacher_bank, geometry, cfg, method, out, log, refresh=None, on_step=None):
    torch.manual_seed(cfg["seed"] + 501)  # Matched randomness and initialization across methods.
    model = copy.deepcopy(original)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    path = out / ("checkpoints/" + method["name"] + ".pt")
    if path.exists():
        model.load_state_dict(load_state(path, world.device))
        log("adapt_loaded", method=method["name"])
        prior = out / "traces.json"
        traces = json.loads(prior.read_text()) if prior.exists() else {}
        return freeze(model), traces.get(method["name"], [])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["adapt_lr"])
    transport = Transport(cfg["epsilon"])
    c_all = world.contexts["train"]
    trace = []
    for step in range(cfg["adapt_steps"]):
        if refresh is not None:
            # Optional adaptive variant: detached geometry is held fixed between refreshes.
            # The preservation reference remains `original` throughout.
            geometry = refresh(step, model, geometry)
        loss, alignment, reg = ot_batch_loss(model, original, c_all, teacher_bank, geometry, cfg, method, transport)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite adaptation loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        opt.step()
        if (step + 1) % cfg["adapt_log_every"] == 0 or step + 1 == cfg["adapt_steps"]:
            row = {"step": step+1, "loss": loss.item(), "sinkhorn": alignment.item(),
                   "penalty": reg.item(), "gradient_norm": float(grad)}
            trace.append(row)
            log("adapt", method=method["name"], **row)
        if on_step is not None:
            on_step(step+1, model)
    checkpoint(path, model.state_dict())
    return freeze(model), trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
    cfg["device"] = args.device
    torch.set_num_threads(cfg.get("threads", 2))
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "checkpoints").mkdir(exist_ok=True)
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Output directory belongs to a different config; choose a fresh output directory")
    save_json(out / "config.json", cfg)
    log = Log(out)
    started = time.monotonic()
    metadata = {"python": platform.python_version(), "torch": torch.__version__,
                "numpy": np.__version__, "platform": platform.platform(), "device": args.device}
    log("start", config=str(args.config), **metadata)
    world = World(cfg, args.device)
    reward, reward_metrics = fit_reward(world, cfg, out, log)
    save_json(out / "reward.json", reward_metrics)
    teacher = fit_diffusion(world, cfg, "teacher", out, log)
    original = fit_diffusion(world, cfg, "student", out, log)
    frozen_hashes = {"reward": fingerprint(reward), "teacher": fingerprint(teacher), "original": fingerprint(original)}
    geometry, bank, geometry_metrics = prepare_geometry(world, reward, teacher, original, cfg, out, log)
    # Validation readiness is determined before looking at test evaluations.
    with torch.no_grad():
        vc = world.contexts["val"]
        vs = draw_model(original, vc, cfg["eval_samples"], cfg)
        vt = draw_model(teacher, vc, cfg["eval_samples"], cfg)
        validation_gap = (world.utility(vt, vc[:, None]) - world.utility(vs, vc[:, None])).mean().item()
        validation_original = world.stats(vs, vc)
        validation_teacher = world.stats(vt, vc)
    style_limit = cfg.get("max_validation_style_distance", float("inf"))
    style_ready = max(validation_original["style_distance_to_catalog"],
                      validation_teacher["style_distance_to_catalog"]) <= style_limit
    readiness = {"validation_teacher_utility_gap": validation_gap,
                 "teacher_better": validation_gap > 0,
                 "geometry_recall_above_0_8": geometry_metrics["subspace_recall"] > 0.8,
                 "style_fidelity_ok": style_ready,
                 "validation_original": validation_original,
                 "validation_teacher": validation_teacher}
    save_json(out / "readiness.json", readiness)
    log("readiness", **readiness)
    if cfg.get("require_ready", True) and (validation_gap <= 0 or geometry_metrics["subspace_recall"] <= 0.8 or not style_ready):
        raise RuntimeError("Pretraining/reward readiness gate failed; inspect diagnostics before adapting")
    c = world.contexts["test"]
    torch.manual_seed(cfg["seed"] + 601)
    noise = torch.randn(len(c), cfg["eval_samples"], cfg["dim"], device=args.device)
    with torch.no_grad():
        original_samples = draw_model(original, c, cfg["eval_samples"], cfg, noise)
        teacher_samples = draw_model(teacher, c, cfg["eval_samples"], cfg)
    base, _ = evaluate(world, original, original_samples, teacher_samples, c, noise, cfg, geometry["U"])
    teacher_stats = world.stats(teacher_samples, c)
    rows = {"original": base, "teacher": teacher_stats}
    trace_path = out / "traces.json"
    traces = json.loads(trace_path.read_text()) if trace_path.exists() else {}
    samples = {"original": original_samples.cpu().numpy(), "teacher": teacher_samples.cpu().numpy(),
               "Q": world.Q.cpu().numpy(), "styles": world.styles.cpu().numpy(),
               "content": world.content.cpu().numpy(), "contexts": c.cpu().numpy()}
    log("evaluation", method="original", **{k:v for k,v in base.items() if k != "context_utilities"})
    log("evaluation", method="teacher", **teacher_stats)
    for method in cfg["methods"]:
        model, trace = adapt(world, original, bank, geometry, cfg, method, out, log)
        stats, xs = evaluate(world, model, original_samples, teacher_samples, c, noise, cfg, geometry["U"])
        gap = teacher_stats["true_utility"] - base["true_utility"]
        stats["teacher_gap_closed"] = (stats["true_utility"] - base["true_utility"]) / gap if gap > 1e-8 else None
        rows[method["name"]] = stats
        traces[method["name"]] = trace
        save_json(out / "traces.json", traces)
        samples[method["name"]] = xs.cpu().numpy()
        save_json(out / "metrics.json", rows)
        log("evaluation", method=method["name"], **{k:v for k,v in stats.items() if k != "context_utilities"})
        del model, xs
    after = {"reward": fingerprint(reward), "teacher": fingerprint(teacher), "original": fingerprint(original)}
    assert frozen_hashes == after, "A frozen component changed during adaptation"
    save_json(out / "metrics.json", rows)
    save_json(out / "traces.json", traces)
    np.savez_compressed(out / "evaluation_samples.npz", **samples)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1024**2 if platform.system() == "Darwin" else 1024)
    summary = {"status": "complete", "readiness": readiness, "reward": reward_metrics,
               "geometry": geometry_metrics, "metrics": rows,
               "wall_seconds": time.monotonic() - started, "peak_process_memory_mb": peak_mb,
               "frozen_component_hashes": after, "environment": metadata,
               "limitations": ["Small synthetic experiment; not evidence of real-image effectiveness.",
                               "Per-context bilinear oracle geometry is rank one.",
                               "Style/content classifiers use hidden factors for evaluation only.",
                               "Held-out contexts are distinct from training and validation contexts.",
                               "No hyperparameter/checkpoint selection uses test metrics."]}
    save_json(out / "summary.json", summary)
    log("complete", wall_seconds=summary["wall_seconds"], peak_process_memory_mb=peak_mb)


if __name__ == "__main__":
    main()
