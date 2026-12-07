"""Does unfreezing the backbone close the gap to PickScore? Partial CLIP-L fine-tune, PickScore-style.

    uv run python scripts/finetune_clip.py --images <storage_root>/data/images/pickapic

Score has PickScore's form: s(x, c) = exp(T) * cos(image_emb(x), text_emb(c)). At step 0 it is plain CLIP-L
similarity. We fine-tune the last --blocks visual transformer blocks, the visual ln_post/proj and T; the text
tower stays frozen (cached text features). Loss = Bradley-Terry on s_a - s_b (for 2 images this equals PickScore's
softmax loss), each pair weighted by 1/(pairs for its prompt) as in PickScore. AdamW, linear warmup then linear
decay, gradient clipping 1.0; the checkpoint with the best accuracy on --val-pairs validation pairs is kept.
Training stops at --train-minutes even if the pass over --max-pairs is not finished.

Needs the JPEGs saved by extract_clip_features.py --save-images (one parquet per source file).
Evaluates the best checkpoint, zero-shot CLIP-L and the frozen-feature judges (outputs/judge_scaling/*_all.pt) on
the SAME test pairs (those with saved images) and on the 318 validation_unique pairs.
Writes outputs/finetune_clip/results.json, results.md and best_trainable.pt (only the fine-tuned tensors).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spot.reward.model import build_head  # noqa: E402
from spot.utils import get_device, load_config, set_seed  # noqa: E402
from spot.utils.config import REPO_ROOT  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pickscore_geometry import load_val_pairs  # noqa: E402


def load_pairs_with_images(img_dir: Path, pairs: pd.DataFrame) -> pd.DataFrame:
    """pair_id, split, prompt_key, label, file for every pair whose JPEGs were saved."""
    rows = []
    for f in sorted(img_dir.glob("*.parquet")):
        ids = pq.read_table(f, columns=["pair_id"]).column("pair_id").to_numpy()
        rows.append(pd.DataFrame({"pair_id": ids, "file": str(f)}))
    df = pd.concat(rows).merge(pairs[["pair_id", "split", "prompt_key", "label"]], on="pair_id")
    return df.reset_index(drop=True)


def jpeg_batches(df: pd.DataFrame, batch: int, seed: int, shuffle: bool):
    """Yield (pair_ids, jpg_a, jpg_b) batches, reading one image file at a time (keeps RAM small)."""
    rng = np.random.default_rng(seed)
    files = df["file"].unique()
    if shuffle:
        files = rng.permutation(files)
    for f in files:
        want = df[df["file"] == f]
        t = pq.read_table(f).to_pandas().set_index("pair_id").loc[want["pair_id"]]
        order = rng.permutation(len(t)) if shuffle else np.arange(len(t))
        for i in range(0, len(order), batch):
            sub = t.iloc[order[i: i + batch]]
            yield sub.index.to_numpy(), list(sub["jpg_a"]), list(sub["jpg_b"])


def prefetch(gen, n: int = 3):
    """Run a generator in a background thread so JPEG reading overlaps with the GPU."""
    q: Queue = Queue(n)
    done = object()

    def run():
        """Producer: push every item of gen, then the end sentinel."""
        for x in gen:
            q.put(x)
        q.put(done)

    threading.Thread(target=run, daemon=True).start()
    while (x := q.get()) is not done:
        yield x


class Scorer:
    """CLIP-L scorer exp(T) * cos(v, t); only the last `blocks` visual blocks, ln_post, proj and T train."""

    def __init__(self, cfg, device, blocks: int):
        """Load the configured CLIP model on device, freeze it, then unfreeze the fine-tuned tensors."""
        import open_clip
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(cfg["clip"]["model"],
                                                                               pretrained=cfg["clip"]["pretrained"])
        self.tokenizer = open_clip.get_tokenizer(cfg["clip"]["model"])
        self.model = self.model.to(device).eval().requires_grad_(False)
        vis = self.model.visual
        self.trainable = list(vis.transformer.resblocks[-blocks:].parameters()) + list(vis.ln_post.parameters()) \
            + [vis.proj, self.model.logit_scale]
        for p in self.trainable:
            p.requires_grad_(True)
        self.device = device
        self.pool = ThreadPoolExecutor(8)

    def _load(self, b: bytes) -> torch.Tensor:
        """Decode one JPEG and apply CLIP preprocessing; returns a (3, H, W) tensor."""
        with Image.open(io.BytesIO(b)) as im:
            return self.preprocess(im.convert("RGB"))

    def images(self, jpegs: list[bytes]) -> torch.Tensor:
        """Decode JPEGs in parallel into a preprocessed (B, 3, H, W) batch on the device."""
        return torch.stack(list(self.pool.map(self._load, jpegs))).to(self.device)

    def score(self, x: torch.Tensor, t_unit: torch.Tensor) -> torch.Tensor:
        """PickScore-style score exp(T) * cos(image_emb(x), t_unit).

        x is a (B, 3, H, W) image batch and t_unit (B, D) unit text features; returns (B,).
        """
        v = F.normalize(self.model.encode_image(x), dim=-1)
        return self.model.logit_scale.exp() * (v * t_unit).sum(-1)

    @torch.no_grad()
    def texts(self, prompts: list[str]) -> torch.Tensor:
        """Encode prompts with the frozen text tower; returns unit-norm (N, D) float features."""
        return F.normalize(self.model.encode_text(self.tokenizer(prompts).to(self.device)).float(), dim=-1)

    def state(self) -> list[torch.Tensor]:
        """CPU copies of the trainable tensors (a checkpoint snapshot)."""
        return [p.detach().cpu().clone() for p in self.trainable]

    def load(self, st: list[torch.Tensor]) -> None:
        """Copy a snapshot from state() back into the trainable tensors in place."""
        with torch.no_grad():
            for p, s in zip(self.trainable, st):
                p.copy_(s.to(p.device))


@torch.no_grad()
def evaluate(sc: Scorer, df: pd.DataFrame, txt: dict, batch: int) -> dict:
    """Accuracy + log loss of the current scorer on df's pairs; also returns per-pair correctness by pair_id."""
    lab = df.set_index("pair_id")["label"]
    pk = df.set_index("pair_id")["prompt_key"]
    correct, losses, ids_all = [], [], []
    for ids, ja, jb in prefetch(jpeg_batches(df, batch, 0, shuffle=False)):
        t = torch.stack([txt[k] for k in pk.loc[ids]]).to(sc.device)
        d = sc.score(sc.images(ja), t) - sc.score(sc.images(jb), t)
        y = torch.from_numpy(lab.loc[ids].to_numpy(np.float32)).to(sc.device)
        losses.append(F.binary_cross_entropy_with_logits(d, y, reduction="none").cpu())
        correct.append(((d > 0).float() == y).float().cpu())
        ids_all.append(ids)
    c = torch.cat(correct)
    return {"accuracy": float(c.mean()), "log_loss": float(torch.cat(losses).mean()), "n": int(len(c)),
            "_ids": np.concatenate(ids_all), "_correct": c.numpy()}


def main() -> None:
    """Fine-tune, keep the best-val checkpoint, and compare it with zero-shot and frozen judges on the same pairs."""
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--blocks", type=int, default=6, help="last N visual blocks to fine-tune (of 24)")
    ap.add_argument("--max-pairs", type=int, default=55000)
    ap.add_argument("--train-minutes", type=float, default=120)
    ap.add_argument("--batch", type=int, default=16, help="pairs per forward pass")
    ap.add_argument("--accum", type=int, default=4, help="forward passes per optimizer step")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--val-pairs", type=int, default=1000)
    ap.add_argument("--eval-every", type=int, default=100, help="optimizer steps between validation checks")
    ap.add_argument("--test-pairs", type=int, default=None, help="limit test pairs (smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    set_seed(args.seed)
    out = REPO_ROOT / "outputs/finetune_clip"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    t0 = time.time()

    pairs = pd.read_parquet(REPO_ROOT / "data/features/pickapic/pairs.parquet")
    df = load_pairs_with_images(Path(args.images), pairs)
    rng = np.random.default_rng(args.seed)
    train = df[df["split"] == "train"]
    train = train.iloc[rng.permutation(len(train))[: args.max_pairs]]
    val = df[df["split"] == "val"]
    val = val.iloc[rng.permutation(len(val))[: args.val_pairs]]
    test = df[df["split"] == "test"]
    if args.test_pairs:
        test = test.iloc[: args.test_pairs]
    n_per_prompt = Counter(train["prompt_key"])
    # PickScore weighting: each prompt contributes equal total weight; w_mean rescales weights to mean 1
    w_of = {k: 1.0 / v for k, v in n_per_prompt.items()}
    w_mean = float(np.mean([w_of[k] for k in train["prompt_key"]]))
    print(f"pairs with images: train {len(train)} (of {int((df.split == 'train').sum())}), val {len(val)}, "
          f"test {len(test)}", flush=True)

    tf = np.load(REPO_ROOT / "data/features/pickapic/text_features.npz")
    feats = F.normalize(torch.from_numpy(tf["feats"].astype(np.float32)), dim=-1)
    txt = {k: feats[i] for i, k in enumerate(tf["prompt_key"])}

    sc = Scorer(cfg, device, args.blocks)
    n_train_params = sum(p.numel() for p in sc.trainable)
    print(f"device={device}  trainable params {n_train_params / 1e6:.1f}M (last {args.blocks} visual blocks + proj + T)",
          flush=True)
    vu = load_val_pairs()
    vu_t = sc.texts(list(vu["caption"])).cpu()
    vu_df = pd.DataFrame({"pair_id": np.arange(len(vu)), "prompt_key": [f"vu{i}" for i in range(len(vu))],
                          "label": (vu["label_0"] == 1.0).astype(np.float32), "file": "vu"})

    @torch.no_grad()
    def eval_vu() -> float:
        """Accuracy of the current scorer on the 318 validation_unique pairs."""
        ok = []
        for i in range(0, len(vu), args.batch):
            s = slice(i, i + args.batch)
            t = vu_t[s].to(device)
            d = sc.score(sc.images(list(vu["jpg_0"][s])), t) - sc.score(sc.images(list(vu["jpg_1"][s])), t)
            ok.append(((d > 0).float().cpu() == torch.from_numpy(vu_df["label"].to_numpy()[s])))
        return float(torch.cat(ok).float().mean())

    res: dict = {"args": vars(args), "trainable_params": n_train_params, "n_train_available": int((df.split == "train").sum())}
    v0 = evaluate(sc, val, txt, args.batch * 2)
    res["step0"] = {"val_acc": v0["accuracy"], "val_unique_acc": eval_vu()}
    print(f"step 0 (zero-shot CLIP-L): val acc {v0['accuracy']:.4f}  val_unique {res['step0']['val_unique_acc']:.3f}  "
          f"({time.time() - t0:.0f}s)", flush=True)

    opt = torch.optim.AdamW(sc.trainable, lr=args.lr, weight_decay=0.0)
    total = max(1, math.ceil(len(train) / (args.batch * args.accum)))
    # linear warmup over --warmup steps, then linear decay toward a floor of 5% of --lr at `total` steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.05, 1 - s / total))
    best = {"val_acc": v0["accuracy"], "step": 0, "state": sc.state()}
    hist, step, seen, micro, run_loss, seen_ids = [], 0, 0, 0, [], []
    lab = train.set_index("pair_id")["label"]
    pk = train.set_index("pair_id")["prompt_key"]
    t_train = time.time()
    stopped_early = False
    for ids, ja, jb in prefetch(jpeg_batches(train, args.batch, args.seed, shuffle=True)):
        t = torch.stack([txt[k] for k in pk.loc[ids]]).to(device)
        y = torch.from_numpy(lab.loc[ids].to_numpy(np.float32)).to(device)
        w = torch.tensor([w_of[k] / w_mean for k in pk.loc[ids]], device=device)
        d = sc.score(sc.images(ja), t) - sc.score(sc.images(jb), t)
        loss = (F.binary_cross_entropy_with_logits(d, y, reduction="none") * w).mean() / args.accum
        loss.backward()
        run_loss.append(loss.item() * args.accum)
        seen += len(ids)
        seen_ids.append(ids)
        micro += 1
        # gradient accumulation: only clip and step every --accum micro-batches
        if micro % args.accum:
            continue
        torch.nn.utils.clip_grad_norm_(sc.trainable, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        mins = (time.time() - t_train) / 60
        if step % 20 == 0:
            print(f"  step {step}/{total}  pairs {seen}  loss {np.mean(run_loss[-20 * args.accum:]):.4f}  "
                  f"T {sc.model.logit_scale.exp().item():.1f}  {seen / (mins * 60):.1f} pairs/s  {mins:.0f} min", flush=True)
        if step % args.eval_every == 0 or mins > args.train_minutes:
            v = evaluate(sc, val, txt, args.batch * 2)
            hist.append({"step": step, "pairs": seen, "val_acc": v["accuracy"], "val_loss": v["log_loss"],
                         "train_loss": float(np.mean(run_loss[-args.eval_every * args.accum:]))})
            print(f"  [val] step {step}  acc {v['accuracy']:.4f}  loss {v['log_loss']:.4f}", flush=True)
            if v["accuracy"] > best["val_acc"]:
                best = {"val_acc": v["accuracy"], "step": step, "state": sc.state()}
                torch.save({"tensors": best["state"], "args": vars(args), "step": step},
                           out / "best_trainable.pt")
            (out / "history.json").write_text(json.dumps(hist, indent=1))
        if mins > args.train_minutes:
            stopped_early = True
            print(f"time budget reached after {seen} pairs", flush=True)
            break
    res.update(train_pairs_seen=seen, steps=step, stopped_on_time=stopped_early, history=hist,
               best_step=best["step"], best_val_acc=best["val_acc"],
               train_minutes=round((time.time() - t_train) / 60, 1))

    # final evaluation: best checkpoint vs. zero-shot vs. frozen-feature judges, on identical pairs
    sc.load(best["state"])
    te = evaluate(sc, test, txt, args.batch * 2)
    res["finetuned"] = {"test_acc": te["accuracy"], "test_log_loss": te["log_loss"], "n_test": te["n"],
                        "val_unique_acc": eval_vu()}
    print(f"fine-tuned (best step {best['step']}): test {te['accuracy']:.4f} on {te['n']} pairs  "
          f"val_unique {res['finetuned']['val_unique_acc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)

    img = np.load(REPO_ROOT / "data/features/pickapic/image_features.npz")
    row = {int(p): i for i, p in enumerate(img["pair_id"])}
    idx = np.array([row[int(p)] for p in te["_ids"]])
    fa = torch.from_numpy(img["f_a"][idx].astype(np.float32))
    fb = torch.from_numpy(img["f_b"][idx].astype(np.float32))
    ftt = torch.stack([txt[k] for k in test.set_index("pair_id").loc[te["_ids"], "prompt_key"]])
    y = torch.from_numpy(test.set_index("pair_id").loc[te["_ids"], "label"].to_numpy(np.float32))
    frozen = {"clip_score": build_head("clip_score", 768)}
    for name in ("linear", "mlp_medium", "bilinear_r64"):
        p = REPO_ROOT / f"outputs/judge_scaling/{name}_all.pt"
        if p.exists():
            ck = torch.load(p, weights_only=False)
            h = build_head(dim=ck["dim"], **ck["spec"])
            h.load_state_dict(ck["state_dict"])
            frozen[name] = h.eval()
    res["frozen_same_test_pairs"] = {}
    for name, h in frozen.items():
        with torch.no_grad():
            ok = (((h(fa, ftt) - h(fb, ftt)) > 0).float() == y).numpy()
        res["frozen_same_test_pairs"][name] = float(ok.mean())
        # paired comparison with the fine-tuned scorer on the same pairs
        diff = te["_correct"] - ok
        boots = [diff[np.random.default_rng(b).integers(0, len(diff), len(diff))].mean() for b in range(1000)]
        res["frozen_same_test_pairs"][name + "_finetuned_minus_this_ci95"] = [float(np.percentile(boots, 2.5)),
                                                                              float(np.percentile(boots, 97.5))]
    print("frozen judges on the same test pairs:", json.dumps(res["frozen_same_test_pairs"]), flush=True)

    # matched data: frozen-feature heads trained on exactly the training pairs the fine-tune saw
    from spot.reward.train import load_split_tensors, train_head
    splits, dim, all_pairs = load_split_tensors(REPO_ROOT / "data/features/pickapic")
    pid_train = all_pairs[all_pairs["split"] == "train"]["pair_id"].to_numpy()
    # boolean mask over the cached train split: pairs the fine-tune actually consumed before stopping
    keep = torch.from_numpy(np.isin(pid_train, np.concatenate(seen_ids)))
    sp = dict(splits, train=tuple(t[keep] for t in splits["train"]))
    res["matched_data"] = {"n_train": int(keep.sum())}
    for name, spec in (("linear", dict(kind="linear")), ("bilinear_r64", dict(kind="bilinear", rank=64))):
        set_seed(args.seed)
        h, _ = train_head(build_head(dim=dim, **spec), sp, dict(cfg["reward"]), args.seed, log=lambda _: None)
        with torch.no_grad():
            ok = (((h(fa, ftt) - h(fb, ftt)) > 0).float() == y).numpy()
        diff = te["_correct"] - ok
        boots = [diff[np.random.default_rng(b).integers(0, len(diff), len(diff))].mean() for b in range(1000)]
        res["matched_data"][name] = float(ok.mean())
        res["matched_data"][name + "_finetuned_minus_this_ci95"] = [float(np.percentile(boots, 2.5)),
                                                                    float(np.percentile(boots, 97.5))]
    print("frozen heads on the same training pairs:", json.dumps(res["matched_data"]), flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=2))

    fz = res["frozen_same_test_pairs"]
    L = [f"Partial CLIP-L fine-tune (last {args.blocks} visual blocks + proj + T; {n_train_params / 1e6:.1f}M params), "
         f"{seen:,} training pairs seen in {res['train_minutes']} min, best val step {best['step']}.", "",
         f"| scorer | test acc ({te['n']:,} pairs with images) | val_unique acc (318) |", "|---|---:|---:|",
         f"| CLIP-L similarity (step 0) | {100 * fz['clip_score']:.1f} | {100 * res['step0']['val_unique_acc']:.1f} |"]
    for name in ("linear", "mlp_medium", "bilinear_r64"):
        if name in fz:
            L.append(f"| frozen {name} (80k pairs) | {100 * fz[name]:.1f} | see judge_scaling |")
    L.append(f"| **fine-tuned CLIP-L** | **{100 * te['accuracy']:.1f}** | **{100 * res['finetuned']['val_unique_acc']:.1f}** |")
    for name in ("linear", "bilinear_r64"):
        L.append(f"| frozen {name}, same {res['matched_data']['n_train']:,} training pairs | "
                 f"{100 * res['matched_data'][name]:.1f} | – |")
    L.append("| PickScore (reference) | – | 73.6 |")
    for name in ("linear", "bilinear_r64"):
        lo, hi = res["matched_data"][name + "_finetuned_minus_this_ci95"]
        L.append(f"\nFine-tuned minus frozen {name} trained on the same pairs: 95% bootstrap CI [{100 * lo:+.1f}, {100 * hi:+.1f}] points.")
    for name in ("clip_score", "bilinear_r64"):
        if name + "_finetuned_minus_this_ci95" in fz:
            lo, hi = fz[name + "_finetuned_minus_this_ci95"]
            L.append(f"\nFine-tuned minus {name} on the same test pairs: 95% bootstrap CI [{100 * lo:+.1f}, {100 * hi:+.1f}] points.")
    L.append(f"\nTotal time {time.time() - t0:.0f}s.")
    (out / "results.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
