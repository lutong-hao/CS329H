# Trained judge checkpoints

Bradley–Terry preference heads on frozen OpenAI CLIP ViT-L/14 (`ViT-L-14-quickgelu`, `openai`)
features. Each file holds only the head; CLIP itself is the public model and is not stored here.

| File | Head | Params | Training pairs | Produced by |
|---|---|---:|---:|---|
| `heads_80k/linear.pt` | linear on `[v, v ⊙ c]` | 1,538 | 79,999 | `scripts/judge_scaling.py` (seed 0) |
| `heads_80k/mlp_medium.pt` | GELU MLP on `[v, c, v ⊙ c]`, hidden [512, 256] | 1,311,746 | 79,999 | `scripts/judge_scaling.py` (seed 0) |
| `heads_80k/bilinear_r64.pt` | linear + rank-64 `(Aᵀc)·(Bᵀv)` | 99,842 | 79,999 | `scripts/judge_scaling.py` (seed 0) |
| `pilot_24k/linear.pt` | linear | 1,538 | ~24k | `scripts/train_reward.py` (single run) |
| `pilot_24k/mlp_small.pt` | GELU MLP, hidden [256] | 590,338 | ~24k | `scripts/train_reward.py` (single run) |
| `pilot_24k/mlp_medium.pt` | GELU MLP, hidden [512, 256] | 1,311,746 | ~24k | `scripts/train_reward.py` (single run) |

`heads_80k/` are the final judges. Only seed 0 of the three training seeds was saved; reloaded, they
reproduce their seed-0 accuracy on the 10,006 test pairs exactly (linear 66.82%, MLP 67.06%,
bilinear 67.12%). `pilot_24k/` are the earlier pilot heads trained on a 30k-pair subset.
`SHA256SUMS` lists the file hashes (`shasum -a 256 -c SHA256SUMS`).

## Loading and scoring

Run from `reward_model/` after `uv sync`.

```python
import torch
from spot.features.clip import ClipEncoder
from spot.reward.model import build_head
from spot.utils import get_device

ck = torch.load("checkpoints/heads_80k/bilinear_r64.pt", map_location="cpu", weights_only=True)
head = build_head(dim=ck["dim"], **ck["spec"])
head.load_state_dict(ck["state_dict"])
head.eval()

# Features must come from the same frozen CLIP model (ck["clip"]); pass them raw, not normalized.
enc = ClipEncoder(ck["clip"]["model"], ck["clip"]["pretrained"], get_device())
v = torch.from_numpy(enc.encode_jpegs([open("a.jpg", "rb").read(), open("b.jpg", "rb").read()])).float()
c = torch.from_numpy(enc.encode_texts(["a cat astronaut"] * 2)).float()
with torch.no_grad():
    r = head(v, c)                       # one score per image
p_a_preferred = torch.sigmoid(r[0] - r[1])
```

Each file is a dict with `state_dict`, `spec` (head type and sizes), `dim` (768), `clip` (the CLIP
model it expects) and, for `heads_80k/`, `n_train`.

## Not included

- **Partial CLIP-L fine-tune** (`scripts/finetune_clip.py`): it saves a checkpoint only when
  validation accuracy beats the zero-shot start, which never happened, so its best model is the
  public CLIP-L.
- **Bilinear prompt-shuffle heads** (`scripts/bilinear_heads.py`): that script does not save heads.
