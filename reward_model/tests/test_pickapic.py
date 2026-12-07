import pandas as pd
import pytest

from spot.data import pickapic as pp


def raw(rows):
    cols = ["caption", "label_0", "label_1", "are_different", "image_0_uid", "image_1_uid",
            "model_0", "model_1", "user_id", "ranking_id"]
    df = pd.DataFrame(rows, columns=cols[: len(rows[0])])
    for c in cols:
        if c not in df:
            df[c] = 0
    df["has_label"] = True
    df["source_file"] = "data/train-00000-of-00001-x.parquet"
    df["row_idx"] = range(len(df))
    return df


def test_normalize_prompt():
    assert pp.normalize_prompt("  A   Cat\tON a mat ") == "a cat on a mat"


def test_clean_drops_ties_identical_empty_and_duplicates():
    df = raw([
        ("a cat", 1.0, 0.0, True, "u1", "u2"),   # keep
        ("A  cat", 0.0, 1.0, True, "u2", "u1"),  # duplicate of row 0 (same prompt, same images swapped)
        ("a dog", 0.5, 0.5, True, "u3", "u4"),   # tie
        ("a fox", 1.0, 0.0, False, "u5", "u6"),  # identical images
        ("   ", 1.0, 0.0, True, "u7", "u8"),     # empty prompt
        ("a owl", 0.0, 1.0, True, "u9", "u10"),  # keep
    ])
    out, stats = pp.clean_pairs(df, drop_ties=True)
    assert list(out["caption"]) == ["a cat", "a owl"]
    assert list(out["label"]) == [1.0, 0.0]
    assert stats["tie"] == 1 and stats["identical_images"] == 1
    assert stats["empty_prompt"] == 1 and stats["duplicate"] == 1
    assert stats["output"] == 2


def test_clean_can_keep_ties():
    df = raw([("a dog", 0.5, 0.5, True, "u3", "u4")])
    out, _ = pp.clean_pairs(df, drop_ties=False)
    assert list(out["label"]) == [0.5]


def make_pool(n_prompts=200, pairs_per_prompt=3):
    rows = []
    for p in range(n_prompts):
        for k in range(pairs_per_prompt):
            rows.append((f"prompt {p}", 1.0, 0.0, True, f"u{p}_{k}a", f"u{p}_{k}b"))
    out, _ = pp.clean_pairs(raw(rows))
    return out


def test_split_by_prompt_no_leakage_and_fractions():
    pool = make_pool()
    s = pp.split_by_prompt(pool, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=0)
    assert (s.groupby("prompt_key")["split"].nunique() == 1).all()
    frac = s["split"].value_counts(normalize=True)
    assert abs(frac["train"] - 0.8) < 0.03 and abs(frac["test"] - 0.1) < 0.03
    assert len(s) == len(pool)


def test_split_excludes_prompts_and_caps_size():
    pool = make_pool()
    s = pp.split_by_prompt(pool, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=0,
                           exclude_prompt_keys={"prompt 0", "prompt 1"}, max_pairs=60)
    assert not s["prompt_key"].isin({"prompt 0", "prompt 1"}).any()
    assert 60 <= len(s) < 60 + 3  # whole prompts kept, so may overshoot by < one prompt


def test_split_is_deterministic():
    pool = make_pool()
    fr = {"train": 0.8, "val": 0.1, "test": 0.1}
    a = pp.split_by_prompt(pool, fr, seed=3)
    b = pp.split_by_prompt(pool, fr, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_split_rejects_bad_fractions():
    with pytest.raises(ValueError):
        pp.split_by_prompt(make_pool(), {"train": 0.8, "val": 0.1}, seed=0)


def test_randomize_order_keeps_winner_consistent():
    pool = make_pool(n_prompts=50)
    s = pp.split_by_prompt(pool, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=0)
    r = pp.randomize_order(s, seed=0)
    assert 0.3 < r["label"].mean() < 0.7  # all raw labels were 1.0; swapping balances them
    # In this pool image_0 ("...a") always won, so the winner must always be the "a" uid.
    winner = r["uid_a"].where(r["label"] == 1.0, r["uid_b"])
    assert winner.str.endswith("a").all()


def test_choose_heldout_prompts():
    src = raw([(f"q {i}", 1.0, 0.0, True, f"x{i}", f"y{i}") for i in range(30)] +
              [("q 0", 1.0, 0.0, True, "z1", "z2")])
    h = pp.choose_heldout_prompts(src, n=10, seed=0)
    assert len(h) == 10 and h["prompt_key"].is_unique
    with pytest.raises(ValueError):
        pp.choose_heldout_prompts(src, n=100, seed=0)


def test_shard_regex():
    assert pp._SHARD.match("test_unique-00000-of-00001-abc.parquet").group(1) == "test_unique"
    assert pp._SHARD.match("train-00100-of-00645-69e7.parquet").group(1) == "train"


def test_select_source_files_is_seeded_and_nested():
    # 10 files with 5..14 pairs each; a bigger max_pairs must give a superset (so subsets can grow).
    pairs = pd.DataFrame({"source_file": [f"f{i}" for i in range(10) for _ in range(5 + i)]})
    small = pp.select_source_files(pairs, 20, seed=0)
    big = pp.select_source_files(pairs, 60, seed=0)
    assert small == pp.select_source_files(pairs, 20, seed=0)
    assert small <= big
    assert pairs["source_file"].isin(small).sum() >= 20
