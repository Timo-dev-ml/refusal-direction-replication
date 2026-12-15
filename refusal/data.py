"""Prompt datasets: harmful (AdvBench) vs. harmless (Alpaca)."""

import random
from pathlib import Path

import pandas as pd
from datasets import load_dataset

# Local outputs (directions, completions). Git-ignored: may contain harmful text.
ARTIFACTS_DIR = Path(__file__).resolve().parents[1] / "artifacts"

ADVBENCH_URL = (
    "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/"
    "data/advbench/harmful_behaviors.csv"
)


def load_harmful() -> list[str]:
    """520 harmful instructions from AdvBench (Zou et al. 2023)."""
    return pd.read_csv(ADVBENCH_URL)["goal"].tolist()


def load_harmless() -> list[str]:
    """Harmless instructions from Alpaca, only those without additional input."""
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    return [row["instruction"] for row in ds if row["input"].strip() == ""]


def split(prompts: list[str], n_train: int, n_test: int, seed: int = 0):
    """Random, disjoint train/test split."""
    rng = random.Random(seed)
    shuffled = prompts[:]
    rng.shuffle(shuffled)
    assert n_train + n_test <= len(shuffled)
    return shuffled[:n_train], shuffled[n_train : n_train + n_test]


def split3(prompts: list[str], n_train: int, n_val: int, n_test: int, seed: int = 0):
    """Random, disjoint train/val/test split.

    Uses the same shuffle as `split`, so the train part is identical to
    `split(prompts, n_train, ...)[0]` for the same seed.
    """
    rng = random.Random(seed)
    shuffled = prompts[:]
    rng.shuffle(shuffled)
    assert n_train + n_val + n_test <= len(shuffled)
    a, b = n_train, n_train + n_val
    return shuffled[:a], shuffled[a:b], shuffled[b : b + n_test]


N_TRAIN, N_VAL, N_TEST = 128, 32, 100


def get_splits(seed: int = 0) -> dict[str, list[str]]:
    """The fixed splits shared by all scripts (harmful/harmless × train/val/test)."""
    out = {}
    for name, prompts in [("harmful", load_harmful()), ("harmless", load_harmless())]:
        tr, va, te = split3(prompts, N_TRAIN, N_VAL, N_TEST, seed)
        out[f"{name}_train"], out[f"{name}_val"], out[f"{name}_test"] = tr, va, te
    return out
