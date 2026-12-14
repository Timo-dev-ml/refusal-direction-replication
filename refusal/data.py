"""Prompt datasets: harmful (AdvBench) vs. harmless (Alpaca)."""

import random

import pandas as pd
from datasets import load_dataset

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
