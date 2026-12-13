"""Shared utilities for the data-fetch pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import yaml

# Project root relative paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "indices.yaml"
DATA_ROOT = PROJECT_ROOT / "data"


def load_indices() -> List[dict[str, Any]]:
    """Load the index configuration table."""
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing config file: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or []
    if not isinstance(data, list):
        raise ValueError("indices.yaml must define a list of index entries")
    return data


def ensure_data_dir(*segments: str) -> Path:
    """Ensure a sub-directory under data/ exists and return its path."""
    target = DATA_ROOT.joinpath(*segments)
    target.mkdir(parents=True, exist_ok=True)
    return target


def ensure_workspace_dir(*segments: str) -> Path:
    """Ensure a directory relative to project root exists."""
    target = PROJECT_ROOT.joinpath(*segments)
    target.mkdir(parents=True, exist_ok=True)
    return target


# --- Price series cleaning -------------------------------------------------
# ETF net-value feeds occasionally carry un-adjusted split/dividend spikes:
# a single day jumps >25% and snaps back the next day. A-share indices/ETFs
# have a 10% daily limit, so any isolated ±25% move is data noise, not a real
# move. We repair only ISOLATED spikes (neighbours agree with each other),
# leaving genuine consecutive trends untouched. The same rule is mirrored in
# docs/index.html so the chart and the table always agree.
SPIKE_RATIO = 0.25       # isolated point deviating >25% from its neighbours
NEIGHBOUR_TOL = 0.15     # the two neighbours must agree within 15%

def clean_isolated_spikes(values: "List[float]", ratio: float = SPIKE_RATIO,
                          tol: float = NEIGHBOUR_TOL,
                          iterations: int = 4) -> "List[float]":
    """Replace isolated one-day spikes with the mean of their two neighbours.

    Idempotent: a second pass makes no further changes. Real consecutive
    rallies/drops (e.g. +20% then another +20%) are preserved because their
    neighbours do not agree with each other.
    """
    cur = [float(v) for v in values]
    for _ in range(iterations):
        nxt = cur[:]
        changed = False
        for i in range(1, len(cur) - 1):
            left, right = cur[i - 1], cur[i + 1]
            if left <= 0 or right <= 0:
                continue
            if abs(left / right - 1.0) > tol:
                continue
            if cur[i] / left > 1.0 + ratio or left / cur[i] > 1.0 + ratio:
                nxt[i] = round((left + right) / 2.0, 6)
                changed = True
        cur = nxt
        if not changed:
            break
    return cur


__all__ = [
    "PROJECT_ROOT", "DATA_ROOT", "load_indices", "ensure_data_dir",
    "ensure_workspace_dir", "clean_isolated_spikes",
]
