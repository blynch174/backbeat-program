"""Train/test splitting, grouped by drum kit.

A kit is the part of a filename before the first '#', so
WaveDrum02_51#KD#train.wav and WaveDrum02_51#MIX.wav are the same drums
recorded twice. Splitting at file level would put both sides of that pair
in train and test, letting the model recognise the kit instead of the
drum, so every split here groups by kit.

The three sound sources support a harder test: train on two, test on the
third.

    RealDrum     acoustic kits recorded in a room
    WaveDrum     commercial drum sample libraries
    TechnoDrum   drum synthesizers
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

RANDOM_STATE = 42
N_FOLDS = 5

SOURCES = ["RealDrum", "WaveDrum", "TechnoDrum"]


def kit_id(path):
    """Drum kit a file belongs to: the filename up to the first '#'."""
    stem = Path(path).stem
    if "#" not in stem:
        raise ValueError(
            f"{stem!r} has no '#' separator; kit_id expects IDMT-SMT-Drums "
            "filenames such as WaveDrum02_51#MIX.wav"
        )
    return stem.split("#")[0]


def source_id(path):
    """Which of SOURCES a file came from, or None."""
    match = re.match(r"([A-Za-z]+)", kit_id(path))
    name = match.group(1) if match else ""
    return name if name in SOURCES else None


def held_out_kits(kits, fraction=0.25, seed=RANDOM_STATE):
    """Pick the kits reserved for evaluation. Shared by train.py and pick_demo.py."""
    kits = sorted(set(kits))
    rng = np.random.default_rng(seed)
    n = max(1, int(round(fraction * len(kits))))
    return set(rng.choice(kits, size=n, replace=False).tolist())


def cv_splitter(n_folds=N_FOLDS):
    """GroupKFold, so each kit stays inside one fold. Pass groups= when scoring."""
    # GroupKFold rather than StratifiedKFold: stratification does not apply
    # to multi-label targets.
    return GroupKFold(n_splits=n_folds)


def safe_n_folds(groups, requested=N_FOLDS):
    """Clamp the fold count to the number of distinct kits available."""
    return max(2, min(requested, len(np.unique(groups))))
