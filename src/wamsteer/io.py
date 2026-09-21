"""Portable numeric archives with no pickled objects."""

from pathlib import Path

import numpy as np

from .core import Candidate, CandidateBank


def save_bank(path: str | Path, bank: CandidateBank) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        schema_version=np.array(1),
        observation_rgb=bank.observation_rgb,
        seeds=np.array([c.seed for c in bank.candidates], dtype=np.int64),
        actions=np.stack([c.actions for c in bank.candidates]),
        future_rgb=np.stack([c.future_rgb for c in bank.candidates]),
        # Missing values are explicit, never treated as valid metric scores.
        learned_value=np.array([
            np.nan if c.learned_value is None else c.learned_value for c in bank.candidates
        ]),
    )


def load_bank(path: str | Path) -> CandidateBank:
    with np.load(path, allow_pickle=False) as data:
        if data["schema_version"].shape != () or int(data["schema_version"]) != 1:
            raise ValueError("unsupported candidate bank schema")
        seeds, actions = data["seeds"], data["actions"]
        futures, values = data["future_rgb"], data["learned_value"]
        if seeds.ndim != 1 or values.shape != seeds.shape:
            raise ValueError("invalid seed or value shape")
        if actions.ndim != 3 or futures.ndim != 4:
            raise ValueError("invalid candidate action or future shape")
        if actions.shape[0] != len(seeds) or futures.shape[0] != len(seeds):
            raise ValueError("candidate counts do not match")
        return CandidateBank(data["observation_rgb"], tuple(
            Candidate(seed, action, future, None if np.isnan(value) else value)
            for seed, action, future, value in zip(seeds, actions, futures, values)
        ))
