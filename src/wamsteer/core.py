"""Keep each predicted future attached to the actions generated with it."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral
from typing import Protocol

import numpy as np


def rgb_image(image: np.ndarray, name: str) -> np.ndarray:
    """Validate a single RGB frame; never guess temporal or channel axes."""
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"{name} must be uint8 RGB with shape (height, width, 3)")
    if min(image.shape[:2]) < 7:
        raise ValueError(f"{name} must be at least 7 × 7 pixels for SSIM")
    image = image.copy()
    image.flags.writeable = False
    return image


@dataclass(frozen=True)
class Candidate:
    seed: int
    actions: np.ndarray  # (action_horizon, action_dimension), in the upstream units
    future_rgb: np.ndarray  # one predicted future timestep, (H, W, 3), uint8
    learned_value: float | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        actions = np.asarray(self.actions)
        if actions.ndim != 2 or 0 in actions.shape or actions.dtype.kind not in "fiu":
            raise ValueError("actions must be a non-empty numeric (horizon, action_dim) array")
        if not np.isfinite(actions).all():
            raise ValueError("actions contain non-finite values")
        actions = actions.copy()
        actions.flags.writeable = False
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(self, "future_rgb", rgb_image(self.future_rgb, "future_rgb"))
        if self.learned_value is not None:
            value = float(self.learned_value)
            if not np.isfinite(value):
                raise ValueError("learned_value must be finite")
            object.__setattr__(self, "learned_value", value)


@dataclass(frozen=True)
class CandidateBank:
    observation_rgb: np.ndarray  # same camera and preprocessing as future_rgb
    candidates: tuple[Candidate, ...]

    def __post_init__(self) -> None:
        observation = rgb_image(self.observation_rgb, "observation_rgb")
        candidates = tuple(self.candidates)
        if not candidates:
            raise ValueError("candidate bank is empty")
        if len({c.seed for c in candidates}) != len(candidates):
            raise ValueError("each candidate must have a distinct sampling seed")
        for candidate in candidates:
            if candidate.future_rgb.shape != observation.shape:
                raise ValueError("observation and futures must share the same shape and camera")
            if candidate.actions.shape != candidates[0].actions.shape:
                raise ValueError("all candidates must have the same action shape")
        object.__setattr__(self, "observation_rgb", observation)
        object.__setattr__(self, "candidates", candidates)


class Metric(Protocol):
    """Higher is better. Scores must not use realised outcomes."""

    name: str

    def score(self, observation_rgb: np.ndarray, candidate: Candidate) -> float: ...


@dataclass(frozen=True)
class Selection:
    index: int
    candidate: Candidate
    scores: tuple[float, ...]
    metric: str


def select(bank: CandidateBank, metric: Metric) -> Selection:
    """Score every candidate. Exact ties choose the first in the saved order.

    Invalid scores raise rather than silently becoming zero or random choices.
    No actions execute here; the caller controls the environment and horizon.
    """
    scores = tuple(float(metric.score(bank.observation_rgb, c)) for c in bank.candidates)
    if not np.isfinite(scores).all():
        raise ValueError(f"{metric.name} returned a non-finite score")
    index = int(np.argmax(scores))
    return Selection(index, bank.candidates[index], scores, metric.name)
