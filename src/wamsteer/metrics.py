"""Two lightweight scores. Neither uses future ground truth or success labels."""

from __future__ import annotations

import numpy as np
from skimage.metrics import structural_similarity

from .core import Candidate


class SSIM:
    """Current-to-predicted grayscale SSIM, with higher similarity preferred.

    This is an appearance-similarity baseline, not a measure of task progress.
    RGB channels are averaged, matching the study's grayscale SSIM convention.
    The two images must already share a camera, orientation and resolution.
    """

    name = "SSIM"

    def score(self, observation_rgb: np.ndarray, candidate: Candidate) -> float:
        current = observation_rgb.astype(np.float32).mean(axis=2) / 255.0
        future = candidate.future_rgb.astype(np.float32).mean(axis=2) / 255.0
        return float(structural_similarity(current, future, data_range=1.0))


class LearnedValue:
    """The pretrained scalar returned alongside a model's paired sample."""

    name = "Learned value"

    def score(self, observation_rgb: np.ndarray, candidate: Candidate) -> float:
        if candidate.learned_value is None:
            raise ValueError("this candidate has no learned value")
        return candidate.learned_value
