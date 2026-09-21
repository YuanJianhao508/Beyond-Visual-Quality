"""Thin wrapper around NVlabs/cosmos-policy's public get_action API.

API checked at commit 18a2accadf4e7a3531e56754102af5a24d2316da.
No upstream source, weights, simulator or training data are bundled here.
"""

from __future__ import annotations

from copy import deepcopy
from numbers import Integral
from typing import Any, Callable, Iterable

import numpy as np

from ..core import Candidate, CandidateBank


class CosmosPolicy:
    """Sample serially from one unchanged observation using distinct seeds.

    The primary camera's model-preprocessed current image is returned by the
    upstream API. Using it avoids comparing a raw camera image with a resized
    or cropped prediction. Temporal decoding slots are never treated as video.
    """

    def __init__(self, cfg: Any, model: Any, dataset_stats: dict,
                 *, get_action_fn: Callable | None = None):
        if get_action_fn is None:
            from cosmos_policy.experiments.robot.cosmos_utils import get_action
            get_action_fn = get_action
        if cfg.suite not in ("libero", "robocasa", "aloha"):
            raise ValueError(f"unsupported Cosmos suite: {cfg.suite}")
        if not cfg.use_third_person_image:
            raise ValueError("the example scores the primary third-person camera")
        self.cfg, self.model, self.dataset_stats = cfg, model, dataset_stats
        self._get_action = get_action_fn

    def sample(self, observation: dict, instruction: str,
               seeds: Iterable[int]) -> CandidateBank:
        seeds = tuple(seeds)
        if not seeds or any(isinstance(s, bool) or not isinstance(s, Integral) or s < 0
                            for s in seeds):
            raise ValueError("provide at least one non-negative integer seed")
        if len(set(seeds)) != len(seeds):
            raise ValueError("sampling seeds must be distinct")
        candidates = []
        reference = None
        # Upstream input order is [wrist, primary, ...], or two wrists for ALOHA.
        primary_index = 2 if self.cfg.suite == "aloha" else 1
        for seed in seeds:
            result = self._get_action(
                self.cfg, self.model, self.dataset_stats, deepcopy(observation),
                instruction, seed=int(seed), randomize_seed=False, batch_size=1,
                num_denoising_steps_action=self.cfg.num_denoising_steps_action,
                generate_future_state_and_value_in_parallel=True,
            )
            current = np.asarray(result["all_camera_images"][primary_index])
            if reference is None:
                reference = current.copy()
            elif not np.array_equal(reference, current):
                raise ValueError("current-image preprocessing changed across candidates; "
                                 "use deterministic preprocessing for a fixed context")
            candidates.append(Candidate(
                seed=int(seed), actions=np.asarray(result["actions"]),
                future_rgb=np.asarray(result["future_image_predictions"]["future_image"]),
                learned_value=result["value_prediction"],
            ))
            # Do not retain upstream latent tensors between serial samples.
            del result
        return CandidateBank(reference, tuple(candidates))
