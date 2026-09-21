from types import SimpleNamespace

import numpy as np
import pytest

from wamsteer import LearnedValue, SSIM, select
from wamsteer.adapters.cosmos_policy import CosmosPolicy


def setup_backend(suite="libero"):
    cfg = SimpleNamespace(suite=suite, num_denoising_steps_action=5, use_third_person_image=True)
    calls = []
    def backend(cfg, model, stats, observation, instruction, **kwargs):
        calls.append((observation.copy(), instruction, kwargs))
        seed = kwargs["seed"]
        current = np.full((8, 8, 3), 100, dtype=np.uint8)
        wrist = np.zeros_like(current)
        cameras = [wrist, wrist, current] if suite == "aloha" else [wrist, current]
        observation["changed_by_backend"] = True
        return {"actions": np.full((16, 7), seed, dtype=np.float32),
                "future_image_predictions": {"future_image": current.copy()},
                "value_prediction": seed / 10, "all_camera_images": cameras}
    return CosmosPolicy(cfg, None, {}, get_action_fn=backend), calls


@pytest.mark.parametrize("suite", ["libero", "robocasa", "aloha"])
def test_seeds_pairing_and_primary_camera(suite):
    adapter, calls = setup_backend(suite)
    observation = {"proprio": np.ones(7)}
    bank = adapter.sample(observation, "pick up object", [2, 4])
    assert "changed_by_backend" not in observation
    assert [call[2]["seed"] for call in calls] == [2, 4]
    assert all(not call[2]["randomize_seed"] for call in calls)
    assert all(call[2]["batch_size"] == 1 for call in calls)
    assert np.all(bank.observation_rgb == 100)  # not the wrist and not raw pixels
    assert select(bank, SSIM()).scores == (1.0, 1.0)
    assert select(bank, LearnedValue()).candidate.seed == 4


@pytest.mark.parametrize("seeds", [[], [1, 1], [-1], [1.5], [True]])
def test_bad_seeds_rejected_before_model_call(seeds):
    adapter, calls = setup_backend()
    with pytest.raises(ValueError):
        adapter.sample({}, "task", seeds)
    assert not calls


def test_changed_context_fails():
    adapter, _ = setup_backend()
    original = adapter._get_action
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        result["all_camera_images"][1][:] += kwargs["seed"]
        return result
    adapter._get_action = changed
    with pytest.raises(ValueError, match="preprocessing changed"):
        adapter.sample({}, "task", [0, 1])
