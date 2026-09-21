import numpy as np
import pytest

from wamsteer import Candidate, CandidateBank, LearnedValue, SSIM, select
from wamsteer.io import load_bank, save_bank


def candidate(seed=0, value=0.5, future=None):
    image = np.zeros((8, 8, 3), dtype=np.uint8) if future is None else future
    return Candidate(seed, np.full((2, 3), seed, dtype=np.float32), image, value)


def test_pairing_and_ties():
    candidates = (candidate(10, .1), candidate(20, .8), candidate(30, .8))
    bank = CandidateBank(candidates[0].future_rgb, candidates)
    result = select(bank, LearnedValue())
    assert result.index == 1
    assert result.candidate is candidates[1]
    assert np.all(result.candidate.actions == 20)


def test_ssim_prefers_identical_image():
    current = np.random.default_rng(1).integers(0, 256, (16, 16, 3), dtype=np.uint8)
    bank = CandidateBank(current, (candidate(0, future=current), candidate(1, future=255-current)))
    result = select(bank, SSIM())
    assert result.index == 0
    assert result.scores[0] == pytest.approx(1.0)


def test_missing_value_raises():
    c = candidate(value=None)
    with pytest.raises(ValueError, match="no learned value"):
        select(CandidateBank(c.future_rgb, (c,)), LearnedValue())


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_invalid_scores_raise(value):
    class BadScore:
        name = "bad"
        def score(self, observation, candidate):
            return value
    c = candidate()
    with pytest.raises(ValueError, match="non-finite"):
        select(CandidateBank(c.future_rgb, (c,)), BadScore())


@pytest.mark.parametrize("shape", [(4, 8, 8, 3), (3, 8, 8), (8, 8), (8, 8, 4)])
def test_rejects_non_rgb_and_video(shape):
    with pytest.raises(ValueError, match="uint8 RGB"):
        candidate(future=np.zeros(shape, dtype=np.uint8))


def test_rejects_float_rgb():
    with pytest.raises(ValueError, match="uint8 RGB"):
        candidate(future=np.zeros((8, 8, 3), dtype=np.float32))


def test_empty_duplicate_and_misaligned_banks():
    c = candidate()
    with pytest.raises(ValueError, match="empty"):
        CandidateBank(c.future_rgb, ())
    with pytest.raises(ValueError, match="distinct"):
        CandidateBank(c.future_rgb, (c, c))
    with pytest.raises(ValueError, match="same shape"):
        CandidateBank(np.zeros((9, 9, 3), dtype=np.uint8), (c,))


def test_invalid_action_and_value():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="non-finite"):
        Candidate(0, np.full((2, 3), np.nan), image)
    with pytest.raises(ValueError, match="learned_value"):
        candidate(value=np.inf)


def test_defensive_array_copies():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    c = candidate(future=image)
    image[:] = 255
    assert c.future_rgb.max() == 0
    assert not c.future_rgb.flags.writeable
    assert not c.actions.flags.writeable


def test_archive_round_trip(tmp_path):
    c = candidate(1, None)
    bank = CandidateBank(c.future_rgb, (c, candidate(2, .6)))
    path = tmp_path / "bank.npz"
    save_bank(path, bank)
    restored = load_bank(path)
    assert restored.candidates[0].learned_value is None
    assert restored.candidates[1].learned_value == .6
    np.testing.assert_array_equal(restored.candidates[1].actions, bank.candidates[1].actions)
    np.testing.assert_array_equal(restored.candidates[0].future_rgb, bank.candidates[0].future_rgb)
    assert select(restored, SSIM()).index == 0


def test_invalid_archive_count(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(path, schema_version=1, seeds=[0, 1], learned_value=[.1, .2],
             actions=np.zeros((1, 2, 3)), future_rgb=np.zeros((2, 8, 8, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="counts"):
        load_bank(path)
