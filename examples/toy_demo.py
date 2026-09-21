"""CPU smoke test with synthetic images/actions; not an empirical result."""

import argparse
from pathlib import Path

import numpy as np

from wamsteer import Candidate, CandidateBank, LearnedValue, SSIM, select
from wamsteer.io import save_bank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/toy_candidates.npz"))
    args = parser.parse_args()
    rng = np.random.default_rng(7)
    current = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    # The first future is unchanged. SSIM should prefer it, even though the
    # invented learned values prefer another candidate. No task is simulated.
    candidates = tuple(Candidate(
        seed=i, actions=np.full((8, 7), i / 10, dtype=np.float32),
        future_rgb=np.roll(current, i, axis=1), learned_value=[.2, .4, .8, .3][i],
    ) for i in range(4))
    bank = CandidateBank(current, candidates)
    print("Synthetic CPU smoke test — these are not WAM outputs or paper results.")
    for metric in (SSIM(), LearnedValue()):
        selected = select(bank, metric)
        print(f"{metric.name}: seed={selected.candidate.seed}, "
              f"scores={np.round(selected.scores, 3).tolist()}, "
              f"paired actions={selected.candidate.actions.shape}")
    save_bank(args.output, bank)
    print(f"Saved candidate bank to {args.output}")


if __name__ == "__main__":
    main()
