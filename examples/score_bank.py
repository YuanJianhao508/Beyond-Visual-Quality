"""Re-score a saved numeric candidate bank without loading a WAM."""

import argparse

from wamsteer import LearnedValue, SSIM, select
from wamsteer.io import load_bank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank")
    parser.add_argument("--metric", choices=["ssim", "value"], default="ssim")
    args = parser.parse_args()
    result = select(load_bank(args.bank), SSIM() if args.metric == "ssim" else LearnedValue())
    print(f"{result.metric}: selected index {result.index}, seed {result.candidate.seed}")
    print(f"Scores: {result.scores}")


if __name__ == "__main__":
    main()
