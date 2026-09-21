"""Sample paired futures/actions using the official Cosmos Policy environment.

Run from the upstream repository root, with this package installed in its
environment. See examples/README.md. Requires an NVIDIA GPU and model access.
This example generates a bank only; it does not execute a robot or simulator.
"""

import argparse
from pathlib import Path

import numpy as np

from wamsteer import LearnedValue, SSIM, select
from wamsteer.adapters.cosmos_policy import CosmosPolicy
from wamsteer.io import save_bank


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observation", type=Path, required=True,
                        help="NPZ with primary_image, wrist_image and proprio (no pickle)")
    parser.add_argument("--instruction", required=True,
                        help="task instruction present in the upstream T5 cache")
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("outputs/cosmos_candidates.npz"))
    args = parser.parse_args()
    if args.k < 1 or args.seed < 0:
        parser.error("--k must be positive and --seed must be non-negative")

    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_model, init_t5_text_embeddings_cache, load_dataset_stats,
    )
    cfg = PolicyEvalConfig(
        config="cosmos_predict2_2b_480p_libero__inference_only",
        ckpt_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B",
        config_file="cosmos_policy/config/config.py",
        dataset_stats_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_dataset_statistics.json",
        t5_text_embeddings_path="nvidia/Cosmos-Policy-LIBERO-Predict2-2B/libero_t5_embeddings.pkl",
        use_wrist_image=True, use_proprio=True, normalize_proprio=True,
        unnormalize_actions=True, chunk_size=16, num_open_loop_steps=16,
        trained_with_image_aug=True, use_jpeg_compression=True, flip_images=True,
        num_denoising_steps_action=5, num_denoising_steps_future_state=1,
        num_denoising_steps_value=1,
    )
    with np.load(args.observation, allow_pickle=False) as archive:
        observation = {k: archive[k] for k in ("primary_image", "wrist_image", "proprio")}
    stats = load_dataset_stats(cfg.dataset_stats_path)
    init_t5_text_embeddings_cache(cfg.t5_text_embeddings_path)
    model, _ = get_model(cfg)
    model.eval()
    adapter = CosmosPolicy(cfg, model, stats)
    bank = adapter.sample(observation, args.instruction, range(args.seed, args.seed + args.k))
    save_bank(args.output, bank)
    for metric in (SSIM(), LearnedValue()):
        result = select(bank, metric)
        print(f"{metric.name}: selected seed {result.candidate.seed}; scores={result.scores}")
    print(f"Saved {len(bank.candidates)} candidates to {args.output}. No actions executed.")


if __name__ == "__main__":
    main()
