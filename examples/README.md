# Cosmos Policy example

This example follows the official [Cosmos Policy quick start](https://github.com/NVlabs/cosmos-policy#quick-start), using its LIBERO checkpoint. The API was inspected at commit `18a2accadf4e7a3531e56754102af5a24d2316da`.

## 1. Set up the upstream environment

Follow the upstream [setup instructions](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/SETUP.md), including the NVIDIA GPU, CUDA, LIBERO and checkpoint-access requirements. Use the upstream environment rather than trying to add Cosmos dependencies to the lightweight CPU environment.

For a pinned checkout, after cloning upstream, run:

```bash
git checkout 18a2accadf4e7a3531e56754102af5a24d2316da
```

Inside that environment, install this example package. Replace `/path/to/Beyond-Visual-Quality` with its location inside your container or machine.

```bash
uv pip install -e /path/to/Beyond-Visual-Quality
```

Keep your working directory at the **upstream Cosmos Policy repository root**, because its configuration uses relative paths. The Python interpreter running the example must be the same one into which the package was installed. If using upstream `uv run`, add `--no-sync` after its environment has been prepared, to avoid removing this extra local package.

## 2. Provide an observation

Use the observation dictionary already prepared by the upstream LIBERO evaluation code, not an arbitrary camera frame. It contains `primary_image`, `wrist_image` and `proprio`. Preserve upstream image orientation and proprioception ordering; do not flip or normalise them a second time.

```python
import numpy as np

np.savez_compressed(
    "observation.npz",
    primary_image=observation["primary_image"],
    wrist_image=observation["wrist_image"],
    proprio=observation["proprio"],
)
```

Alternatively, upstream supplies `cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl` for its quick start. You can convert this **trusted upstream fixture** once in that environment:

```python
import pickle
import numpy as np

with open("cosmos_policy/experiments/robot/libero/sample_libero_10_observation.pkl", "rb") as f:
    observation = pickle.load(f)
np.savez_compressed("observation.npz", **{
    key: observation[key] for key in ("primary_image", "wrist_image", "proprio")
})
```

Only load a pickle you trust. Our public example accepts numeric NPZ files with pickle loading disabled. The corresponding upstream sample instruction is `put both the alphabet soup and the tomato sauce in the basket`. Other instructions must already exist in the selected upstream T5 embedding cache.

## 3. Sample and score

```bash
python /path/to/Beyond-Visual-Quality/examples/cosmos_libero.py \
  --observation observation.npz \
  --instruction "put both the alphabet soup and the tomato sauce in the basket" \
  --k 4 --seed 0 \
  --output outputs/cosmos_candidates.npz
```

The script uses the upstream quick-start settings, samples serially with seeds `0,1,2,3`, saves paired action/future candidates, and prints SSIM and learned-value selections. **It does not execute actions or report task success.** The checkpoint/configuration is LIBERO-specific; do not reuse it on RoboCasa without a compatible checkpoint, configuration and observation adapter.

To inspect selection later without a GPU:

```bash
python /path/to/Beyond-Visual-Quality/examples/score_bank.py \
  outputs/cosmos_candidates.npz --metric ssim
```

## Connecting an execution loop

`select(bank, metric).candidate.actions` returns exactly the actions paired with the chosen future. In a simulator integration, execute only your configured action prefix, check termination after each step, obtain a new observation and sample again. Do not change the environment while building a candidate bank. Account for checkpoint-specific action conventions before execution.

This is a one-decision integration example, not the original evaluation harness. It intentionally omits benchmark orchestration, simulator-state restoration, success labels, VLM services and HPC scheduling.

## Validation status

- CPU unit tests exercise sampling seeds, fixed observations, camera alignment, data validation, scoring, selection and archive round trips.
- The adapter was checked against the upstream source API.
- A real GPU smoke test is still needed before treating the integration as validated on a specific machine/checkpoint. GPU requirements and checkpoint terms remain those of upstream.
