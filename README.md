# Beyond Visual Quality

### A Study of Test-Time Planning with World Action Models

[Project page](https://yuanjianhao508.github.io/Beyond-Visual-Quality/) · [Paper](https://yuanjianhao508.github.io/Beyond-Visual-Quality/assets/paper.pdf)

Jianhao Yuan, Yu Yuan, Benjamin Ramtoula, Lukas Vierling, Paul Newman, Lars Kunze, Philip Torr, Daniele De Martini

University of Oxford · Purdue University · UWE Bristol

This is a **minimal example release**, not the full experiment infrastructure. It shows how to sample paired actions and visual futures, score the futures, and return the selected actions without breaking their pairing. Best-of-K selection is the instrument used in our study, not a new method we propose.

## Quick start

Python 3.10 or newer. No GPU, simulator, model weights or API keys are needed for this smoke test.

```bash
git clone https://github.com/YuanJianhao508/Beyond-Visual-Quality.git
cd Beyond-Visual-Quality
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python examples/toy_demo.py
python examples/score_bank.py outputs/toy_candidates.npz --metric ssim
pytest
```

On Windows, activate with `.venv\Scripts\activate` instead. The demo uses **synthetic images, actions and values** solely to test the interface. SSIM selects seed 0; the invented learned value selects seed 2. Neither is a robot success result.

## What is included

| Component | Purpose |
| --- | --- |
| `src/wamsteer/core.py` | Validated paired candidates, score comparison and stable first-candidate tie handling |
| `src/wamsteer/metrics.py` | Current-to-predicted grayscale SSIM and pretrained learned value |
| `src/wamsteer/adapters/cosmos_policy.py` | Thin adapter to the official Cosmos Policy sampling API |
| `examples/cosmos_libero.py` | Generate and score a real candidate bank in the upstream LIBERO environment |
| `src/wamsteer/io.py` | Save and reload numeric NPZ archives with `allow_pickle=False` |
| `docs/` | Static project webpage, paper and two paper figures |

The library does not train a model, execute robot actions, infer missing outcomes, or include our private experiment infrastructure. Additional scorers and benchmark reproduction are outside this initial release.

## Use the interface

```python
from wamsteer import Candidate, CandidateBank, SSIM, select

# Arrays from your model. current_rgb and predicted_rgb are uint8 (H, W, 3).
# actions is (action_horizon, action_dimension), in your environment's units.
candidate = Candidate(seed=0, actions=actions, future_rgb=predicted_rgb)
bank = CandidateBank(current_rgb, (candidate,))  # supply K candidates here
result = select(bank, SSIM())
selected_actions = result.candidate.actions
```

To add a scorer, implement `name` and `score(observation_rgb, candidate) -> float`. Higher scores must be better. The score must be finite and must not use realised outcomes. For a lower-is-better distance, negate it explicitly. The built-in scorers ignore the action array; a custom scorer should follow the same restriction when evaluating future-only selection.

SSIM averages the RGB channels, scales by 255, and applies `skimage.metrics.structural_similarity` with `data_range=1.0`. It favours appearance similarity to the current observation; it is **not** a measure of progress, physical plausibility or general video quality. `LearnedValue` uses the model's pretrained value without refitting it. Missing values and scorer errors raise exceptions instead of being silently converted to zero.

## Connect a world action model

See [the Cosmos Policy example](examples/README.md). Install and run it inside the official [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy) environment. We neither vendor upstream code nor redistribute model weights.

The adapter is source-checked against upstream commit `18a2accadf4e7a3531e56754102af5a24d2316da`. Its data contract and seed handling are tested with a fake backend. **Real GPU inference has not been validated as part of this minimal release.** The example uses the official LIBERO checkpoint and its compatible observation interface; it is not a reproduction of the paper's primary RoboCasa evaluation.

Important conventions

- Each candidate contains one predicted primary-camera RGB frame, its paired action sequence, the sampling seed, and optionally the learned value.
- Cosmos's decoded slots must not be reinterpreted as a temporal rollout. This example does not repeat a frame to manufacture a video.
- SSIM uses the current camera image returned by upstream model preprocessing, with the same camera and image shape as the prediction. Preprocessing is checked for equality across candidates.
- Sampling never steps the environment. Execution horizon, termination checks and replanning belong to the caller. Validate an adapter in simulation before considering hardware use.
- Oracle outcomes are deliberately absent from the selector interface. Estimating selection opportunity requires separately executing candidates from restored states under a controlled continuation policy.

## Scope of the study

The paper separates the opportunity in sampled actions from the ability to recognise a better choice in generated futures. In the initial same-state Cosmos Policy/RoboCasa experiment, an outcome-informed oracle raises success from 68.9% under uniform selection to 79.2%. These numbers describe 48 recorded decision states across four tasks at K=16, not the full-benchmark success rate. Some tested scores yield observed gains, but the matched selectors recover little of the available opportunity. See the paper for the broader metric audit, complete-action execution and additional model checks.

## Website

The same repository hosts the static project page from `docs/` through GitHub Pages. No JavaScript framework, build step, cookies, analytics or external fonts are used.

```bash
python -m http.server 8000 --directory docs
```

Open `http://localhost:8000`. Only `docs/` is published by the Pages workflow.

## Citation

Preprint: [arXiv:2609.24745](https://arxiv.org/abs/2609.24745).

```bibtex
@misc{yuan2026beyondvisualquality,
  title  = {Beyond Visual Quality: A Study of Test-Time Planning with World Action Models},
  author = {Yuan, Jianhao and Yuan, Yu and Ramtoula, Benjamin and Vierling, Lukas
            and Newman, Paul and Kunze, Lars and Torr, Philip and De Martini, Daniele},
  year   = {2026},
  eprint        = {2609.24745},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2609.24745},
  url           = {https://arxiv.org/abs/2609.24745}
}
```

## Licence and attribution

Our example code is MIT licensed. The paper and its figures in `docs/assets/` are CC BY 4.0. Upstream models, code, datasets and simulator assets retain their own licences. See [ATTRIBUTION.md](ATTRIBUTION.md) for the boundaries and sources.
