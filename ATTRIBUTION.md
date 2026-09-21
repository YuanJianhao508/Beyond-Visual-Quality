# Attribution and release boundaries

## Our code

The Python modules, examples, tests, website HTML/CSS and workflow definitions are newly written minimal examples released under the MIT licence in `LICENSE`. They are not a dump of the private research workspace. No internal correspondence, collaborator reviews, credentials, cluster configuration, original experiment logs, simulator assets or model weights are included.

## Paper and figures

`docs/assets/paper.pdf`, `selection-opportunity.png` and `method.png` are from **Beyond Visual Quality: A Study of Test-Time Planning with World Action Models**, by Jianhao Yuan, Yu Yuan, Benjamin Ramtoula, Lukas Vierling, Paul Newman, Lars Kunze, Philip Torr and Daniele De Martini (2026). These paper materials are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), not the code's MIT licence.

The method diagram contains RoboCasa simulation views already used in the paper. Underlying simulator and dataset assets are not redistributed by this code release; consult the [RoboCasa project](https://robocasa.ai/) for its terms. The method image is an illustration of the study, not a new logged candidate bank supplied with the code.

## Upstream software and models

- [Cosmos Policy](https://github.com/NVlabs/cosmos-policy), NVIDIA and its contributors. Its repository has its own Apache-2.0 licence; checkpoints and their dependencies may have separate terms. The adapter calls the upstream API and does not bundle upstream source or weights.
- [Cosmos Policy LIBERO checkpoint](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B). Users must obtain access and review the model's terms independently.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) supplies the compatible benchmark used by the example. No benchmark assets are bundled.
- [scikit-image](https://scikit-image.org/) implements structural similarity under its BSD licence. The SSIM measure originates from Wang et al., *Image Quality Assessment: From Error Visibility to Structural Similarity*, IEEE Transactions on Image Processing (2004), [DOI 10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861).

Our MIT licence grants no rights over upstream models, code, data or simulator assets.
