# Licences of the dependencies

This repository is licensed under AGPL-3.0 (see `LICENSE`), because it builds on Ultralytics YOLO.

| Package | Licence | Purpose |
|---|---|---|
| ultralytics | AGPL-3.0 | detection, ByteTrack (closed commercial use needs an Enterprise licence) |
| torch / torchvision | BSD-3-Clause | inference (via ultralytics) |
| lap | BSD-2-Clause | assignment in the tracker |
| opencv-python | Apache-2.0 (package: MIT) | video, homography |
| numpy | BSD-3-Clause | numerics |
| pandas | BSD-3-Clause | tables |
| scipy | BSD-3-Clause | assignment (Hungarian method) |
| scikit-learn | BSD-3-Clause | clustering |
| matplotlib | PSF-style (BSD-compatible) | figures |
| pytest | MIT | tests (development only) |
| sn-trackeval | MIT | official HOTA computation for GS-HOTA (benchmark only) |

## Fine-tuned ball model (`train/`)

| Part | Licence | Note |
|---|---|---|
| Starting weights `football-ball-detection.pt` (Roboflow sports, YOLOv8x) | YOLOv8: AGPL-3.0; licence of the weights not stated in the repo | see `docs/data.md` |
| Training data SoccerNet-GSR, games 4 and 6 (train) | GPL-3.0 (dataset card) | game 9 (holdout) and test are excluded (`assert` in `train/ball_dataset.py`) |
| Resulting weights | AGPL-3.0 (Ultralytics) and GPL-3.0 data | kept locally in `data/runs/ball/` and `data/weights/`, not in git, not distributed |

Training uses no additional Python dependency. On the rented GPU only `ultralytics`, in the same version as
locally, was installed from PyPI.

## Data

SoccerNet-GSR is published under GPL-3.0 (dataset card). The SoccerNet FAQ states that the videos contain
copyrighted material and that the data are meant for research, not commercial use. This repository therefore
contains no video frames, clips or annotations from the dataset; the only animation (`docs/figures/`) shows
the pipeline's top-view output.
