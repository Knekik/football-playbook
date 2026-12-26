# Data and weights: sources, access, licences

As of 2026-12-10. None of this is in git; everything lives under `./data` and `./.cache`.

## SoccerNet-GSR (Game State Reconstruction)

| | |
|---|---|
| Source | Hugging Face `SoccerNet/SN-GSR-2025` (official mirror), revision `ce84ee7d9acb2f9fe999ceed2b38e303ffa5efb9` |
| Access | public, not gated (API: `gated: false`), no login, no NDA, no password |
| Licence | `gpl-3.0` according to the dataset card; the `sn-gamestate` code is GPL-3.0 as well |
| Version | annotations must have `info.version >= 1.3` (corrected `bbox_pitch`) |
| Size | 57 train, 58 valid, 49 test clips (counted 2026-12-25, all with labels), 30 s each, main camera, 1080p (task page; the README says "200 clips" including the challenge set) |
| Download sizes | train.zip 9.76 GB · valid.zip 11.2 GB · test.zip 8.85 GB · challenge.zip 5.31 GB |

The SoccerNet NDA covers the full broadcast videos and, among others, Ball Action Spotting, not GSR.

Only `valid.zip` was loaded at first, into `data/gsr/valid/`; the zip file was deleted after unpacking.
`test` was loaded and touched only for the final report.

GS-HOTA metric: similarity = LocSim × IdSim, LocSim = exp(ln(0.05) · d² / τ²) with τ = 5 m,
IdSim = 1 only if role, team and jersey number match. Reference implementation:
`SoccerNet/sn-trackeval` (a fork of TrackEval).

## Ball events (for pass evaluation)

SoccerNet Ball Action Spotting (`SoccerNet/SN-BAS-2025`): 7 English Football League games, 720p,
12 classes (Pass, Drive, Header, High Pass, Out, Cross, Throw In, Shot, Ball Player Block,
Player Successful Tackle, Free Kick, Goal), 19.3 GB. **Gated: access only on request, with a
personal NDA and manual approval.** No pitch positions, and different games from GSR.
Consequence: passes are derived from the GSR positions and spot-checked on 10 clips instead; this
dataset was not used and no NDA was signed.

## Model weights

| Weights | Source | Note |
|---|---|---|
| COCO `yolo26*.pt` | Ultralytics (GitHub assets / HF `Ultralytics/YOLO26`), AGPL-3.0 | official source |
| `football-player-detection.pt`, `football-ball-detection.pt`, `football-pitch-detection.pt` | official repo `roboflow/sports`, linked only from `examples/soccer/setup.sh`, hosted on **Google Drive** | download needs the Google Drive host |
| `football-ball-detection-gsr46.pt` | fine-tuned here from `football-ball-detection.pt` on GSR train games 4 and 6 (`train/train_ball.py`) | not distributed; `bench.py --ball-weights roboflow` runs without it |

The licence of the Roboflow weights is not stated in the repo; the code is MIT, the models are YOLOv8
(AGPL-3.0; the `examples/soccer` README states "the YOLO models used in this demo are AGPL-3.0"), and
the training data come from the Kaggle competition "DFL – Bundesliga Data Shootout" according to the README.

**Test split (2026-12-25):** `test.zip` (8 845 186 210 bytes, same revision as above) was unpacked straight
from the download stream into `data/gsr/test/` (HTTP range requests, CRC32 checked per file) without storing
the zip file, to stay below a 40 GB disk budget. 49 clips of 750 frames, 9.2 GB.
