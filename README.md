# Football playbook from broadcast footage

Reconstructs player and ball positions on the pitch from an ordinary TV broadcast (no sensors, no GPS)
and builds a tactical summary from them: shape with and without the ball, passes per team, recurring
plays. Every number comes with a measured error against ground truth.

![Top view rendered from pipeline output, SoccerNet-GSR clip SNGS-088 (valid), seconds 10 to 18](docs/figures/topview_SNGS-088.gif)

*Top view drawn only from pipeline output (no ground truth): players in team colour with their paths over
the last 3 s, the ball with a 1 s trail, and the line of the rearmost outfield player per team.*

## Quick start

1. Install the tested versions: `pip install -r requirements.txt`
2. Download SoccerNet-GSR and the model weights from the official sources into `data/`
   (see [Data and weights](#data-and-weights-download-yourself)).
3. Run the pipeline and the benchmark: `python bench.py --split valid --clips 12`
   (runs stage 1 on each clip, scores it against the ground truth and prints the table; add
   `--ball-weights roboflow` if you do not have the fine-tuned ball model).

Step-by-step instructions follow below.

## Pipeline

```mermaid
flowchart LR
    V[Broadcast video<br/>or image sequence] --> S1
    subgraph S1[Stage 1: extract_tracks.py + stage1/]
        direction TB
        H[Pitch registration<br/>camera model, line fit, optical flow] --> D[Detection<br/>YOLO players + ball]
        D --> T[Tracking on the pitch plane<br/>Kalman, two-stage association]
        T --> B[Ball path<br/>max-speed constraint]
        T --> C[Teams<br/>torso colour minus grass, 2 clusters]
    end
    S1 --> CSV[(tracks.csv<br/>frame, t, segment, track,<br/>role, team, x, y in metres)]
    CSV --> S2
    subgraph S2[Stage 2]
        direction TB
        P[build_playbook.py<br/>touches, passes, plays, shape]
        TS[team_shape.py<br/>positions, lines, zones per team]
        PN[eval_pass_network.py<br/>pass network per team]
    end
    CSV --> BE[bench.py<br/>every stage against SoccerNet-GSR ground truth]
```

The two stages only talk through `tracks.csv` (metres on a 105 x 68 m pitch, origin at the top-left corner
of the TV picture). Details: [`docs/report.md`](docs/report.md), section 2.

## Results

SoccerNet-GSR, 30-second clips, every 2nd frame, 5 m matching tolerance. Baseline = first working version
(`e3cd711231`), final = frozen pipeline `897cfdb4d6`. The test split (games 7, 8, 11) was run once, after
all decisions had been made on train/valid.

This repository is a cleaned snapshot of an internal development history. Git hashes in `results/log.csv`
and `docs/report.md` refer to that internal history; the pipeline key (a hash of the stage-1 code, the
weights and the stride) is what identifies a measured version. Since the code comments were translated for
publication, `bench.py` prints the key `af821eb54c` for the same code as `897cfdb4d6` (report, section 3).

| Metric | Baseline, valid (58 clips) | Final, valid (58 clips) | Final, test (49 clips) |
|---|---|---|---|
| Foot-point error, median / p90 | 6.18 / 24.83 m | 0.37 / 1.16 m | 0.39 / 1.64 m |
| Foot points within 2 m | 12.9 % | 96.4 % | 92.1 % |
| Player recall | 44.8 % | 91.2 % | 87.7 % |
| Person precision | 58.2 % | 93.1 % | 92.3 % |
| Ball recall | 10.2 % | 64.1 % | 67.9 % |
| ID switches per minute | 562.1 | 291.0 | 276.2 |
| GS-HOTA (official) | 2.7 % | 14.2 % | 13.9 % |
| GS-HOTA, location only | 13.0 % | 64.7 % | 61.2 % |
| Team accuracy | 60.0 % | 95.7 % | 92.9 % |
| Goalkeeper role rate | 38.0 % | 72.6 % | 52.3 % |
| Pass precision / recall | 12.9 / 15.6 % | 31.2 / 59.1 % | 31.9 / 52.3 % |
| Formation stability, half 1 vs 2 (GT reference) | 5.08 m (4.14 m) | 4.36 m (4.14 m) | 4.17 m (4.55 m) |

Source: [`results/log.csv`](results/log.csv); per clip in `results/per_clip_*.csv`. What each step
contributed, what did not work and why: [`docs/report.md`](docs/report.md) and
[`docs/negative_results.md`](docs/negative_results.md).

## Limitations

- **30-second clips carry little tactics.** 20 to 37 ground-truth passes per team and match; the camera
  shows only part of the pitch. Whole halves would be needed for a real playbook.
- **Passes are noisy.** Precision is about 31 %, and the pass ground truth itself is derived from positions
  (no public pass annotation fits GSR), covering high and long balls poorly.
- **Identity.** No jersey numbers and no re-identification, so official GS-HOTA stays low and tracks end at
  every camera cut.
- **Goalkeepers and referees.** The goalkeeper role is found for 52 to 73 % of matched goalkeepers; a
  referee the detector calls a player can get a team colour (about 21 % of matched referees on valid).
- **Unseen matches.** Team accuracy drops to 79.6 % on holdout game 9 (probably striped shirts).
- **Camera model.** One main camera at a fixed position, no lens distortion, pitch fixed at 105 x 68 m;
  high balls are projected onto the grass.

## Next steps

- **Jersey numbers and re-identification.** The pipeline reads no jersey numbers, which official GS-HOTA
  requires, so it stays at 14.2 % on valid (64.7 % when only location is scored), and tracks cannot be linked
  across clips ([report, section 7](docs/report.md#7-limitations), "Identity"). Reading numbers or
  re-identifying players would aim to keep identities across camera cuts and lower ID switches (291 per minute
  on valid); this has not been measured.
- **A dedicated cue for goalkeeper and referee roles.** Two referee rules built on colour, detector shares and
  position were measured and rejected, because these cues do not separate an advanced goalkeeper from the
  referee ([report, section 6](docs/report.md#6-negative-results), referee rules versions 2 and 3).
- **A full match instead of 30-second clips.** A team has only 20 to 37 ground-truth passes per match in this
  data, and few team comparisons are supported even in the ground truth; whole halves would be needed
  ([report, section 7](docs/report.md#7-limitations), "30-second clips do not carry tactics").

## Installation

Tested with Python 3.13 on macOS (Apple silicon, `mps`); CUDA and CPU are picked automatically.

```bash
git clone <this repository>
cd football-playbook
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
source env.sh            # keeps all caches inside the project folder (./.cache)
python -m pytest -q      # synthetic regression test; the GSR test is skipped without data
```

## Data and weights (download yourself)

Nothing of this is in the repository.

**SoccerNet-GSR** from the official Hugging Face mirror
[`SoccerNet/SN-GSR-2025`](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025)
(project page: [soccer-net.org](https://www.soccer-net.org/), code: [`SoccerNet/sn-gamestate`](https://github.com/SoccerNet/sn-gamestate)).
Unzip `train.zip`, `valid.zip` and `test.zip` so that each clip ends up as

```
data/gsr/<split>/SNGS-xxx/img1/000001.jpg ...
data/gsr/<split>/SNGS-xxx/Labels-GameState.json
```

**Weights** go to `data/weights/`. The player, pitch and ball models of the Roboflow
[`sports`](https://github.com/roboflow/sports) project are downloaded by its
[`examples/soccer/setup.sh`](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh):
`football-player-detection.pt`, `football-pitch-detection.pt`, `football-ball-detection.pt`.

The benchmark numbers above use a ball model fine-tuned from the Roboflow one on GSR train games 4 and 6
(`football-ball-detection-gsr46.pt`). It is not distributed. Either reproduce it with
`train/ball_dataset.py` and `train/train_ball.py` (a GPU is recommended), or run the benchmark with the
original Roboflow ball model:

```bash
python bench.py --split valid --ball-weights roboflow
```

This was not measured here. Expect a lower ball recall and fewer correct passes than in the table above,
because fine-tuning raised both on valid; the run gets its own pipeline key, so it never mixes with cached
results of the fine-tuned model.

## Usage

**Stage 2 without any video** (synthetic data with a known answer):

```bash
python make_synthetic.py                                   # writes demo_tracks.csv
python build_playbook.py --tracks demo_tracks.csv --team 0 --out demo_out
```

**Stage 1 on a video or an image sequence:**

```bash
python extract_tracks.py --video match.mp4 \
    --player-model data/weights/football-player-detection.pt \
    --pitch-model  data/weights/football-pitch-detection.pt \
    --ball-model   data/weights/football-ball-detection.pt \
    --out tracks.csv
python build_playbook.py --tracks tracks.csv --team 0 --halftime-sec 3300 --out playbook
```

**Benchmark** against SoccerNet-GSR (prints the table and appends a row to `results/log.csv`):

```bash
python bench.py --split valid              # all 58 valid clips (several hours on a laptop)
python bench.py --split valid --clips 12   # fixed 12-clip subset
python bench.py --no-extract               # re-evaluate cached outputs only
```

The test split is refused unless `--final` is given; it is meant to be run once.

**Demo video** from a benchmark run (TV picture on top, top view below), drawn from the cached benchmark
output of the given pipeline key:

```bash
python render_demo.py --split valid --clips SNGS-088 --pos all --key <key printed by bench.py>
```

The three scripts in `dev/` reproduce material described in the report: `demo_excerpts.py` picks the demo clips
and their excerpts, `demo_stills.py` renders stills of single processing steps, and `rescore_baseline.py`
re-evaluates the cached baseline outputs with the current `bench.py`.

## Documentation

- [`docs/report.md`](docs/report.md): method, results per work step, error analysis, limitations
- [`docs/negative_results.md`](docs/negative_results.md): what was tried and not adopted, with numbers
- [`docs/data.md`](docs/data.md), [`docs/licenses.md`](docs/licenses.md): sources and licences

## License

AGPL-3.0, because the pipeline builds on Ultralytics YOLO (AGPL-3.0). See [`LICENSE`](LICENSE).

## Acknowledgements and sources

- **SoccerNet-GSR:** Somers, V., Joos, V., Cioppa, A., Giancola, S., Ghasemzadeh, S. A., Magera, F.,
  Standaert, B., Mansourian, A. M., Zhou, X., Kasaei, S., Ghanem, B., Alahi, A., Van Droogenbroeck, M.,
  De Vleeschouwer, C. *SoccerNet Game State Reconstruction: End-to-End Athlete Tracking and Identification
  on a Minimap.* CVPR Workshops 2024. [arXiv:2404.11335](https://arxiv.org/abs/2404.11335).
  Dataset licence on Hugging Face: GPL-3.0. The videos are copyrighted by their rights holders; see the
  [SoccerNet FAQ](https://www.soccer-net.org/faq).
- **Ultralytics YOLO:** Jocher, G., Qiu, J., Chaurasia, A. *Ultralytics YOLO.*
  [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0.
- **Roboflow sports:** football player, ball and pitch models from
  [github.com/roboflow/sports](https://github.com/roboflow/sports) (code MIT; the YOLO models are AGPL-3.0
  according to `examples/soccer/README.md`). The models were trained on data derived from the Kaggle
  competition *DFL – Bundesliga Data Shootout*.
- **GS-HOTA:** [`SoccerNet/sn-trackeval`](https://github.com/SoccerNet/sn-trackeval) (MIT), a fork of
  TrackEval.
