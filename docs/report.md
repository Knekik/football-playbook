# Playbook from broadcast footage: final report

## 1. Goal

Reconstruct a team's tactical playbook from an ordinary TV broadcast, without sensors or GPS: recurring
moves, shape with and without the ball, pass network, set pieces. Every statement is meant to carry a
measured error rate. The project counts as good only if the benchmark numbers are good.

Short answer at the end of the project: player positions on the pitch are accurate to well under a metre at
the median, on valid (0.37 m) and on the untouched test split (0.39 m). Teams are right for 95.7 % of matched
players on valid and 92.9 % on test, but only 79.6 % on holdout game 9. Passes are not usable (precision about
31 % on valid and on test), and 30-second clips do not support tactical comparisons between teams.

## 2. Pipeline

```
video -> extract_tracks.py + stage1/ -> tracks.csv -> build_playbook.py, team_shape.py, eval_*.py
```

### Stage 1: video to pitch coordinates

| Module | What it does |
|---|---|
| `stage1/homography.py` | Registers the pitch over the whole clip. The main camera has a fixed position, estimated once per video; each frame has only pan, tilt and zoom. White pitch lines are segmented and the camera is fitted to the pitch model; optical flow carries the solution between anchor frames. Pitch landmarks from a pose model serve only as starting values. |
| detection (in `extract_tracks.py`) | YOLO player detector and a separate ball detector. |
| `stage1/tracking.py` | Kalman tracking of foot points on the pitch plane (metres), two-stage association, shirt colour in the association cost. |
| `stage1/ball.py` | Chooses one ball path through all candidates of a shot under a maximum-speed constraint; short gaps are interpolated. |
| `stage1/teams.py` | Feature per detection: torso colour in Lab minus grass colour of the same crop. Grass is every pixel within Lab distance τ = 25 (OpenCV scaling) of the local grass colour. Two team clusters per video; goalkeepers are assigned by pitch half. |

Weights (`data/weights/`, not in git): the player and pitch models from the Roboflow `sports` project, and
a ball model fine-tuned from the Roboflow one on GSR train games 4 and 6 ("gsr46"). Licences are in
`docs/licenses.md` and `docs/data.md`.

### Interface

`tracks.csv`: `frame, t, segment, track, role, team, x, y`. `x, y` are metres on a 105 x 68 pitch, origin
at the top-left corner of the TV picture. A `segment` is one camera shot; `track` ids are valid only within
a segment.

### Stage 2: coordinates to playbook

- `build_playbook.py`: ball touches (nearest player within 2.5 m), passes and possession chains (at least
  0.5 m ball travel), clustering of ball paths into plays, shapes with and without the ball, pass network,
  corners.
- `team_shape.py` / `eval_team_shape.py`: position-based playbook per team over all clips of a match
  (10 role positions, last-line height, length, width, zones), pipeline against ground truth.
- `eval_pass_network.py`: passes per team (zone-to-zone network, directions), pipeline against ground truth.

## 3. Measurement method

### Data

SoccerNet-GSR (Game State Reconstruction), official Hugging Face mirror `SoccerNet/SN-GSR-2025`, licence
GPL-3.0 per dataset card (`docs/data.md`). 30-second broadcast clips from the main camera with pitch
position, role, team and jersey number per person.

| Split | Used for |
|---|---|
| valid, 58 clips, games 2, 3, 5 | development and all before/after decisions |
| train games 4 and 6 (18 and 19 clips) | parameter search, team diagnosis, ball-model training. Ball and pass numbers there are flattered. |
| train game 9 (20 clips, SNGS-151 to 170) | holdout, never used for tuning; measured only at the end of phases |
| test (49 labelled clips in the downloaded archive) | measured exactly once with the frozen pipeline `897cfdb4d6` |

The task page lists 50 test clips; the downloaded archive contains 49, all with labels (`docs/data.md`).

### Metrics (`bench.py`)

All runs process every second frame (stride 2). The matching tolerance on the pitch is 5 m, the GS-HOTA τ.

| Metric | Definition |
|---|---|
| Usable frames | share of processed frames with a homography |
| Foot-point error | annotated foot points in the image, projected with the pipeline's homography, against the annotated pitch position (usable frames only, independent of detection) |
| Player recall / person precision | one-to-one matching of positions within 5 m; recall over GT players and goalkeepers, precision over all predicted persons |
| Ball recall | GT ball frames with a predicted ball within 5 m |
| ID switches per minute | CLEAR-MOT style: an existing GT-to-track assignment is kept while it stays within 5 m |
| GS-HOTA | official variant: all frames, role, team and jersey must match. The pipeline predicts no jersey numbers and skips every second frame, so variants are reported too: evaluated frames only, and location only. |
| Team accuracy | matched outfield players, best of the two label swaps per clip; "unknown" counts as wrong. Also with fixed left/right mapping, and including goalkeepers. |
| Goalkeeper role rate | matched GT goalkeepers that the pipeline labels `goalkeeper` |
| Pass precision / recall | GSR has no pass labels. GT passes are derived from GT positions with the same touch rule as the pipeline, with at least 0.5 m ball travel on both sides. A match needs start time within 1 s and both end points within 10 m. |
| Formation stability | mean distance between the 10 role positions in first- and second-half clips of the same match, median over team pairs |
| Play recovery | scripted plays of `make_synthetic.py` found again by `build_playbook.py` |

The derived pass GT was spot-checked on 10 valid clips in two independent automated reviews, with a few
disputed cases checked again; it was not annotated by a human (offline experiment, not a bench.py result). Before the 0.5 m rule, 23 of 45 derived passes were judged real; with it, 23 of 31.
A second blind check found that high and long balls are largely missing from the derived GT (8 of 23 present).

### Pipeline key

Every run is identified by a hash of the stage-1 code, the weight files (name and size), and the stride.
Stage 2 and `bench.py` are not part of the hash, so rows with the same key can differ in pass or ID-switch
numbers when the evaluation changed (section 8).

The hash covers the raw bytes of the files, comments included. For publication, comments in
`stage1/teams.py`, `stage1/homography.py` and `extract_tracks.py` were translated or shortened; the code is unchanged (identical syntax tree without
docstrings), but the printed key is now `af821eb54c`. `af821eb54c` and `897cfdb4d6` are the same pipeline:
scoring the cached valid tracks under the new key gives a byte-identical per-clip result file. All result
files keep the name `897cfdb4d6`. Running `bench.py --ball-weights roboflow` gives yet another key.

The free-text `tag` column of `results/log.csv` was written in German during development and is quoted
verbatim where this report names a row.

## 4. Results: baseline to final

"Final" is pipeline `897cfdb4d6`, the frozen version. The baseline (`e3cd711231`) was **not** benchmarked
on game 9 or on test: test may be touched only once. All test numbers in this report belong to
`897cfdb4d6`. Two later attempts (version 2, a referee rule, and version 3, the same rule with a goalkeeper
exception) were made after the test measurement, were measured on train and valid only, and were both rejected;
the pipeline stays at `897cfdb4d6` (section 6).

| Metric | Baseline valid | Final valid | Final game 9 (24.12.) | Game 9 first run (23.12., `f54a536d6e`) | Final test |
|---|---|---|---|---|---|
| Clips | 58 | 58 | 20 | 20 | 49 |
| Usable frames | 94.3 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| Foot-point error, mean | 31.94 m | 0.58 m | 1.20 m | 1.20 m | 0.75 m |
| Foot-point error, median | 6.18 m | 0.37 m | 0.44 m | 0.44 m | 0.39 m |
| Foot-point error, p90 | 24.83 m | 1.16 m | 2.46 m | 2.46 m | 1.64 m |
| Foot points within 2 m | 12.9 % | 96.4 % | 88.2 % | 88.2 % | 92.1 % |
| Player recall | 44.8 % | 91.2 % | 86.1 % | 86.1 % | 87.7 % |
| Person precision | 58.2 % | 93.1 % | 94.1 % | 94.2 % | 92.3 % |
| Ball recall | 10.2 % | 64.1 % | 65.6 % | 65.6 % | 67.9 % |
| ID switches per minute | 562.1 | 291.0 | 253.2 | 247.6 | 276.2 |
| GS-HOTA, official | 2.7 % | 14.2 % | 13.9 % | 13.8 % | 13.9 % |
| GS-HOTA, evaluated frames | 4.7 % | 24.9 % | 24.5 % | 24.3 % | 24.3 % |
| GS-HOTA, location only | 13.0 % | 64.7 % | 61.8 % | 62.1 % | 61.2 % |
| Team accuracy | 60.0 % | 95.7 % | 79.6 % | 77.8 % | 92.9 % |
| Team accuracy, left/right | 57.5 % | 93.6 % | 75.7 % | 73.8 % | 84.0 % |
| Team accuracy, incl. goalkeepers | 59.8 % | 95.2 % | 79.9 % | 77.9 % | 91.9 % |
| Goalkeeper role rate | 38.0 % | 72.6 % | 85.3 % | 91.9 % | 52.3 % |
| Pass precision | 12.9 % | 31.2 % | 41.5 % | 41.5 % | 31.9 % |
| Pass recall | 15.6 % | 59.1 % | 65.0 % | 65.0 % | 52.3 % |
| Passes GT / predicted | 154 / 186 | 154 / 292 | 60 / 94 | 60 / 94 | 151 / 248 |
| Formation stability (pipeline) | 5.08 m | 4.36 m | 4.40 m | 4.15 m | 4.17 m |
| Formation stability (GT reference) | 4.14 m | 4.14 m | 4.41 m | 4.41 m | 4.55 m |
| Formation pairs | 6 | 6 | 2 | 2 | 6 |
| Synthetic play recovery | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |

Source: `results/log.csv`, rows 2026-12-25T02:23:33 "Baseline-Ausgaben (e3cd711231) neu ausgewertet …",
2026-12-24T09:36:47 "Rasenmaske valid", 2026-12-24T11:26:41 "Holdout Spiel 9, Rasenmaske …" and
2026-12-23T00:45:13 "Holdout Spiel 9, Endstand 98f459a" and 2026-12-25T06:36:05 "Abschlussmessung Test,
eingefroren 897cfdb4d6 (einmalig)". Per clip: `results/per_clip_test_897cfdb4d6.csv`.

**Test split.** Measured once, as an overnight run on all 49 test clips (games 7, 8 and 11), with the code
and thresholds frozen at `897cfdb4d6`. Nothing was adjusted afterwards. Most values are close to valid:

- The homography holds (median 0.39 m against 0.37 m on valid). The p90 rises from 1.16 to 1.64 m, mostly
  from two game-11 clips, SNGS-191 (median 3.24 m) and SNGS-188 (3.05 m).
- Teams reach 92.9 %, per game 96.1 % (7), 86.1 % (8) and 95.6 % (11), unweighted clip means. The
  worst clips are in game 8: SNGS-144 68.1 %, SNGS-140 70.9 %.
- The goalkeeper role is the clear weak point: 52.3 % of matched goalkeepers are labelled `goalkeeper`
  (valid 72.6 %), in game 7 only 35.7 %.
- Ball recall 67.9 % and pass precision/recall 31.9 / 52.3 % are in the range of valid.
- GS-HOTA (official) 13.9 % against 14.2 % on valid.

Per-game values: `results/per_clip_test_897cfdb4d6.csv`, summed over clips (goalkeepers) or averaged per
clip (everything else).

Game 9 was measured with `bench.py` twice (before and after the grass mask). Package A had also measured
its homography there once, offline, on 19 clips.

## 5. What each work package brought

### Valid, step by step (58 clips)

| Metric | Baseline `e3cd711231` | A: pitch registration `488ef76d48` | C: teams `eea1021b8f` | B: detection, tracking, ball `c38f6b436e` | Ball model gsr46 `2edca8c97d` | Team outliers `f54a536d6e` | Grass mask `897cfdb4d6` |
|---|---|---|---|---|---|---|---|
| Foot-point median | 6.18 m | 0.37 m | 0.37 m | 0.37 m | 0.37 m | 0.37 m | 0.37 m |
| Foot-point p90 | 24.83 m | 1.16 m | 1.16 m | 1.16 m | 1.16 m | 1.16 m | 1.16 m |
| Within 2 m | 12.9 % | 96.4 % | 96.4 % | 96.4 % | 96.4 % | 96.4 % | 96.4 % |
| Player recall | 44.8 % | 80.7 % | 80.7 % | 91.2 % | 91.2 % | 91.2 % | 91.2 % |
| Person precision | 58.2 % | 95.2 % | 95.2 % | 93.1 % | 93.1 % | 93.1 % | 93.1 % |
| Ball recall | 10.2 % | 31.6 % | 31.6 % | 57.1 % | 64.1 % | 64.1 % | 64.1 % |
| ID switches/min, old counting | 1034.7 | 797.3 | 797.3 | - | - | - | - |
| ID switches/min, CLEAR-MOT | 562.1 | - | 484.8 | 288.1 | 288.1 | 288.1 | 291.0 |
| GS-HOTA official | 2.7 % | 7.5 % | 8.3 % | 14.1 % | 14.1 % | 14.2 % | 14.2 % |
| GS-HOTA location only | 13.0 % | 44.2 % | 44.2 % | 64.9 % | 64.9 % | 64.9 % | 64.7 % |
| Team accuracy | 60.0 % | 77.1 % | 96.0 % | 94.7 % | 94.7 % | 95.4 % | 95.7 % |
| Goalkeeper role rate | 38.0 % | 46.1 % | 46.1 % | 73.0 % | 73.0 % | 73.0 % | 72.6 % |
| Pass P / R, old GT (195) | 16.7 / 18.5 % | 20.3 / 30.8 % | 26.1 / 32.3 % | 25.2 / 51.8 % | 32.2 / 55.4 % | - | - |
| Pass P / R, 0.5 m GT (154) | 12.9 / 15.6 % | - | - | - | - | 29.7 / 58.4 % | 31.2 / 59.1 % |
| Formation stability | 5.08 m | 4.12 m | 4.26 m | 4.21 m | 4.21 m | 4.38 m | 4.36 m |

Source: `results/log.csv`, rows 2026-12-25T02:23:33, 2026-12-12T03:56:55 (old counting and old GT for the
baseline), 2026-12-13T08:20:39, 2026-12-15T03:06:13 (old counting), 2026-12-15T03:07:03,
2026-12-15T08:48:22, 2026-12-16T10:18:17, 2026-12-23T00:39:49 and 2026-12-24T09:36:47.
The row 2026-12-16T20:47:16 (`f54a536d6e` with the 0.5 m rule on the GT side only) gives 26.8 / 59.7 %.

The columns are cumulative: each package is measured on top of the previous ones.

**A, pitch registration.** The landmark model is several metres off on this footage. Fitting a fixed-position
pan-tilt-zoom camera to the pitch lines, chained by optical flow, is where positions became usable. Recall,
team and pass gains in that column follow from correct positions alone. It also corrected four landmark
definitions at the penalty arc.

**C, teams.** Subtracting the local grass colour from the shirt colour makes sun and shadow mostly cancel.
The ID-switch definition changed around here: the same pipeline gives 797.3 with the old counting and
484.8 with CLEAR-MOT (rows "main-nach-C (alte ID-Zaehlung)" and "main nach C, CLEAR-MOT-ID-Wechsel").

**B, detection, tracking, ball.** Tracking on the pitch plane instead of in the image, and a ball path over
all candidates. Recall and ID switches improve clearly. Team accuracy and person precision dropped slightly;
this trade-off was accepted.

**Ball model gsr46.** The path search could not replace missing candidates. Fine-tuning on games 4 and 6
raised ball recall on valid, and pass precision with it.

**Team outliers and pass rule.** Outlier crops now take their track's majority team. The 0.5 m minimum
ball travel was added to the pipeline side as well, trading a little recall for precision.

### Grass mask on train games 4 and 6

| Metric | Game 4 before | Game 4 after | Game 6 before | Game 6 after |
|---|---|---|---|---|
| Team accuracy | 89.7 % | 95.7 % | 95.7 % | 95.7 % |
| Ball recall | 83.6 % | 83.6 % | 78.9 % | 78.9 % |
| ID switches/min | 328.4 | 333.1 | 252.0 | 243.7 |
| GS-HOTA official | 14.6 % | 15.3 % | 13.7 % | 13.8 % |
| Pass P / R | 29.0 / 57.4 % | 29.8 / 63.0 % | 33.0 / 76.2 % | 31.3 / 73.8 % |

Source: `results/log.csv`, rows 2026-12-23T02:25:17 and 2026-12-23T04:16:38 (before, `f54a536d6e`),
2026-12-24T03:05:22 and 2026-12-24T04:44:05 (after, `897cfdb4d6`). Ball and pass values are flattered
because the ball model was trained on these games.

The cause was that a fixed green hue range cut green shirts away as grass.

### D, events

Package D produced the measurement rather than a new event model: the check of the derived pass GT, the
0.5 m rule, and an error analysis of false and missed passes. Only passes are
measured. Shots, set pieces, ball out of play and turnovers have no ground truth here.

### E, playbook

Position-based team metrics on valid, pipeline against the same computation on GT positions, mean absolute
error over 12 cases (3 matches x 2 teams x with/without ball):

| Quantity | Mean error |
|---|---|
| Last-line height | 4.49 m |
| Team centroid | 4.95 m |
| Length | 1.58 m |
| Width | 1.75 m |
| Role positions (formation) | 2.80 m |
| Line gaps defence-midfield / midfield-attack | 2.31 / 1.04 m |
| Zone distribution (total variation) | 10.6 % |

Source: `results/team_shape_valid_897cfdb4d6.json` (means of the per-case errors).

Team comparisons are only made between frames with the camera on the same third of the pitch. Of 144 tests,
the pipeline makes 9 statements; 2 are also GT statements, 8 point the same way in GT, none the opposite
way. GT makes 13 statements, 11 of which the pipeline misses. Source: the same file, key `aussagen`.

## 6. Negative results

Unless a `results/` file is named, the numbers in this section are **offline experiments documented in
`docs/negative_results.md`, not bench.py results**. Some used only 12 clips.

### Mowing stripes as extra reference lines

Stripes would give lines where midfield has few markings. On the early baseline homography, the midfield
median went from 5.31 to 5.06 m and p90 did not improve. On top of package A the grid could be learned
correctly, but midfield median/p90 stayed at 0.32 / 0.95 m against 0.32 / 0.96 m with stripes. Line
registration is already more accurate than stripe edges. Dropped.

### Flight filter for high balls

The GT projects a ball in the air onto the ground, and the pipeline often picks a false ground candidate
while the real ball flies. Three attempts (ground speed, box size, box size with the retrained ball model)
did not give a robust gain. The best of 12 variants with the new model moved pass precision/recall from
42.0 / 63.0 % to 44.9 / 67.4 % on 12 clips, two more hits out of 46, chosen on the same clips, and every
variant lost ball recall. Not built in.

### Temporal smoothing of pan, tilt and zoom

The share of player steps faster than 12 m/s due to the camera fell only from 0.92 % to 0.87 % (σ = 2
frames), with unchanged position error. The optical-flow chaining already smooths. Not built in.

### Formation

- The formation label (e.g. 4-4-2) was never the same in both halves, in the pipeline **and in the GT**
  (0.0 % in all 58-clip rows of `results/log.csv`, columns `form_same_shape`, `form_same_shape_gt`).
- Pipeline and GT agree on the line shape in 1 of 12 cases (`results/team_shape_valid_897cfdb4d6.json`).
- Formation stability rests on 6 pairs on valid: 4.36 m against a GT reference of 4.14 m
  (`results/log.csv`, row "Rasenmaske valid"). It cannot separate good from bad pipelines.

Role positions relative to the centroid are usable (2.80 m error); formation names are not.

### Passes per team

One attempt with an abort rule fixed in advance: ratio of pipeline error to the real GT difference between
the two teams (below 0.5 carries, 0.5 to 1 weak, 1 or more does not carry).

| Quantity | Error | GT difference A/B | GT noise | Ratio | Verdict |
|---|---|---|---|---|---|
| Share forward | 0.074 | 0.093 | 0.078 | 0.80 | weak |
| Share backward | 0.051 | 0.118 | 0.070 | 0.44 | carries |
| Mean length | 2.08 m | 2.07 m | 2.63 m | 1.00 | does not carry |
| Share long | 0.064 | 0.074 | 0.073 | 0.87 | weak |
| Direction distribution | 0.224 | 0.261 | 0.195 | 0.86 | weak |
| Third-to-third network | 0.197 | 0.408 | 0.151 | 0.48 | carries |

Source: `results/pass_network_valid_897cfdb4d6.json`, key `urteil`.

**0 supported statements**, for the pipeline and for the GT (same file, key `aussagen`). The pass network
mostly measures territory: the start third alone explains 0.32 of the 0.41 GT difference (offline
recalculation). No clustering of plays was built on top.

### Referee rule (version 2, after the test measurement, rejected)

Made after the test measurement and measured **on train and valid only**; test was neither run nor looked at
again, and the test numbers in this report remain those of `897cfdb4d6`.

- **Problem.** On valid, 21.1 % of matched referees carry a team (game 5: 41 %). The detector calls the
  referee "player" in 87–94 % of frames, below the 15 % minority vote for the role. Most of his colour features
  are outliers (team −1), and the few that pass give the whole track a team.
- **Rule.** A player track with ≥ 10 features, ≥ 30 % colour outliers and ≥ 3 % detector "referee" becomes a
  referee. Thresholds were chosen offline on 16 train clips (games 4 and 6).
- **12 valid clips:** referees with a team 30.3 → 12.0 %, all other rows equal except formation (noise).
- **58 valid clips** (`results/log.csv`, rows 2026-12-25T07:50:01 and 15:18:55, key `dd9069516e`):
  - referee role recognised 73.5 → 89.6 %, referees with a team 21.1 → 9.3 %, GS-HOTA 14.2 → 14.8 %;
  - but goalkeeper team (matched) 83.0 → 80.9 % and players/goalkeepers labelled referee 0.86 → 1.06 %.
- **Why rejected.** The rule also turns goalkeepers into referees, because they too wear an outlier colour.
  The whole goalkeeper loss comes from three game-5 clips (SNGS-093, 084, 096). This is systematic, not noise,
  so rule 2 applies. The train clips did not contain such a goalkeeper.

### Referee rule with goalkeeper exception (version 3, after the test measurement, rejected)

Second and last attempt, again **on train and valid only**; test untouched, test numbers remain those of
`897cfdb4d6`. The referee is left as it is.

- **Rule.** As version 2, but a track is not turned into a referee if the detector calls it "goalkeeper" in
  ≥ 3 % of frames or its median x lies within 20 m of a goal line (outlier share ≥ 0.7, detector "referee"
  ≥ 2 %). Thresholds were searched offline on all 57 train clips (1176 settings) with a tolerance of
  0.05 points for goalkeeper team, players labelled referee and teams, fixed before the valid run.
- **58 valid clips, no quick test** (`results/log.csv`, rows 2026-12-25T07:50:01 and 2026-12-26T00:40:30,
  key `27facb0d8a`):
  - referees with a team 21.1 → 12.0 %, referee role recognised 73.5 → 87.6 %, GS-HOTA 14.2 → 14.7 %;
  - goalkeeper team (all / matched) 69.0 → 68.3 % and 83.0 → 82.2 %, players/goalkeepers labelled referee
    0.86 → 0.94 %, all three beyond the tolerance.
- **Why rejected.** The exception keeps two of the three game-5 goalkeepers out, not the third: in SNGS-093
  the goalkeeper track stands 27 m in front of its goal and is rarely detected as goalkeeper, so neither
  exception applies (86 rows, the whole goalkeeper loss). Colour, detector shares and position do not separate
  an advanced goalkeeper from the referee.

### Smaller ones

- **Possession variants.** Other radii and hold times only trade accuracy for coverage. Requiring two
  touches before possession changes was worse: 72.9 / 70.6 % correct against 81.3 / 81.7 %
  (train 4+6 / valid).
- **Tracker colour relative to grass.** On 12 clips, ID switches rose from 268 to 295 per minute and the
  goalkeeper role rate fell from 80.5 to 75.1 %, without helping team accuracy in game 3.
- **Side effects of the grass mask (accepted).** Team accuracy of matched goalkeepers on valid fell from
  84.3 to 83.0 %, and passes on game 6 lost precision and recall (table in section 5). Source for the
  goalkeeper value: `results/log.csv`, rows 2026-12-23T00:39:49 and 2026-12-24T09:36:47.

## 7. Limitations

**Teams on unseen matches.** 95.7 % on valid, 92.9 % on test (also unseen games), 79.6 % on holdout game 9. Six game-9 clips are below 70 %
(SNGS-165 38.3 %, 154 43.0 %, 152 45.6 %, 167 65.7 %, 170 66.0 %, 161 69.1 %). The grass mask's gain there
comes almost entirely from one clip, SNGS-156 (37.8 to 74.0 %). Striped shirts are the suspected cause;
this was not verified, and game 9 is used up as a holdout.
Source: `results/per_clip_train_f54a536d6e_game9.csv`, `results/per_clip_train_897cfdb4d6_game9.csv`.

**Ball in game 3.** Unweighted mean of per-clip ball recall on valid: game 2 73.6 %, game 3 47.0 %, game 5
75.5 %. The worst clip is SNGS-056 with 2.5 %. Source: `results/per_clip_valid_897cfdb4d6.csv`. The ball
detector itself is the bottleneck there: on a 12-clip sample the retrained model reached an average precision
of 0.040 in game 3 against 0.736 and 0.669 in games 2 and 5 (offline experiment, not a bench.py result).

**Goalkeeper role.** Only 72.6 % of matched goalkeepers are labelled `goalkeeper` on valid, and 83.1 % of
goalkeepers are matched at all. On test it is 52.3 % and 66.5 %; in test game 7 only 35.7 % of matched
goalkeepers get the role. A goalkeeper seen as an outfield player gets a wrong or unknown team.
Source: `results/log.csv`, rows "Rasenmaske valid" and "Abschlussmessung Test …";
`results/per_clip_test_897cfdb4d6.csv` for game 7.

**30-second clips do not carry tactics.** A team has 20 to 37 GT passes per match in this data
(`results/pass_network_valid_897cfdb4d6.json`). The camera follows the ball and shows only part of the
pitch, so team height and length depend on framing. Few team comparisons are supported, even in GT.
Whole halves would be needed.

**Passes.** Precision on valid is 31.2 %: the pipeline predicts 292 passes against 154 GT passes. The GT
itself is derived, covers ground passes reasonably and high or long balls poorly. A playbook built from
these passes would be mostly noise.

**Flattered numbers.** Ball and pass values on train games 4 and 6 are not independent (ball model trained
there). Valid was used for all accept/reject decisions, so it is mildly optimistic too.

**Camera and pitch.**

- One main camera at a fixed position near the halfway line is assumed; other cameras are only caught by a
  cost threshold that was never tested on real foreign shots.
- Lens distortion is not modelled, and the pitch is fixed at 105 x 68 m.
- Homography can fail on a whole clip. SNGS-152 (game 9) has a median foot-point error of 8.47 m, p90
  14.02 m and 0.0 % ball recall, cause unresolved
  (`results/per_clip_train_897cfdb4d6_game9.csv`).

**Identity.** No jersey numbers and no re-identification, so official GS-HOTA stays low and tracks cannot
be linked across clips. Which team is which across clips needs the half to be given.

## 8. Why the baseline rows for ID switches and passes differ from earlier tables

Earlier tables showed the baseline with **1035 ID switches per minute** and **pass precision/recall
16.7 / 18.5 %**. This report shows **562** and **12.9 / 15.6 %**. The pipeline output is the same; the
measurement changed.

| | Earlier rows | Rescored row |
|---|---|---|
| Rows in `results/log.csv` | 2026-12-10 to 12-12, pipeline `e3cd711231` | 2026-12-25T02:23:33, same pipeline |
| ID-switch counting | Hungarian re-assignment in every frame | CLEAR-MOT: keep an assignment while it is within 5 m |
| ID switches per minute | 1034.7 | 562.1 |
| Pass GT | no minimum ball travel, 195 passes | at least 0.5 m, 154 passes |
| Pipeline passes | no minimum ball travel, 216 predicted | at least 0.5 m, 186 predicted |
| Pass precision / recall | 16.7 / 18.5 % | 12.9 / 15.6 % |

Source: `results/log.csv`, rows 2026-12-11T04:24:41, 2026-12-11T04:26:09, 2026-12-12T03:56:55 and
2026-12-25T02:23:33. The very first row (2026-12-10) has the same ID-switch value, but stage 2 crashed on
most clips then, so its pass values are not comparable.

- **ID switches.** Matching anew in every frame counts position noise as identity switches.
- **Passes.** Without a minimum ball travel, a resting ball between two team-mates produced "passes" in GT
  and pipeline alike, and these counted as hits. Removing them lowers the baseline.
- **Caveat.** ID switches are not normalised by the number of matches. A pipeline with low recall has fewer
  chances to switch, so the baseline looks better on this metric than it is.
- **Earlier reports.** Both versions have appeared in them. The comparison table in the German report of
  24.12. mistakenly set the old-count baseline (1035, 16.7 / 18.5 %) against today's counting. The
  rescored row fixes that.

## 9. Demo material

All demo material is in `data/demo/` (not in git, like all videos). It shows only pipeline output
(`897cfdb4d6`, read from the benchmark cache), never ground truth.

**Videos.** `SNGS-xxx_demo.mp4`, 1080 x 1350 (4:5), 25 fps, H.264, full clip length (750 frames).
Made with `render_demo.py`.

- **Top: the TV picture.** It shows:
  - boxes in team colour with the track number;
  - referees in grey;
  - the ball box;
  - the pitch model projected with the frame's homography, in yellow.
- **Bottom: the top view.** A drawn 105 x 68 m pitch with:
  - one dot per person in team colour with the track number;
  - the path of the last 3 s;
  - the ball with a 1 s trail;
  - a white ring on the player on the ball (nearest non-referee within 2.5 m);
  - goalkeepers as diamonds.
- **Header:** the number of players per team.

**Display revision of 25.12. (SNGS-088 only so far).** Only `render_demo.py` changed; the pipeline and the
cached output are untouched. `SNGS-088_demo.mp4` was rendered again with:

1. **TV picture.** Boxes in team colour only, without track numbers.
2. **Top view.** Track number as a small label "P12" next to the dot.
3. **Header.** It shows three items:
   - left, "Tracked: N players": players and goalkeepers of both teams;
   - centre, "Ball: Team X" while stage 2 sees possession, otherwise empty. Possession uses the same rule
     as `team_shape.possession`: the team of the last ball touch, held for up to 1 s after it;
   - right, clip and time.
4. **Ball trail.** No line across a frame where the ball is missing from `tracks.csv` or where it jumps more
   than 8 m per frame; the trail starts again after it.
   - In SNGS-088 this cuts the trail at one gap: 371 of 375 processed frames have a ball.
   - A jump over 8 m per frame does not occur there: the ball path of stage 1 already limits steps, and the
     largest is 4.25 m per frame.
   - Possession is shown in 288 of 375 processed frames.

Stills at 7, 11 and 25 s are in `data/demo/stills_088/`. The other four videos and the stills in
`data/demo/stills/` still show the earlier layout.

**Second display revision of 25.12. (SNGS-088 only).** Again only `render_demo.py` changed; the pipeline and
its cached output are untouched. SNGS-088 was rendered in two variants, `SNGS-088_demo_a.mp4` and
`SNGS-088_demo_b.mp4` (h264, 750 frames each). They differ only in the position labels (item 2).
`SNGS-088_demo.mp4` from the first revision is kept.

1. **TV picture, markers.**
   - Boxes in team colour, now always 1 px wide.
   - New: an ellipse in team colour on the grass at each foot point. It is a 1 m circle around the pitch
     position, projected into the picture with the inverse homography, so it follows the perspective. It is
     scaled so that its width equals the box width.
   - New: a small triangle above the head of the player on the ball. This is the same player the top view
     rings: the nearest player within 2.5 m of the ball. In SNGS-088 that is the case in 413 of 750 frames.
2. **Position labels.**
   - The pitch position in metres, x then y, one decimal (e.g. "34.2 x 12.5").
   - Drawn small above the head, on a dark semi-transparent background, and kept inside the picture.
   - Variant a shows them for every person; variant b only for the player on the ball.
   - Labels can overlap where players stand close together.
3. **Line of the last outfield player.**
   - A thin line in team colour across the pitch, at the x of the rearmost outfield player of that team.
     Goalkeepers are excluded.
   - Drawn in the top view and, through the homography, in the TV picture.
   - Drawn only when at least 6 outfield players of the team are tracked in the frame.
   - Which goal a team defends follows `bench.lr_mapping`: the team that stands further left on average in
     the clip defends x = 0. This is a per-clip assumption, so a clip that spans the half-time change of
     ends would be drawn wrongly. SNGS-088 does not.
   - The line is drawn in 533 of 750 frames for the blue team and in 735 for the orange team.
   - "Outfield player" means the pipeline's role. A person the pipeline wrongly labels a player counts too.
     At 11 s a person in a yellow shirt, probably the referee, carries an orange box for this reason.

Stills at 7, 11 and 17 s for both variants are in `data/demo/stills_088_v3/`. They were taken from the
rendered videos.

**Referee display and version-2 video (25.12.).** `render_demo.py` now draws persons with the pipeline role
referee with a black box, ellipse and dot and without a position label. It can also draw the cached output of
another pipeline key (`--key`, default `897cfdb4d6`).

- `SNGS-088_demo_a_v2.mp4` (variant a) shows the output of the **rejected** version 2 (`dd9069516e`). Stills at
  11, 17 and 27 s are in `data/demo/stills_088_v2ref/`. There the referee has no team colour.
- At 27 s the goalkeeper in the dark kit is also drawn black. The detector calls him a referee in all 88 of
  his rows, in version 1 as well. This is the goalkeeper-role weakness of section 7, not an effect of the rule.
- The other videos still show version 1, where the referee keeps his team box (e.g. SNGS-088 at 11 s).

**Debug-style display, `SNGS-088_demo_v4.mp4` (26.12.).** Only `render_demo.py` changed; the pipeline and its
cached output are untouched. The video draws version 1 (`897cfdb4d6`, positions for every player as in
variant a). The drawn pitch keeps its dark green bands and white lines; everything else now looks like raw
OpenCV debug output.

1. **Font.** `cv2.FONT_HERSHEY_SIMPLEX` everywhere, 1 px stroke: black on the pitch, white in the header.
2. **Header.** No symbols. Left "Top-Down View: N Players" (players and goalkeepers). Centre "Ball: Team 1" or
   "Ball: Team 2" while stage 2 sees possession, otherwise nothing. Clip name and time are no longer shown.
3. **Legend** at the top right of the header: "Coordinates in metres", "Grid: 10 m", and colour dots for
   Team 1, Team 2 and the ball.
4. **Grid.** Thin lines every 10 m over the drawn pitch, with small metre numbers along the left (y) and bottom
   (x) edges. There is no free margin below the pitch at 4:5, so the numbers sit just inside the touchlines.
5. **Persons.** Plain filled circles with a 1 px dark rim, no ring, no transparency, no special goalkeeper
   shape.
   - Team 1 is pure blue, Team 2 pure red. "Team 1" is the team with the bluer shirts in the picture (as
     before, chosen from the pipeline boxes), so its number can differ from the pipeline's team id.
   - Pipeline role referee or goalkeeper: black, in both views. A goalkeeper the pipeline labels a player
     stays in team colour, and a referee it labels a player keeps a team colour (section 6).
6. **Labels.** Only "P12" in black next to every dot, including referees; no coordinates in the top view.
7. **Paths.** Last 3 s for every person, 2 px, full team colour, drawn as a plain polyline without fading
   or anti-aliasing. The positions are those in `tracks.csv` (the tracker's Kalman estimate); the renderer adds
   no smoothing. The ring around the player on the ball is gone.
8. **Ball.** White dot with a dark rim and a white 1 s trail. As before, the trail breaks at gaps and at jumps
   over 8 m per frame.
9. **Last outfield player.** 1 px line in team colour, labelled "LAST DEFENDER" in the top view on the side
   facing the opponent's goal (the two labels sit at different heights so they do not overlap).
10. **TV picture.** Boxes and foot ellipses 1 px in blue, red or black; no triangle above the player on the
    ball. Coordinates above the head of every player and goalkeeper (not referees) as "34.2 x 12.5", white
    with a 1 px dark outline and no background. The outline is the same 1 px text shifted by 1 px in every
    direction: a thicker stroke also widens OpenCV's glyph advance and would split the digits.

Stills at 11, 17 and 27 s are in `data/demo/stills_088_v4/`, taken from the video. At 11 and 27 s the referee in yellow still carries a red
box, and at 27 s the goalkeeper is black because the pipeline labels him referee (both as described above).
The other videos keep their earlier look.

**`SNGS-088_demo_v5.mp4` (26.12.).** Again only `render_demo.py`; everything else as in v4. Version 1
(`897cfdb4d6`).

1. **Team 2 in orange** instead of red everywhere: dots, paths, boxes, foot ellipses, the last-defender line
   and the legend. It is the orange of the earlier videos (BGR 48, 114, 244). Team 1 stays pure blue.
2. **Track labels** "P12" in the top view are white with a 1 px dark outline instead of black.
3. **Header bar** of the top view is light (almost white, 240) with black text for "Top-Down View: N Players",
   "Ball: Team X" and the legend. The bar is 8 px taller (64 px) so the larger legend fits in three rows. The
   gap above the pitch shrank by the same amount, so the pitch keeps its size and position.
4. **Larger text for phones.** In the top view, "P12", the metre numbers, "LAST DEFENDER" and the legend are
   1.5 times as large as in v4. The coordinates above the heads in the TV picture are 20 % larger (font scale
   0.40 to 0.48).

Stills at 11, 17 and 27 s are in `data/demo/stills_088_v5/`, taken from the video.

**`SNGS-088_demo_v6.mp4` (26.12.).** Again only `render_demo.py`; everything else as in v5. Version 1
(`897cfdb4d6`).

1. **No last-outfield-player lines.** The lines and their "LAST DEFENDER" labels are gone from the top view
   and the TV picture, and the code that computed them was removed. The description of the line in the
   second display revision above applies only to the earlier videos (`_a`, `_b`, v4, v5).
2. **Position labels in the TV picture** sit on a black box at 55 % opacity with 3 px padding around the
   text. The text stays white; the dark outline is gone. Where players stand close together, a later box can
   now cover part of an earlier label instead of the two texts running into each other.
3. **Drawing order.** The labels are now drawn after all boxes and the ball marker, so no box line or ball
   circle crosses a label (in the first v6 render the goalkeeper's black box crossed "89.3 x 47.0" at 27 s).

Stills at 11, 17 and 27 s are in `data/demo/stills_088_v6/`, taken from the video.

**`SNGS-088_demo_v7.mp4` (26.12.).** Again only `render_demo.py`; everything else as in v6. Version 1
(`897cfdb4d6`).

1. **Last-outfield-player lines are back** in the top view and the TV picture, 1 px in team colour as in v5,
   with the same rule (at least 6 outfield players, goal side from `bench.lr_mapping`). The "LAST DEFENDER"
   label stays gone.
2. **Position labels in the TV picture** are smaller: font scale 0.48 to 0.42. The 55 % black box follows the
   text size with the same 3 px padding.
3. **Foot ellipses in the TV picture** are 2 px instead of 1 px; boxes stay at 1 px.

Stills at 11, 17 and 27 s are in `data/demo/stills_088_v7/`, taken from the video.

Technical notes:

- **Odd frames.** The pipeline runs at stride 2, so positions on odd frames are interpolated between the two
  neighbouring frames.
- **Boxes.** `tracks.csv` holds no boxes. The renderer runs the same player and ball detector a second time
  and attaches a box to a track when its foot point lies within 0.5 m of the track position. In SNGS-085 that
  holds for 98.8 % of track rows.
- **Team colours.** The two display colours are assigned by the measured shirt colour (the bluer team gets
  blue). They do not carry a meaning across clips.
- **Departures from the original plan.** The layout (TV picture on top, top view below) replaces the
  side-by-side layout with play names from the original project plan: 30-second clips carry no plays
  (section 7).

**Selection.** From the 37 valid clips of games 2 and 5 (game 3 left out), the five with
the best rank sum over:

- median foot-point error;
- team accuracy;
- ball recall.

Values per clip are from `results/per_clip_valid_897cfdb4d6.csv` (collected in `data/demo/excerpts.csv`
by `dev/demo_excerpts.py`):

| Clip | Game | Action | Foot-point error mean / median / p90 | Player recall | Team accuracy | Ball recall | ID switches/min | GS-HOTA |
|---|---|---|---|---|---|---|---|---|
| SNGS-085 | 5 | Kick-off | 0.38 / 0.22 / 0.78 m | 94.3 % | 97.7 % | 94.1 % | 228 | 4.9 % |
| SNGS-088 | 5 | Offside | 0.45 / 0.31 / 0.94 m | 96.3 % | 99.0 % | 80.9 % | 160 | 17.9 % |
| SNGS-082 | 5 | Shots on target | 0.39 / 0.23 / 0.89 m | 95.7 % | 98.3 % | 80.0 % | 324 | 6.2 % |
| SNGS-078 | 5 | Clearance | 0.38 / 0.26 / 0.85 m | 94.7 % | 97.4 % | 81.7 % | 180 | 7.1 % |
| SNGS-029 | 2 | Yellow card | 0.58 / 0.46 / 1.17 m | 92.8 % | 98.7 % | 93.4 % | 166 | 15.0 % |

These are the best clips, not typical ones. Four of the five come from game 5. Official GS-HOTA stays low
even here because the pipeline reads no jersey numbers.

**Excerpts.** For each video, a 10 to 15 s window was chosen in 0.5 s steps, within one camera shot.
Each window gets a score, the mean of three per-frame shares, measured against GT:

- foot points within 1 m;
- correct teams;
- ball within 5 m.

The best window wins; on a tie within 0.01, the longer one.

| Clip | Excerpt | Score | Within 1 m | Teams | Ball |
|---|---|---|---|---|---|
| SNGS-085 | 0.0 to 12.5 s | 0.993 | 98.6 % | 99.3 % | 100.0 % |
| SNGS-088 | 9.6 to 22.1 s | 0.977 | 94.3 % | 98.8 % | 100.0 % |
| SNGS-082 | 2.4 to 12.4 s | 0.995 | 99.9 % | 98.6 % | 100.0 % |
| SNGS-078 | 15.84 to 28.34 s | 0.939 | 86.3 % | 98.1 % | 97.4 % |
| SNGS-029 | 15.36 to 25.36 s | 0.971 | 94.3 % | 98.1 % | 98.9 % |

Source: `data/demo/excerpts.csv`, made by `dev/demo_excerpts.py` from the cache and the GT. GT is used only
to choose the window, never drawn.

**Stills.** `data/demo/stills/` holds stills for an explainer video, made with `dev/demo_stills.py`. All
are 1920 x 1080 PNG, from SNGS-085, frame 200 (t = 8.0 s):

- (a) the raw TV frame;
- (b) player and ball boxes;
- (c) the segmented line pixels with the projected pitch model;
- (d) six shirt crops with the grass mask and the resulting colour;
- (e) the top view.

`camera.txt` gives this frame's camera values and homography:

- camera position (52.5, 87.9, -10.9) m;
- pan 2.78 degrees, tilt 10.67 degrees;
- focal length 3222.8 px, horizontal field of view 33.2 degrees.

`README.txt` there explains each image.

## 10. Open issues

- **Teams on game 9.** The holdout game stays at 79.6 % team accuracy against 95.7 % on valid. Striped shirts
  are the suspected cause, unverified. Game 9 is used up as a holdout; a check would need a train game with
  striped shirts.
- **Team drop in game 3 after package B.** Team accuracy of matched players in game 3 fell from 96.4 to
  91.8 % with field-plane tracking and recovered to 93.1 % after a later fix; the cause (track mix-ups between
  teams, or the ±8-frame vote on the new tracks) was never checked on the images. SNGS-056, a cluster of
  players at the image border, stays poor.
- **Goalkeeper role.** 72.6 % of matched goalkeepers get the role on valid, 52.3 % on test (game 7:
  35.7 %). A goalkeeper seen as an outfield player gets a wrong or unknown team. Candidate cause: a
  goalkeeper shirt close to an outfield colour; to be checked on train/valid only.
- **Referees with a team colour.** 21.1 % of matched referees on valid carry a team (game 5: 41 %). Two
  rules based on colour, detector shares and position were rejected (section 6); a fix needs another cue.
- **Homography outliers.** Single clips lose registration fully or partly: SNGS-152 (game 9, median
  8.47 m), and on test SNGS-191 (3.24 m) and SNGS-188 (3.05 m). Cause unresolved; a similar case would
  have to be found on train.
- **High and long balls in the pass GT.** The derived GT catches about a third of them, because GSR projects
  the ball onto the ground. A small hand-labelled pass set would settle this; none exists.
