# What did not work

Rule 5: every attempt that brought nothing is listed here with a number. Errors are foot-point errors in metres
against the GSR annotation (valid), measured as in `bench.py`.

## Mowing stripes as reference lines for the homography (work package A, branch `paket-a-streifen`, not merged)

As of 2026-12-11, valid.

**Idea:** learn the position of the mowing stripes per game from frames with a good homography, and use them in
midfield frames as additional lines x = const.

**Detectability (1740 frames, every 25th frame of all 58 clips, rectified with the GT homography):** 37.1 % of all
frames, 55.7 % of midfield frames. Game 2: 45.2 %, game 3: 0.3 %, game 5: 70.2 %. This is above the
abort threshold of one third, but depends on the contrast threshold (1.5 grey levels: 44.9 %; 4 grey levels:
21.4 %). Game 3 has no mowing stripes, only hard shadows and a fine 4 m texture.

**Effect without GT as input (12 clips, stride 2, same frames, baseline `et.pitch_homography`):**

| Foot-point error | Baseline | with stripes |
|---|---|---|
| Midfield median / 90 % | 5.31 / 14.77 m | 5.06 / 14.89 m |
| all frames median / 90 % | 5.19 / 18.06 m | 5.03 / 18.03 m |
| Midfield game 2 / 3 / 5 (median) | 8.42 / 4.50 / 5.16 m | 8.42 / 4.53 / 4.75 m |

The midfield median drops by 0.25 m (bootstrap over clips: −0.53 to −0.04 m; controls with a
shifted or swapped grid: −0.04 to +0.15 m). This is measurable but small, comes only from game 5,
half of it from a single clip (without SNGS-095: −0.13 m), and the 90 % value does not drop.

**What does not work about it:**

1. The grid cannot be learned correctly with the baseline homography. Game 5: stripe width 6.56 instead of
   6.0 m, every stripe line 0.9–2.7 m off the true position. Game 2: no grid found. Game 3: a grid was
   found although there are no stripes; it is applied in 99.9 % of midfield frames and makes all
   four clips slightly worse (+0.04 to +0.11 m).
2. "Frames with a good homography" cannot be selected in the baseline: no criterion based on the number of
   landmarks, inlier share and residual RMS brings the x error of the foot points below 1.1 m at the median.
3. Even with the correct grid (learned with GT, as a diagnosis only) it is only 5.31 → 5.11 m. With perfect
   lines 3.41 m would be possible. Edge search and assignment fail because the initial homography is several metres off.
4. Transverse stripes correct only x. The larger part of the error is in y (median 3.6 m in midfield) and
   remains.
5. Longitudinal stripes (checkerboard pattern in game 2) could not be measured at a fixed position even with the GT homography.

**Decision:** not built into the pipeline, not to be merged. The code is in `stage1/stripes.py` on the
branch. To be resumed once work package A delivers a much more accurate homography; then relearn and measure with
`experiments/streifen/step2.py --homo-dir`. How accurate it has to be for this has not been
measured; with a 6 m stripe width, my estimate is that learning needs an x error below about 1.5 m.

Example images: `data/debug/paket-a-streifen/beispiel_spiel5_streifen_klar.jpg`,
`beispiel_spiel2_karo_schwach.jpg`, `beispiel_spiel3_keine_streifen_schatten.jpg`.

**Re-measurement on the homographies of work package A (2026-12-13, after the merge, pipeline 488ef76d48):**
`experiments/streifen/step2.py learn 4 / eval 2 --homo-dir .cache/bench/488ef76d48/valid`, same 12 clips.
The grid can now be learned cleanly: game 2 width 5.96 m, game 5 5.94 m, game 3 no grid
(correct, there are no stripes there). The effect, however, is zero:

| Foot-point error (same frames) | Work package A | Work package A + stripes |
|---|---|---|
| Midfield median / 90 % | 0.32 / 0.95 m | 0.32 / 0.96 m |
| all frames median / 90 % | 0.40 / 1.64 m | 0.40 / 1.64 m |
| Midfield game 2 / 5 (median) | 0.35 / 0.28 m | 0.36 / 0.27 m |

Line registration with optical flow already hits midfield to about 0.3 m; the x error there is
0.11 m and therefore smaller than the accuracy with which stripe edges can be found. The remaining error is
in y and at the penalty areas, where transverse stripes do not help. **Finally discarded**, the branch stays as an archive.

## Work package A – pitch registration

All numbers offline on cached model outputs of the 12-clip subset, unless noted otherwise.

| Attempt | Result | Why discarded |
|---|---|---|
| Landmarks alone, but fitted as a camera with 3 degrees of freedom (pan, tilt, zoom) and the **true** camera position instead of as a free homography | median 2.95 m (SNGS-043) and 2.72 m (SNGS-023), single-frame baseline there 2.85 and 3.98 m; only 8–20 % of frames ≤ 2 m | The landmarks themselves are off: at confidence > 0.9 their pitch position scatters by 3–8 m (interquartile range per landmark). Better estimators on the same points hardly help. |
| The same system without line fitting (landmarks → camera model → chaining via optical flow → group check) | offline, 12 valid clips: median 2.68 m, 90 % 5.28 m, 34.1 % of foot points ≤ 2 m (baseline 5.19 / 18.06 m; with lines 0.41 / 1.66 m without the group check) | Confirmed: smoothing and outlier rejection on landmarks is not enough. |
| Line refinement with a fixed default camera position (52.5 / 88 / 12 m high) instead of an estimated one | median 1.70 m (SNGS-043) and 2.09 m (SNGS-023); with the true position 0.38 and 0.86 m | A position that is 5 m wrong costs a good 1 m. The position has to be estimated per video. |
| Search for the camera position with Nelder-Mead on the truncated line cost function | barely moved the position (88.0 → 89.0 m with a true value of 93.6 m), 110 s per clip | Cost landscape too rough (the inner optimisation gets stuck in local minima). Replaced by point-to-line ICP with least squares: 93.6 m in 5 s. |
| Determine anchors jointly from several frames chained via the flow (window ±12 frames) | median 1.48 m, 90 % 61 m (SNGS-043); 110 s per clip | Chaining smears the sharp line cost function, and it was slow. The number is additionally affected by a bug still present at the time (pan angle jumped by 360°), so it is not clean. Single-frame anchors plus group check are better and faster. |
| An anchor is valid if 2 neighbours within 3 s agree via the flow | SNGS-095: 90 % error 16 m, because a wrong solution was confirmed by its equally wrong neighbours | Replaced by: per shot, the largest self-consistent group of anchors is valid, all other anchors are re-determined from it (90 % afterwards 4.6 m, with the better line mask 1.0 m). |
| Read the camera parameters of a chained homography in closed form (instead of a fit on an image grid) | SNGS-023 median 0.88 → 2.60 m, SNGS-031 0.59 → 9.33 m | The projective part of a homography estimated from optical flow is noisy; the closed form depends exactly on it. Removed again. |
| Line mask from brightness (top-hat on grey value) and whiteness condition `\|R − B\| < 50` | line recall against the annotated lines 0.71 / 0.55 / 0.63 (game 2 / 3 / 5); in game 5 the centre circle was missing entirely | On sunny, saturated grass the lines are blown out to yellow-green. Top-hat on min(R, G, B) plus orientation filter: 0.89 / 0.99 / 0.98. |
| Grass mask with a single hue band around the most frequent green | game 3: recall 0.55, because sun (hue 36) and shadow (74) are far apart | Wide green band, with saturation relative to the grass saturation and a density filter against the crowd. |
| Simply lower the thresholds of the line mask | recall unchanged, precision 0.74 → 0.13 (game 2) | Noise from the dark grass. Solved by the orientation filter and a threshold rising towards the bottom of the image. |

Not investigated, because no longer needed after the result: lower landmark confidence, a different
input size for the landmark model, estimation of lens distortion.

## Work package A, completion (camera position estimation, holdout)

| Attempt | Result | Why discarded / what it shows |
|---|---|---|
| Camera position with prior knowledge (distance 20 m, height 12 m as a weighted initial value) | valid 12: median 0.407 / 90 % 1.663 m; with prior 35 m/20 m height: 83 % usable, 5.8 m (90 %); with 8 m/6 m: 5.0 m median; prior 10 m off the halfway line: 1.58 m | A wrongly set prior destroys the result, its width (sigma ×3, ×10) does not matter. Replaced by multi-start without any assumption about distance and height (train 0.376 / 1.311 m against 0.390 / 1.292 m). |
| Multi-start with 2 elevation angles (9°, 15°) | train 0.415 / 1.369 m, 70 s per clip | 1 elevation angle (12°) is better (0.376 / 1.311 m) and takes half as long. |
| 3 instead of 2 refinement rounds of the camera position | train 90 % −2.2 %, median equal, +10 % time | below the 3 % threshold, discarded. 1 round: median +10 %, 0 rounds: +90 %. |
| Further start grids (10/25/45 m; 6/12/20/30/45 m; 5–65 m), `RELOCK` 0.6/1.0, `C_SIGMA_X` 0.75/4, `C_WEIGHT` 0.3/3 | all within ±1 % of 0.376 / 1.311 m | Noise; values unchanged. |
| Holdout game 9 (once, 19 clips) | median 0.43 m, 90 % 2.63 m, ≤ 2 m 87.6 % | Not a failure of the method, but two clips fail: SNGS-152 (median 10.1 m, cause unresolved: annotation or mirroring of the point-symmetric pitch) and SNGS-166 (2.1 m, little panning). No such total failure occurred on valid; one clip out of 19 with ten metres of error is the honest estimate of what happens on unseen clips. Not patched afterwards. |

## Work package C – teams

Measurement: image plane, cached detections matched to GT boxes by IoU >= 0.5, GT players only,
best of the two team swaps per clip. Preliminary stage on GT boxes (12 clips).

- **Cause of the 52 % in game 3:** not the clustering alone, but the features. Mean Lab including
  lightness separates sun from shadow (GT boxes: 98 / 52 / 97 % for game 2 / 3 / 5).
- **Only a, b without lightness:** 93 % overall, but game 2 drops to 91 % (shirts differ in lightness there).
- **Chromaticity (a, b divided by L):** 87.5 %, game 2 only 85 %. Discarded.
- **Median instead of mean of the shirt pixels:** worse (89 % instead of 93 %).
- **Dividing lightness by the grass lightness of the crop:** makes game 3 worse (down to 69 %). Discarded.
  What worked was the **difference** (shirt Lab minus grass Lab in the same crop): game 3 from 92 % to 99.5 %.
- **Voting over the whole track:** worse (clip 023: 98.7 % per detection -> 89 % with track majority),
  because ByteTrack tracks contain ID switches between the teams. Replaced by averaging over only +-8 frames
  (0 / 4 / 8 frames practically equally good).
- **Weight of lightness** (0 to 0.5): insensitive after grass normalisation (+-0.2 percentage points).
- Pixel-wise voting (2-means on pixels instead of the mean per box): measurement not finished (too slow,
  Python loop), not pursued further because > 99 % had already been reached.

## Work package B – detection, tracking, ball

Offline on cached detections (boxes/scores of both models at a low threshold) and the homographies from main;
tracking parameters searched on the train clips SNGS-062/101, confirmed on the valid clips (valid clips: SNGS-023/043/095/031 for structure, 12 clips for the final result).

| Attempt | Result | Why discarded / what it shows |
|---|---|---|
| Reading the ID switches of the old measurement as a measure of track breaks | GT tracks with constant IDs and only 1 m position noise gave 3150 "switches" per minute (correct: 0) | The measurement re-matched in every frame. Changed to CLEAR-MOT (separate commit); at least two thirds of the 812 per minute on main were measurement noise (SNGS-023: 2334 → 626 per minute with the same pipeline). |
| Leave tracking in the image (ByteTrack) as is, only change parameters | 203 tracks for 22 players in SNGS-023, median track length 6 frames | Boxes jump during pans; association on the pitch (homographies known) with a Kalman filter brings the same detections down to 65–74 tracks. |
| Tracking on the pitch without duplicate suppression | recall 93.4 %, but two tracks on the same player (distance 0.3–0.6 m) alternating from frame to frame; location-only HOTA 0.366 against 0.375 with it | Discard the weaker of the detections with foot points < 0.8 m apart (1.2 m: recall −8 %, 0.6 m: duplicates again). |
| Tracking by motion only (without shirt colour) | location-only HOTA 0.559 (4 valid clips), track purity with respect to the true team 0.865 against 0.914 with ByteTrack; team accuracy on SNGS-085 from 96 % to 87 % | Longer tracks merge players of different teams in clusters of players, and the per-track team vote then flips whole tracks. Shirt colour (Lab mean, weight 0.06 m per unit) in the association: purity 0.930, HOTA 0.592. |
| Shirt feature only from detections with confidence ≥ 0.5 | team accuracy SNGS-085 0.875 against 0.874 | Not the cause; back to 0.25 as before. |
| Ball: ball model at full-image size 640 / 960 / 1280 / 1600 px | SNGS-043 (45 frames): 0 / 1 / 1 / 2 hits in the image (≤ 30 px), 26–49 false detections; SNGS-095 (42 frames): 10 / 14 / 15 / 12 | 1280 is best; higher resolution does not help. |
| Ball: 4 overlapping tiles 1080×600, each scaled to 1280 | SNGS-057 (36 frames): 1 hit instead of 4 with the full image, 70 instead of 17 false detections | The model simply does not detect the 10–16 px ball in these clips; tiles only produce more candidates. Only retraining helps here. |
| Ball: take the most confident box per frame | hits ≤ 5 m 41.6 % (4 valid clips); track with jumps across the pitch | Replaced by a path over all candidates of the shot (reachability by maximum speed, sum of confidences), short gaps linear: 49.4 %. |
| Ball: restart penalty 0.5, maximum speed 50 m/s, smoothing penalty 0 | recall −1 to −2 points (train 62/101: 91.8 → 89.9 / 90.0 / 90.7 %) | Default kept (penalty 1.5, 38 m/s, 0.02 per m). Maximum speed 25 m/s was 0.7 points better, below the noise, not adopted. |
| Model high balls ("floating") separately | not built | The GT ball position is the same ground projection of the image point as ours (error in the image 0.1–2.5 px, on the pitch caused only by the homography). There is no flight height to detect without knowing the height of the camera above the ball. |

## Tracker compares shirt colour relative to the grass (after work package B, not built in)

- **Idea:** 83 % of the team errors in game 3 occur on tracks that mix players of both teams. The tracker should therefore compare shirt Lab minus grass Lab instead of raw Lab, so that light and shadow interfere less.
- **Measured** on 12 clips:
  - Teams in game 3 unchanged (−0.4 to +1.2 points per clip).
  - ID switches 268 → 295 per minute (SNGS-059: 134 → 298).
  - Goalkeeper role 80.5 → 75.1 %.
- **Assumption:** the grass mean of small image crops is noisy and weakens the separation in the tracker.
- Discarded.

## Camera jitter: temporal smoothing of pan, tilt, zoom (not built in)

Measured on 58 clips, pipeline eea1021b8f (main after A and C).

- **Starting point:** share of steps faster than 12 m/s (2 frames apart):
  - GT positions: 0.14 %;
  - GT foot points through the pipeline homography (that is, only the camera share): 0.92 %;
  - pipeline tracks (ByteTrack): 4.2 %.
  So the implausible speeds come mainly from detection and tracking, not from the camera.
- **Offline smoothing:** camera parameters computed back from the homographies, smoothed per shot with Gaussian-weighted local-linear smoothing.

| Variant | > 12 m/s | Position error median | p90 |
|---|---|---|---|
| without smoothing | 0.92 % | 0.396 m | 1.22 m |
| σ = 1 frame | 0.88 % | 0.398 m | 1.23 m |
| σ = 2 frames | 0.87 % | 0.397 m | 1.23 m |
| σ = 4 frames | 0.92 % | 0.412 m | 1.26 m |

- **Result:** 0.05 points fewer fast steps at the same position error. Not built in.
- **Reason:** anchoring via optical flow between two confirmed anchors already smooths. The rest sits in a few wrongly registered clips (SNGS-027 4.2 %, SNGS-022 2.9 %), which smoothing does not repair.

## High balls: detect and bridge flight phases (not built in)

Measured on the 12 bench clips, outputs of work package B (c38f6b436e).

- **The GT itself:** GSR also projects the flying ball onto the ground; for a high ball in front of the stand, the GT is at y = −675 m.
  - 20.5 % of GT ball frames count as flight (outside the pitch or faster than 34 m/s).
  - The pass GT hardly changes with flight cleaning (195 → 196 on 58 clips).
- **The pipeline:** 55 % of the false passes of B lie within 1 s of a GT flight phase, compared with 25 % of the correct ones.
  - Cause in the image: while the real ball is flying, the ball path picks a false detection on the ground next to the players that looks reachable.
- **Attempt 1, stage 2:** flight from ground speed (> 25/30/34 m/s) and distance to all players (> 2/3/5 m), then interpolate.
  - Precision 27.8–32.1 % against 29.3 %, recall 47.8–55.6 % against 52.2 %.
  - Noise: the ball path of B allows no steps above 38 m/s, so a flight appears as a false slow ground ball.
- **Attempt 2, stage 1, size of the ball box:**
  - The long box side mainly measures motion blur of fast ground passes, not height.
  - The short box side separates better: ground balls p50/p90 1.00/1.20 of the clip median, flying balls p50 1.49.
  - Candidates outside the pitch are advertising boards, hardly flying balls.
  - The detector finds the flying ball in only about 23 % of flight frames.
- **Results of attempt 2:**
  - a, discard everything in the flight window and bridge linearly: precision 26.3–30.4 %, recall 41.3–52.2 %, ball recall on the ground 56.9–64.7 % against 65.6 %.
  - b, in the flight window discard only candidates closer than 2.5 m to a player: precision 26.2–30.6 %, recall 45.7–52.2 %.
  - No variant raises precision above the noise (one pass ≈ 1.2 points); all cost recall.
- **Open:** check again with the retrained ball model. A flight flag in the data contract is only worthwhile once flight phases are detected reliably.
- **Attempt 3, with the retrained ball model (gsr46), 12 clips, offline:**
  - The new model sees 44 % of flight frames (previously about 23 %).
  - The short box side (rn > 1.5) separates flight from ground: 77 % of real flying balls against 1.6 % of real ground balls.
  - It does not separate flight from false detections: 40 % of the wrong candidates are also above the threshold.
  - Flight window as in attempt 2, 12 variants, against the ball path without a window (precision 42.0 %, recall 63.0 %, 29 hits, ball 66.2 %):
    - best variant precision 44.9 %, recall 67.4 % (31 hits), ball 64.8 %;
    - range of all variants: precision 39.7–44.9 %, recall 54–67 %.
  - Two more hits out of 46, picked from 12 variants on the same clips, are selection noise. Every variant costs 1 to 5 points of ball recall. The flight path against the interpolated GT does not get better (8–19 %).
  - Not built in. A new attempt is only worthwhile with a feature that recognises the flight over several frames (parabola in the image), instead of only via the box size in a single frame.

## Work package E: ball possession variants for the position playbook (not adopted)

- Chosen on train 4+6, checked on valid. Measured was the share of correct possession in frames where both pipeline and GT name a possessing team.
- "Change of possession only after two consecutive touches by the new team": 72.9 / 70.6 % instead of 81.3 / 81.7 % (radius 2.5 m, HOLD 1 s).
  - Reason: the GT, following the same rule, also changes on single touches. Filtering only shifts the change in the pipeline to a later point.
- Radius 1.5–3.5 m and HOLD 0.5–2 s:
  - No gain, only a trade-off between 80 and 85 % correct and 50 to 88 % coverage.
  - Game 3 stays at about 72 % in every variant.
- Script: `.cache/analysis/poss_sweep.py`.

## Grass mask τ = 25: known side effects (built in 2026-12-24)
- The mask is adopted (teams game 4 89.7 → 95.7 %, valid 95.4 → 95.7 %). Two rows get slightly worse; both are rated as not noticeable, but are listed here.
- **Goalkeeper team on valid 84.3 → 83.0 %** (−130 of about 10 520 matched frames):
  - −88 from SNGS-089. There the right goalkeeper is detected as an outfield player. With the old mask he happened to land in the correct team, now he falls to team −1 as an outlier.
  - The rest from SNGS-040 (−23), SNGS-082 (−18), SNGS-047 (−6); in the opposite direction SNGS-056 (+12).
  - On the train games the same row rises: game 4 94.4 → 98.9 %, game 6 78.6 → 83.2 %.
  - The actual cause is goalkeeper role recognition (72.6 % on valid), not the mask.
- **Passes game 6:** P 33.0 → 31.3 %, R 76.2 → 73.8 %, one hit fewer (32 → 31 of 42). Game 4 and valid gain. Ball and passes are flattered on 4+6.

## Work package E part 2: pass network and pass directions per team (one attempt, 2026-12-24)
- valid, pipeline 897cfdb4d6, abort rule fixed beforehand (ratio of error to true difference A against B; < 0.5 carries).
- Result:
  - Backward-pass share 0.44 and third-to-third pass network 0.48 narrowly "carry".
  - Forward 0.80, long 0.87, directions 0.86 weak; mean length 1.00 does not carry.
- 0 statements that can be substantiated, even in the GT. With 20–37 GT passes per team and game, the true differences are hardly above the noise.
- The third-to-third pass network mainly measures territory: the start third alone explains 0.32 of the 0.41 difference in the GT.
- Therefore no clustering of plays.

## Version 2: referee rule (one attempt, rejected 2026-12-25)

Created after the test measurement; measured on train and valid only. The test split was not touched for it.

- **Problem:** on valid, 21.1 % of matched referees carry a team colour (game 5: 41 %, SNGS-088: 68 %).
  - Cause: the detector calls the referee "player" in 87–94 % of frames. His referee share (6–11 %) stays below the minority threshold of 0.15 in `vote_roles`.
  - In `assign_teams`, 54–100 % of his features are colour outliers (team −1). The track majority of the few remaining rows then gives the whole track a team.
- **Rule:** a player track with ≥ 10 features, outlier share ≥ 0.3 and detector referee share ≥ 0.03 becomes a referee (branch `schiri`, commit 90756f9, key dd9069516e).
  - Thresholds searched offline on 16 train clips (games 4 and 6): referees with a team 14.4 → 5.3 %, goalkeeper team unchanged at 92.8 %, players as referees 0.56 → 0.58 %.
- **Quick test valid, 12 clips (passed):**
  - Referees with a team 30.3 → 12.0 %, role recognised 64.0 → 87.5 %.
  - All other rows equal except formation, 4.81 → 5.05 m, rated as noise.
- **Confirmation valid, 58 clips (failed):** `results/log.csv`, rows 2026-12-25T07:50:01 (version 1) and 2026-12-25T15:18:55 (version 2).

  | Row | Version 1 | Version 2 |
  |---|---|---|
  | Referee role recognised | 73.5 % | 89.6 % |
  | Referees with team 0/1 | 21.1 % | 9.3 % |
  | GS-HOTA | 14.2 % | 14.8 % |
  | Goalkeeper team, all | 69.0 % | 67.3 % |
  | Goalkeeper team, matched | 83.0 % | 80.9 % |
  | Players/goalkeepers as referee | 0.86 % | 1.06 % |
  | Teams incl. goalkeepers | 95.2 % | 95.1 % |
  | Pass recall | 59.1 % | 58.4 % (1 of 154) |

- **Why rejected:** the rule also turns goalkeepers into referees. Goalkeepers also wear an outlier colour, and 3 % "referee" from the detector is enough.
  - The loss of 218 correct goalkeeper rows lies entirely in three clips from game 5: SNGS-093 (193 → 107), SNGS-084 (130 → 51), SNGS-096 (107 → 54).
  - In each of them, the goalkeeper track that the pipeline carries as an outfield player is converted. The same happens in SNGS-092, without consequence for the metric.
  - Of 5168 converted rows, 4330 are real referees, 299 goalkeepers, 296 outfield players and 243 without a GT match (cross-check from the review).
  - This is systematic, not noise. The requirement "no other row noticeably worse" is not met. The review (work package R) also rejected it.
- **Why train did not show this:** in the 16 train clips, no goalkeeper met both conditions at the same time.
- **For a later attempt:** exclude goalkeeper tracks, for example via the detector share "goalkeeper" or the position near the goal.
  - The idea comes from valid errors. Criterion and threshold therefore to be searched on train only, with more clips.
- Scripts: `.cache/analysis/ref_audit.py`, `ref_trace.py`, `ref_why.py`, `ref_sim.py`, `form_pairs.py`, `form_vs_gt.py`.

## Version 3: referee rule with goalkeeper exception (second and last attempt, rejected 2026-12-26)

Created after the test measurement; measured on train and valid only. The test split was not touched for it. The referee is left as it is; there will be no further attempt.

- **Rule:** as version 2, but a track does not become a referee if the detector calls it "goalkeeper" in at least 3 % of frames or its median x lies at most 20 m in front of a goal line (branch `schiri2`, commit 4d20277, key 27facb0d8a).
  - Further thresholds: outlier share ≥ 0.7, detector referee share ≥ 0.02, ≥ 10 features.
  - Searched offline on all 57 train clips (games 4, 6, 9), 1176 settings. Tolerance 0.05 percentage points for goalkeeper team, players as referees and teams (fixed beforehand).
  - train: referees with a team 19.0 → 12.2 %, role 78.2 → 87.6 %, goalkeeper team unchanged, players as referees +52 rows (5.267 → 5.285 %).
- **Confirmation valid, 58 clips, without quick test (failed):** `results/log.csv`, rows 2026-12-25T07:50:01 (version 1) and 2026-12-26T00:40:30 (version 3); per clip `results/per_clip_valid_27facb0d8a.csv`.

  | Row | Version 1 | Version 2 | Version 3 | Condition |
  |---|---|---|---|---|
  | Referees with team 0/1 | 21.13 % | 9.33 % | 11.96 % | ≤ 16.13 %: met |
  | Referee role recognised | 73.47 % | 89.62 % | 87.61 % | ≥ 78.47 %: met |
  | Goalkeeper team, all | 68.99 % | 67.26 % | 68.31 % | ≥ 68.94 %: **missed** |
  | Goalkeeper team, matched | 83.00 % | 80.93 % | 82.19 % | ≥ 82.95 %: **missed** |
  | Players/goalkeepers as referee | 0.86 % | 1.06 % | 0.94 % | ≤ 0.91 %: **missed** |
  | GS-HOTA | 14.23 % | 14.76 % | 14.70 % | |
  | Teams | 95.70 % | 95.63 % | 95.67 % | |
  | Pass recall | 59.09 % | 58.44 % | 59.09 % | |
  | Formation half 1 vs 2 | 4.36 m | 4.19 m | 4.17 m | |

- **Why it failed:**
  - The goalkeeper exception keeps out two of the three goalkeepers from game 5 (SNGS-084, SNGS-096), not the third.
  - The entire goalkeeper loss (86 rows, 8737 → 8651 correct) lies in SNGS-093, track 0_59, frames 400–570. The track's median is at x = 78 m, that is 27 m in front of the goal, and the detector calls it "goalkeeper" in less than 3 % of frames. Neither of the two exceptions applies.
  - "Players as referees" rises by 239 rows: the same 86 in SNGS-093, 76 in SNGS-034, the rest spread over 9 clips. On train it was only 52 rows.
  - The referee rows get clearly better, but the condition fixed beforehand for goalkeepers and the cross-check is not met. Therefore no review and no merge.
- **Lesson:** a goalkeeper who stands far in front of his goal and is carried by the detector as an outfield player cannot be separated from the referee by colour, detector shares and position. A solution would need a different feature (for example a separate shirt cluster for each goalkeeper or a retrained role classifier).
- Scripts: `.cache/analysis/ref_sim2.py`, `ref_trace.py`; grid result `.cache/analysis/ref_sim2_train_train57.csv`.
