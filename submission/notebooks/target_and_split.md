# Target & split documentation (Phase 1)

## Question
From pre-draft NFL Combine data, can we predict how hard a rookie wide receiver
accelerates right after the snap? Outcome = mean per-player maximum acceleration
(yd/s^2) over eligible rookie-season plays, adjusted for the player's rookie
draft class.

## Population
- All supplied prospects in players.csv: 510. These players were drafted or
  signed; results do not apply to all Combine prospects.
- Combine position == WR (combine_results.combine_position): 107. (One of these
  is labeled TE in players.nfl_position; the Combine listing is used.)
- Regular-season games of the player's rookie season only (games.season ==
  player's draft_year and games.season_type == "REG").
- Eligible play: route_ran is not null, route != SCREEN, and the player was not
  in motion at the snap. in_motion_at_ball_snap is coded True/False/missing;
  missing values are kept (not treated as in motion).
- Per play: take the maximum of column `a` over frames from snap to snap + 1.5 s.
  Require at least 14 frames in the window.
- Per player: n_plays, mean of play outcomes (unadjusted target), variance.
- Eligible players: n_plays >= 5.

## Season-level measurement shift (cause unknown)
Diagnosis (notebooks/diagnose.py) found the 2023 tracking season reads
acceleration higher than 2024/2025, inflating the 2023 draft class's rookie
target. The same 2023-class WRs measure ~4.91 yd/s^2 in their rookie year but
only ~4.05-4.11 in 2024/2025, while 2024-class rookies measure 4.15 (not 4.91).
This is a season-of-measurement effect, not a genuine rookie effect. Cause is
unknown; it is not asserted to be a calibration error.

## Target adjustment
Primary target (in cache/wr_model_table.parquet and used by train.py):
    target = player mean - mean of his rookie draft class (yd/s^2)
In cross-validation, class means are computed from TRAINING players only and
applied to test players. draft_year is used only to adjust the outcome, never as
a predictor. The unadjusted column (target_unadjusted) is kept for reference.
The API adds the 2025 class mean back so the app still shows yd/s^2.

Rookie class means (eligible players, >= 5 plays):
- 2023: mean 4.9242, std 0.2670, n=30
- 2024: mean 4.1599, std 0.1390, n=27
- 2025: mean 4.1885, std 0.1841, n=23

Adjusted target: mean approx -0.01, std 0.19, range -0.64 to 0.47 yd/s^2.

## Combine tracking features (by draft_year)
FORTY_YARD_DASH player rows, median across attempts:
- peak_speed: 2023=11.05, 2024=11.07, 2025=11.09 yd/s (no clear class shift)
- a_p95: 2023=5.87, 2024=5.86, 2025=5.30 yd/s^2
- t_to_90pct_peak: 2023=2.75, 2024=2.68, 2025=2.84 s
peak_speed shows no clear shift; the target adjustment is driven by the game
tracking outcome, not the combine tracking features.

Limitation: combine clips often start with the player already moving —
677 of 793 attempts (85.4%) begin above 0.5 yd/s, median first-frame speed
0.63 yd/s. So peak speed and time-to-90%-of-peak are not pure start-reaction
measures, and t_to_90pct_peak is measured from clip start, not from the snap.

## Filters applied
- Exclude SCREEN routes.
- Keep non-in-motion at snap (missing kept).
- Require >= 14 frames in the [snap, snap + 1.5 s] window.
- Snap time computed from the event column ("ball_snap" or "snap_direct"), not
  the phase logic in etl.py.
- 6 eligible player-plays had no snap event and were excluded.

## Counts (player-count funnel)
| Stage | Count |
|---|---:|
| All prospects | 510 |
| combine_position == WR | 107 |
| WR with rookie-season game tracking (>= 1 eligible play) | 80 |
| WR with >= 5 eligible plays | 76 |
| WR with >= 5 plays and both feature blocks | 68 |
| Complete values for all 13 features | 18 |

Why 27 of 107 WRs have no outcome: all 27 have no rookie-season REG play at
all (inactive/injured/not on roster in rookie year). 0 have rookie plays but no
qualifying outcome; 0 affected by missing snap events.

Plays per eligible player (>= 5 plays): min 6, median 190, max 529.
Eligible plays retained (>= 14 frames): 15,403 across 80 players.

## Split
- One row per player, so no player appears in both train and test.
- 5-fold CV repeated 20 times, fixed seed 42 (100 outer folds).
- Alpha chosen by an inner 5-fold CV on the training fold only (grid
  [0.01, 0.1, 1, 10, 100, 1000, 10000]), scoring neg MAE.
- All preprocessing (median imputer + missing indicator, standard scaler) is
  fitted inside each training fold.
- Class-mean baseline included: predicts each test player's training rookie
  class mean (adjusted target = 0).

## Results (models/cv_results.csv)
| Model | MAE mean | MAE std | RMSE mean | R2 mean |
|---|---:|---:|---:|---:|
| class-mean baseline | 0.1491 | 0.0275 | 0.1938 | -0.1085 |
| Ridge, conventional features | 0.1536 | 0.0270 | 0.1970 | -0.1546 |
| Ridge, conventional + tracking | 0.1529 | 0.0284 | 0.1970 | -0.1527 |

Ridge does not beat the class-mean baseline (reported plainly; no further
tuning). Results are compared only with the new class-mean baseline, not with
any earlier MAE. Final pipelines are saved as one joblib file each
(alpha: conventional 10000, tracking 1000).

Sensitivity check (target divided by training class std):
| Model | MAE mean | MAE std |
|---|---:|---:|
| Ridge, conventional | 0.8797 | 0.2129 |
| Ridge, conventional + tracking | 0.8736 | 0.2147 |

## File inventory (submission/)
- notebooks/data_prep.py — builds cache/wr_play_outcomes.parquet and
  cache/wr_model_table.parquet (includes target_unadjusted, target, class_mean,
  class_std). Prints the funnel, plays-per-player, target distribution.
- notebooks/train.py — nested CV, saves models/, cv_results.csv,
  metadata.json, sample_prospects.json, insights.json.
- notebooks/diagnose.py — target season-shift diagnosis.
- models/model_conventional.joblib, model_tracking.joblib — single joblib
  pipelines fitted on all 76 eligible players (adjusted target).
- models/metadata.json — feature order, training min/max per feature, CV MAE
  per model, sensitivity CV, player count, library versions, CPU, GPU, RAM,
  training time, class means/stds, alpha grid.
- models/sample_prospects.json — 5 eligible players (all 3 draft classes,
  low/mid/high) with features, actual outcome, class mean, and out-of-fold
  predictions (never in-sample).
- models/cv_results.csv, models/insights.json — results and aggregates.
- app/backend/main.py — FastAPI: /health, /insights, /samples, /predict.
  Adds the 2025 class mean back so predictions are in yd/s^2.
- app/frontend/app.py — Streamlit: calls the API only. Tabs: Predict,
  Model insights. Altair charts.
- .streamlit/config.toml — formal light theme.
- notebooks/target_and_split.md — this file.
- README.md — install and run commands.

## Assumptions / surprises
- The adjusted target is narrowly distributed, so the class-mean baseline is
  strong; Ridge cannot beat it.
- Only 18 of 76 eligible players have complete values for all 13 features
  (three_cone and short_shuttle most missing); the pipeline uses median
  imputation with missing indicators as specified.
- route_ran is only recorded on pass plays; most player-play rows lack it.
- The 510 supplied players were drafted or signed; results do not generalize to
  all Combine prospects.

## Phase 2 reliability and model comparison

- Reliability uses the same 76 eligible players and class-centered play outcomes.
  ICC(1,1) is one-way random-effects with unequal counts; split-half averages
  Pearson correlation over 200 random halves, with player bootstrap (2,000).
- Same 100 repeated outer folds and same alpha grid as Phase 1. Inner tuning
  uses five seeded folds; class means and variance parameters are fitted again
  on each inner training fold (stricter than Phase 1's outer-fold centering
  during inner tuning). Test targets are never shrunk.
- A: ordinary Ridge; B: count-weighted; C: conventional shrinkage;
  D: precision-weighted. All weights mean one. Pooled within-player variance
  is degrees-of-freedom weighted, and between-player variance is adjusted by
  the mean sampling variance. The positive floor is 1e-8.
- MAE/RMSE/R² are averaged across outer folds, consistent with Phase 1.
  Paired MAE differences and bootstrap CIs average absolute error across
  repeats per player first. High-play MAE uses players at or above the
  overall median play count for descriptive reporting only (not fitting).
- No confidence interval for B/C/D vs A excluded zero in its favor;
  deployed Phase 1 files were retained.
