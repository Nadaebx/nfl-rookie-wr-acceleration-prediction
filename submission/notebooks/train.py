"""Train and evaluate the Phase 1 WR acceleration models.

Target (primary): player mean post-snap acceleration minus the mean of his
rookie draft class (yd/s^2).  In cross-validation the class means are computed
from the TRAINING players only and applied to the test players; draft_year is
used only to adjust the outcome, never as a predictor.

A sensitivity run repeats CV with the adjusted target divided by the training
players' class standard deviation and reports it separately.

Run from the submission folder:
    python notebooks/train.py
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
import pyarrow
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("CACHE_DIR", BASE_DIR / "cache"))
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5
N_REPEATS = 20
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
MIN_PLAYS = 5
ADD_BACK_CLASS = 2025  # class mean added back by the API so the app shows yd/s^2

CONVENTIONAL_FEATURES = [
    "combine_height",
    "combine_weight",
    "arm_length",
    "hand_size",
    "forty",
    "ten_yd_split",
    "vertical",
    "broad_jump",
    "three_cone",
    "short_shuttle",
]
TRACKING_FEATURES = ["peak_speed", "a_p95", "t_to_90pct_peak"]
ALL_FEATURES = CONVENTIONAL_FEATURES + TRACKING_FEATURES
TARGET_UNADJUSTED = "target_unadjusted"
TARGET = "target"  # adjusted = unadjusted - rookie class mean

MODEL_SPECS = {
    "ridge_conventional": {
        "features": CONVENTIONAL_FEATURES,
        "kind": "ridge",
    },
    "ridge_tracking": {
        "features": ALL_FEATURES,
        "kind": "ridge",
    },
}
MODEL_ORDER = list(MODEL_SPECS)


def _print_title(text: str) -> None:
    print(f"\n=== {text} ===", flush=True)


def make_pipeline(alpha: float, features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def json_number(value: float | None) -> float | None:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return None
    return float(value)


def cpu_name() -> str:
    name = platform.processor() or platform.machine()
    return name or "unknown"


def gpu_name() -> str:
    # This machine is CPU-only; no GPU is available or used.
    return "None (CPU only)"


def class_means_from_training(
    df: pd.DataFrame, train_idx: np.ndarray
) -> dict[int, float]:
    """Mean of the unadjusted target per draft_year, training players only."""
    train = df.iloc[train_idx]
    return train.groupby("draft_year")[TARGET_UNADJUSTED].mean().to_dict()


def class_stds_from_training(
    df: pd.DataFrame, train_idx: np.ndarray
) -> dict[int, float]:
    train = df.iloc[train_idx]
    return train.groupby("draft_year")[TARGET_UNADJUSTED].std().to_dict()


def adjust_targets(
    df: pd.DataFrame, idx: np.ndarray, class_means: dict[int, float]
) -> np.ndarray:
    sub = df.iloc[idx]
    means = sub["draft_year"].map(class_means)
    return (sub[TARGET_UNADJUSTED].to_numpy(dtype=float) - means.to_numpy(dtype=float))


def main() -> int:
    started = time.perf_counter()
    _print_title("Load eligible players")
    table_path = CACHE_DIR / "wr_model_table.parquet"
    if not table_path.exists():
        print(f"Missing {table_path}. Run notebooks/data_prep.py first.", flush=True)
        return 2
    df = pd.read_parquet(table_path)
    df = df.loc[df["n_plays"] >= MIN_PLAYS].reset_index(drop=True)
    if df.empty:
        print("No eligible players.", file=__import__("sys").stderr)
        return 2
    print(f"  eligible players: {len(df)}")
    print(f"  with both feature blocks: {int(df['has_both_blocks'].sum())}")
    print(f"  complete all {len(ALL_FEATURES)} features: "
          f"{int(df['complete_all_features'].sum())}")
    print(f"  draft years: {sorted(df['draft_year'].dropna().unique())}")

    n = len(df)
    y_unadj = df[TARGET_UNADJUSTED].to_numpy(dtype=float)

    _print_title("Cross-validation design")
    print(f"  outer: {N_SPLITS}-fold repeated {N_REPEATS} times, seed {SEED}")
    print(f"  inner: 5-fold CV on each training fold, alpha grid {ALPHAS}")
    print("  target: player mean - training rookie class mean (yd/s^2)")
    print("  baseline: training mean of the player's rookie class")
    print("  preprocessing fitted inside each training fold only.")

    splits = list(
        RepeatedKFold(
            n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED
        ).split(df)
    )

    # Out-of-fold predictions (adjusted units), averaged over repeats per player.
    oof_adj: dict[str, np.ndarray] = {
        name: np.zeros(n, dtype=float) for name in MODEL_ORDER
    }
    oof_count: dict[str, np.ndarray] = {
        name: np.zeros(n, dtype=int) for name in MODEL_ORDER
    }

    # Per-repeat metrics for the table.
    repeat_rows: list[dict] = []
    sensitivity_rows: list[dict] = []
    outer_alphas: dict[str, list[float]] = {name: [] for name in MODEL_ORDER}

    for fold_index, (train_idx, test_idx) in enumerate(splits):
        repeat = fold_index // N_SPLITS

        class_means = class_means_from_training(df, train_idx)
        class_stds = class_stds_from_training(df, train_idx)

        # ---------- baseline: training class mean (adjusted units = 0) ----------
        y_test_adj = adjust_targets(df, test_idx, class_means)
        baseline_pred = np.zeros_like(y_test_adj)
        bm = metrics(y_test_adj, baseline_pred)
        repeat_rows.append(
            {
                "model": "class_mean_baseline",
                "repeat": repeat,
                **bm,
            }
        )

        # ---------- scaled sensitivity target (adjusted / class std) ----------
        sens_scale = {}
        for cls, stdv in class_stds.items():
            sens_scale[cls] = stdv if (stdv is not None and np.isfinite(stdv) and stdv > 0) else 1.0
        y_test_sens = y_test_adj.copy()
        for cls, scale in sens_scale.items():
            mask = df.iloc[test_idx]["draft_year"].eq(cls)
            y_test_sens[mask] = y_test_sens[mask] / scale

        for name, spec in MODEL_SPECS.items():
            features = spec["features"]
            X_train = df.iloc[train_idx][features]
            X_test = df.iloc[test_idx][features]

            # adjusted-target fit
            y_train_adj = adjust_targets(df, train_idx, class_means)
            inner_cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
            search = GridSearchCV(
                make_pipeline(1.0, features),
                param_grid={"ridge__alpha": ALPHAS},
                cv=inner_cv,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
                refit=True,
            )
            search.fit(X_train, y_train_adj)
            alpha = float(search.best_params_["ridge__alpha"])
            outer_alphas[name].append(alpha)
            pred_adj = search.best_estimator_.predict(X_test)
            oof_adj[name][test_idx] += pred_adj
            oof_count[name][test_idx] += 1
            m = metrics(y_test_adj, pred_adj)
            repeat_rows.append(
                {
                    "model": name,
                    "repeat": repeat,
                    **m,
                }
            )

            # scaled sensitivity fit
            y_train_sens = y_train_adj.copy()
            for cls, scale in sens_scale.items():
                mask = df.iloc[train_idx]["draft_year"].eq(cls)
                y_train_sens[mask] = y_train_sens[mask] / scale
            search_sens = GridSearchCV(
                make_pipeline(1.0, features),
                param_grid={"ridge__alpha": ALPHAS},
                cv=inner_cv,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
                refit=True,
            )
            search_sens.fit(X_train, y_train_sens)
            pred_sens = search_sens.best_estimator_.predict(X_test)
            m_sens = metrics(y_test_sens, pred_sens)
            sensitivity_rows.append(
                {
                    "model": name,
                    "repeat": repeat,
                    "alpha": float(search_sens.best_params_["ridge__alpha"]),
                    **m_sens,
                }
            )

    # Average OOF over repeats for the players predicted.
    oof_mean_adj: dict[str, np.ndarray] = {}
    for name in MODEL_ORDER:
        with np.errstate(invalid="ignore", divide="ignore"):
            oof_mean_adj[name] = np.where(
                oof_count[name] > 0, oof_adj[name] / np.where(oof_count[name] > 0, oof_count[name], 1),
                np.nan,
            )

    _print_title("Cross-validation results (adjusted target, training class means only)")
    summary: list[dict] = []
    for name in ["class_mean_baseline"] + MODEL_ORDER:
        rep = [r for r in repeat_rows if r["model"] == name]
        maes = [r["MAE"] for r in rep]
        rmses = [r["RMSE"] for r in rep]
        r2s = [r["R2"] for r in rep]
        summary.append(
            {
                "model": name,
                "n_players": n,
                "n_repeats": N_REPEATS,
                "MAE_mean": float(np.mean(maes)),
                "MAE_std": float(np.std(maes, ddof=1)),
                "RMSE_mean": float(np.mean(rmses)),
                "RMSE_std": float(np.std(rmses, ddof=1)),
                "R2_mean": float(np.mean(r2s)),
                "R2_std": float(np.std(r2s, ddof=1)),
            }
        )
    results = pd.DataFrame(summary)
    results.to_csv(MODELS_DIR / "cv_results.csv", index=False)
    print(results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    baseline_row = results[results.model.eq("class_mean_baseline")].iloc[0]
    baseline_mae = float(baseline_row["MAE_mean"])
    print("\n=== Comparison vs class-mean baseline ===")
    for _, row in results[results.model.str.startswith("ridge_")].iterrows():
        better = row["MAE_mean"] < baseline_mae
        print(
            f"  {row['model']}: MAE {row['MAE_mean']:.4f} vs baseline {baseline_mae:.4f} "
            f"({'beats baseline' if better else 'does not beat baseline'})"
        )

    _print_title("Sensitivity check: target divided by training class std")
    sens_summary: list[dict] = []
    for name in MODEL_ORDER:
        rep = [r for r in sensitivity_rows if r["model"] == name]
        maes = [r["MAE"] for r in rep]
        rmses = [r["RMSE"] for r in rep]
        r2s = [r["R2"] for r in rep]
        sens_summary.append(
            {
                "model": name,
                "n_players": n,
                "n_repeats": N_REPEATS,
                "MAE_mean": float(np.mean(maes)),
                "MAE_std": float(np.std(maes, ddof=1)),
                "RMSE_mean": float(np.mean(rmses)),
                "RMSE_std": float(np.std(rmses, ddof=1)),
                "R2_mean": float(np.mean(r2s)),
                "R2_std": float(np.std(r2s, ddof=1)),
            }
        )
    sens_results = pd.DataFrame(sens_summary)
    print(sens_results.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    _print_title("Final pipelines on all eligible players")
    # Overall class means from all eligible players (stored in the cache).
    overall_means = df.groupby("draft_year")[TARGET_UNADJUSTED].mean().to_dict()
    overall_stds = df.groupby("draft_year")[TARGET_UNADJUSTED].std().to_dict()
    # Re-verify the stored `target` column equals unadjusted - overall class mean.
    check = (df[TARGET_UNADJUSTED] - df["draft_year"].map(overall_means)) - df[TARGET]
    print(f"  max |stored target - recomputed adjusted target|: {float(check.abs().max()):.6f}")

    final_alphas = {
        name: float(np.median(outer_alphas[name])) for name in MODEL_ORDER
    }
    print(f"  chosen alpha (median of outer-fold choices): {final_alphas}")
    fitted: dict[str, Pipeline] = {}
    for name, spec in MODEL_SPECS.items():
        pipe = make_pipeline(final_alphas[name], spec["features"])
        pipe.fit(df[spec["features"]], df[TARGET])
        fitted[name] = pipe
        path = MODELS_DIR / f"model_{name.replace('ridge_', '')}.joblib"
        joblib.dump(pipe, path)
        print(f"  saved {path} ({path.stat().st_size / 1024:.1f} KB)")

    _print_title("Out-of-fold predictions for sample prospects")
    # Pick 5 samples across ALL three draft classes, with low/middle/high
    # adjusted-target values within each class.
    samples: list = []
    for cls in sorted(df["draft_year"].dropna().unique()):
        sub = df[df["draft_year"].eq(cls)].sort_values(TARGET)
        if sub.empty:
            continue
        n_cls = len(sub)
        picks_idx = sorted({0, n_cls // 2, n_cls - 1})
        for i in picks_idx:
            samples.append(sub.iloc[i])
    # Ensure all three classes are represented and keep exactly 5:
    # low & mid from 2023, mid & high from 2024, mid from 2025.
    by_class: dict[int, list] = {}
    for row in samples:
        by_class.setdefault(int(row["draft_year"]), []).append(row)
    chosen: list = []
    classes = sorted(by_class)
    # low & mid from the first class
    chosen.extend(by_class[classes[0]][:2])
    # mid & high from the second class
    chosen.extend(by_class[classes[1]][1:3])
    # mid from the third class
    if len(classes) >= 3:
        chosen.append(by_class[classes[2]][1])
    samples = chosen[:5]
    print(f"  selected {len(samples)} samples across classes "
          f"{sorted(set(int(s['draft_year']) for s in samples))}")

    sample_list: list[dict] = []
    for row in samples:
        idx = int(row.name)
        tracking_complete = bool(
            np.isfinite(df.loc[idx, TRACKING_FEATURES].to_numpy(dtype=float)).all()
        )
        model_key = "ridge_tracking" if tracking_complete else "ridge_conventional"
        sample_list.append(
            {
                "nfl_id": int(row["nfl_id"]),
                "display_name": row["display_name"],
                "draft_year": int(row["draft_year"]),
                "n_plays": int(row["n_plays"]),
                "actual_outcome_unadjusted": float(row[TARGET_UNADJUSTED]),
                "actual_outcome_adjusted": float(row[TARGET]),
                "class_mean": float(row["class_mean"]),
                "model_used_for_oof": model_key,
                "oof_prediction_adjusted": float(oof_mean_adj[model_key][idx]),
                "features": {
                    feature: (
                        None if pd.isna(row[feature]) else float(row[feature])
                    )
                    for feature in ALL_FEATURES
                },
            }
        )
    sample_doc = {
        "note": (
            "OOF predictions are averages of 20 repeated 5-fold CV predictions made "
            "while that player was in the test fold (never in-sample). Targets are "
            "adjusted (player mean - training rookie class mean). The API adds the "
            "2025 class mean back so the app shows yd/s^2."
        ),
        "add_back_class": ADD_BACK_CLASS,
        "class_means": {int(k): float(v) for k, v in overall_means.items()},
        "class_stds": {int(k): float(v) for k, v in overall_stds.items()},
        "samples": sample_list,
    }
    with open(MODELS_DIR / "sample_prospects.json", "w", encoding="utf-8") as fh:
        json.dump(sample_doc, fh, indent=2)
    print(f"  wrote {MODELS_DIR / 'sample_prospects.json'} with {len(sample_list)} samples")
    for s in sample_list:
        print(
            f"  {s['display_name']} ({s['nfl_id']}, class {s['draft_year']}): "
            f"actual_adj {s['actual_outcome_adjusted']:.4f}, "
            f"OOF {s['model_used_for_oof']} {s['oof_prediction_adjusted']:.4f}"
        )

    _print_title("Insights")
    # Ridge coefficients (standardized scale) from final pipelines.
    coef_rows: list[dict] = []
    for name, spec in MODEL_SPECS.items():
        pipe = fitted[name]
        ridge = pipe.named_steps["ridge"]
        scaler = pipe.named_steps["scaler"]
        for feature, coef, scale in zip(
            spec["features"], ridge.coef_, scaler.scale_
        ):
            coef_rows.append(
                {
                    "model": name,
                    "feature": feature,
                    "coef_standardized": float(coef),
                    "coef_original_scale": float(coef / scale) if scale else None,
                }
            )
    coef_df = pd.DataFrame(coef_rows)

    # WR mean and percentiles for each measurement (eligible players, non-null).
    meas_rows: list[dict] = []
    for feature in ALL_FEATURES:
        vals = df[feature].dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            continue
        meas_rows.append(
            {
                "feature": feature,
                "n": int(len(vals)),
                "mean": float(np.mean(vals)),
                "p5": float(np.percentile(vals, 5)),
                "p25": float(np.percentile(vals, 25)),
                "p50": float(np.percentile(vals, 50)),
                "p75": float(np.percentile(vals, 75)),
                "p95": float(np.percentile(vals, 95)),
            }
        )
    meas_df = pd.DataFrame(meas_rows)

    # Target histogram (adjusted).
    hist_counts, hist_edges = np.histogram(df[TARGET].dropna(), bins=12)
    hist = [
        {
            "bin_left": float(hist_edges[i]),
            "bin_right": float(hist_edges[i + 1]),
            "count": int(hist_counts[i]),
        }
        for i in range(len(hist_counts))
    ]

    # OOF actual vs predicted per model (adjusted units).
    oof_payload: dict[str, list[dict]] = {}
    for name in MODEL_ORDER:
        valid = ~np.isnan(oof_mean_adj[name])
        oof_payload[name] = [
            {
                "nfl_id": int(df.iloc[i]["nfl_id"]),
                "actual_adjusted": float(df.iloc[i][TARGET]),
                "predicted_adjusted": float(oof_mean_adj[name][i]),
                "draft_year": int(df.iloc[i]["draft_year"]),
            }
            for i in np.where(valid)[0]
        ]

    insights = {
        "target_histogram": hist,
        "target_note": (
            "Adjusted target = player mean post-snap acceleration - rookie class mean (yd/s^2)."
        ),
        "cv_results": results.to_dict(orient="records"),
        "sensitivity_cv_results": sens_results.to_dict(orient="records"),
        "baseline_model": "class_mean_baseline",
        "ridge_coefficients": coef_df.to_dict(orient="records"),
        "measurement_percentiles": meas_df.to_dict(orient="records"),
        "oof_actual_vs_predicted": oof_payload,
        "n_players": int(n),
        "class_means": {int(k): float(v) for k, v in overall_means.items()},
        "class_stds": {int(k): float(v) for k, v in overall_stds.items()},
    }
    with open(MODELS_DIR / "insights.json", "w", encoding="utf-8") as fh:
        json.dump(insights, fh, indent=2)
    print(f"  wrote {MODELS_DIR / 'insights.json'}")

    _print_title("Metadata")
    training_min = {}
    training_max = {}
    for feature in ALL_FEATURES:
        values = df[feature].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        training_min[feature] = json_number(float(np.min(values)) if len(values) else None)
        training_max[feature] = json_number(float(np.max(values)) if len(values) else None)

    metadata = {
        "task": "Phase 1: predict rookie WR post-snap acceleration (adjusted for rookie class mean)",
        "population_note": (
            "The 510 supplied players were drafted or signed; results do not apply "
            "to all Combine prospects."
        ),
        "season_shift_note": (
            "Season-level measurement shift, cause unknown: the 2023 tracking season "
            "reads acceleration higher than 2024/2025, inflating the 2023 draft "
            "class's rookie target. The target is adjusted per rookie class so "
            "seasons are not mixed; draft_year is never a predictor."
        ),
        "eligible_rule": f"n_plays >= {MIN_PLAYS}",
        "player_count": int(n),
        "n_with_both_feature_blocks": int(df["has_both_blocks"].sum()),
        "n_complete_all_features": int(df["complete_all_features"].sum()),
        "target": {
            "column": TARGET,
            "unit": "yd/s^2",
            "window_seconds": 1.5,
            "min_frames": 14,
            "definition": (
                "player mean of per-play max acceleration in [snap, snap+1.5s], "
                "minus the mean of his rookie draft class"
            ),
        },
        "feature_order": {
            "conventional": CONVENTIONAL_FEATURES,
            "tracking": TRACKING_FEATURES,
            "combined": ALL_FEATURES,
        },
        "training_min": training_min,
        "training_max": training_max,
        "cv_mae": {row["model"]: float(row["MAE_mean"]) for _, row in results.iterrows()},
        "cv_metrics": {
            row["model"]: {
                "MAE_mean": float(row["MAE_mean"]),
                "MAE_std": float(row["MAE_std"]),
                "RMSE_mean": float(row["RMSE_mean"]),
                "RMSE_std": float(row["RMSE_std"]),
                "R2_mean": float(row["R2_mean"]),
                "R2_std": float(row["R2_std"]),
            }
            for _, row in results.iterrows()
        },
        "sensitivity_cv_mae": {
            row["model"]: float(row["MAE_mean"]) for _, row in sens_results.iterrows()
        },
        "chosen_alpha": final_alphas,
        "outer_fold_alphas": {
            name: [float(a) for a in values] for name, values in outer_alphas.items()
        },
        "alpha_grid": [float(a) for a in ALPHAS],
        "add_back_class": ADD_BACK_CLASS,
        "class_means": {int(k): float(v) for k, v in overall_means.items()},
        "class_stds": {int(k): float(v) for k, v in overall_stds.items()},
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "joblib": joblib.__version__,
            "pyarrow": pyarrow.__version__,
            "psutil": psutil.__version__,
            "fastapi": "0.168.0",
            "uvicorn": "0.56.0",
            "streamlit": "1.68.0",
        },
        "cpu": {
            "name": cpu_name(),
            "count": os.cpu_count(),
        },
        "gpu": gpu_name(),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "training_time_seconds": round(time.perf_counter() - started, 2),
        "notes": [
            "The 510 supplied players were drafted or signed; results do not apply "
            "to all Combine prospects.",
            "The tracking features come from FORTY_YARD_DASH player clips and are "
            "median-across-attempts; many combine clips start with the player "
            "already moving, so they are not pure start-reaction measures.",
            "Only 18 of 76 players have complete values for all 13 features; the "
            "pipeline uses median imputation with missing indicators.",
            "New results are compared only with the new class-mean baseline, not "
            "with any earlier MAE.",
        ],
    }
    with open(MODELS_DIR / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2)
    print(f"  wrote {MODELS_DIR / 'metadata.json'}")
    print(f"  training time: {metadata['training_time_seconds']:.2f} s")
    print(f"  CPU: {metadata['cpu']['name']} ({metadata['cpu']['count']} cores); "
          f"GPU: {metadata['gpu']}; RAM: {metadata['ram_gb']} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())