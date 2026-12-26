"""Build the WR movement dataset for Phase 1.

Population
----------
Combine recruits listed as WR in combine_results.csv.  The outcome is the
maximum acceleration (a, yd/s^2) observed in the 1.5 s after the snap, for
eligible rookie-season regular-season passes where the player ran a non-screen
route and was not in motion at the snap.  Missing in_motion values are kept.

The script streams every game_tracking_*.csv in chunks and never loads a whole
file.  It writes:
    cache/wr_play_outcomes.parquet   one row per eligible play
    cache/wr_model_table.parquet     one row per eligible player, with features

Run from the submission folder:
    python notebooks/data_prep.py

Set DATA_DIR to override the dataset location.  CACHE_DIR overrides the
output cache folder (default: <submission>/cache).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ["DATA_DIR"]) if "DATA_DIR" in os.environ else None
BASE_DIR = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.environ.get("CACHE_DIR", BASE_DIR / "cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

SNAP_EVENTS = {"ball_snap", "snap_direct"}
WINDOW_SECONDS = 1.5
MIN_FRAMES = 14
MIN_PLAYS = 5
CHUNK_ROWS = 1_000_000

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

TRACKING_DTYPES = {
    "nfl_id": "int32",
    "attempt": "int16",
    "s": "float32",
    "a": "float32",
}


def _print_title(text: str) -> None:
    print(f"\n=== {text} ===", flush=True)


def _read_tracking_chunks(path: Path, usecols: list[str], dtypes: dict | None = None):
    """Yield chunks from a tracking CSV without loading the whole file."""
    reader = pd.read_csv(
        path,
        usecols=usecols,
        chunksize=CHUNK_ROWS,
        dtype=dtypes,
        low_memory=False,
    )
    for chunk in reader:
        yield chunk


def extract_snap_times(data_dir: Path) -> pd.DataFrame:
    """First pass: earliest snap event per (game_id, play_id)."""
    parts: list[pd.DataFrame] = []
    for path in sorted(data_dir.glob("game_tracking_*.csv")):
        print(f"  snap pass: {path.name}", flush=True)
        for chunk in _read_tracking_chunks(
            path,
            ["game_id", "play_id", "time", "event"],
            {"game_id": "int64", "play_id": "int16", "event": "string"},
        ):
            mask = chunk["event"].isin(SNAP_EVENTS)
            if not mask.any():
                continue
            sub = chunk.loc[mask, ["game_id", "play_id", "time"]].copy()
            sub["time"] = pd.to_datetime(sub["time"], format="ISO8601", errors="coerce")
            parts.append(sub)

    if not parts:
        return pd.DataFrame(columns=["game_id", "play_id", "snap_time"])

    snaps = (
        pd.concat(parts, ignore_index=True)
        .groupby(["game_id", "play_id"], as_index=False)["time"]
        .min()
        .rename(columns={"time": "snap_time"})
    )
    return snaps


def compute_play_outcomes(
    data_dir: Path, lookup: pd.DataFrame
) -> pd.DataFrame:
    """Second pass: max a in [snap, snap + 1.5 s] for eligible player-plays.

    The lookup has one row per eligible (game_id, play_id, nfl_id) with its snap
    time.  Chunks are merged to the lookup, windowed, and partially aggregated.
    Partial counts are summed and partial maxima are maxed when chunks split a
    play across a chunk boundary.
    """
    parts: list[pd.DataFrame] = []
    for path in sorted(data_dir.glob("game_tracking_*.csv")):
        print(f"  outcome pass: {path.name}", flush=True)
        for chunk in _read_tracking_chunks(
            path,
            ["game_id", "play_id", "nfl_id", "time", "a"],
            {
                "game_id": "int64",
                "play_id": "int16",
                "nfl_id": "int32",
                "a": "float32",
            },
        ):
            if lookup.empty:
                return pd.DataFrame(
                    columns=[
                        "game_id",
                        "play_id",
                        "nfl_id",
                        "snap_time",
                        "n_frames",
                        "outcome",
                    ]
                )
            chunk = chunk.merge(
                lookup,
                on=["game_id", "play_id", "nfl_id"],
                how="inner",
                validate="many_to_one",
            )
            if chunk.empty:
                continue
            chunk["time"] = pd.to_datetime(
                chunk["time"], format="ISO8601", errors="coerce"
            )
            window_end = chunk["snap_time"] + pd.Timedelta(seconds=WINDOW_SECONDS)
            mask = (
                chunk["time"].notna()
                & chunk["snap_time"].notna()
                & (chunk["time"] >= chunk["snap_time"])
                & (chunk["time"] <= window_end)
            )
            window = chunk.loc[mask]
            if window.empty:
                continue
            grouped = window.groupby(
                ["game_id", "play_id", "nfl_id"], as_index=False
            ).agg(n_frames=("a", "size"), outcome=("a", "max"))
            parts.append(grouped)

    if not parts:
        return pd.DataFrame(
            columns=["game_id", "play_id", "nfl_id", "n_frames", "outcome"]
        )

    out = (
        pd.concat(parts, ignore_index=True)
        .groupby(["game_id", "play_id", "nfl_id"], as_index=False)
        .agg(n_frames=("n_frames", "sum"), outcome=("outcome", "max"))
    )
    out = out.loc[out["n_frames"] >= MIN_FRAMES].dropna(subset=["outcome"])
    return out


def compute_forty_features(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Per-attempt FORTY_YARD_DASH kinematics, then per-player medians.

    Per attempt: peak speed (max s), 95th percentile of a, and seconds from
    the first frame to the first frame at >= 90% of peak speed.  The player
    feature is the median across attempts.
    """
    parts: list[pd.DataFrame] = []
    path = data_dir / "combine_tracking.csv"
    print(f"  forty pass: {path.name}", flush=True)
    for chunk in _read_tracking_chunks(
        path,
        ["nfl_id", "entity_type", "drill_type", "attempt", "time", "s", "a"],
        TRACKING_DTYPES,
    ):
        mask = chunk["drill_type"].eq("FORTY_YARD_DASH") & chunk[
            "entity_type"
        ].eq("PLAYER")
        if mask.any():
            parts.append(chunk.loc[mask, ["nfl_id", "attempt", "time", "s", "a"]].copy())

    if not parts:
        return pd.DataFrame(columns=["nfl_id", *TRACKING_FEATURES, "forty_attempts"]), {}

    forty = pd.concat(parts, ignore_index=True)
    forty["time"] = pd.to_datetime(forty["time"], format="ISO8601", errors="coerce")
    forty = forty.sort_values(["nfl_id", "attempt", "time"])

    rows: list[dict] = []
    for (nfl_id, attempt), g in forty.groupby(["nfl_id", "attempt"], sort=False):
        s = g["s"].to_numpy(dtype=float)
        a = g["a"].to_numpy(dtype=float)
        t = (
            g["time"] - g["time"].iloc[0]
        ).dt.total_seconds().to_numpy(dtype=float)
        peak = float(np.nanmax(s)) if np.isfinite(s).any() else np.nan
        a_p95 = float(np.nanpercentile(a, 95)) if np.isfinite(a).any() else np.nan
        if np.isfinite(peak) and peak > 0:
            idx = int(np.argmax(s >= 0.9 * peak))
            t90 = float(t[idx])
        else:
            t90 = np.nan
        rows.append(
            {
                "nfl_id": int(nfl_id),
                "attempt": int(attempt),
                "n_frames": len(g),
                "s_first": float(s[0]) if len(s) else np.nan,
                "peak_s": peak,
                "a_p95": a_p95,
                "t90": t90,
            }
        )

    attempts = pd.DataFrame(rows)
    features = (
        attempts.groupby("nfl_id", as_index=False)
        .agg(
            peak_speed=("peak_s", "median"),
            a_p95=("a_p95", "median"),
            t_to_90pct_peak=("t90", "median"),
            forty_attempts=("attempt", "nunique"),
        )
    )

    diagnostics = {
        "attempts": int(len(attempts)),
        "players": int(attempts["nfl_id"].nunique()),
        "attempts_starting_moving": int((attempts["s_first"] > 0.5).sum()),
        "median_first_speed": float(attempts["s_first"].median()),
        "min_first_speed": float(attempts["s_first"].min()),
        "max_first_speed": float(attempts["s_first"].max()),
    }
    return features, diagnostics


def main() -> int:
    if DATA_DIR is None:
        print("ERROR: Set DATA_DIR to the extracted Kaggle dataset.", file=sys.stderr)
        return 2
    _print_title("Inputs")
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"CACHE_DIR = {CACHE_DIR}")
    for name in (
        "games.csv",
        "players.csv",
        "combine_results.csv",
        "combine_tracking.csv",
        "player_play.csv",
    ):
        path = DATA_DIR / name
        print(f"  {name}: {'found' if path.exists() else 'MISSING'}")
    if not (DATA_DIR / "combine_results.csv").exists():
        print("ERROR: combine_results.csv not found", file=sys.stderr)
        return 2

    _print_title("Small reference tables")
    games = pd.read_csv(
        DATA_DIR / "games.csv", usecols=["game_id", "season", "season_type"]
    )
    players = pd.read_csv(
        DATA_DIR / "players.csv",
        usecols=["nfl_id", "display_name", "nfl_position"],
    )
    combine = pd.read_csv(DATA_DIR / "combine_results.csv")
    player_play = pd.read_csv(
        DATA_DIR / "player_play.csv",
        usecols=[
            "game_id",
            "play_id",
            "nfl_id",
            "route_ran",
            "in_motion_at_ball_snap",
        ],
    )

    print(f"  games rows: {len(games):,}")
    print(f"  players rows: {len(players):,}")
    print(f"  combine_results rows: {len(combine):,}")
    print(f"  player_play rows: {len(player_play):,}")

    # Merge-key checks before any join.
    if not games["game_id"].is_unique:
        raise ValueError("games.csv game_id is not unique")
    if not players["nfl_id"].is_unique:
        raise ValueError("players.csv nfl_id is not unique")
    if not combine["nfl_id"].is_unique:
        raise ValueError("combine_results.csv nfl_id is not unique")
    key = ["game_id", "play_id", "nfl_id"]
    if player_play.duplicated(subset=key).any():
        raise ValueError("player_play.csv has duplicate (game_id, play_id, nfl_id) keys")

    base = player_play.merge(
        combine[
            [
                "nfl_id",
                "draft_year",
                "combine_position",
                *CONVENTIONAL_FEATURES,
            ]
        ],
        on="nfl_id",
        how="inner",
        validate="many_to_one",
    )
    base = base.merge(players, on="nfl_id", how="left", validate="many_to_one")
    base = base.merge(games, on="game_id", how="left", validate="many_to_one")

    wr = base.loc[base["combine_position"].eq("WR")].copy()
    wr_rookie = wr.loc[
        wr["season_type"].eq("REG") & wr["season"].eq(wr["draft_year"])
    ].copy()
    route = wr_rookie["route_ran"].astype("string").str.upper()
    in_motion = wr_rookie["in_motion_at_ball_snap"]
    eligible_mask = (
        wr_rookie["route_ran"].notna()
        & route.ne("SCREEN")
        & in_motion.ne(True)  # False and missing are kept
    )
    eligible = wr_rookie.loc[eligible_mask].copy()

    print("\n=== Play eligibility counts (WR, rookie season, REG) ===")
    print(f"  WR rookie-season regular-season player-play rows: {len(wr_rookie):,}")
    print(f"  in_motion_at_ball_snap missing in that set: "
          f"{int(in_motion.isna().sum()):,}")
    print(f"  after route != SCREEN and not in motion: {len(eligible):,}")
    print(f"  missing in_motion among eligible plays: "
          f"{int(eligible['in_motion_at_ball_snap'].isna().sum()):,}")
    print(f"  distinct eligible player-plays: "
          f"{len(eligible[key].drop_duplicates()):,}")

    lookup_keys = eligible[key].drop_duplicates().reset_index(drop=True)
    print("\n=== Snap times ===")
    snaps = extract_snap_times(DATA_DIR)
    print(f"  snap rows found: {len(snaps):,}")
    lookup = lookup_keys.merge(
        snaps, on=["game_id", "play_id"], how="left", validate="many_to_one"
    )
    print(f"  eligible keys without a snap event: {int(lookup['snap_time'].isna().sum()):,}")
    lookup = lookup.dropna(subset=["snap_time"]).reset_index(drop=True)

    _print_title("Play outcomes")
    plays = compute_play_outcomes(DATA_DIR, lookup)
    print(f"  eligible player-plays with >= {MIN_FRAMES} frames: {len(plays):,}")
    print(f"  distinct players with an outcome: {plays['nfl_id'].nunique():,}")

    plays = plays.merge(
        eligible[
            key + ["route_ran", "in_motion_at_ball_snap", "draft_year", "season"]
        ].drop_duplicates(subset=key),
        on=key,
        how="left",
        validate="one_to_one",
    )
    plays = plays.rename(columns={"outcome": "play_outcome"})

    player_agg = (
        plays.groupby("nfl_id", as_index=False)
        .agg(
            n_plays=("play_outcome", "size"),
            target_unadjusted=("play_outcome", "mean"),
            target_variance=("play_outcome", "var"),
        )
    )
    print(f"  players with >=1 eligible play: {len(player_agg):,}")
    print(f"  players with >= {MIN_PLAYS} eligible plays: "
          f"{int((player_agg['n_plays'] >= MIN_PLAYS).sum()):,}")

    _print_title("Combine forty tracking features")
    forty_features, forty_diag = compute_forty_features(DATA_DIR)
    print(f"  FORTY_YARD_DASH player attempts: {forty_diag['attempts']:,}")
    print(f"  distinct players: {forty_diag['players']:,}")
    print(f"  attempts starting with speed > 0.5 yd/s: "
          f"{forty_diag['attempts_starting_moving']:,} of "
          f"{forty_diag['attempts']:,} "
          f"({100 * forty_diag['attempts_starting_moving'] / max(forty_diag['attempts'], 1):.1f}%)")
    print(f"  median first-frame speed: {forty_diag['median_first_speed']:.3f} yd/s "
          f"(range {forty_diag['min_first_speed']:.3f}-"
          f"{forty_diag['max_first_speed']:.3f})")
    print("  LIMITATION: combine clips often start with the player already moving;")
    print("            peak speed and time-to-90%-of-peak are not true start-")
    print("            reaction measures, and t_to_90pct_peak is measured from")
    print("            clip start, not from the snap.")

    _print_title("Player model table")
    model = player_agg.merge(
        combine[
            [
                "nfl_id",
                "draft_year",
                "combine_position",
                *CONVENTIONAL_FEATURES,
            ]
        ],
        on="nfl_id",
        how="left",
        validate="one_to_one",
    )
    model = model.merge(
        forty_features,
        on="nfl_id",
        how="left",
        validate="one_to_one",
    )
    model = model.merge(
        players[["nfl_id", "display_name", "nfl_position"]],
        on="nfl_id",
        how="left",
        validate="one_to_one",
    )
    model["has_conventional_block"] = model["combine_height"].notna() | model[
        "combine_weight"
    ].notna()
    model["has_tracking_block"] = model["forty_attempts"].fillna(0).gt(0)
    model["has_both_blocks"] = (
        model["has_conventional_block"] & model["has_tracking_block"]
    )
    model["complete_all_features"] = model[ALL_FEATURES].notna().all(axis=1)

    eligible_players = model.loc[model["n_plays"] >= MIN_PLAYS].copy()
    wr_ids = set(combine.loc[combine["combine_position"].eq("WR"), "nfl_id"])

    # Rookie class means over the ELIGIBLE players (>= 5 plays). These are the
    # class means stored in the cache; cross-validation recomputes class means
    # from the training players only (see notebooks/train.py).
    class_stats = (
        eligible_players.groupby("draft_year")[TARGET_UNADJUSTED]
        .agg(class_mean="mean", class_std="std", class_n="size")
        .reset_index()
    )
    print("\n=== Rookie class means (overall, eligible players >= 5 plays) ===")
    print(class_stats.round(4).to_string(index=False))
    class_mean_map = class_stats.set_index("draft_year")["class_mean"].to_dict()
    eligible_players["class_mean"] = eligible_players["draft_year"].map(
        class_mean_map
    )
    eligible_players["class_std"] = eligible_players["draft_year"].map(
        class_stats.set_index("draft_year")["class_std"].to_dict()
    )
    # Primary target: player mean minus his rookie class mean (yd/s^2).
    # The unadjusted column is kept for reference.
    eligible_players["target"] = (
        eligible_players[TARGET_UNADJUSTED] - eligible_players["class_mean"]
    )

    _print_title("Player-count funnel")
    print(f"  1. all prospects (players.csv):                       {len(players):,}")
    print(f"  2. combine_position == WR:                            "
          f"{int(combine['combine_position'].eq('WR').sum()):,}")
    wr_with_plays = player_agg.loc[player_agg["nfl_id"].isin(wr_ids)]
    print(f"  3. WR with rookie-season game tracking (>=1 play):    "
          f"{len(wr_with_plays):,}")
    print(f"  4. WR with >= {MIN_PLAYS} eligible plays:                "
          f"{int((wr_with_plays['n_plays'] >= MIN_PLAYS).sum()):,}")
    both = eligible_players.loc[eligible_players["has_both_blocks"]]
    complete = eligible_players.loc[eligible_players["complete_all_features"]]
    print(f"  5. WR with >= {MIN_PLAYS} plays and both feature blocks: "
          f"{len(both):,}")
    print(f"     diagnostic: complete values for all {len(ALL_FEATURES)} features: "
          f"{len(complete):,}")

    print("\n=== Plays per eligible player (>=5) ===")
    counts = eligible_players["n_plays"]
    print(f"  min {int(counts.min())} | median {counts.median():.0f} | "
          f"max {int(counts.max())}")

    print("\n=== Target distribution (adjusted: player mean - rookie class mean, yd/s^2) ===")
    print(eligible_players["target"].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())
    print(f"  skew {eligible_players['target'].skew():.3f}")
    print("\n=== Unadjusted target distribution (mean play acceleration, yd/s^2) ===")
    print(eligible_players["target_unadjusted"].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_string())
    print(f"  skew {eligible_players['target_unadjusted'].skew():.3f}")
    hist, edges = np.histogram(eligible_players["target"].dropna(), bins=12)
    low, high = edges[0], edges[-1]
    print("  ASCII histogram (adjusted target):")
    for count, left, right in zip(hist, edges[:-1], edges[1:]):
        bar = "#" * int(round(40 * count / max(hist.max(), 1)))
        print(f"  {left:6.2f} to {right:6.2f} | {bar} {count}")

    if len(eligible_players) < 50:
        print("\nSTOP: fewer than 50 eligible players. See the funnel above.",
              file=sys.stderr)
        return 2

    out_plays = CACHE_DIR / "wr_play_outcomes.parquet"
    out_model = CACHE_DIR / "wr_model_table.parquet"
    plays.to_parquet(out_plays, index=False)
    eligible_players.to_parquet(out_model, index=False)
    print(f"\nWrote {out_plays} {plays.shape}")
    print(f"Wrote {out_model} {eligible_players.shape}")
    print(f"Eligible players: {len(eligible_players)} (>= 50: "
          f"{'YES' if len(eligible_players) >= 50 else 'NO'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())