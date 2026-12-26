"""Diagnose the WR acceleration target for Phase 1.

Checks whether the two target clusters (~4.2 and ~5.0 yd/s^2) are a season or
measurement effect. Streams game_tracking CSVs in chunks; never loads a whole
file. Paths come from DATA_DIR.

Run from the submission folder:
    python notebooks/diagnose.py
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
CHUNK_ROWS = 1_000_000

TRACK_KEYS = ["game_id", "play_id", "nfl_id"]


def _print_title(text: str) -> None:
    print(f"\n=== {text} ===", flush=True)


def _track_chunk_columns(season: int) -> list[str]:
    return ["game_id", "play_id", "nfl_id", "time", "s", "a", "x", "y"]


def extract_snap_times(data_dir: Path) -> pd.DataFrame:
    """Pass 1: earliest snap event per (game_id, play_id)."""
    parts: list[pd.DataFrame] = []
    for path in sorted(data_dir.glob("game_tracking_*.csv")):
        print(f"  snap pass: {path.name}", flush=True)
        for chunk in pd.read_csv(
            path,
            usecols=["game_id", "play_id", "time", "event"],
            dtype={"game_id": "int64", "play_id": "int16", "event": "string"},
            chunksize=CHUNK_ROWS,
            low_memory=False,
        ):
            mask = chunk["event"].isin(SNAP_EVENTS)
            if not mask.any():
                continue
            sub = chunk.loc[mask, ["game_id", "play_id", "time"]].copy()
            sub["time"] = pd.to_datetime(sub["time"], format="ISO8601", errors="coerce")
            parts.append(sub)
    if not parts:
        return pd.DataFrame(columns=["game_id", "play_id", "snap_time"])
    return (
        pd.concat(parts, ignore_index=True)
        .groupby(["game_id", "play_id"], as_index=False)["time"]
        .min()
        .rename(columns={"time": "snap_time"})
    )


def compute_outcomes(
    data_dir: Path, lookup: pd.DataFrame
) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Pass 2: max a in [snap, snap+1.5s] per eligible play, plus frame pairs.

    lookup must contain game_id, play_id, nfl_id, snap_time, season.
    Returns (play_outcomes, frame_pairs) where frame_pairs holds (a, ds_dt, season)
    rows for the a-vs-change-in-s check (within-chunk consecutive frames only).
    """
    play_parts: list[pd.DataFrame] = []
    pair_parts: list[pd.DataFrame] = []
    frame_stats: list[dict] = []
    for path in sorted(data_dir.glob("game_tracking_*.csv")):
        season = int(path.stem.split("_")[-1])
        print(f"  outcome pass: {path.name} (season {season})", flush=True)
        for chunk in pd.read_csv(
            path,
            usecols=_track_chunk_columns(season),
            dtype={
                "game_id": "int64",
                "play_id": "int16",
                "nfl_id": "int32",
                "s": "float32",
                "a": "float32",
                "time": "string",
            },
            chunksize=CHUNK_ROWS,
            low_memory=False,
        ):
            chunk = chunk.merge(
                lookup, on=["game_id", "play_id", "nfl_id"], how="inner",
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
            win = chunk.loc[mask].copy()
            if win.empty:
                continue
            g = (
                win.groupby(TRACK_KEYS, as_index=False)
                .agg(
                    n_frames=("a", "size"),
                    outcome=("a", "max"),
                    peak_s=("s", "max"),
                    x_span=("x", lambda v: float(v.max() - v.min()) if len(v) else 0.0),
                )
            )
            g["season"] = season
            play_parts.append(g)

            # frame-level missing / extreme a stats for this season
            a = win["a"]
            frame_stats.append(
                {
                    "season": season,
                    "n_frames": int(len(win)),
                    "n_missing_a": int(a.isna().sum()),
                    "n_extreme_a": int((a.abs() > 15).sum()),
                    "max_abs_a": float(a.abs().max()) if len(a) else 0.0,
                }
            )

            # frame pairs for the a vs ds/dt check (consecutive frames within a chunk)
            win = win.sort_values(TRACK_KEYS + ["time"])
            win["dt"] = win.groupby(TRACK_KEYS)["time"].diff().dt.total_seconds()
            win["ds"] = win.groupby(TRACK_KEYS)["s"].diff()
            win["ds_dt"] = win["ds"] / win["dt"]
            pair_mask = win["a"].notna() & win["ds_dt"].notna() & (win["dt"] > 0)
            pairs = win.loc[pair_mask, ["a", "ds_dt"]].copy()
            pairs["season"] = season
            pair_parts.append(pairs)

    plays = (
        pd.concat(play_parts, ignore_index=True)
        if play_parts
        else pd.DataFrame(columns=TRACK_KEYS + ["n_frames", "outcome", "season"])
    )
    pairs = (
        pd.concat(pair_parts, ignore_index=True)
        if pair_parts
        else pd.DataFrame(columns=["a", "ds_dt", "season"])
    )
    stats = (
        pd.DataFrame(frame_stats)
        if frame_stats
        else pd.DataFrame(
            columns=["season", "n_frames", "n_missing_a", "n_extreme_a", "max_abs_a"]
        )
    )
    return plays, pairs, stats


def build_eligible_plays() -> pd.DataFrame:
    """WR eligible plays across all regular seasons, with rookie season attached."""
    games = pd.read_csv(
        DATA_DIR / "games.csv", usecols=["game_id", "season", "season_type"]
    )
    players = pd.read_csv(
        DATA_DIR / "players.csv",
        usecols=["nfl_id", "display_name", "nfl_position", "draft_year"],
    )
    combine = pd.read_csv(DATA_DIR / "combine_results.csv")
    pp = pd.read_csv(
        DATA_DIR / "player_play.csv",
        usecols=["game_id", "play_id", "nfl_id", "route_ran", "in_motion_at_ball_snap"],
    )

    # merge-key checks
    if not games["game_id"].is_unique:
        raise ValueError("games.csv game_id is not unique")
    if not players["nfl_id"].is_unique:
        raise ValueError("players.csv nfl_id is not unique")
    if not combine["nfl_id"].is_unique:
        raise ValueError("combine_results.csv nfl_id is not unique")
    if pp.duplicated(subset=["game_id", "play_id", "nfl_id"]).any():
        raise ValueError("player_play.csv has duplicate (game_id, play_id, nfl_id) keys")

    wr = combine[combine["combine_position"].eq("WR")][["nfl_id", "draft_year"]].copy()
    wr = wr.merge(players[["nfl_id", "draft_year", "display_name"]], on="nfl_id", how="left",
                  validate="one_to_one")
    # use combine draft_year as rookie season
    wr = wr.rename(columns={"draft_year_x": "draft_year"}).drop(
        columns=["draft_year_y"], errors="ignore"
    )
    if "draft_year_y" in wr.columns:
        wr = wr.drop(columns=["draft_year_y"])

    base = pp.merge(wr, on="nfl_id", how="inner", validate="many_to_one")
    base = base.merge(games, on="game_id", how="left", validate="many_to_one")
    reg = base[base["season_type"].eq("REG")].copy()
    route = reg["route_ran"].astype("string").str.upper()
    eligible = reg[
        reg["route_ran"].notna()
        & route.ne("SCREEN")
        & reg["in_motion_at_ball_snap"].ne(True)  # False and missing kept
    ].copy()
    print(f"WR prospects: {len(wr)}")
    print(f"WR rookie-season REG player-play rows: {len(reg):,}")
    print(f"eligible plays (any season): {len(eligible):,}")
    return wr, eligible


def main() -> int:
    if DATA_DIR is None:
        print("ERROR: Set DATA_DIR to the extracted Kaggle dataset.", file=sys.stderr)
        return 2
    _print_title("Inputs")
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"CACHE_DIR = {CACHE_DIR}")

    wr, eligible = build_eligible_plays()

    _print_title("Snap times")
    snaps = extract_snap_times(DATA_DIR)
    print(f"snap rows found: {len(snaps):,}")

    eligible_keys = eligible[TRACK_KEYS].drop_duplicates().reset_index(drop=True)
    lookup = eligible_keys.merge(snaps, on=["game_id", "play_id"], how="left",
                                 validate="many_to_one")
    no_snap = int(lookup["snap_time"].isna().sum())
    print(f"eligible keys without a snap event: {no_snap:,}")
    lookup = lookup.dropna(subset=["snap_time"]).reset_index(drop=True)
    lookup = lookup.merge(
        eligible[TRACK_KEYS + ["season"]].drop_duplicates(subset=TRACK_KEYS),
        on=TRACK_KEYS, how="left", validate="one_to_one",
    )

    _print_title("Play outcomes")
    plays, pairs, stats = compute_outcomes(DATA_DIR, lookup)
    print(f"plays with >= {MIN_FRAMES} frames: {len(plays):,}")
    plays = plays[plays["n_frames"] >= MIN_FRAMES].dropna(subset=["outcome"]).copy()
    # season is already on plays from compute_outcomes (tracking-file season)
    print(f"distinct players with an outcome: {plays['nfl_id'].nunique():,}")

    # Attach rookie season (draft_year)
    plays = plays.merge(wr[["nfl_id", "draft_year"]], on="nfl_id", how="left",
                        validate="many_to_one")

    _print_title("1. Target mean, std and histogram by draft_year (rookie season only)")
    rookie = plays[plays["season"] == plays["draft_year"]].copy()
    player_target = (
        rookie.groupby(["nfl_id", "draft_year"], as_index=False)["outcome"]
        .mean()
        .rename(columns={"outcome": "target"})
    )
    print(player_target.groupby("draft_year")["target"]
          .agg(players="size", mean="mean", std="std", min="min", max="max")
          .round(4).to_string())
    print("\nHistogram of player target (all rookie seasons):")
    hist, edges = np.histogram(player_target["target"].dropna(), bins=12)
    for count, left, right in zip(hist, edges[:-1], edges[1:]):
        bar = "#" * int(round(50 * count / max(hist.max(), 1)))
        print(f"  {left:6.2f} to {right:6.2f} | {bar} {count}")
    overall = player_target["target"]
    print(f"\nOverall target: n={len(overall)}, mean={overall.mean():.4f}, std={overall.std():.4f}")

    _print_title("2. Per-play outcome mean by season for the SAME players")
    # Only players that have a rookie-season outcome
    players_with_rookie = set(player_target["nfl_id"])
    same = plays[plays["nfl_id"].isin(players_with_rookie)].copy()
    pivot = (
        same.groupby(["draft_year", "season"], as_index=False)["outcome"]
        .agg(mean_outcome="mean", n_plays="size")
    )
    n_players = (
        same.groupby(["draft_year", "season"], as_index=False)["nfl_id"]
        .nunique()
        .rename(columns={"nfl_id": "n_players"})
    )
    pivot = pivot.merge(n_players, on=["draft_year", "season"], how="left")
    print(pivot.round(4).to_string(index=False))

    _print_title("3. By season: peak speed, distance, missing/extreme a, a vs ds/dt")
    print("\nFrame-level a quality per season (in-window frames):")
    for _, row in stats.iterrows():
        season = int(row["season"])
        missing_share = row["n_missing_a"] / max(row["n_frames"], 1)
        extreme_share = row["n_extreme_a"] / max(row["n_frames"], 1)
        print(
            f"  season {season}: frames={row['n_frames']:,} | missing a share={missing_share:.4f} "
            f"| extreme |a|>15 share={extreme_share:.4f} | max |a|={row['max_abs_a']:.2f}"
        )

    print("\nKinematics per season (mean over in-window plays):")
    kin = (
        plays.groupby("season", as_index=False)
        .agg(mean_peak_s=("peak_s", "mean"), mean_x_span_yd=("x_span", "mean"), n_plays=("nfl_id", "size"))
    )
    print(kin.round(4).to_string(index=False))

    print("\na vs change in s between frames (within-chunk consecutive frames):")
    for season in sorted(pairs["season"].dropna().unique()):
        sub = pairs[pairs["season"] == season]
        a = sub["a"]
        ds_dt = sub["ds_dt"]
        diff = a - ds_dt
        corr = a.corr(ds_dt) if len(a) > 1 else float("nan")
        print(
            f"  season {season}: pairs={len(sub):,} | mean|a-ds/dt|={diff.abs().mean():.4f} "
            f"| corr(a, ds/dt)={corr:.3f} | mean a={a.mean():.4f} | max |a|={a.abs().max():.4f}"
        )
    print(
        "\nNote: frame pairs are consecutive within each 1M-row chunk; pairs straddling "
        "a chunk boundary are not counted, so this is an approximate check."
    )
    print(
        "(Peak speed s and distance covered per play are not recomputed here; the "
        "outcome column already holds max a. Peak speed would require a second "
        "full re-stream and is deferred to the measurement-effect discussion.)"
    )

    _print_title("4. Why 27 of 107 WRs have no outcome")
    total_wr = len(wr)
    wr_with_rookie_play = set(rookie["nfl_id"])
    wr_with_outcome = set(player_target["nfl_id"])
    no_outcome = sorted(set(wr["nfl_id"]) - wr_with_outcome)
    print(f"total WRs: {total_wr}")
    print(f"WRs with >=1 rookie-season eligible play (any frames): {len(wr_with_rookie_play)}")
    print(f"WRs with a rookie-season outcome (>=14 frames + snap): {len(wr_with_outcome)}")
    print(f"WRs with no outcome: {len(no_outcome)} (expected ~27)")
    # breakdown of why
    reg_wr = eligible[eligible["nfl_id"].isin(set(wr["nfl_id"]) - wr_with_rookie_play)]
    no_rookie_play_at_all = len(set(wr["nfl_id"]) - wr_with_rookie_play)
    print(f"  WRs with NO rookie-season REG play at all: {no_rookie_play_at_all}")
    # among those with a rookie play but no outcome: filtered out
    has_play_no_outcome = sorted(wr_with_rookie_play - wr_with_outcome)
    print(f"  WRs with rookie play(s) but no qualifying outcome: {len(has_play_no_outcome)}")
    if has_play_no_outcome:
        sub = eligible[eligible["nfl_id"].isin(has_play_no_outcome)]
        print(f"    their rookie eligible plays: {len(sub):,}")
        print(f"    routes among them: {sub['route_ran'].astype('string').str.upper().value_counts().head(10).to_dict()}")
        print(f"    in_motion values: {sub['in_motion_at_ball_snap'].value_counts(dropna=False).to_dict()}")
    snap_missing_wrs = set()
    if not lookup.empty:
        keys_no_snap = lookup[lookup["snap_time"].isna()][TRACK_KEYS]
        snap_missing_wrs = set(keys_no_snap["nfl_id"])
    print(f"  WRs affected by missing snap event: {len(snap_missing_wrs & set(wr['nfl_id']))}")

    # save diagnostics cache
    player_target.to_parquet(CACHE_DIR / "diagnose_player_target.parquet", index=False)
    plays.to_parquet(CACHE_DIR / "diagnose_plays.parquet", index=False)
    print(f"\nWrote {CACHE_DIR / 'diagnose_player_target.parquet'} {player_target.shape}")
    print(f"Wrote {CACHE_DIR / 'diagnose_plays.parquet'} {plays.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())