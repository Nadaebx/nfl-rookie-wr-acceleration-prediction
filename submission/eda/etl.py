"""
ETL / data-engineering layer for the NFL Big Data Bowl 2027 EDA.

Why this exists
---------------
The raw in-game tracking data is ~22.7M rows across three ~1GB CSVs, and the
machine running this has 11.7 GB of RAM. Loading them whole is not an option,
and re-parsing 2GB of CSV on every notebook run is impractical.

So this module streams each tracking CSV in chunks and reduces it to a small
set of analysis-ready parquet caches that the notebook loads in <1s:

    cache/tk_play_player.parquet   per (game, play, player) kinematics
    cache/tk_align.parquet         per (game, play, player) snap alignment
    cache/tk_events.parquet        every labelled tracking event
    cache/tk_grid.parquet          x/y histogram by season x phase
    cache/tk_season_player.parquet per (player, season) workload

Assumptions are documented inline so the notebook can cite them directly.
"""
from __future__ import annotations

import time
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if "DATA_DIR" not in os.environ:
    raise RuntimeError("Set DATA_DIR to raw Kaggle CSV directory")
DATA = Path(os.environ["DATA_DIR"])
CACHE = ROOT / "cache"
CACHE.mkdir(exist_ok=True)

TRACKING_FILES = [DATA / f"game_tracking_{y}.csv" for y in (2023, 2024, 2025)]

# 1.2M rows x 13 cols ~= 100MB peak per chunk; comfortably inside 11.7GB.
CHUNK = 1_200_000

TRACK_COLS = ["game_id", "play_id", "nfl_id", "time", "x", "y",
              "s", "a", "dis", "o", "dir", "event"]

TRACK_DTYPES = {
    "game_id": "int64", "play_id": "int16", "nfl_id": "int32",
    "x": "float32", "y": "float32", "s": "float32", "a": "float32",
    "dis": "float32", "o": "float32", "dir": "float32",
}

# Field is 120 x 53.3 yards; tracking carries ~6yd of out-of-bounds spill.
X_BINS = np.arange(-6.0, 127.0, 1.0)
Y_BINS = np.arange(-8.0, 62.0, 1.0)

ALIGN_WINDOW = 0.15     # +/- seconds around ball_snap used for "alignment"

KEY3 = ["game_id", "play_id", "nfl_id"]


def play_meta() -> pd.DataFrame:
    """Per-play reference: season, week, play_direction, possession team.

    `play_direction` is the single most important field for spatial work: it
    says which way the offense is moving, which is what lets us flip every
    play onto a common left-to-right axis.
    """
    games = pd.read_csv(DATA / "games.csv",
                        usecols=["game_id", "season", "season_type", "week"])
    pp = pd.read_csv(DATA / "player_play.csv",
                     usecols=["game_id", "play_id", "team_abbr",
                              "possession_team", "play_direction"],
                     low_memory=False)
    # Extract play-level fields only; verify agreement across player rows.
    pp = pp.drop(columns="team_abbr").drop_duplicates()
    if pp.duplicated(["game_id","play_id"]).any():
        raise ValueError("Conflicting play metadata")
    meta = pp.merge(games, on="game_id", how="left", validate="many_to_one")
    # 12 of ~115k plays have no direction recorded -> default to 'right'.
    meta["play_direction"] = meta["play_direction"].fillna("right")
    return meta


def player_ref() -> pd.DataFrame:
    """nfl_id -> name, listed position, 5-group combine position, draft info."""
    players = pd.read_csv(DATA / "players.csv")
    comb = pd.read_csv(DATA / "combine_results.csv", na_values=["NA"],
                       usecols=["nfl_id", "combine_position"])
    return players.merge(comb, on="nfl_id", how="left", validate="one_to_one")



def event_times() -> pd.DataFrame:
    """Pass 1 over tracking: per-play timestamps of key events.

    Four anchors define the play phases used throughout the EDA:
      snap_time   - ball_snap
      throw_time  - pass_forward (NaN on runs)
      end_time    - first of (tackle, out_of_bounds, first_contact, ...)
    """
    keep = ["game_id", "play_id", "time", "event"]
    parts = []
    for f in TRACKING_FILES:
        df = pd.read_csv(f, usecols=keep)
        parts.append(df[df["event"].notna()])
    ev = pd.concat(parts, ignore_index=True)
    ev["time"] = pd.to_datetime(ev["time"], format="ISO8601")

    out = {}
    for name, mask in [
        ("snap_time", ev["event"].eq("ball_snap")),
        ("throw_time", ev["event"].eq("pass_forward")),
        ("end_time", ev["event"].isin(["tackle", "out_of_bounds",
                                       "first_contact", "qb_sack",
                                       "touchdown", "safety"])),
    ]:
        out[name] = ev.loc[mask].groupby(["game_id", "play_id"])["time"].min()
    return pd.DataFrame(out).reset_index()


def _reduce_play(df: pd.DataFrame) -> pd.DataFrame:
    """Combine per-chunk partial aggregates for (game, play, player).

    A player's frames inside one play can straddle two read chunks, so the
    partials must be re-merged: sums/maxes aggregate additively, but the mean
    is rebuilt from its sufficient statistics and first/last rows are picked
    by timestamp.
    """
    df = df.sort_values("t_first")
    first = df.groupby(KEY3).first()          # earliest t_first
    df = df.sort_values("t_last")
    last = df.groupby(KEY3).last()            # latest t_last
    g = df.groupby(KEY3)
    out = pd.DataFrame({
        "season": g["season"].first(),
        "frames": g["frames"].sum(),
        "t_first": g["t_first"].min(),
        "t_last": g["t_last"].max(),
        "s_max": g["s_max"].max(),
        "s_sum": g["s_mean_sum"].sum(),
        "a_max": g["a_max"].max(),
        "dis_total": g["dis_total"].sum(),
        "dir_sin": g["dir_sin_sum"].sum(),
        "dir_cos": g["dir_cos_sum"].sum(),
    }).reset_index()
    out["x_first"] = first["x_first"].values
    out["y_first"] = first["y_first"].values
    out["x_last"] = last["x_last"].values
    out["y_last"] = last["y_last"].values
    out["s_mean"] = out["s_sum"] / out["frames"]
    out["dir_mean"] = (np.degrees(np.arctan2(out["dir_sin"], out["dir_cos"]))
                       % 360.0)
    out["dur"] = (out["t_last"] - out["t_first"]).dt.total_seconds()
    out["dx"] = out["x_last"] - out["x_first"]
    out["dy"] = out["y_last"] - out["y_first"]
    return out.drop(columns=["s_sum", "dir_sin", "dir_cos"])


def _reduce_align(df: pd.DataFrame) -> pd.DataFrame:
    """Combine per-chunk alignment partials (sums -> means)."""
    g = df.groupby(KEY3)
    out = g.agg(align_n=("align_n", "sum"),
                x_sum=("align_x_sum", "sum"),
                y_sum=("align_y_sum", "sum"),
                s_sum=("align_s_sum", "sum")).reset_index()
    out["align_x"] = out["x_sum"] / out["align_n"]
    out["align_y"] = out["y_sum"] / out["align_n"]
    out["align_s"] = out["s_sum"] / out["align_n"]
    return out.drop(columns=["x_sum", "y_sum", "s_sum"])


def _dedupe_concat(parts, keys, reducer):
    """Concatenate chunk partials and always run the reducer.

    The reducer must run unconditionally: it also converts the chunk-level
    sufficient statistics (sums of s / dir_sin / dir_cos) into the final
    columns (s_mean, dir_mean, dur, dx, dy). Skipping it when no duplicates
    exist would emit a different schema depending on chunk boundaries.
    """
    if not parts:
        return pd.DataFrame()
    return reducer(pd.concat(parts, ignore_index=True))


# --------------------------------------------------------------------------
# Pass 2: full streaming reduction of the tracking CSVs
# --------------------------------------------------------------------------
def build_tracking_caches(force: bool = False, verbose: bool = True) -> dict:
    """Stream all three tracking files once and write the parquet caches.

    Coordinates are normalized to a common left-to-right frame:

        if play_direction == 'left':  x' = 120 - x
        else:                          x' = x

    This is essential for every spatial claim: without it, the ~50% of plays
    that run left would smear against the ~50% that run right, and any
    "where do WRs line up" heatmap would be meaningless.
    """
    targets = ["tk_play_player", "tk_align", "tk_events", "tk_grid",
               "tk_season_player"]
    if not force and all((CACHE / f"{t}.parquet").exists() for t in targets):
        if verbose:
            print("tracking caches present - skipping build")
        return {t: pd.read_parquet(CACHE / f"{t}.parquet") for t in targets}

    meta = play_meta().set_index(["game_id", "play_id"])
    anchors = event_times().set_index(["game_id", "play_id"])
    t0 = time.time()
    agg_parts, align_parts, ev_parts, grid_parts, sea_parts = [], [], [], [], []

    for f in TRACKING_FILES:
        season = int(f.stem.split("_")[-1])
        reader = pd.read_csv(f, usecols=TRACK_COLS, dtype=TRACK_DTYPES,
                             chunksize=CHUNK)
        for n, ch in enumerate(reader):
            ch["time"] = pd.to_datetime(ch["time"], format="ISO8601")
            key = pd.MultiIndex.from_frame(ch[["game_id", "play_id"]])
            ch["play_direction"] = meta["play_direction"].reindex(key).values
            ch["season"] = season

            # ---- normalize to a common offensive direction -------------
            left = ch["play_direction"].eq("left").to_numpy()
            ch["x_n"] = np.where(left, 120.0 - ch["x"], ch["x"])
            # dir is a bearing: dir = (90 - atan2(dy,dx)) % 360, verified to
            # 0.84 deg median circular error on 3,342 moving frames.
            # Reflecting x maps mv -> (180 - mv), so dir' = (-dir) % 360.
            ch["dir_n"] = np.where(left, (-ch["dir"]) % 360.0, ch["dir"])

            # ---- phase (pre-snap / pre-throw / post) -------------------
            for cname in ("snap_time", "throw_time", "end_time"):
                ch[cname] = anchors[cname].reindex(key).values
            snap, thr = ch["snap_time"], ch["throw_time"]
            ch["phase"] = np.select(
                [ch["time"] < snap,
                 thr.notna() & (ch["time"] <= thr),
                 thr.isna() & (ch["time"] >= snap)],
                ["pre_snap", "post_snap_pre_throw", "post_snap_run"],
                default="post_throw")

            # ---- per (game, play, player) kinematics -------------------
            g = ch.groupby(KEY3, sort=False)
            agg_parts.append(g.agg(
                season=("season", "first"),
                frames=("x_n", "size"),
                t_first=("time", "min"), t_last=("time", "max"),
                x_first=("x_n", "first"), y_first=("y", "first"),
                x_last=("x_n", "last"), y_last=("y", "last"),
                s_max=("s", "max"), s_mean_sum=("s", "sum"),
                a_max=("a", "max"), dis_total=("dis", "sum"),
                dir_sin_sum=("dir_n", lambda v: np.sin(np.radians(v)).sum()),
                dir_cos_sum=("dir_n", lambda v: np.cos(np.radians(v)).sum()),
            ).reset_index())

            # ---- alignment frames (within +/-0.15s of ball snap) --------
            near = ch[(ch["time"] >= snap - pd.Timedelta(seconds=ALIGN_WINDOW)) &
                      (ch["time"] <= snap + pd.Timedelta(seconds=ALIGN_WINDOW))]
            if len(near):
                align_parts.append(near.groupby(KEY3, sort=False).agg(
                    align_n=("x_n", "size"),
                    align_x_sum=("x_n", "sum"),
                    align_y_sum=("y", "sum"),
                    align_s_sum=("s", "sum"),
                ).reset_index())

            # ---- labelled events ---------------------------------------
            lab = ch[ch["event"].notna()]
            if len(lab):
                ev_parts.append(lab[["game_id", "play_id", "nfl_id", "season",
                                     "time", "event", "x_n", "y", "s", "a",
                                     "dir_n"]].copy())

            # ---- spatial histogram -------------------------------------
            ch["xb"] = pd.cut(ch["x_n"], X_BINS).astype(str)
            ch["yb"] = pd.cut(ch["y"], Y_BINS).astype(str)
            grid_parts.append(ch.groupby(
                ["season", "phase", "xb", "yb"], observed=True, sort=False
            ).size().rename("n").reset_index())

            # ---- per (player, season) workload -------------------------
            sea_parts.append(ch.groupby(["nfl_id", "season"], sort=False).agg(
                frames=("x_n", "size"), dis_total=("dis", "sum"),
                s_max=("s", "max"),
            ).reset_index())

            if verbose and n % 5 == 0:
                print(f"  {f.name} chunk {n:>3}  t={time.time()-t0:6.1f}s",
                      flush=True)

    play_player = _dedupe_concat(agg_parts, KEY3, _reduce_play)
    align = _dedupe_concat(align_parts, KEY3, _reduce_align)
    events = pd.concat(ev_parts, ignore_index=True)
    grid = (pd.concat(grid_parts, ignore_index=True)
            .groupby(["season", "phase", "xb", "yb"], sort=False)["n"].sum()
            .reset_index())
    season_player = (pd.concat(sea_parts, ignore_index=True)
                     .groupby(["nfl_id", "season"], sort=False).sum()
                     .reset_index())

    for name, df in [("tk_play_player", play_player), ("tk_align", align),
                     ("tk_events", events), ("tk_grid", grid),
                     ("tk_season_player", season_player)]:
        path = CACHE / f"{name}.parquet"
        df.to_parquet(path, index=False)
        print(f"  wrote {name}.parquet {df.shape} {path.stat().st_size/1e6:.1f}MB")
    if verbose:
        print(f"total build time {time.time()-t0:.1f}s")
    return {"tk_play_player": play_player, "tk_align": align,
            "tk_events": events, "tk_grid": grid,
            "tk_season_player": season_player}


if __name__ == "__main__":
    build_tracking_caches(force="--force" in __import__("sys").argv)
