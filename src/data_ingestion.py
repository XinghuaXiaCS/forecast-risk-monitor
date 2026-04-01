"""
data_ingestion.py

Workflow:
1. Load raw data from load_actual_fcst_data.json (AllSolves[0]["TotalTable"]).
2. Use load_act as the "actual load" series.
3. Parse load.in CLIP lines and set load_act to NaN for those bad hours
   (both HH00 and HH30 each clipped hour). Forecast columns remain unchanged.
4. Build a timestamp from (date, time).
5. Detect NaN gaps in load_act.
6. Fill gaps:
   - Small gaps (<= SMALL_GAP_HOURS): linear interpolation
   - Medium gaps (<= MEDIUM_GAP_HOURS): seasonal x weekday x hour profile (scaled)
   - Large gaps (> MEDIUM_GAP_HOURS): neighbor-day blending using +/-1 day
7. Export final series to load.csv (date, time, load_act, load_fcst, load_s1, etc.).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------------- CONFIG ---------------- #

# Adjust these to your environment if needed
JSON_PATH = r"E:\ForecastRiskMonitor\load_actual_fcst_data.json"
LOAD_IN_PATH = r"E:\ForecastRiskMonitor\load.in"
OUTPUT_CSV = r"E:\ForecastRiskMonitor\load.csv"

DATE_COL = "date"  # from TotalTable
TIME_COL = "time"  # from TotalTable
LOAD_COL = "load_act"  # actual load column; load_s1 is a forecast

FREQ = "30min"
SMALL_GAP_HOURS = 3
MEDIUM_GAP_HOURS = 12


# ---------------- DATA STRUCTURES ---------------- #

@dataclass
class GapSegment:
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    length: int  # number of half-hours
    length_hours: float  # length * 0.5


# ---------------- STEP 1: LOAD JSON & EXTRACT TABLE ---------------- #

def load_total_table(path: str) -> pd.DataFrame:
    """
    Load load_actual_fcst_data.json and extract AllSolves[0]["TotalTable"].
    """
    with open(path, "r") as f:
        data = json.load(f)

    all_solves = data["AllSolves"]
    if not all_solves:
        raise ValueError("AllSolves is empty in JSON file")

    total_table = all_solves[0]["TotalTable"]
    df = pd.DataFrame(total_table)
    print("Columns in TotalTable:", df.columns.tolist())

    # Ensure 'date' and 'time' present
    if DATE_COL not in df.columns or TIME_COL not in df.columns:
        raise KeyError(f"Expected columns '{DATE_COL}' and '{TIME_COL}' not found in TotalTable")

    if LOAD_COL not in df.columns:
        raise KeyError(f"Expected actual load column '{LOAD_COL}' not found in TotalTable")

    return df


# ---------------- NEW: SENTINEL VALUE HANDLING ---------------- #

def convert_sentinel_to_nan(df: pd.DataFrame,
                            load_col: str,
                            sentinel_values: List[float] = None) -> pd.DataFrame:
    """
    Convert sentinel values (e.g., -99, -999) to NaN for proper gap detection.

    Args:
        df: Input DataFrame
        load_col: Name of load column to clean
        sentinel_values: List of sentinel values (default: [-99, -999, -9999])

    Returns:
        DataFrame with sentinel values converted to NaN
    """
    if sentinel_values is None:
        sentinel_values = [-99, -999, -9999]

    out = df.copy()
    total_replaced = 0

    for sentinel in sentinel_values:
        mask = out[load_col] == sentinel
        n_replaced = mask.sum()
        if n_replaced > 0:
            print(f"Converting {n_replaced} instances of {sentinel} to NaN in {load_col}")
            out.loc[mask, load_col] = np.nan
            total_replaced += n_replaced

    if total_replaced > 0:
        print(f"Total sentinel values converted: {total_replaced}")
    else:
        print("No sentinel values found")

    return out


def validate_load_data(df: pd.DataFrame, load_col: str) -> None:
    """
    Validate load data for common issues and suspicious values.
    """
    print("\n=== Load Data Validation ===")
    total = len(df)
    print(f"Total records: {total}")

    # NaN count
    nan_count = df[load_col].isna().sum()
    print(f"NaN values: {nan_count} ({nan_count / total * 100:.1f}%)")

    # Negative values (likely sentinels)
    negative_mask = (df[load_col] < 0) & df[load_col].notna()
    if negative_mask.any():
        n_negative = negative_mask.sum()
        unique_negatives = sorted(df.loc[negative_mask, load_col].unique())
        print(f"[WARNING]  WARNING: {n_negative} negative values: {unique_negatives}")
        print(f"   These should be added to sentinel_values list!")

    # Zero values
    zero_count = (df[load_col] == 0).sum()
    if zero_count > 0:
        print(f"[INFO]  Info: {zero_count} zero load values found ({zero_count / total * 100:.1f}%)")

    # Low values
    low_mask = (df[load_col] > 0) & (df[load_col] < 100)
    if low_mask.any():
        print(f"[INFO]  Info: {low_mask.sum()} values below 100 MW")

    # Statistics
    valid_data = df[load_col].dropna()
    if len(valid_data) > 0:
        print(f"Valid load statistics:")
        print(f"  Min:  {valid_data.min():.1f} MW")
        print(f"  Max:  {valid_data.max():.1f} MW")
        print(f"  Mean: {valid_data.mean():.1f} MW")
        print(f"  Std:  {valid_data.std():.1f} MW")

    print("=" * 35 + "\n")


# ---------------- STEP 2: PARSE load.in & APPLY CLIPS ---------------- #

def parse_clip_ranges(load_in_path: str) -> List[Tuple[int, int]]:
    """
    Parse CLIP lines from load.in and return (start_yyyymmddHH, end_yyyymmddHH) pairs.

    Rules:
    - If CLIP has two timestamps: CLIP YYYYMMDDHH YYYYMMDDHH -> [start, end]
    - If CLIP has one timestamp:  CLIP YYYYMMDDHH          -> [val, val]
      which we treat as a 1-hour range (<= 3h gap once converted to half-hours).
    """
    ranges: List[Tuple[int, int]] = []

    with open(load_in_path, "r") as f:
        for line in f:
            raw = line.rstrip("\n")
            line = raw.strip()
            if not line:
                continue

            # ignore comment-only lines
            if line.startswith("!"):
                continue

            # keep only CLIP lines (allowing for leading spaces)
            if not line.lstrip().startswith("CLIP"):
                continue

            # remove trailing comment (anything after '!')
            line_no_comment = line.split("!")[0].strip()
            parts = line_no_comment.split()
            if len(parts) < 2:
                continue

            # parts[0] = "CLIP"
            if len(parts) == 2:
                # single timestamp -> start=end
                start_str = end_str = parts[1]
            else:
                start_str, end_str = parts[1], parts[2]

            try:
                start = int(start_str)
                end = int(end_str)
            except ValueError:
                continue

            ranges.append((start, end))

    print(f"Parsed {len(ranges)} CLIP ranges from load.in")
    return ranges


def yyyymmddhh_to_components(val: int) -> Tuple[int, int, int, int]:
    s = f"{val:010d}"
    y = int(s[0:4])
    m = int(s[4:6])
    d = int(s[6:8])
    h = int(s[8:10])
    return y, m, d, h


def apply_clips_to_load_act(
        df: pd.DataFrame,
        clip_ranges: List[Tuple[int, int]],
        date_col: str,
        time_col: str,
        load_col: str,
) -> pd.DataFrame:
    """
    For each CLIP [start_yyyymmddHH, end_yyyymmddHH], set load_col (load_act) to NaN
    for HH00 and HH30 of each hour in the range (inclusive).

    - If start == end (single timestamp CLIP), only that 1 hour is clipped.
    - Forecast columns (e.g., load_fcst, load_s1) are left unchanged.
    """
    out = df.copy()

    out[date_col] = out[date_col].astype(int)
    out[time_col] = out[time_col].astype(int)

    # Get min/max date from data to guard ranges
    min_date_int = int(out[date_col].min())
    max_date_int = int(out[date_col].max())

    bad_pairs = set()  # (date_int, time_int)

    for start, end in clip_ranges:
        # safety: if start > end, skip
        if start > end:
            continue

        cur = start
        max_steps = 24 * 365 * 10  # hard cap: 10 years of hours

        steps = 0
        while True:
            steps += 1
            if steps > max_steps:
                # something is wrong with this CLIP range; break
                break

            try:
                y, m, d, h = yyyymmddhh_to_components(cur)
                cur_ts = pd.Timestamp(year=y, month=m, day=d, hour=h)
            except Exception:
                # invalid date/time; stop expanding this range
                break

            date_val = int(f"{y:04d}{m:02d}{d:02d}")

            # skip if outside the actual data range
            if date_val < min_date_int or date_val > max_date_int:
                # once we leave the range, break for this CLIP to avoid nonsense
                break

            # mark both HH00 and HH30 for this hour
            for minute in (0, 30):
                tval = h * 100 + minute
                bad_pairs.add((date_val, tval))

            if cur == end:
                # finished this CLIP range
                break

            # move forward 1 hour safely
            try:
                cur_ts_next = cur_ts + pd.Timedelta(hours=1)
            except Exception:
                break

            cur = int(cur_ts_next.strftime("%Y%m%d%H"))

    # apply mask
    mask_bad = out.apply(
        lambda r: (int(r[date_col]), int(r[time_col])) in bad_pairs,
        axis=1,
    )
    n_bad = int(mask_bad.sum())
    print(f"Marking {n_bad} half-hours as NaN in {load_col} based on load.in CLIPs")

    out.loc[mask_bad, load_col] = np.nan
    return out


# ---------------- STEP 3: BUILD TIMESTAMP ---------------- #

def add_timestamp(df: pd.DataFrame, date_col: str, time_col: str) -> pd.DataFrame:
    out = df.copy()
    out[date_col] = out[date_col].astype(str)
    out[time_col] = out[time_col].astype(str).str.zfill(4)

    out["year"] = out[date_col].str.slice(0, 4).astype(int)
    out["month"] = out[date_col].str.slice(4, 6).astype(int)
    out["day"] = out[date_col].str.slice(6, 8).astype(int)
    out["hour"] = out[time_col].str.slice(0, 2).astype(int)
    out["minute"] = out[time_col].str.slice(2, 4).astype(int)

    out["timestamp"] = pd.to_datetime(out[["year", "month", "day", "hour", "minute"]])
    return out.drop(columns=["year", "month", "day", "hour", "minute"])


# ---------------- STEP 4: GAP DETECTION ---------------- #

def detect_nan_gaps(df: pd.DataFrame, load_col: str) -> List[GapSegment]:
    d = df.sort_values("timestamp").reset_index(drop=True)
    mask = d[load_col].isna().values

    segments: List[GapSegment] = []
    n = len(d)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue

        start_idx = i
        while i + 1 < n and mask[i + 1]:
            i += 1
        end_idx = i

        start_ts = d.loc[start_idx, "timestamp"]
        end_ts = d.loc[end_idx, "timestamp"]
        length = end_idx - start_idx + 1
        length_hours = length * 0.5  # 30 min steps

        segments.append(GapSegment(start_ts, end_ts, length, length_hours))
        i += 1

    return segments


# ---------------- STEP 5: PROFILE BUILDING ---------------- #

def build_season_weekday_profile(df: pd.DataFrame, load_col: str) -> pd.DataFrame:
    d = df.dropna(subset=[load_col]).copy()
    d["month"] = d["timestamp"].dt.month
    d["dow"] = d["timestamp"].dt.dayofweek
    d["is_weekend"] = d["dow"].isin([5, 6]).astype(int)
    d["hour"] = d["timestamp"].dt.hour
    d["minute"] = d["timestamp"].dt.minute

    conditions = [
        d["month"].isin([12, 1, 2]),
        d["month"].isin([6, 7, 8]),
    ]
    choices = ["winter", "summer"]
    d["season"] = np.select(conditions, choices, default="shoulder")

    profile = (
        d.groupby(["season", "is_weekend", "hour", "minute"])[load_col]
        .mean()
        .reset_index()
        .rename(columns={load_col: "avg_load"})
    )
    return profile


def get_profile_value(profile: pd.DataFrame, ts: pd.Timestamp) -> Optional[float]:
    month = ts.month
    dow = ts.dayofweek
    hour = ts.hour
    minute = ts.minute

    is_weekend = int(dow in [5, 6])
    if month in [12, 1, 2]:
        season = "winter"
    elif month in [6, 7, 8]:
        season = "summer"
    else:
        season = "shoulder"

    row = profile[
        (profile["season"] == season)
        & (profile["is_weekend"] == is_weekend)
        & (profile["hour"] == hour)
        & (profile["minute"] == minute)
        ]
    if row.empty:
        return None
    return float(row["avg_load"].iloc[0])


# ---------------- STEP 6: GAP FILLING METHODS ---------------- #

def fill_small_gap_linear(df: pd.DataFrame, seg: GapSegment, load_col: str) -> None:
    """
    For small gaps (<= 3 hours): linear interpolation between neighbors.
    """
    d = df.sort_values("timestamp")
    idx = d.index
    ts = d["timestamp"]

    start_pos = ts[ts == seg.start_ts].index[0]
    end_pos = ts[ts == seg.end_ts].index[0]

    before_pos = start_pos - 1
    after_pos = end_pos + 1
    if before_pos < 0 or after_pos >= len(d):
        return

    before_val = d.loc[before_pos, load_col]
    after_val = d.loc[after_pos, load_col]
    if pd.isna(before_val) or pd.isna(after_val):
        return

    n_total = seg.length + 2
    interp_vals = np.linspace(before_val, after_val, n_total)

    fill_positions = list(range(start_pos, end_pos + 1))
    for j, pos in enumerate(fill_positions, start=1):
        df.loc[idx[pos], load_col] = interp_vals[j]


def fill_medium_gap_profile(df: pd.DataFrame, seg: GapSegment, profile: pd.DataFrame, load_col: str) -> None:
    """
    For medium gaps (4-12 hours): use season x weekend x hour profile,
    scaled to match neighboring values.
    """
    d = df.sort_values("timestamp")
    idx = d.index
    ts = d["timestamp"]

    start_pos = ts[ts == seg.start_ts].index[0]
    end_pos = ts[ts == seg.end_ts].index[0]

    before_pos = start_pos - 1
    after_pos = end_pos + 1

    before_val = d.loc[before_pos, load_col] if before_pos >= 0 else None
    after_val = d.loc[after_pos, load_col] if after_pos < len(d) else None

    missing_ts = pd.date_range(seg.start_ts, seg.end_ts, freq=FREQ)

    prof_vals = []
    for t in missing_ts:
        pv = get_profile_value(profile, t)
        prof_vals.append(pv if pv is not None else np.nan)
    prof_vals = np.array(prof_vals, dtype=float)
    if np.all(np.isnan(prof_vals)):
        return

    prof_avg = np.nanmean(prof_vals)
    scale = 1.0
    if prof_avg and not np.isnan(prof_avg):
        if before_val is not None and not pd.isna(before_val) and after_val is not None and not pd.isna(after_val):
            neighbor_avg = (before_val + after_val) / 2.0
            scale = neighbor_avg / prof_avg
        elif before_val is not None and not pd.isna(before_val):
            scale = before_val / prof_avg
        elif after_val is not None and not pd.isna(after_val):
            scale = after_val / prof_avg

    filled_vals = prof_vals * scale
    for t, val in zip(missing_ts, filled_vals):
        pos = ts[ts == t].index
        if len(pos) == 0:
            continue
        df.loc[pos[0], load_col] = val


def fill_large_gap_neighbor_blend(df: pd.DataFrame, seg: GapSegment, load_col: str) -> None:
    """
    For large gaps (> 12 hours): neighbor-day blend.
    (You may later choose to drop these days from training/labeling.)
    """
    d = df.sort_values("timestamp")
    ts = d["timestamp"]

    missing_ts = pd.date_range(seg.start_ts, seg.end_ts, freq=FREQ)
    for t in missing_ts:
        prev_t = t - pd.Timedelta(days=1)
        next_t = t + pd.Timedelta(days=1)
        candidates = []

        pos_prev = ts[ts == prev_t].index
        if len(pos_prev) > 0:
            val_prev = d.loc[pos_prev[0], load_col]
            if not pd.isna(val_prev):
                candidates.append(val_prev)

        pos_next = ts[ts == next_t].index
        if len(pos_next) > 0:
            val_next = d.loc[pos_next[0], load_col]
            if not pd.isna(val_next):
                candidates.append(val_next)

        if len(candidates) == 0:
            continue

        fill_val = float(np.mean(candidates))
        pos_cur = ts[ts == t].index
        if len(pos_cur) > 0:
            df.loc[pos_cur[0], load_col] = fill_val


def fill_gaps(df: pd.DataFrame, load_col: str) -> Tuple[pd.DataFrame, List[GapSegment]]:
    """
    Detect NaN gaps in load_col and fill them according to:
      - 1-3 hours  -> linear interpolation
      - 4-12 hours -> seasonal profile
      - >12 hours  -> neighbor-day blend (can later drop these days)
    """
    df = df.copy()
    df.sort_values("timestamp", inplace=True)

    segments = detect_nan_gaps(df, load_col)
    if not segments:
        print("No NaN gaps detected in", load_col)
        return df, []

    print(f"Detected {len(segments)} NaN gap segments in {load_col}.")
    profile = build_season_weekday_profile(df, load_col)

    for seg in segments:
        if seg.length_hours <= SMALL_GAP_HOURS:
            print(f"Small gap ({seg.length_hours}h): {seg.start_ts} -> {seg.end_ts} -> linear")
            fill_small_gap_linear(df, seg, load_col)
        elif seg.length_hours <= MEDIUM_GAP_HOURS:
            print(f"Medium gap ({seg.length_hours}h): {seg.start_ts} -> {seg.end_ts} -> profile")
            fill_medium_gap_profile(df, seg, profile, load_col)
        else:
            print(f"Large gap ({seg.length_hours}h): {seg.start_ts} -> {seg.end_ts} -> neighbor blend")
            fill_large_gap_neighbor_blend(df, seg, load_col)

    return df, segments


# ---------------- OPTIONAL QC PLOT ---------------- #

def plot_day_before_after(df_orig: pd.DataFrame, df_filled: pd.DataFrame, load_col: str, day: str) -> None:
    day_dt = pd.to_datetime(day).date()
    o = df_orig[df_orig["timestamp"].dt.date == day_dt]
    f = df_filled[df_filled["timestamp"].dt.date == day_dt]

    plt.figure(figsize=(10, 5))
    plt.plot(o["timestamp"], o[load_col], marker="o", label="original", alpha=0.6)
    plt.plot(f["timestamp"], f[load_col], marker="x", label="filled", alpha=0.8)
    plt.title(f"Load Before vs After Filling - {day}")
    plt.xlabel("Time")
    plt.ylabel("Load")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------- MAIN ---------------- #

def main():
    print("=" * 60)
    print("LOAD DATA PROCESSING WITH GAP FILLING")
    print("=" * 60)

    # 1. Load TotalTable from JSON
    print("\nStep 1: Loading data from JSON...")
    df_raw = load_total_table(JSON_PATH)
    print(f"Loaded {len(df_raw)} records")

    # 1.5 NEW: Convert sentinel values to NaN
    print("\nStep 1.5: Converting sentinel values to NaN...")
    df_clean = convert_sentinel_to_nan(df_raw, LOAD_COL)

    # 1.6 NEW: Validate data
    validate_load_data(df_clean, LOAD_COL)

    # 2. Parse CLIP ranges and set load_act to NaN
    print("Step 2: Processing CLIP ranges from load.in...")
    clip_ranges = parse_clip_ranges(LOAD_IN_PATH)
    df_clipped = apply_clips_to_load_act(
        df_clean, clip_ranges, DATE_COL, TIME_COL, LOAD_COL
    )

    # 3. Add timestamp
    print("\nStep 3: Building timestamps...")
    df_ts = add_timestamp(df_clipped, DATE_COL, TIME_COL)
    df_before_fill = df_ts.copy()

    # 4. Fill gaps in load_act
    print("\nStep 4: Detecting and filling gaps...")
    df_filled, segments = fill_gaps(df_ts, LOAD_COL)

    # 5. Rebuild date/time as ints, drop timestamp for CSV
    print("\nStep 5: Preparing output...")
    df_filled[DATE_COL] = df_filled["timestamp"].dt.strftime("%Y%m%d").astype(int)
    df_filled[TIME_COL] = df_filled["timestamp"].dt.strftime("%H%M").astype(int)
    df_out = df_filled.drop(columns=["timestamp"])

    # 6. Save to CSV
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n{'=' * 60}")
    print("[OK] SUCCESS!")
    print(f"{'=' * 60}")
    print(f"Output: {OUTPUT_CSV}")
    print(f"Total rows: {len(df_out)}")
    print(f"Gaps filled: {len(segments)}")
    print("=" * 60)

    # Optional QC
    # plot_day_before_after(df_before_fill, df_filled, LOAD_COL, "2023-07-15")


if __name__ == "__main__":
    main()