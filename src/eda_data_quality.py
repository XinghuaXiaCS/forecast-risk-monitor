"""
eda_data_quality.py

Fully parse load_actual_fcst_data.json including nested AllSolves,
then run basic data quality checks (missing, duplicates, outliers, etc.).

Usage:
    python eda_load_json_allsolves.py
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ========================
# CONFIG
# ========================

FILE_PATH = "load_actual_fcst_data.json"  # adjust if needed

# Optional: if the flattened data has datetime and value columns, you can fill these later
TIME_COL: Optional[str] = None   # e.g. "timestamp"
VALUE_COL: Optional[str] = None  # e.g. "load_actual" or "Fcst"


# ========================
# UTILS
# ========================

def load_raw_json(path: str) -> Any:
    if not os.path.exists(path):
        print(f"ERROR: File not found: {path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    print(f"\nLoaded raw JSON from {path}")
    print(f"Top-level type: {type(obj).__name__}")
    return obj


def pretty_print_top_structure(obj: Any) -> None:
    """Print top-level keys and types to understand the JSON structure."""
    print("\n=== TOP-LEVEL STRUCTURE ===")
    if isinstance(obj, dict):
        for k, v in obj.items():
            print(f"{k:12s} -> type={type(v).__name__}")
    elif isinstance(obj, list):
        print(f"Top-level is a list with length {len(obj)}")
        if obj:
            print("First element type:", type(obj[0]).__name__)
            if isinstance(obj[0], dict):
                print("First element keys:", list(obj[0].keys()))
    else:
        print("Top-level is:", obj)


# ========================
# FLATTENING LOGIC
# ========================

def flatten_top_record(obj: Dict[str, Any]) -> pd.DataFrame:
    """
    Flatten the top-level record (SiteID, Units, DailyNObs, FlatLined, TimeFormat, etc.)
    into a single-row DataFrame.
    """
    df_top = pd.json_normalize(obj)
    print("\n=== TOP-LEVEL FLATTENED DATAFRAME (1 row) ===")
    print(df_top.head())
    return df_top


def flatten_allsolves(obj: Dict[str, Any]) -> Optional[pd.DataFrame]:
    """
    Try to flatten the 'AllSolves' structure into a tabular DataFrame.

    This function is intentionally generic; it will:
    - Detect if AllSolves is a dict or list
    - json_normalize it
    - If it has nested lists (e.g. per-solve series), it will try to explode them
    """
    if "AllSolves" not in obj:
        print("\nNo 'AllSolves' key found in JSON.")
        return None

    allsolves = obj["AllSolves"]
    print(f"\n=== AllSolves type: {type(allsolves).__name__} ===")

    # Case 1: AllSolves is already a list of dicts
    if isinstance(allsolves, list):
        print(f"AllSolves is a list with length {len(allsolves)}")
        df = pd.json_normalize(allsolves)
        print("\nAllSolves flattened (list) head:")
        print(df.head())
        return df

    # Case 2: AllSolves is a dict (likely your case)
    if isinstance(allsolves, dict):
        print("AllSolves keys:", list(allsolves.keys()))
        df = pd.json_normalize(allsolves)
        print("\nAllSolves flattened (dict) head:")
        print(df.head())

        # If any column is a list, try to explode it
        list_cols = [c for c in df.columns if df[c].apply(lambda x: isinstance(x, list)).any()]
        if list_cols:
            print("\nDetected list-like columns inside AllSolves:", list_cols)
            # For simplicity, explode only the first list column deeply
            col = list_cols[0]
            print(f"Exploding on list column: {col}")
            df_exploded = df.explode(col, ignore_index=True)

            # Normalize the exploded dicts in that column (if they are dicts)
            if df_exploded[col].apply(lambda x: isinstance(x, dict)).any():
                nested = pd.json_normalize(df_exploded[col])
                # Attach parent columns
                parent_cols = [c for c in df_exploded.columns if c != col]
                df_flat = pd.concat([df_exploded[parent_cols].reset_index(drop=True),
                                     nested.reset_index(drop=True)], axis=1)
                print("\nAllSolves exploded & nested normalized head:")
                print(df_flat.head())
                return df_flat
            else:
                print("\nExploded list column does not contain dicts; returning exploded frame.")
                return df_exploded

        return df

    print("\nAllSolves is neither dict nor list; cannot flatten generically.")
    print("Value:", allsolves)
    return None


# ========================
# DATA QUALITY CHECKS
# ========================

def basic_overview(df: pd.DataFrame, name: str = "") -> None:
    print(f"\n=== BASIC INFO {('('+name+')') if name else ''} ===")
    df.info()
    print("\nDESCRIBE (numeric):")
    print(df.describe().T)
    print("\nDESCRIBE (object/category):")
    try:
        print(df.describe(include=["object", "category"]).T)
    except ValueError:
        print("No object/category columns.")


def check_missing(df: pd.DataFrame, name: str = "") -> pd.DataFrame:
    missing_count = df.isna().sum()
    missing_pct = df.isna().mean() * 100
    missing_df = pd.DataFrame({
        "missing_count": missing_count,
        "missing_pct": missing_pct.round(2)
    }).sort_values("missing_pct", ascending=False)
    print(f"\n=== MISSING VALUES PER COLUMN {('('+name+')') if name else ''} ===")
    print(missing_df)
    return missing_df


def check_duplicates(df: pd.DataFrame, name: str = "", key_cols: Optional[List[str]] = None) -> None:
    print(f"\n=== DUPLICATES {('('+name+')') if name else ''} ===")
    df_str = df.astype(str)
    dup_all = df_str.duplicated().sum()
    print(f"Duplicated full rows (stringified): {dup_all}")
    if key_cols:
        missing_keys = [c for c in key_cols if c not in df.columns]
        if missing_keys:
            print(f"WARNING: key_cols {missing_keys} not in dataframe columns; skipping key-based duplicates.")
        else:
            dup_key = df_str.duplicated(subset=key_cols).sum()
            print(f"Duplicated on keys {key_cols} (stringified): {dup_key}")


def check_outliers_iqr(df: pd.DataFrame, name: str = "") -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    print(f"\nNumeric columns {('('+name+')') if name else ''}: {numeric_cols}")
    rows = []
    for col in numeric_cols:
        col_series = df[col].dropna()
        if col_series.empty:
            continue
        Q1 = col_series.quantile(0.25)
        Q3 = col_series.quantile(0.75)
        IQR = Q3 - Q1
        lb = Q1 - 1.5 * IQR
        ub = Q3 + 1.5 * IQR
        n_out = ((col_series < lb) | (col_series > ub)).sum()
        rows.append({
            "column": col,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "lower_bound": lb,
            "upper_bound": ub,
            "n_outliers": n_out,
        })
    out_df = pd.DataFrame(rows).set_index("column") if rows else pd.DataFrame()
    print(f"\n=== IQR OUTLIERS SUMMARY {('('+name+')') if name else ''} ===")
    if out_df.empty:
        print("No numeric columns or no data.")
    else:
        print(out_df)
    return out_df


def check_correlation(df: pd.DataFrame, name: str = "") -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        print(f"\nNot enough numeric columns for correlation matrix {('('+name+')') if name else ''}.")
        return pd.DataFrame()
    corr = df[numeric_cols].corr()
    print(f"\n=== CORRELATION MATRIX {('('+name+')') if name else ''} ===")
    print(corr)
    return corr


def parse_datetime(df: pd.DataFrame, col: Optional[str]) -> pd.DataFrame:
    if col is None or col not in df.columns:
        return df
    df = df.copy()
    df[col] = pd.to_datetime(df[col], errors="coerce")
    print(f"\nParsed '{col}' as datetime. Invalid/missing: {df[col].isna().sum()}")
    return df


def plot_time_series(df: pd.DataFrame, time_col: Optional[str], value_col: Optional[str]) -> None:
    if not time_col or not value_col:
        return
    if time_col not in df.columns or value_col not in df.columns:
        print(f"\nCannot plot: '{time_col}' or '{value_col}' not in columns.")
        return
    df2 = df[[time_col, value_col]].dropna().sort_values(time_col)
    if df2.empty:
        print(f"\nNo data to plot for {value_col} over {time_col}.")
        return
    plt.figure(figsize=(10, 4))
    plt.plot(df2[time_col], df2[value_col])
    plt.title(f"{value_col} over time")
    plt.xlabel(time_col)
    plt.ylabel(value_col)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# ========================
# MAIN
# ========================

def main():
    raw = load_raw_json(FILE_PATH)
    pretty_print_top_structure(raw)

    # Expecting the JSON to be a single dict (like your example)
    if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
        record = raw[0]
    elif isinstance(raw, dict):
        record = raw
    else:
        print("\nUnsupported top-level shape for this script (expected dict or single-element list of dict).")
        sys.exit(1)

    # 1) Flatten top-level
    df_top = flatten_top_record(record)
    basic_overview(df_top, name="TOP")
    check_missing(df_top, name="TOP")
    check_duplicates(df_top, name="TOP")
    check_outliers_iqr(df_top, name="TOP")
    check_correlation(df_top, name="TOP")

    # 2) Flatten AllSolves (the nested interesting part)
    df_allsolves = flatten_allsolves(record)
    if df_allsolves is not None:
        # Optionally parse datetime if you know the column
        df_allsolves = parse_datetime(df_allsolves, TIME_COL)

        basic_overview(df_allsolves, name="AllSolves")
        check_missing(df_allsolves, name="AllSolves")
        check_duplicates(df_allsolves, name="AllSolves")
        check_outliers_iqr(df_allsolves, name="AllSolves")
        check_correlation(df_allsolves, name="AllSolves")

        # Optional plot if you later fill TIME_COL, VALUE_COL
        plot_time_series(df_allsolves, TIME_COL, VALUE_COL)
    else:
        print("\nCould not flatten AllSolves; only top-level EDA was run.")


if __name__ == "__main__":
    main()
