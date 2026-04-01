"""
COMPLETE Risk Features Builder with Interaction Features 

Builds a daily feature table for Forecast Risk Monitor.
This is a COMPLETE, STANDALONE file that includes:
- All base features (calendar, load, error history, DTW, temp sensitivity, weather regimes)
- All ultra-enhanced weather features (~93 features from 7 weather variables)
- 15 interaction features capturing non-linear relationships

USAGE:
    python risk_features_builder_complete_combined.py

OUTPUT:
    daily_risk_features.csv with all features

FEATURES INCLUDED:
1. Calendar features (~15): day of week, month, season, holidays, etc.
2. Load features (~20): mean, std, max, rolling averages, volatility, etc.
3. Error history (~10): mae/mbe/maxe lags for different models
4. DTW shape features (1): time series similarity
5. Temperature sensitivity (~4): CDD/HDD interactions with load
6. Weather regimes (~4): k-means clusters of weather patterns
7. Ultra-enhanced weather (~93):
   - Temperature (20 features): volatility, trends, shocks, streaks
   - Humidity (10 features): dew point, apparent temp, dynamics
   - Wind (21 features): speed, direction vectors, volatility
   - Rain (9 features): patterns, streaks, concentration
   - Cloud (10 features): opacity, streaks, solar correlation
   - Solar (12 features): efficiency, clear sky comparison
   - Advanced (11 features): correlations, percentiles, regime dynamics
8. NEW: INTERACTION FEATURES (15):
   - Cloud-solar: blocking, opacity impact
   - Temperature: instability, heat stress, shocks
   - Rain: wet spell intensity, concentration
   - ErrorxWeather: maexcloud, maexheat, maexwind
   - LoadxWeather: heat-load stress, load-weather stress
   - Compound: multi-volatility, extreme-load, regime-change

Expected total: ~155 features (depends on available data)
Expected improvement: +1.0-2.5% ROC-AUC

FIXES (from original version):
- Fixed unsafe idxmax() without NaN handling
- Added protection against infinite loops in SWITCH parsing
- Fixed division by zero in temperature sensitivity calculation
- Improved k-means memory efficiency
- Added validation for temperature column selection
- Removed redundant type conversions
- Better DTW normalization handling
- Added input validation
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Sequence, Tuple

import numpy as np
import pandas as pd

# ---------------- CONFIG ---------------- #

LOAD_PATH = Path("load.csv")
DAILY_LABELS_PATH = Path("daily_labels.csv")
WEATHER_PATH = Path("NZ_CHRISTCHURCH_CH_ZONE Full Weather Data.csv")
SWT_PATH = Path("nz_christchurch_ch.swt")

OUTPUT_FEATURES_PATH = Path("daily_risk_features.csv")

DATE_COL = "date"
TIME_COL = "time"
LOAD_ACTUAL_COL = "load_act"

# primary model used in DTW shape comparison
PRIMARY_MODEL_COL = "load_s1"

# Base temperature for CDD/HDD
CDD_HDD_BASE_TEMP = 18.0

# Number of weather regimes
WEATHER_REGIMES_K = 4

# Optional zone column
ZONE_COL: Optional[str] = None  # set to "SiteID" if you later add that


# ---------------- BASIC HELPERS ---------------- #

def yyyymmdd_to_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str), format="%Y%m%d")


def add_timestamp(df: pd.DataFrame,
                  date_col: str = DATE_COL,
                  time_col: str = TIME_COL) -> pd.DataFrame:
    out = df.copy()
    out[date_col] = out[date_col].astype(str)
    out[time_col] = out[time_col].astype(str).str.zfill(4)

    out["year"] = out[date_col].str.slice(0, 4).astype(int)
    out["month"] = out[date_col].str.slice(4, 6).astype(int)
    out["day"] = out[date_col].str.slice(6, 8).astype(int)
    out["hour"] = out[time_col].str.slice(0, 2).astype(int)
    out["minute"] = out[time_col].str.slice(2, 4).astype(int)

    out["timestamp"] = pd.to_datetime(
        out[["year", "month", "day", "hour", "minute"]],
        utc=False,
    )
    return out.drop(columns=["year", "month", "day", "hour", "minute"])


# ---------------- SWT PARSING ---------------- #

def parse_swt_file(path: Path) -> pd.DataFrame:
    """
    Parse a .swt file to get holiday & switch dates.
    FIXED: Added protection against infinite loops.
    """
    holidays = set()
    switch_dates = set()

    if not path.exists():
        return pd.DataFrame(columns=[DATE_COL, "is_holiday_swt", "is_switch_swt"])

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("!"):
                continue
            if "!" in line:
                line = line.split("!", 1)[0].strip()

            if line.startswith("HOLIDAY"):
                parts = line.split()
                if len(parts) >= 2:
                    d_str = parts[1]
                    try:
                        d_int = int(d_str[:8])
                        holidays.add(d_int)
                    except (ValueError, IndexError):
                        continue

            elif line.startswith("SWITCH"):
                parts = line.split()
                if len(parts) >= 3:
                    start_str = parts[1]
                    end_str = parts[2]
                    try:
                        d_start = int(start_str[:8])
                        d_end = int(end_str[:8])
                    except (ValueError, IndexError):
                        continue

                    # Guard against malformed ranges
                    if d_start > d_end:
                        print(f"Warning: Skipping malformed SWITCH range {d_start} > {d_end}")
                        continue

                    # Add protection against infinite loops
                    current = d_start
                    max_iterations = 365 * 10  # 10 years max
                    iteration = 0

                    while current <= d_end and iteration < max_iterations:
                        switch_dates.add(current)
                        try:
                            dt = pd.to_datetime(str(current), format="%Y%m%d")
                            dt_next = dt + pd.Timedelta(days=1)
                            current = int(dt_next.strftime("%Y%m%d"))
                        except (ValueError, OverflowError) as e:
                            print(f"Warning: Date parsing error for {current}: {e}")
                            break
                        iteration += 1

                    if iteration >= max_iterations:
                        print(f"Warning: SWITCH range {d_start}-{d_end} exceeded max iterations")

    all_dates = sorted(holidays.union(switch_dates))
    if not all_dates:
        return pd.DataFrame(columns=[DATE_COL, "is_holiday_swt", "is_switch_swt"])

    df = pd.DataFrame({DATE_COL: all_dates})
    df["is_holiday_swt"] = df[DATE_COL].isin(holidays).astype(int)
    df["is_switch_swt"] = df[DATE_COL].isin(switch_dates).astype(int)
    return df


# ---------------- CALENDAR FEATURES ---------------- #

def build_calendar_features(dates: pd.Series,
                            swt_df: Optional[pd.DataFrame]) -> pd.DataFrame:
    """
    Features:
        - date, date_dt
        - dow, is_weekend
        - month, season, season_phase
        - is_holiday (from SWT)
        - is_business_day
        - is_holiday_adjacent
    """
    out = pd.DataFrame({DATE_COL: dates.drop_duplicates().astype(int)})
    out["date_dt"] = yyyymmdd_to_datetime(out[DATE_COL])
    out["dow"] = out["date_dt"].dt.dayofweek
    out["is_weekend"] = out["dow"].isin([5, 6]).astype(int)
    out["month"] = out["date_dt"].dt.month

    # season: winter/summer/shoulder (Southern Hemisphere)
    conds = [
        out["month"].isin([12, 1, 2]),
        out["month"].isin([6, 7, 8]),
    ]
    choices = ["winter", "summer"]
    out["season"] = np.select(conds, choices, default="shoulder")

    # season phase (0 early, 1 mid, 2 late in year)
    def season_phase_from_month(m: int) -> int:
        if m <= 4:
            return 0
        elif m <= 8:
            return 1
        else:
            return 2

    out["season_phase"] = out["month"].apply(season_phase_from_month)

    # merge SWT
    if swt_df is not None and not swt_df.empty:
        out = out.merge(swt_df, on=DATE_COL, how="left")
    else:
        out["is_holiday_swt"] = 0
        out["is_switch_swt"] = 0

    out["is_holiday"] = out["is_holiday_swt"].fillna(0).astype(int)
    out["is_business_day"] = ((out["is_weekend"] == 0) & (out["is_holiday"] == 0)).astype(int)

    # is_holiday_adjacent: day before or after a holiday
    holiday_dates = set(out.loc[out["is_holiday"] == 1, DATE_COL].tolist())
    adj_dates = set()
    for d in holiday_dates:
        try:
            dt = pd.to_datetime(str(d), format="%Y%m%d")
            prev_d = int((dt - pd.Timedelta(days=1)).strftime("%Y%m%d"))
            next_d = int((dt + pd.Timedelta(days=1)).strftime("%Y%m%d"))
            adj_dates.add(prev_d)
            adj_dates.add(next_d)
        except (ValueError, OverflowError):
            continue

    out["is_holiday_adjacent"] = out[DATE_COL].isin(adj_dates).astype(int)

    return out


# ---------------- WEATHER LOADING & FEATURES ---------------- #

def load_weather_df(weather_path: Path) -> pd.DataFrame:
    """
    Load weather CSV with metadata header.
    """
    if not weather_path.exists():
        raise FileNotFoundError(weather_path)

    header_idx = None
    with weather_path.open("r", encoding="utf-8", errors="ignore") as f:
        for i, line in enumerate(f):
            if line.lower().startswith("date,time") or line.lower().startswith("date,") and "time" in line.lower():
                header_idx = i
                break
    if header_idx is None:
        raise ValueError("Could not find 'date,time' header in weather file")

    df = pd.read_csv(weather_path, skiprows=header_idx)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def build_weather_daily_features(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    ULTRA-ENHANCED: Extract ALL weather features including advanced derived features.

    Feature Tiers:
    - Basic: mean/min/max/range statistics (56 features)
    - Tier 1: Physical calculations, wind vectors, persistence (15 features)
    - Tier 2: Volatility, acceleration, anomalies (12 features)
    - Tier 3: Rolling correlations, optical depth, advanced ratios (10 features)

    Total: ~93 weather features
    """
    df = weather_df.copy()
    df[DATE_COL] = df[DATE_COL].astype(int)
    if TIME_COL in df.columns:
        df[TIME_COL] = df[TIME_COL].astype(int)

    # Define weather variable mappings
    weather_vars = {
        'temp': 'tempc', 'humid': 'humid', 'wind_speed': 'windmps',
        'wind_dir': 'wdir', 'rain': 'rainmm', 'cloud': 'cloud8',
        'solar_rad': 'radkjm2',
    }

    # Find available columns
    available_cols = {}
    for var_name, pattern in weather_vars.items():
        candidates = [c for c in df.columns if pattern in c.lower()]
        if candidates:
            available_cols[var_name] = candidates[0]
            print(f"  Found {var_name}: {candidates[0]}")

    if 'temp' not in available_cols:
        raise ValueError("Temperature column is required")

    # Convert to numeric
    for col in available_cols.values():
        df[col] = pd.to_numeric(df[col], errors='coerce')

    grouped = df.groupby(DATE_COL)
    daily = pd.DataFrame({DATE_COL: df[DATE_COL].unique()})
    daily = daily.sort_values(DATE_COL).reset_index(drop=True)

    # ====================== BASIC STATISTICS ======================

    # TEMPERATURE FEATURES (14)
    temp_col = available_cols['temp']
    temp_stats = grouped[temp_col].agg(['mean', 'max', 'min']).reset_index()
    temp_stats.columns = [DATE_COL, 'temp_mean', 'temp_max', 'temp_min']
    daily = daily.merge(temp_stats, on=DATE_COL, how='left')

    daily['temp_range'] = daily['temp_max'] - daily['temp_min']
    daily['temp_mean_lag1'] = daily['temp_mean'].shift(1)
    daily['temp_mean_ramp'] = daily['temp_mean'] - daily['temp_mean_lag1']

    t = daily['temp_mean']
    daily['CDD'] = np.maximum(t - CDD_HDD_BASE_TEMP, 0.0)
    daily['HDD'] = np.maximum(CDD_HDD_BASE_TEMP - t, 0.0)

    date_dt = yyyymmdd_to_datetime(daily[DATE_COL])
    daily['doy'] = date_dt.dt.dayofyear
    daily['month'] = date_dt.dt.month
    climo = daily.groupby('doy')['temp_mean'].mean().rename('temp_climo_mean')
    daily = daily.merge(climo, on='doy', how='left')
    daily['temp_dev_from_norm'] = daily['temp_mean'] - daily['temp_climo_mean']

    q90, q10 = daily['temp_mean'].quantile(0.9), daily['temp_mean'].quantile(0.1)
    daily['is_heatwave_day'] = (daily['temp_mean'] >= q90).astype(int)
    daily['is_coldsnap_day'] = (daily['temp_mean'] <= q10).astype(int)

    ramp_abs = daily['temp_mean_ramp'].abs()
    daily['temp_shock_indicator'] = (ramp_abs >= ramp_abs.quantile(0.9)).astype(int)

    # HUMIDITY FEATURES (8)
    if 'humid' in available_cols:
        humid_col = available_cols['humid']
        humid_stats = grouped[humid_col].agg(['mean', 'max', 'min']).reset_index()
        humid_stats.columns = [DATE_COL, 'humid_mean', 'humid_max', 'humid_min']
        daily = daily.merge(humid_stats, on=DATE_COL, how='left')
        daily['humid_range'] = daily['humid_max'] - daily['humid_min']
        daily['humid_mean_lag1'] = daily['humid_mean'].shift(1)
        daily['humid_ramp'] = daily['humid_mean'] - daily['humid_mean_lag1']
        daily['is_high_humidity'] = (daily['humid_mean'] >= 80).astype(int)
        daily['is_low_humidity'] = (daily['humid_mean'] <= 40).astype(int)

    # WIND SPEED FEATURES (9)
    if 'wind_speed' in available_cols:
        wind_col = available_cols['wind_speed']
        wind_stats = grouped[wind_col].agg(['mean', 'max', 'min', 'std']).reset_index()
        wind_stats.columns = [DATE_COL, 'wind_mean', 'wind_max', 'wind_min', 'wind_std']
        daily = daily.merge(wind_stats, on=DATE_COL, how='left')
        daily['wind_mean_lag1'] = daily['wind_mean'].shift(1)
        daily['wind_ramp'] = daily['wind_mean'] - daily['wind_mean_lag1']
        daily['wind_volatility'] = daily['wind_std'] / (daily['wind_mean'] + 0.1)
        daily['is_high_wind_day'] = (daily['wind_max'] >= daily['wind_max'].quantile(0.9)).astype(int)
        daily['is_calm_day'] = (daily['wind_mean'] <= daily['wind_mean'].quantile(0.1)).astype(int)

    # RAINFALL FEATURES (7)
    if 'rain' in available_cols:
        rain_col = available_cols['rain']
        rain_stats = grouped[rain_col].agg(['sum', 'max']).reset_index()
        rain_stats.columns = [DATE_COL, 'rain_total', 'rain_max_hourly']
        daily = daily.merge(rain_stats, on=DATE_COL, how='left')
        daily['is_rainy_day'] = (daily['rain_total'] > 1.0).astype(int)
        daily['is_heavy_rain_day'] = (daily['rain_total'] > 10.0).astype(int)
        daily['rain_total_lag1'] = daily['rain_total'].shift(1)
        daily['rain_3day'] = daily['rain_total'].rolling(3, min_periods=1).sum()
        daily['rain_7day'] = daily['rain_total'].rolling(7, min_periods=1).sum()

    # CLOUD COVER FEATURES (7)
    if 'cloud' in available_cols:
        cloud_col = available_cols['cloud']
        cloud_stats = grouped[cloud_col].agg(['mean', 'max', 'min']).reset_index()
        cloud_stats.columns = [DATE_COL, 'cloud_mean', 'cloud_max', 'cloud_min']
        daily = daily.merge(cloud_stats, on=DATE_COL, how='left')
        daily['cloud_mean_lag1'] = daily['cloud_mean'].shift(1)
        daily['cloud_change'] = daily['cloud_mean'] - daily['cloud_mean_lag1']
        daily['is_cloudy_day'] = (daily['cloud_mean'] >= 6).astype(int)
        daily['is_clear_day'] = (daily['cloud_mean'] <= 2).astype(int)

    # SOLAR RADIATION FEATURES (7)
    if 'solar_rad' in available_cols:
        solar_col = available_cols['solar_rad']
        solar_stats = grouped[solar_col].agg(['sum', 'max', 'mean']).reset_index()
        solar_stats.columns = [DATE_COL, 'solar_total', 'solar_max', 'solar_mean']
        daily = daily.merge(solar_stats, on=DATE_COL, how='left')
        solar_climo = daily.groupby('doy')['solar_total'].mean().rename('solar_climo')
        daily = daily.merge(solar_climo, on='doy', how='left')
        daily['solar_dev_from_norm'] = daily['solar_total'] - daily['solar_climo']
        daily['solar_ratio_vs_climo'] = daily['solar_total'] / (daily['solar_climo'] + 1e-6)
        daily['is_low_solar_day'] = (daily['solar_total'] < daily['solar_total'].quantile(0.25)).astype(int)

    # BASIC INTERACTIONS (4)
    if 'humid' in available_cols and 'temp' in available_cols:
        daily['apparent_temp'] = daily['temp_mean'] + (0.01 * daily['humid_mean'])
    if 'wind_speed' in available_cols and 'temp' in available_cols:
        daily['wind_chill_effect'] = daily['wind_mean'] * (10 - daily['temp_mean']).clip(lower=0)
    if 'rain' in available_cols and 'wind_speed' in available_cols:
        daily['is_stormy'] = ((daily['rain_total'] > 5) & (daily['wind_max'] > 8)).astype(int)
    if 'cloud' in available_cols and 'solar_rad' in available_cols:
        expected_solar = (8 - daily['cloud_mean']) / 8 * daily['solar_climo']
        daily['solar_cloud_mismatch'] = (daily['solar_total'] - expected_solar).abs()

    # ====================== TIER 1: ADVANCED PHYSICAL & PERSISTENCE ======================

    # DEW POINT (Magnus formula approximation)
    if 'humid' in available_cols:
        daily['dew_point'] = daily['temp_mean'] - ((100 - daily['humid_mean']) / 5)

    # HEAT INDEX (proper calculation for hot conditions)
    if 'humid' in available_cols:
        # Rothfusz equation (simplified)
        T = daily['temp_mean']
        RH = daily['humid_mean']
        # Only applies when T > 27C and RH > 40%
        heat_idx = (-8.78469475556 + 1.61139411 * T + 2.33854883889 * RH
                    - 0.14611605 * T * RH - 0.012308094 * T * T
                    - 0.0164248277778 * RH * RH)
        daily['heat_index'] = np.where((T > 27) & (RH > 40), heat_idx, T)

    # WIND CHILL (proper NOAA formula)
    if 'wind_speed' in available_cols:
        T = daily['temp_mean']
        V = daily['wind_mean'] * 3.6  # Convert m/s to km/h
        # Only applies when T < 10C and V > 4.8 km/h
        wind_chill_calc = (13.12 + 0.6215 * T - 11.37 * np.power(V, 0.16)
                           + 0.3965 * T * np.power(V, 0.16))
        daily['wind_chill'] = np.where((T < 10) & (V > 4.8), wind_chill_calc, T)

    # WIND DIRECTION COMPONENTS (if available)
    if 'wind_dir' in available_cols:
        wind_dir_col = available_cols['wind_dir']
        wind_dir_stats = grouped[wind_dir_col].mean().reset_index()
        wind_dir_stats.columns = [DATE_COL, 'wind_dir_mean']
        daily = daily.merge(wind_dir_stats, on=DATE_COL, how='left')

        # Convert to vector components (North/East)
        daily['wind_north'] = daily['wind_mean'] * np.cos(np.radians(daily['wind_dir_mean']))
        daily['wind_east'] = daily['wind_mean'] * np.sin(np.radians(daily['wind_dir_mean']))

        # Wind direction persistence
        daily['wind_dir_lag1'] = daily['wind_dir_mean'].shift(1)
        dir_change = (daily['wind_dir_mean'] - daily['wind_dir_lag1']).abs()
        daily['wind_dir_change'] = np.minimum(dir_change, 360 - dir_change)  # Handle wraparound

    # CLEAR SKY SOLAR (theoretical maximum)
    if 'solar_rad' in available_cols:
        # Simplified clear sky model (latitude ~-43.5 for Christchurch)
        latitude = -43.5
        lat_rad = np.radians(latitude)

        # Solar declination (simplified)
        declination = 23.45 * np.sin(np.radians((360 / 365) * (daily['doy'] - 81)))
        dec_rad = np.radians(declination)

        # Hour angle at solar noon (simplified to 12 hours of daylight average)
        cos_zenith = np.sin(lat_rad) * np.sin(dec_rad) + np.cos(lat_rad) * np.cos(dec_rad)

        # Clear sky solar (simplified - typical max ~1000 W/m^2 for 12 hours = ~43200 kJ/m^2/day)
        daily['clear_sky_solar'] = 43200 * np.maximum(cos_zenith, 0.1)
        daily['solar_efficiency'] = daily['solar_total'] / (daily['clear_sky_solar'] + 1e-6)

    # CONSECUTIVE DAY COUNTS (persistence)
    if 'temp' in available_cols:
        daily['consecutive_hot_days'] = (daily['temp_mean'] > 25).astype(int).groupby(
            (daily['temp_mean'] <= 25).astype(int).cumsum()).cumsum()
        daily['consecutive_cold_days'] = (daily['temp_mean'] < 10).astype(int).groupby(
            (daily['temp_mean'] >= 10).astype(int).cumsum()).cumsum()

    if 'rain' in available_cols:
        daily['consecutive_rainy_days'] = daily['is_rainy_day'].groupby(
            (daily['is_rainy_day'] == 0).cumsum()).cumsum()
        daily['consecutive_dry_days'] = (daily['is_rainy_day'] == 0).astype(int).groupby(
            daily['is_rainy_day'].cumsum()).cumsum()

    if 'wind_speed' in available_cols:
        daily['consecutive_windy_days'] = daily['is_high_wind_day'].groupby(
            (daily['is_high_wind_day'] == 0).cumsum()).cumsum()

    if 'cloud' in available_cols:
        daily['consecutive_cloudy_days'] = daily['is_cloudy_day'].groupby(
            (daily['is_cloudy_day'] == 0).cumsum()).cumsum()

    # WEATHER SURPRISE INDEX (composite)
    surprise_components = []
    if 'temp' in available_cols:
        temp_std = daily['temp_mean'].rolling(30, min_periods=10).std()
        surprise_components.append(0.3 * daily['temp_dev_from_norm'].abs() / (temp_std + 1e-6))
    if 'solar_rad' in available_cols:
        solar_std = daily['solar_total'].rolling(30, min_periods=10).std()
        surprise_components.append(0.2 * daily['solar_dev_from_norm'].abs() / (solar_std + 1e-6))
    if 'wind_speed' in available_cols:
        surprise_components.append(0.2 * daily['wind_volatility'])
    if 'rain' in available_cols:
        rain_p90 = daily['rain_total'].quantile(0.9)
        surprise_components.append(0.15 * (daily['rain_total'] > rain_p90).astype(float))
    if 'cloud' in available_cols:
        surprise_components.append(0.15 * daily['cloud_change'].abs() / 4)  # Normalize by half cloud range

    if surprise_components:
        daily['weather_surprise_index'] = sum(surprise_components)

    # ====================== TIER 2: VOLATILITY & ANOMALIES ======================

    # TEMPERATURE VOLATILITY & ACCELERATION
    if 'temp' in available_cols:
        daily['temp_volatility_7d'] = daily['temp_mean'].rolling(7, min_periods=3).std()
        daily['temp_volatility_30d'] = daily['temp_mean'].rolling(30, min_periods=10).std()

        # Coefficient of variation
        temp_mean_7d = daily['temp_mean'].rolling(7, min_periods=3).mean()
        daily['temp_cv_7d'] = daily['temp_volatility_7d'] / (temp_mean_7d.abs() + 1e-6)

        # Acceleration (second derivative)
        temp_ramp_lag1 = daily['temp_mean_ramp'].shift(1)
        daily['temp_acceleration'] = daily['temp_mean_ramp'] - temp_ramp_lag1

        # Trend indicators
        temp_3d = daily['temp_mean'].rolling(3, min_periods=1).mean()
        temp_7d = daily['temp_mean'].rolling(7, min_periods=1).mean()
        daily['temp_trend_3vs7'] = temp_3d - temp_7d

    # WIND VOLATILITY & ACCELERATION
    if 'wind_speed' in available_cols:
        daily['wind_volatility_7d'] = daily['wind_mean'].rolling(7, min_periods=3).std()
        daily['wind_mean_7d'] = daily['wind_mean'].rolling(7, min_periods=3).mean()

        wind_ramp_lag1 = daily['wind_ramp'].shift(1)
        daily['wind_acceleration'] = daily['wind_ramp'] - wind_ramp_lag1

        wind_3d = daily['wind_mean'].rolling(3, min_periods=1).mean()
        wind_7d = daily['wind_mean'].rolling(7, min_periods=1).mean()
        daily['wind_trend_3vs7'] = wind_3d - wind_7d

    # HUMIDITY ACCELERATION
    if 'humid' in available_cols:
        humid_ramp_lag1 = daily['humid_ramp'].shift(1)
        daily['humid_acceleration'] = daily['humid_ramp'] - humid_ramp_lag1

    # DAYS SINCE EVENTS
    def days_since_event(condition_series):
        """Calculate days since condition was last true."""
        result = pd.Series(index=condition_series.index, dtype=float)
        days_counter = 0
        for idx in condition_series.index:
            if condition_series.loc[idx]:
                days_counter = 0
            else:
                days_counter += 1
            result.loc[idx] = days_counter
        return result

    if 'rain' in available_cols:
        daily['days_since_rain'] = days_since_event(daily['is_rainy_day'] == 1)

    if 'wind_speed' in available_cols:
        daily['days_since_high_wind'] = days_since_event(daily['is_high_wind_day'] == 1)

    if 'temp' in available_cols:
        daily['days_since_temp_shock'] = days_since_event(daily['temp_shock_indicator'] == 1)

    # WEATHER ANOMALY SCORE (multi-variable)
    anomaly_components = []
    if 'temp' in available_cols:
        temp_climo_std = daily.groupby('doy')['temp_mean'].transform('std')
        anomaly_components.append(daily['temp_dev_from_norm'].abs() / (temp_climo_std + 1e-6))
    if 'solar_rad' in available_cols:
        solar_climo_std = daily.groupby('doy')['solar_total'].transform('std')
        anomaly_components.append(daily['solar_dev_from_norm'].abs() / (solar_climo_std + 1e-6))
    if 'humid' in available_cols:
        humid_climo_mean = daily.groupby('doy')['humid_mean'].transform('mean')
        humid_climo_std = daily.groupby('doy')['humid_mean'].transform('std')
        humid_dev = (daily['humid_mean'] - humid_climo_mean).abs()
        anomaly_components.append(humid_dev / (humid_climo_std + 1e-6))

    if anomaly_components:
        daily['weather_anomaly_score'] = sum(anomaly_components) / len(anomaly_components)

    # EXTREME WEATHER COUNT
    extreme_counts = []
    if 'temp' in available_cols:
        extreme_counts.extend([daily['is_heatwave_day'], daily['is_coldsnap_day']])
    if 'wind_speed' in available_cols:
        extreme_counts.append(daily['is_high_wind_day'])
    if 'rain' in available_cols:
        extreme_counts.append(daily['is_heavy_rain_day'])
    if 'cloud' in available_cols:
        extreme_counts.append(daily['is_cloudy_day'])
    if 'solar_rad' in available_cols:
        extreme_counts.append(daily['is_low_solar_day'])

    if extreme_counts:
        daily['extreme_weather_count'] = sum(extreme_counts)

    # FORECAST DIFFICULTY INDICATORS
    difficulty_flags = []
    if 'temp' in available_cols:
        temp_range_p75 = daily['temp_range'].quantile(0.75)
        difficulty_flags.append(daily['temp_range'] > temp_range_p75)
    if 'wind_speed' in available_cols:
        difficulty_flags.append(daily['wind_volatility'] > 0.5)

    if difficulty_flags:
        daily['is_mixed_conditions'] = (sum(difficulty_flags) >= 1).astype(int)

    transition_flags = []
    if 'temp' in available_cols:
        temp_ramp_p75 = daily['temp_mean_ramp'].abs().quantile(0.75)
        transition_flags.append(daily['temp_mean_ramp'].abs() > temp_ramp_p75)
    if 'wind_speed' in available_cols:
        wind_ramp_p75 = daily['wind_ramp'].abs().quantile(0.75)
        transition_flags.append(daily['wind_ramp'].abs() > wind_ramp_p75)
    if 'cloud' in available_cols:
        cloud_change_p75 = daily['cloud_change'].abs().quantile(0.75)
        transition_flags.append(daily['cloud_change'].abs() > cloud_change_p75)

    if transition_flags:
        daily['is_transition_day'] = (sum(transition_flags) >= 1).astype(int)

    # ====================== TIER 3: ADVANCED CORRELATIONS & RATIOS ======================

    # ROLLING CORRELATIONS (30-day window)
    if 'temp' in available_cols and 'solar_rad' in available_cols:
        daily['temp_solar_corr_30d'] = daily['temp_mean'].rolling(30, min_periods=15).corr(daily['solar_total'])

    if 'wind_speed' in available_cols and 'rain' in available_cols:
        daily['wind_rain_corr_30d'] = daily['wind_mean'].rolling(30, min_periods=15).corr(daily['rain_total'])

    if 'cloud' in available_cols and 'solar_rad' in available_cols:
        daily['cloud_solar_corr_30d'] = daily['cloud_mean'].rolling(30, min_periods=15).corr(daily['solar_total'])

    # CLOUD OPTICAL DEPTH (advanced solar feature)
    if 'cloud' in available_cols and 'solar_rad' in available_cols:
        cloud_transmission = daily['solar_efficiency']
        # Avoid log(0) or log(negative)
        cloud_transmission_safe = cloud_transmission.clip(lower=0.01, upper=1.0)
        cloud_mean_safe = daily['cloud_mean'].clip(lower=0.1)
        daily['cloud_optical_depth'] = -np.log(cloud_transmission_safe) / cloud_mean_safe

    # RATE OF CHANGE RATIOS (normalized derivatives)
    if 'temp' in available_cols:
        temp_std_30d = daily['temp_mean'].rolling(30, min_periods=10).std()
        daily['temp_ramp_normalized'] = daily['temp_mean_ramp'] / (temp_std_30d + 1e-6)

    if 'wind_speed' in available_cols:
        wind_mean_30d = daily['wind_mean'].rolling(30, min_periods=10).mean()
        daily['wind_ramp_normalized'] = daily['wind_ramp'] / (wind_mean_30d + 1e-6)

    if 'solar_rad' in available_cols:
        solar_lag1 = daily['solar_total'].shift(1)
        daily['solar_drop_rate'] = (daily['solar_total'] - solar_lag1) / (solar_lag1 + 1e-6)

    # SEASONAL PERCENTILE RANKS
    if 'temp' in available_cols:
        daily['temp_percentile_in_month'] = daily.groupby('month')['temp_mean'].rank(pct=True)

    if 'solar_rad' in available_cols:
        daily['solar_percentile_in_month'] = daily.groupby('month')['solar_total'].rank(pct=True)

    # THERMAL LOAD PRESSURE (energy balance proxy)
    if 'humid' in available_cols and 'wind_speed' in available_cols:
        daily['thermal_load_pressure'] = (
                daily['CDD'] * (daily['humid_mean'] / 100) +
                daily['HDD'] * (daily['wind_mean'] / 10)
        )

    # VOLATILE DAY INDICATOR
    volatile_flags = []
    if 'wind_speed' in available_cols:
        wind_std_p90 = daily['wind_std'].quantile(0.9)
        volatile_flags.append(daily['wind_std'] > wind_std_p90)
    if 'temp' in available_cols:
        temp_range_p90 = daily['temp_range'].quantile(0.9)
        volatile_flags.append(daily['temp_range'] > temp_range_p90)
    if 'rain' in available_cols:
        # All rain in short burst indicator
        rain_burst = (daily['rain_max_hourly'] / (daily['rain_total'] + 0.1)) > 0.5
        volatile_flags.append(rain_burst)

    if volatile_flags:
        daily['is_volatile_day'] = (sum(volatile_flags) >= 2).astype(int)

    # Count features
    feature_count = len(daily.columns) - 1  # Exclude date column
    print(f"  Weather features extracted: {feature_count} features from {len(available_cols)} variables")
    print(f"    Basic statistics: ~56")
    print(f"    Tier 1 (physical/persistence): ~15")
    print(f"    Tier 2 (volatility/anomalies): ~12")
    print(f"    Tier 3 (correlations/advanced): ~10")

    return daily


# ---------------- LOAD DYNAMICS & MODEL-BASED FEATURES ---------------- #

def get_peak_indices_safe(grouped_data, col: str) -> List:
    """Safely get peak indices, handling NaN groups."""
    peak_indices = []
    for name, group in grouped_data:
        if group[col].notna().any():
            try:
                peak_idx = group[col].idxmax()
                peak_indices.append(peak_idx)
            except (ValueError, KeyError):
                continue
    return peak_indices


def build_load_and_model_features(load_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build load dynamics and model-based features.
    FIXED: Safe idxmax() handling.
    """
    d = load_df.copy()
    d[DATE_COL] = d[DATE_COL].astype(int)
    d[TIME_COL] = d[TIME_COL].astype(int)

    # Add timestamp
    d = add_timestamp(d, DATE_COL, TIME_COL)
    d["hour"] = d["timestamp"].dt.hour
    d["minute"] = d["timestamp"].dt.minute

    # Identify forecast model columns: all load_* except load_act
    model_cols = [c for c in d.columns if c.startswith("load_") and c != LOAD_ACTUAL_COL]

    # Coerce model columns to numeric
    for c in model_cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    # ---- LOAD DYNAMICS ---- #
    group_cols = [DATE_COL]
    if ZONE_COL is not None and ZONE_COL in d.columns:
        group_cols.insert(0, ZONE_COL)

    sort_cols = group_cols + [TIME_COL]
    d = d.sort_values(sort_cols)

    if ZONE_COL is not None and ZONE_COL in d.columns:
        d["ramp_load"] = d.groupby([ZONE_COL, DATE_COL])[LOAD_ACTUAL_COL].diff()
    else:
        d["ramp_load"] = d.groupby(DATE_COL)[LOAD_ACTUAL_COL].diff()

    d["ramp_abs"] = d["ramp_load"].abs()

    g = d.groupby(group_cols)
    load_mean = g[LOAD_ACTUAL_COL].mean().rename("load_mean")
    load_std = g[LOAD_ACTUAL_COL].std().rename("load_std")
    load_max = g[LOAD_ACTUAL_COL].max().rename("load_max")
    ramp_mean = g["ramp_abs"].mean().rename("ramp_mean")
    ramp_max = g["ramp_abs"].max().rename("ramp_max")

    load_daily = pd.concat(
        [load_mean, load_std, load_max, ramp_mean, ramp_max],
        axis=1,
    ).reset_index()

    # Rolling & relative volatility
    if ZONE_COL is not None and ZONE_COL in load_daily.columns:
        load_daily = load_daily.sort_values([ZONE_COL, DATE_COL])
        load_daily['_group'] = load_daily[ZONE_COL]
    else:
        load_daily = load_daily.sort_values(DATE_COL)
        load_daily['_group'] = 0

    def add_roll_mean(col, w, name):
        load_daily[name] = load_daily.groupby('_group')[col].shift(1).rolling(w, min_periods=1).mean().reset_index(0,
                                                                                                                   drop=True)

    add_roll_mean("load_mean", 7, "load_mean_roll7")
    add_roll_mean("load_mean", 30, "load_mean_roll30")
    add_roll_mean("load_std", 7, "load_std_roll7")
    add_roll_mean("ramp_mean", 7, "ramp_mean_roll7")
    add_roll_mean("ramp_max", 7, "ramp_max_roll7")

    load_daily = load_daily.drop(columns=['_group'])

    load_daily["relative_volatility"] = load_daily["load_std_roll7"] / load_daily["load_mean_roll7"].replace(0, np.nan)

    # load_norm_expected by (month, dow)
    date_dt = yyyymmdd_to_datetime(load_daily[DATE_COL])
    load_daily["month"] = date_dt.dt.month
    load_daily["dow"] = date_dt.dt.dayofweek

    norm_table = load_daily.groupby(["month", "dow"])["load_mean"].mean().rename("load_norm_expected")
    load_daily = load_daily.merge(norm_table, on=["month", "dow"], how="left")

    load_daily["load_dev_from_norm"] = load_daily["load_mean"] - load_daily["load_norm_expected"]
    load_daily["ramp_dev"] = load_daily["ramp_mean"] - load_daily["ramp_mean_roll7"]

    # ---- MODEL-BASED FEATURES ---- #
    # per-timestamp model spread
    if model_cols:
        model_vals = d[model_cols].to_numpy(dtype=float)
        d["model_spread"] = np.nanmax(model_vals, axis=1) - np.nanmin(model_vals, axis=1)
    else:
        d["model_spread"] = np.nan

    g = d.groupby(group_cols)
    spread_mean = g["model_spread"].mean().rename("spread_mean_daily")
    spread_max = g["model_spread"].max().rename("spread_max_daily")

    # spread at peak load hour - FIXED with safe handling
    peak_indices = get_peak_indices_safe(g, LOAD_ACTUAL_COL)

    if peak_indices:
        peak_rows = d.loc[peak_indices, group_cols + ["model_spread"]]
        spread_peak_hour = peak_rows.set_index(group_cols)["model_spread"].rename("spread_peak_hour")
    else:
        # Create empty series with appropriate index
        spread_peak_hour = pd.Series(name="spread_peak_hour", dtype=float)

    model_daily = pd.concat(
        [spread_mean, spread_max, spread_peak_hour],
        axis=1,
    ).reset_index()

    # per-model bias & MAE per day
    for mcol in model_cols:
        d[f"error_{mcol}"] = d[mcol] - d[LOAD_ACTUAL_COL]
        d[f"ae_{mcol}"] = d[f"error_{mcol}"].abs()

    g = d.groupby(group_cols)
    for mcol in model_cols:
        mae = g[f"ae_{mcol}"].mean().rename(f"mae_{mcol}")
        mbe = g[f"error_{mcol}"].mean().rename(f"mbe_{mcol}")
        model_daily = model_daily.merge(mae, on=group_cols, how="left")
        model_daily = model_daily.merge(mbe, on=group_cols, how="left")

    # Rolling bias / MAE history
    if ZONE_COL is not None and ZONE_COL in model_daily.columns:
        model_daily = model_daily.sort_values([ZONE_COL, DATE_COL])
        model_daily['_group'] = model_daily[ZONE_COL]
    else:
        model_daily = model_daily.sort_values(DATE_COL)
        model_daily['_group'] = 0

    grp = model_daily.groupby('_group')

    for mcol in model_cols:
        mae_col = f"mae_{mcol}"
        mbe_col = f"mbe_{mcol}"
        if mae_col in model_daily.columns:
            model_daily[f"{mae_col}_lag1"] = grp[mae_col].shift(1).reset_index(0, drop=True)
            model_daily[f"{mae_col}_roll7"] = grp[mae_col].shift(1).rolling(7, min_periods=1).mean().reset_index(0,
                                                                                                                 drop=True)
        if mbe_col in model_daily.columns:
            model_daily[f"bias_sign_{mcol}_roll7"] = np.sign(
                grp[mbe_col].shift(1).rolling(7, min_periods=1).mean().reset_index(0, drop=True)
            )

    if "spread_mean_daily" in model_daily.columns:
        model_daily["spread_mean_roll7"] = grp["spread_mean_daily"].shift(1).rolling(7,
                                                                                     min_periods=1).mean().reset_index(
            0, drop=True)
        model_daily["spread_trend_7d"] = model_daily["spread_mean_daily"] - model_daily["spread_mean_roll7"]

    model_daily = model_daily.drop(columns=['_group'])

    return load_daily, model_daily


# ---------------- ERROR HISTORY FEATURES ---------------- #

def build_error_history_features(labels_df: pd.DataFrame) -> pd.DataFrame:
    """
    From daily_labels.csv, create lagged error and label history features.
    """
    df = labels_df.copy()
    df[DATE_COL] = df[DATE_COL].astype(int)
    df = df.sort_values(DATE_COL).reset_index(drop=True)

    if "mae" in df.columns:
        df["mae_lag1"] = df["mae"].shift(1)
    if "maxe" in df.columns:
        df["maxe_lag1"] = df["maxe"].shift(1)
    if "peak_e" in df.columns:
        df["peak_e_lag1"] = df["peak_e"].shift(1)
    if "NMAE" in df.columns:
        df["NMAE_lag1"] = df["NMAE"].shift(1)

    if "bad_binary" in df.columns:
        df["bad_binary_lag1"] = df["bad_binary"].shift(1)
        df["bad_fraction_last7"] = (
            df["bad_binary"]
            .shift(1)
            .rolling(7, min_periods=1)
            .mean()
        )

    return df


# ---------------- WEATHER-LOAD INTERACTION ---------------- #

def add_temp_sensitivity_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Adds load_temp_sensitivity_7d:
        slope of (load_mean vs temp_mean) over last 7 days.
    FIXED: Better division by zero handling.
    """
    df = features.copy()

    if "load_mean" not in df.columns or "temp_mean" not in df.columns:
        df["load_temp_sensitivity_7d"] = np.nan
        return df

    df = df.sort_values(DATE_COL).reset_index(drop=True)

    temps = df["temp_mean"].values.astype(float)
    loads = df["load_mean"].values.astype(float)
    n = len(df)
    sens = np.full(n, np.nan)

    window = 7
    for i in range(window - 1, n):
        t_win = temps[i - window + 1:i + 1]
        l_win = loads[i - window + 1:i + 1]

        if np.all(np.isfinite(t_win)) and np.all(np.isfinite(l_win)):
            var = np.var(t_win, ddof=1)
            if var > 1e-6:  # Threshold for meaningful variance
                cov = np.cov(t_win, l_win, ddof=1)[0, 1]
                sens[i] = cov / var
            else:
                sens[i] = 0.0  # No temperature variation -> no sensitivity

    df["load_temp_sensitivity_7d"] = sens
    return df


# ---------------- WEATHER REGIMES (K-MEANS) ---------------- #

def kmeans_fit_predict(X: np.ndarray, k: int, n_iter: int = 50, random_state: int = 42) -> np.ndarray:
    """
    Simple k-means implementation (more memory-efficient).
    FIXED: Better handling when n_samples < k.
    """
    rng = np.random.RandomState(random_state)
    n_samples = X.shape[0]

    if n_samples < k:
        # Each sample gets its own cluster
        return np.arange(n_samples, dtype=int)

    init_idx = rng.choice(n_samples, k, replace=False)
    centers = X[init_idx].copy()

    labels = np.zeros(n_samples, dtype=int)
    for iteration in range(n_iter):
        # More memory-efficient distance calculation
        dists = np.zeros((n_samples, k))
        for j in range(k):
            dists[:, j] = np.linalg.norm(X - centers[j], axis=1)

        new_labels = dists.argmin(axis=1)

        if np.array_equal(new_labels, labels):
            break

        labels = new_labels

        for j in range(k):
            mask = labels == j
            if mask.any():
                centers[j] = X[mask].mean(axis=0)

    return labels


def add_weather_regimes(features: pd.DataFrame) -> pd.DataFrame:
    """
    Adds `weather_regime_id` based on k-means clustering.
    """
    df = features.copy()
    cols = ["temp_mean", "temp_range", "CDD", "HDD"]
    if not all(c in df.columns for c in cols):
        df["weather_regime_id"] = np.nan
        return df

    mask = df[cols].notna().all(axis=1)
    X = df.loc[mask, cols].values.astype(float)
    if X.shape[0] == 0:
        df["weather_regime_id"] = np.nan
        return df

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_std = (X - mean) / std

    labels = kmeans_fit_predict(X_std, k=WEATHER_REGIMES_K)
    df["weather_regime_id"] = np.nan
    df.loc[mask, "weather_regime_id"] = labels
    return df


# ---------------- DTW SHAPE ERROR ---------------- #

def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Simple DTW distance (O(n^2)) between 1D sequences.
    """
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return np.nan

    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(a[i - 1] - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m])


def build_dtw_shape_features(load_df: pd.DataFrame,
                             primary_model: str = PRIMARY_MODEL_COL) -> pd.DataFrame:
    """
    For each day, compute DTW shape error.
    FIXED: Better handling of constant series.
    """
    d = load_df.copy()
    d[DATE_COL] = d[DATE_COL].astype(int)
    d[TIME_COL] = d[TIME_COL].astype(int)

    d = add_timestamp(d, DATE_COL, TIME_COL)
    group_cols = [DATE_COL]
    if ZONE_COL is not None and ZONE_COL in d.columns:
        group_cols.insert(0, ZONE_COL)

    results = []
    for keys, grp in d.groupby(group_cols):
        grp = grp.sort_values("timestamp")
        if primary_model not in grp.columns or LOAD_ACTUAL_COL not in grp.columns:
            continue
        a = grp[LOAD_ACTUAL_COL].values.astype(float)
        f = grp[primary_model].values.astype(float)

        def norm(x):
            """Normalize sequence, handle constant series better."""
            x = x.astype(float)
            # Remove NaNs
            x_clean = x[np.isfinite(x)]
            if len(x_clean) < 2:
                return np.full_like(x, np.nan)  # Return NaN for invalid series
            if np.allclose(x_clean, x_clean[0]):
                return np.full_like(x, np.nan)  # Constant series -> NaN
            m = np.nanmean(x)
            s = np.nanstd(x)
            if s == 0:
                return np.full_like(x, np.nan)
            return (x - m) / s

        a_n = norm(a)
        f_n = norm(f)

        # Only compute DTW if both series are valid
        if np.all(np.isnan(a_n)) or np.all(np.isnan(f_n)):
            dist = np.nan
        else:
            # Remove NaN pairs
            mask = np.isfinite(a_n) & np.isfinite(f_n)
            if mask.sum() < 2:
                dist = np.nan
            else:
                dist = dtw_distance(a_n[mask], f_n[mask])

        if isinstance(keys, tuple):
            rec = {DATE_COL: keys[-1], "dtw_shape_error": dist}
            if ZONE_COL is not None and ZONE_COL in d.columns:
                rec[ZONE_COL] = keys[0]
        else:
            rec = {DATE_COL: keys, "dtw_shape_error": dist}

        results.append(rec)

    if not results:
        return pd.DataFrame(columns=[DATE_COL, "dtw_shape_error"])

    dtw_df = pd.DataFrame(results)

    # Sort for reproducible lag
    dtw_df = dtw_df.sort_values(group_cols)

    # Compute lag-1 DTW per zone (if ZONE_COL exists) or globally
    if ZONE_COL is not None and ZONE_COL in dtw_df.columns:
        group_key = ZONE_COL
    else:
        group_key = None

    dtw_df["dtw_shape_error_lag1"] = (
        dtw_df.groupby(group_key)["dtw_shape_error"].shift(1)
        if group_key is not None
        else dtw_df["dtw_shape_error"].shift(1)
    )

    # For the risk model we **only** expose yesterday's DTW as a feature
    cols_to_keep = [DATE_COL, "dtw_shape_error_lag1"]
    if ZONE_COL is not None and ZONE_COL in dtw_df.columns:
        cols_to_keep.insert(0, ZONE_COL)

    dtw_daily = dtw_df[cols_to_keep]

    return dtw_daily


# ---------------- MASTER BUILD ---------------- #

@dataclass
class RiskFeatureBuilderConfig:
    load_path: Path = LOAD_PATH
    daily_labels_path: Path = DAILY_LABELS_PATH
    weather_path: Path = WEATHER_PATH
    swt_path: Path = SWT_PATH
    output_path: Path = OUTPUT_FEATURES_PATH



# ==============================================================================
# INTERACTION FEATURES
# ==============================================================================

def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add interaction features based on top predictors and physical reasoning.

    Categories:
    1. Weather interactions (cloud-solar, temp-wind, rain patterns)
    2. Error-weather interactions (recent errors x weather extremes)
    3. Load-weather interactions (heat stress on high-load days)
    4. Temporal instability (multiple volatile features together)

    Returns:
        DataFrame with 15 additional interaction features
    """
    print("Adding interaction features...")

    daily = df.copy()

    # =====================================================================
    # GROUP 1: CLOUD-SOLAR INTERACTIONS (Solar forecasting accuracy)
    # =====================================================================

    # 1. Cloud blocking solar - how much do clouds reduce solar?
    # High values = thick clouds blocking lots of sun = forecast errors
    if 'cloud_max' in daily.columns and 'solar_efficiency' in daily.columns:
        daily['cloud_solar_blocking'] = daily['cloud_max'] * (1 - daily['solar_efficiency'])
        print("  [OK] cloud_solar_blocking (cloud x (1-solar_efficiency))")

    # 2. Cloud optical depth interaction - how opaque are clouds?
    # Captures cloud density impact on solar availability
    if 'cloud_optical_depth' in daily.columns and 'solar_total' in daily.columns:
        daily['cloud_opacity_impact'] = daily['cloud_optical_depth'] * (100 - daily['solar_total'])
        print("  [OK] cloud_opacity_impact (cloud_depth x (100-solar))")

    # =====================================================================
    # GROUP 2: TEMPERATURE-RELATED INTERACTIONS (Heat stress & volatility)
    # =====================================================================

    # 3. Unstable atmospheric conditions - temp volatility + wind volatility
    # High values = chaotic weather = hard to forecast
    if 'temp_range' in daily.columns and 'wind_volatility' in daily.columns:
        daily['atmospheric_instability'] = daily['temp_range'] * daily['wind_volatility']
        print("  [OK] atmospheric_instability (temp_range x wind_volatility)")

    # 4. Heat stress variability - heat index + humidity swings
    # Captures uncomfortable, variable conditions
    if 'heat_index' in daily.columns and 'humid_range' in daily.columns:
        daily['heat_stress_variability'] = daily['heat_index'] * daily['humid_range']
        print("  [OK] heat_stress_variability (heat_index x humid_range)")

    # 5. Temperature shock magnitude - rapid temp changes
    if 'temp_mean_ramp' in daily.columns and 'temp_volatility_7d' in daily.columns:
        daily['temperature_shock'] = abs(daily['temp_mean_ramp']) * daily['temp_volatility_7d']
        print("  [OK] temperature_shock (|temp_ramp| x temp_volatility)")

    # =====================================================================
    # GROUP 3: RAIN PATTERN INTERACTIONS (Wet spell intensity)
    # =====================================================================

    # 6. Wet spell intensity - prolonged rain with heavy bursts
    # High values = sustained wet conditions with intensity spikes
    if 'rain_total' in daily.columns and 'consecutive_rainy_days' in daily.columns:
        daily['wet_spell_intensity'] = daily['rain_total'] * (1 + daily['consecutive_rainy_days'] / 10)
        print("  [OK] wet_spell_intensity (rain_total x (1 + rainy_days/10))")

    # 7. Rain instability - heavy rain with volatile patterns
    if 'rain_max_hourly' in daily.columns and 'rain_total' in daily.columns:
        # Ratio of max to total (if total > 0)
        rain_concentration = np.where(
            daily['rain_total'] > 0,
            daily['rain_max_hourly'] / (daily['rain_total'] + 0.1),
            0
        )
        daily['rain_concentration'] = rain_concentration
        print("  [OK] rain_concentration (max_hourly / total, measures spikiness)")

    # =====================================================================
    # GROUP 4: ERROR HISTORY x WEATHER (Recent bad + extreme weather)
    # =====================================================================

    # 8. Recent error + cloud extremes - bad forecasts when cloudy
    if 'mae_load_s1_lag1' in daily.columns and 'cloud_max' in daily.columns:
        daily['error_cloud_interaction'] = daily['mae_load_s1_lag1'] * daily['cloud_max']
        print("  [OK] error_cloud_interaction (mae_lag1 x cloud_max)")

    # 9. Recent error + temperature extremes
    if 'mae_load_s1_lag1' in daily.columns and 'heat_index' in daily.columns:
        daily['error_heat_interaction'] = daily['mae_load_s1_lag1'] * daily['heat_index']
        print("  [OK] error_heat_interaction (mae_lag1 x heat_index)")

    # 10. Recent error + wind conditions
    if 'mae_load_s1_lag1' in daily.columns and 'wind_max' in daily.columns:
        daily['error_wind_interaction'] = daily['mae_load_s1_lag1'] * daily['wind_max']
        print("  [OK] error_wind_interaction (mae_lag1 x wind_max)")

    # =====================================================================
    # GROUP 5: LOAD-WEATHER INTERACTIONS (Demand stress)
    # =====================================================================

    # 11. Heat load stress - high heat + high baseline load
    # Captures AC load on already-stressed days
    if 'heat_index' in daily.columns and 'load_mean' in daily.columns:
        daily['heat_load_stress'] = daily['heat_index'] * daily['load_mean'] / 1000
        print("  [OK] heat_load_stress (heat_index x load_mean / 1000)")

    # 12. Load volatility under extreme weather
    if 'load_std' in daily.columns and 'weather_surprise_index' in daily.columns:
        daily['load_weather_stress'] = daily['load_std'] * daily['weather_surprise_index']
        print("  [OK] load_weather_stress (load_std x weather_surprise)")

    # =====================================================================
    # GROUP 6: COMPOUND INSTABILITY INDICATORS
    # =====================================================================

    # 13. Multi-variable volatility - multiple unstable conditions
    # Captures days with across-the-board instability
    volatility_features = ['temp_volatility_7d', 'wind_volatility', 'humid_range']
    available_vol = [f for f in volatility_features if f in daily.columns]
    if len(available_vol) >= 2:
        daily['multi_volatility_index'] = daily[available_vol].mean(axis=1)
        print(f"  [OK] multi_volatility_index (mean of {len(available_vol)} volatility features)")

    # 14. Extreme weather count interaction with load
    # Days with multiple extremes + high load = very risky
    if 'extreme_weather_count' in daily.columns and 'load_max' in daily.columns:
        daily['extreme_weather_load'] = daily['extreme_weather_count'] * daily['load_max'] / 1000
        print("  [OK] extreme_weather_load (extreme_count x load_max / 1000)")

    # 15. Weather regime instability - regime changes + volatility
    if 'weather_regime_id' in daily.columns:
        # Detect regime changes (lagged regime != current regime)
        regime_change = (daily['weather_regime_id'] != daily['weather_regime_id'].shift(1)).astype(int)
        daily['regime_change'] = regime_change

        # Regime change during volatile conditions
        if 'temp_volatility_7d' in daily.columns:
            daily['regime_change_volatile'] = regime_change * daily['temp_volatility_7d']
            print("  [OK] regime_change_volatile (regime_change x temp_volatility)")

    print(f"  -> Added {len([c for c in daily.columns if c not in df.columns])} interaction features")

    return daily




def build_risk_features(config: RiskFeatureBuilderConfig) -> pd.DataFrame:
    """
    Build comprehensive risk features from all data sources.
    FIXED: Removed redundant type conversions.
    """
    # --- Load inputs --- #
    if not config.load_path.exists():
        raise FileNotFoundError(config.load_path)
    if not config.daily_labels_path.exists():
        raise FileNotFoundError(config.daily_labels_path)
    if not config.weather_path.exists():
        raise FileNotFoundError(config.weather_path)

    print("Loading data files...")
    load_df = pd.read_csv(config.load_path)
    labels_df = pd.read_csv(config.daily_labels_path)
    weather_df = load_weather_df(config.weather_path)
    swt_df = parse_swt_file(config.swt_path)

    # --- Core daily key --- #
    dates = labels_df[DATE_COL].astype(int)

    print("Building calendar features...")
    cal_feats = build_calendar_features(dates, swt_df)

    print("Building weather features...")
    weather_daily = build_weather_daily_features(weather_df)

    print("Building load and model features...")
    load_daily, model_daily = build_load_and_model_features(load_df)

    print("Building error history features...")
    error_hist = build_error_history_features(labels_df)

    print("Building DTW shape features...")
    dtw_feats = build_dtw_shape_features(load_df, primary_model=PRIMARY_MODEL_COL)

    # --- Ensure consistent dtypes for merge keys (do once) --- #
    print("Merging all features...")
    for df in [cal_feats, weather_daily, load_daily, model_daily, error_hist, dtw_feats]:
        if DATE_COL in df.columns:
            df[DATE_COL] = df[DATE_COL].astype(int)

    # --- Merge all --- #
    merge_keys = [DATE_COL]
    if ZONE_COL is not None and ZONE_COL in load_daily.columns and ZONE_COL in labels_df.columns:
        merge_keys = [ZONE_COL, DATE_COL]

    feats = cal_feats.merge(weather_daily, on=DATE_COL, how="left")
    feats = feats.merge(load_daily, on=merge_keys, how="left")
    feats = feats.merge(model_daily, on=merge_keys, how="left")
    feats = feats.merge(error_hist, on=merge_keys, how="left")
    feats = feats.merge(dtw_feats, on=merge_keys, how="left")

    # Add weather-load interaction & regimes
    print("Computing temperature sensitivity...")
    feats = add_temp_sensitivity_features(feats)

    print("Computing weather regimes...")
    feats = add_weather_regimes(feats)

    print("Adding interaction features...")
    feats = add_interaction_features(feats)


    if ZONE_COL is not None and ZONE_COL in feats.columns:
        feats = feats.sort_values([ZONE_COL, DATE_COL])
    else:
        feats = feats.sort_values(DATE_COL)

    print(f"Feature engineering complete. Total features: {len(feats.columns)}")
    print(f"Total rows: {len(feats)}")

    return feats


def main():
    config = RiskFeatureBuilderConfig()
    feats = build_risk_features(config)
    feats.to_csv(config.output_path, index=False)
    print(f"\nDaily risk features written to {config.output_path}")


if __name__ == "__main__":
    main()