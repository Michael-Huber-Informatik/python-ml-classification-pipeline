"""Feature engineering and heuristic style labels for fighter data."""

import numpy as np
import pandas as pd


REFERENCE_DATE = pd.Timestamp("2024-01-01")

STRIKING_COLUMN = "significant_strikes_landed_per_minute"
TAKEDOWN_COLUMN = "average_takedowns_landed_per_15_minutes"
SUBMISSION_COLUMN = "average_submissions_attempted_per_15_minutes"
LABEL_COLUMNS = [STRIKING_COLUMN, TAKEDOWN_COLUMN, SUBMISSION_COLUMN]

RAW_NUMERIC_FEATURES = [
    "wins",
    "losses",
    "draws",
    "height_cm",
    "weight_in_kg",
    "reach_in_cm",
    "significant_striking_accuracy",
    "significant_strikes_absorbed_per_minute",
    "significant_strike_defence",
    "takedown_accuracy",
    "takedown_defense",
]
DERIVED_NUMERIC_FEATURES = [
    "win_rate",
    "total_fights",
    "bmi",
    "age",
    "reach_to_height",
]
NUMERIC_MODEL_FEATURES = RAW_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES
CATEGORICAL_MODEL_FEATURES = ["stance"]
MODEL_FEATURES = NUMERIC_MODEL_FEATURES + CATEGORICAL_MODEL_FEATURES

LABELS = ["Grappler", "Striker"]


def engineer_features(fighters: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the data with model and style-score features.

    The three label-defining columns are optional here so the same function can
    be used for prediction on CSV files that do not contain fight statistics.
    """

    required = set(RAW_NUMERIC_FEATURES + CATEGORICAL_MODEL_FEATURES)
    missing = sorted(required.difference(fighters.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = fighters.copy()
    for column in RAW_NUMERIC_FEATURES + LABEL_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
        else:
            df[column] = np.nan

    if "date_of_birth" not in df.columns:
        df["date_of_birth"] = np.nan
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    df["stance"] = df["stance"].replace("", np.nan)

    total_fights = df[["wins", "losses", "draws"]].sum(axis=1, min_count=1)
    df["total_fights"] = total_fights
    df["win_rate"] = df["wins"] / total_fights.replace(0, np.nan)

    height_m = df["height_cm"] / 100
    valid_height = df["height_cm"].gt(0)
    df["bmi"] = (df["weight_in_kg"] / height_m.pow(2)).where(valid_height)
    df["reach_to_height"] = (df["reach_in_cm"] / df["height_cm"]).where(valid_height)

    age_days = (REFERENCE_DATE - df["date_of_birth"]).dt.days
    df["age"] = (age_days / 365.25).where(df["date_of_birth"].le(REFERENCE_DATE))

    df["striking_volume_per_minute"] = df[STRIKING_COLUMN]
    df["grappling_volume_per_minute"] = (
        df[TAKEDOWN_COLUMN] + df[SUBMISSION_COLUMN]
    ) / 4
    df["style_score"] = (
        df["striking_volume_per_minute"] - df["grappling_volume_per_minute"]
    )
    df["has_recorded_activity"] = (
        df[LABEL_COLUMNS].notna().all(axis=1)
        & df[LABEL_COLUMNS].gt(0).any(axis=1)
        & df["style_score"].notna()
    )
    return df


def make_style_labels(featured: pd.DataFrame, threshold: float) -> pd.Series:
    """Create pseudo-labels from a precomputed style-score threshold."""

    labels = pd.Series(np.nan, index=featured.index, dtype="object", name="style_label")
    labeled = featured["style_score"].notna()
    labels.loc[labeled] = "Grappler"
    labels.loc[featured["style_score"].gt(threshold)] = "Striker"
    return labels


def label_active_fighters(featured: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return active fighters with their heuristic style label attached."""

    active = featured.loc[featured["has_recorded_activity"]].copy()
    active["style_label"] = make_style_labels(active, threshold)
    return active
