"""
Phase 2: Feature Engineering
Reads data/processed/rounds.csv and produces data/processed/features.csv
ready for model training.

Run: python ml/features.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

# Economy thresholds (sum of 5 T-side players' loadout values)
ECO_THRESHOLD = 10_000
FORCE_THRESHOLD = 20_000

MAPS_3_SITE = {"haven", "lotus", "abyss"}


def classify_economy(loadout_total: pd.Series) -> pd.Series:
    return pd.cut(
        loadout_total,
        bins=[-1, ECO_THRESHOLD, FORCE_THRESHOLD, float("inf")],
        labels=["eco", "force", "full"],
    )


def expanding_site_winrate(group: pd.DataFrame, site: str) -> pd.Series:
    """
    Leakage-safe running win rate for a given site within a match.
    Uses cumsum().shift(1) so the current round's outcome is excluded.
    """
    won_at_site = ((group["plant_site"] == site) & (group["round_winner"] == "T")).astype(float)
    visited_site = (group["plant_site"] == site).astype(float)

    cumwins = won_at_site.cumsum().shift(1)
    cumvisits = visited_site.cumsum().shift(1)

    with np.errstate(divide="ignore", invalid="ignore"):
        rate = cumwins / cumvisits
    return rate.where(cumvisits > 0, other=np.nan)


def times_gone_site_this_half(group: pd.DataFrame, site: str) -> pd.Series:
    """Count of times T went to this site in the current half, excluding current round."""
    # half = 0 for rounds 0-11, 1 for rounds 12-23
    result = pd.Series(0.0, index=group.index)
    for half_val in [0, 1]:
        mask = group["half"] == half_val
        sub = group.loc[mask]
        visited = (sub["plant_site"] == site).astype(float)
        result.loc[mask] = visited.cumsum().shift(1).fillna(0).values
    return result


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["match_id", "round_num"]).reset_index(drop=True)

    # --- Base features ---
    df["half"] = (df["round_num"] >= 12).astype(int)
    df["score_diff"] = df["t_score_start"] - df["ct_score_start"]
    df["economy_type"] = classify_economy(df["t_loadout_total"])

    # --- Lag features ---
    for lag, prefix in [(1, "last"), (2, "last_2"), (3, "last_3")]:
        df[f"{prefix}_site"] = df.groupby("match_id")["plant_site"].shift(lag).fillna("NONE")
        df[f"{prefix}_outcome"] = df.groupby("match_id")["round_winner"].shift(lag).fillna("CT")

    df["last_had_plant"] = df["last_site"] != "NONE"
    df["first_kill_time_last"] = df.groupby("match_id")["first_kill_time_ms"].shift(1).fillna(-1)

    # --- Running site winrates (leakage-safe) ---
    for site in ["A", "B", "C"]:
        df[f"site_{site}_winrate"] = df.groupby("match_id", group_keys=False).apply(
            lambda g: expanding_site_winrate(g, site)
        )

    # --- Times gone per site this half (leakage-safe) ---
    for site in ["A", "B", "C"]:
        df[f"times_gone_{site}_half"] = df.groupby("match_id", group_keys=False).apply(
            lambda g: times_gone_site_this_half(g, site)
        )

    # --- Label: where does T go NEXT round ---
    df["next_site"] = df.groupby("match_id")["plant_site"].shift(-1)

    # --- Filter rows ---
    # Drop last round of each match (no label)
    df = df[df["next_site"].notna()]
    # Drop rounds where T didn't plant next round (no label)
    df = df[df["next_site"] != "NONE"]
    # Drop first 3 rounds (lag features are undefined)
    df = df[df["round_num"] >= 3]

    # --- Encode categoricals ---
    cat_cols = [
        "map", "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    return df


FEATURE_COLS = [
    "map", "round_num", "half", "score_diff", "economy_type",
    "last_site", "last_outcome",
    "last_2_site", "last_2_outcome",
    "last_3_site", "last_3_outcome",
    "site_A_winrate", "site_B_winrate", "site_C_winrate",
    "times_gone_A_half", "times_gone_B_half", "times_gone_C_half",
    "last_had_plant", "first_kill_time_last",
]

LABEL_COL = "next_site"


def main():
    raw_path = PROCESSED_DIR / "rounds.csv"
    if not raw_path.exists():
        print(f"[error] {raw_path} not found. Run collect.py first.")
        return

    print(f"[features] Loading {raw_path}...")
    df = pd.read_csv(raw_path)
    print(f"[features] Loaded {len(df)} raw rounds from {df['match_id'].nunique()} matches")

    # Null rate report
    null_plant = (df["plant_site"].isna() | (df["plant_site"] == "NONE")).mean()
    print(f"[features] plant_site null/NONE rate: {null_plant:.1%}")

    print("[features] Building features...")
    df = build_features(df)

    print(f"[features] After filtering: {len(df)} labeled rows")
    print(f"[features] Label distribution:\n{df[LABEL_COL].value_counts()}")

    out_path = PROCESSED_DIR / "features.csv"
    df.to_csv(out_path, index=False)
    print(f"[features] Saved to {out_path}")


if __name__ == "__main__":
    main()
