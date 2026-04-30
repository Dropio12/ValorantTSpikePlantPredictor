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

# Standard Valorant Economy Thresholds (Avg per player)
ECO_THRESHOLD = 2100
FULL_THRESHOLD = 3900

def classify_economy_fine(avg_credits: pd.Series) -> pd.Series:
    """Categorizes economy into Eco (0), Semi/Force (1), or Full Buy (2)."""
    return pd.cut(
        avg_credits,
        bins=[-1, ECO_THRESHOLD, FULL_THRESHOLD, float("inf")],
        labels=[0, 1, 2],
    ).astype(int)


def expanding_site_winrate(group: pd.DataFrame, site: str) -> pd.Series:
    """Leakage-safe running win rate for a site within a match."""
    won_at_site = ((group["plant_site"] == site) & (group["round_winner"] == "T")).astype(float)
    visited_site = (group["plant_site"] == site).astype(float)
    cumwins = won_at_site.cumsum().shift(1)
    cumvisits = visited_site.cumsum().shift(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = cumwins / cumvisits
    return rate.where(cumvisits > 0, other=np.nan)


def times_gone_site_this_half(group: pd.DataFrame, site: str) -> pd.Series:
    """Count of times T went to this site in current half, excluding current round."""
    result = pd.Series(0.0, index=group.index)
    for half_val in [0, 1]:
        mask = group["half"] == half_val
        sub = group.loc[mask]
        visited = (sub["plant_site"] == site).astype(float)
        result.loc[mask] = visited.cumsum().shift(1).fillna(0).values
    return result


def last_planted_site_features(group: pd.DataFrame) -> pd.DataFrame:
    """
    For each round, find the most recent round (up to 5 back) where T actually planted.
    This bypasses the NONE mask problem — gives a signal even when last round had no plant.
    """
    sites = group["plant_site"].values
    outcomes = group["round_winner"].values
    n = len(sites)

    last_plant_site = ["NONE"] * n
    last_plant_outcome = ["CT"] * n
    rounds_since = [6] * n          # 6 = "hasn't happened in this half"
    rounds_since_A = [6] * n
    rounds_since_B = [6] * n
    rounds_since_C = [6] * n
    site_streak = [0] * n

    for i in range(n):
        # Scan backwards for last planted round
        for lag in range(1, 6):
            j = i - lag
            if j < 0:
                break
            if sites[j] != "NONE":
                last_plant_site[i] = sites[j]
                last_plant_outcome[i] = outcomes[j]
                rounds_since[i] = lag
                break

        # Rounds since each specific site was visited
        for site, arr in [("A", rounds_since_A), ("B", rounds_since_B), ("C", rounds_since_C)]:
            for lag in range(1, 6):
                j = i - lag
                if j < 0:
                    break
                if sites[j] == site:
                    arr[i] = lag
                    break

        # Site streak: how many consecutive prior rounds T went to same site
        if i > 0 and sites[i - 1] != "NONE":
            streak = 1
            for lag in range(2, 6):
                j = i - lag
                if j < 0 or sites[j] != sites[i - 1]:
                    break
                streak += 1
            site_streak[i] = streak

    result = group[[]].copy()
    result["last_planted_site"] = last_plant_site
    result["last_planted_outcome"] = last_plant_outcome
    result["rounds_since_plant"] = rounds_since
    result["rounds_since_A"] = rounds_since_A
    result["rounds_since_B"] = rounds_since_B
    result["rounds_since_C"] = rounds_since_C
    result["site_streak"] = site_streak
    return result


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["match_id", "round_num"]).reset_index(drop=True)

    # --- Base features ---
    df["half"] = (df["round_num"] >= 12).astype(int)
    df["score_diff"] = df["t_score_start"] - df["ct_score_start"]
    
    # Eco-Momentum (Winning Research Feature)
    df["att_buy_type"] = classify_economy_fine(df["t_loadout_total"])
    df["def_loadout_approx"] = df["ct_score_start"] * 3000 # Placeholder since we lack ct_loadout
    df["def_buy_type"] = classify_economy_fine(df["def_loadout_approx"])
    df["credit_diff"] = df["t_loadout_total"] - df["def_loadout_approx"]

    # --- Standard lag features ---
    for lag, prefix in [(1, "last"), (2, "last_2"), (3, "last_3"), (4, "last_4"), (5, "last_5")]:
        df[f"{prefix}_site"] = df.groupby("match_id")["plant_site"].shift(lag).fillna("NONE")
        df[f"{prefix}_outcome"] = df.groupby("match_id")["round_winner"].shift(lag).fillna("CT")

    df["last_had_plant"] = df["last_site"] != "NONE"
    df["first_kill_time_last"] = df.groupby("match_id")["first_kill_time_ms"].shift(1).fillna(-1)

    # --- Last-planted-site features (pierces through NONE rounds) ---
    planted_feats = df.groupby("match_id", group_keys=False).apply(last_planted_site_features)
    df = pd.concat([df, planted_feats], axis=1)

    # is_repeat: will next round repeat the last planted site?
    # Computed against next_site after shift — set here as a predictor, not current round info
    # (Set to 0 now, overwritten after label is created below)
    df["is_repeat_site"] = 0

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

    # is_repeat_site: Did T go to the same site in the current round as the last round they planted?
    # This is NO LONGER a leak (uses plant_site vs last_planted_site, which are both past/current compared to next_site)
    df["is_repeat_site"] = (df["plant_site"] == df["last_planted_site"]).astype(int)

    # --- Filter rows ---
    df = df[df["next_site"].notna()]
    df = df[df["next_site"] != "NONE"]
    df = df[df["round_num"] >= 3]

    # --- Agent Composition Features ---
    if "atk_comp" in df.columns and "def_comp" in df.columns:
        atk_dummies = df["atk_comp"].str.get_dummies(sep=",").add_prefix("atk_")
        def_dummies = df["def_comp"].str.get_dummies(sep=",").add_prefix("def_")
        atk_dummies = atk_dummies.astype(int)
        def_dummies = def_dummies.astype(int)
        df = pd.concat([df, atk_dummies, def_dummies], axis=1)

    # --- Encode categoricals ---
    cat_cols = [
        "map",
        "last_site", "last_2_site", "last_3_site", "last_4_site", "last_5_site",
        "last_outcome", "last_2_outcome", "last_3_outcome", "last_4_outcome", "last_5_outcome",
        "last_planted_site", "last_planted_outcome",
        "first_kill_site",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    return df


BASE_FEATURE_COLS = [
    # map intentionally excluded — per-map models don't need it
    "round_num", "half", "score_diff",
    "att_buy_type", "def_buy_type", "credit_diff",
    # standard lags (5-round Temporal Memory)
    "last_site", "last_outcome",
    "last_2_site", "last_2_outcome",
    "last_3_site", "last_3_outcome",
    "last_4_site", "last_4_outcome",
    "last_5_site", "last_5_outcome",
    # winrates + counts
    "site_A_winrate", "site_B_winrate", "site_C_winrate",
    "times_gone_A_half", "times_gone_B_half", "times_gone_C_half",
    # last-planted features (new — bypass NONE mask)
    "last_planted_site", "last_planted_outcome",
    "rounds_since_plant",
    "rounds_since_A", "rounds_since_B", "rounds_since_C",
    "site_streak",
    "is_repeat_site",
    # tactical features
    "t_ult_count", "ct_ult_count", "first_kill_site",
    "econ_delta", "t_loadout_total", "ct_loadout_total",
    # kill timing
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

    null_plant = (df["plant_site"].isna() | (df["plant_site"] == "NONE")).mean()
    print(f"[features] plant_site null/NONE rate: {null_plant:.1%}")

    print("[features] Building features...")
    df = build_features(df)

    print(f"[features] After filtering: {len(df)} labeled rows")
    print(f"[features] Label distribution:\n{df[LABEL_COL].value_counts()}")

    dynamic_agent_cols = [
        c for c in df.columns
        if (c.startswith("atk_") or c.startswith("def_"))
        and c not in ["atk_comp", "def_comp"]
    ]
    final_cols = ["match_id", "map", LABEL_COL] + BASE_FEATURE_COLS + dynamic_agent_cols
    df = df[[c for c in final_cols if c in df.columns]]

    out_path = PROCESSED_DIR / "features.csv"
    df.to_csv(out_path, index=False)
    print(f"[features] Saved to {out_path} with {len(df.columns) - 3} features")

    # Quick sanity check on new features
    print(f"\n[features] last_planted_site NONE rate: {(df['last_planted_site']=='NONE').mean():.1%}")
    print(f"[features] rounds_since_plant mean: {df['rounds_since_plant'].mean():.2f}")
    print(f"[features] is_repeat_site rate: {df['is_repeat_site'].mean():.1%}")


if __name__ == "__main__":
    main()
