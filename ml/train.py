"""
Phase 3: Model Training
Reads data/processed/features.csv, trains XGBoost multiclass classifier,
saves artifact to ml/models/predictor.pkl.

Run: python ml/train.py
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder

import xgboost as xgb

from features import FEATURE_COLS, LABEL_COL

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent / "models"

VALID_SITES = {
    "haven":    ["A", "B", "C"],
    "lotus":    ["A", "B", "C"],
    "abyss":    ["A", "B", "C"],
    "bind":     ["A", "B"],
    "ascent":   ["A", "B"],
    "split":    ["A", "B"],
    "fracture": ["A", "B"],
    "icebox":   ["A", "B"],
    "sunset":   ["A", "B"],
    "pearl":    ["A", "B"],
    "breeze":   ["A", "B"],
}


def compute_map_priors(df: pd.DataFrame) -> dict:
    """Global site frequency per map — used for cold-start (rounds 1-3)."""
    priors = {}
    for map_name, group in df.groupby("map"):
        counts = group[LABEL_COL].value_counts(normalize=True)
        priors[map_name] = {
            "A": float(counts.get("A", 0.0)),
            "B": float(counts.get("B", 0.0)),
            "C": float(counts.get("C", 0.0)),
        }
        # Zero out invalid sites and renormalize
        valid = VALID_SITES.get(map_name, ["A", "B", "C"])
        for site in ["A", "B", "C"]:
            if site not in valid:
                priors[map_name][site] = 0.0
        total = sum(priors[map_name].values())
        if total > 0:
            priors[map_name] = {k: v / total for k, v in priors[map_name].items()}
    return priors


def split_by_match(df: pd.DataFrame, test_ratio: float = 0.2, seed: int = 42):
    match_ids = df["match_id"].unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(match_ids)
    split = int(len(match_ids) * (1 - test_ratio))
    train_ids = set(match_ids[:split])
    test_ids = set(match_ids[split:])
    return df[df["match_id"].isin(train_ids)], df[df["match_id"].isin(test_ids)]


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feat_path = PROCESSED_DIR / "features.csv"
    if not feat_path.exists():
        print(f"[error] {feat_path} not found. Run features.py first.")
        return

    print(f"[train] Loading {feat_path}...")
    df = pd.read_csv(feat_path)

    # Re-encode categoricals (lost on CSV round-trip)
    cat_cols = [
        "map", "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    print(f"[train] {len(df)} rows, {df['match_id'].nunique()} matches")
    print(f"[train] Label distribution:\n{df[LABEL_COL].value_counts()}\n")

    # Map priors (computed before train/test split on full data)
    map_priors = compute_map_priors(df)

    # Train/test split by match
    train_df, test_df = split_by_match(df)
    print(f"[train] Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    X_train = train_df[FEATURE_COLS]
    X_test = test_df[FEATURE_COLS]

    le = LabelEncoder()
    y_train = le.fit_transform(train_df[LABEL_COL])
    y_test = le.transform(test_df[LABEL_COL])

    print(f"[train] Classes: {le.classes_}")

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=len(le.classes_),
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        enable_categorical=True,
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    print("[train] Training XGBoost...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )

    # Save artifact
    artifact = {
        "model": model,
        "label_encoder": le,
        "feature_cols": FEATURE_COLS,
        "site_mask": VALID_SITES,
        "map_priors": map_priors,
    }
    out_path = MODELS_DIR / "predictor.pkl"
    joblib.dump(artifact, out_path)
    print(f"\n[train] Model saved to {out_path}")
    print("[train] Run evaluate.py for per-map metrics.")


if __name__ == "__main__":
    main()
