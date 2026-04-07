"""
Phase 3: Model Training
Trains one XGBoost model per map (eliminates map-dominance problem).
Saves artifact to ml/models/predictor.pkl.

Run: python ml/train.py
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, log_loss

import xgboost as xgb

from features import LABEL_COL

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
    priors = {}
    for map_name, group in df.groupby("map"):
        counts = group[LABEL_COL].value_counts(normalize=True)
        priors[map_name] = {
            "A": float(counts.get("A", 0.0)),
            "B": float(counts.get("B", 0.0)),
            "C": float(counts.get("C", 0.0)),
        }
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


def train_map_model(map_df: pd.DataFrame, feature_cols: list, map_name: str):
    """Train and evaluate a single per-map XGBoost model."""
    train_df, test_df = split_by_match(map_df)

    cat_cols = [
        "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
        "last_planted_site", "last_planted_outcome",
    ]

    def encode(df):
        df = df.copy()
        for col in cat_cols:
            if col in df.columns:
                df[col] = df[col].astype("category")
        return df

    train_df = encode(train_df)
    test_df = encode(test_df)

    le = LabelEncoder()
    y_train = le.fit_transform(train_df[LABEL_COL])
    y_test = le.transform(test_df[LABEL_COL])
    n_classes = len(le.classes_)

    # Use map-specific feature cols (exclude 'map' — redundant in per-map model)
    map_feat_cols = [c for c in feature_cols if c != "map"]
    # Keep only cols that exist in this map's data
    map_feat_cols = [c for c in map_feat_cols if c in train_df.columns]

    model = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=n_classes,
        tree_method="hist",
        enable_categorical=True,
        colsample_bytree=0.8,
        learning_rate=0.05,
        max_depth=4,
        n_estimators=300,
        subsample=0.8,
        min_child_weight=3,
        random_state=42,
        n_jobs=-1,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        verbosity=0,
    )

    model.fit(
        train_df[map_feat_cols], y_train,
        eval_set=[(test_df[map_feat_cols], y_test)],
        verbose=False,
    )

    probs = model.predict_proba(test_df[map_feat_cols])
    preds = probs.argmax(axis=1)
    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, probs, labels=list(range(n_classes)))

    # Frequency baseline
    counts = np.bincount(y_test, minlength=n_classes)
    baseline = counts.max() / counts.sum()

    print(f"  {map_name:<12} n={len(map_df):>5}  acc={acc:.1%}  baseline={baseline:.1%}  logloss={ll:.4f}  classes={list(le.classes_)}")

    return model, le, map_feat_cols


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feat_path = PROCESSED_DIR / "features.csv"
    if not feat_path.exists():
        print(f"[error] {feat_path} not found. Run features.py first.")
        return

    print(f"[train] Loading {feat_path}...")
    df = pd.read_csv(feat_path)
    print(f"[train] {len(df)} rows, {df['match_id'].nunique()} matches, {df['map'].nunique()} maps\n")

    map_priors = compute_map_priors(df)

    # Feature cols: everything except match_id, map (handled per-model), label
    # Drop is_repeat_site from inference features — it's a training diagnostic, not usable at inference
    all_feature_cols = [
        c for c in df.columns
        if c not in ["match_id", "map", LABEL_COL, "is_repeat_site"]
    ]

    agent_cols = [c for c in all_feature_cols if c.startswith("atk_") or c.startswith("def_")]
    round_hist_cols = [c for c in all_feature_cols if c not in agent_cols]
    print(f"[train] {len(round_hist_cols)} round-history features + {len(agent_cols)} agent features")

    print("[train] Training per-map models:")
    print(f"  {'MAP':<12} {'N':>7}  {'ACC':>6}  {'BASELINE':>9}  {'LOGLOSS':>8}  CLASSES")
    print("  " + "-" * 65)

    per_map_models = {}   # map_name -> {"model": ..., "le": ..., "feature_cols": ...}

    for map_name, map_df in df.groupby("map"):
        if len(map_df) < 200:
            print(f"  {map_name:<12} skipped — only {len(map_df)} rows")
            continue
        model, le, feat_cols = train_map_model(map_df, all_feature_cols, map_name)
        per_map_models[map_name] = {
            "model": model,
            "label_encoder": le,
            "feature_cols": feat_cols,
        }

    print(f"\n[train] Trained {len(per_map_models)} map models")

    artifact = {
        "per_map_models": per_map_models,
        "site_mask": VALID_SITES,
        "map_priors": map_priors,
    }
    out_path = MODELS_DIR / "predictor.pkl"
    joblib.dump(artifact, out_path)
    print(f"[train] Saved to {out_path}")


if __name__ == "__main__":
    main()
