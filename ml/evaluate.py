"""
Phase 3b: Model Evaluation
Per-map accuracy, log-loss, and feature importance for each map model.

Run: python ml/evaluate.py
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, log_loss

from features import LABEL_COL
from train import split_by_match

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent / "models"


def main():
    feat_path = PROCESSED_DIR / "features.csv"
    model_path = MODELS_DIR / "predictor.pkl"

    if not feat_path.exists() or not model_path.exists():
        print("[error] Run features.py and train.py first.")
        return

    df = pd.read_csv(feat_path)
    art = joblib.load(model_path)
    per_map = art["per_map_models"]

    cat_cols = [
        "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
        "last_planted_site", "last_planted_outcome",
    ]

    print("=" * 60)
    print(f"{'MAP':<12} {'N':>5} {'ACC':>7} {'BASELINE':>9} {'LOGLOSS':>8}")
    print("=" * 60)

    global_true, global_pred_probs, global_pred_labels = [], [], []

    for map_name, map_art in per_map.items():
        model = map_art["model"]
        le = map_art["label_encoder"]
        feat_cols = map_art["feature_cols"]

        map_df = df[df["map"] == map_name].copy()
        for col in cat_cols:
            if col in map_df.columns:
                map_df[col] = map_df[col].astype("category")

        _, test_df = split_by_match(map_df)
        if len(test_df) < 30:
            continue

        y_true = le.transform(test_df[LABEL_COL])
        probs = model.predict_proba(test_df[feat_cols])
        preds = probs.argmax(axis=1)

        acc = accuracy_score(y_true, preds)
        ll = log_loss(y_true, probs, labels=list(range(len(le.classes_))))
        counts = np.bincount(y_true, minlength=len(le.classes_))
        baseline = counts.max() / counts.sum()

        print(f"{map_name:<12} {len(test_df):>5} {acc:>7.1%} {baseline:>9.1%} {ll:>8.4f}")

        global_true.extend(y_true.tolist())
        global_pred_labels.extend(preds.tolist())

    print("=" * 60)
    if global_true:
        global_acc = accuracy_score(global_true, global_pred_labels)
        print(f"{'GLOBAL':<12} {len(global_true):>5} {global_acc:>7.1%}")

    print(f"\nRandom baseline (3 sites): 33.3% | log-loss: {np.log(3):.4f}")
    print(f"Random baseline (2 sites): 50.0% | log-loss: {np.log(2):.4f}")

    # Feature importance per map
    print("\n--- Top 8 Features per Map ---")
    for map_name, map_art in per_map.items():
        model = map_art["model"]
        feat_cols = map_art["feature_cols"]
        importance = model.feature_importances_
        top = sorted(zip(feat_cols, importance), key=lambda x: -x[1])[:8]
        print(f"\n  {map_name}:")
        for feat, imp in top:
            bar = "█" * int(imp * 150)
            print(f"    {feat:<30} {imp:.4f} {bar}")


if __name__ == "__main__":
    main()
