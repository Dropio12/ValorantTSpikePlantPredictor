"""
Phase 3b: Model Evaluation
Per-map accuracy and log-loss, compared against baselines.

Run: python ml/evaluate.py
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import accuracy_score, log_loss

from features import FEATURE_COLS, LABEL_COL

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).parent / "models"


def main():
    feat_path = PROCESSED_DIR / "features.csv"
    model_path = MODELS_DIR / "predictor.pkl"

    if not feat_path.exists() or not model_path.exists():
        print("[error] Run features.py and train.py first.")
        return

    df = pd.read_csv(feat_path)
    cat_cols = [
        "map", "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    art = joblib.load(model_path)
    model = art["model"]
    le = art["label_encoder"]

    # Reproduce same train/test split
    from train import split_by_match
    _, test_df = split_by_match(df)

    X_test = test_df[FEATURE_COLS]
    y_test_enc = le.transform(test_df[LABEL_COL])
    probs = model.predict_proba(X_test)
    preds = probs.argmax(axis=1)

    print("=" * 55)
    print(f"{'MAP':<18} {'N':>5} {'ACC':>7} {'BASELINE':>9} {'LOGLOSS':>8}")
    print("=" * 55)

    for map_name in sorted(test_df["map"].unique()):
        mask = (test_df["map"] == map_name).values
        n = mask.sum()
        if n < 30:
            continue

        map_probs = probs[mask]
        map_labels = y_test_enc[mask]
        map_preds = preds[mask]

        acc = accuracy_score(map_labels, map_preds)
        ll = log_loss(map_labels, map_probs, labels=list(range(len(le.classes_))))

        # Baseline: most frequent class in test for this map
        counts = np.bincount(map_labels, minlength=len(le.classes_))
        baseline_acc = counts.max() / counts.sum()

        print(f"{map_name:<18} {n:>5} {acc:>7.1%} {baseline_acc:>9.1%} {ll:>8.4f}")

    print("=" * 55)

    # Global
    global_acc = accuracy_score(y_test_enc, preds)
    global_ll = log_loss(y_test_enc, probs, labels=list(range(len(le.classes_))))
    print(f"{'GLOBAL':<18} {len(test_df):>5} {global_acc:>7.1%} {'':>9} {global_ll:>8.4f}")
    print(f"\nRandom baseline (3 sites): {1/3:.1%} | log-loss: {np.log(3):.4f}")
    print(f"Random baseline (2 sites): {1/2:.1%} | log-loss: {np.log(2):.4f}")

    # Feature importance
    print("\n--- Top 10 Features by Importance ---")
    importance = model.feature_importances_
    feat_imp = sorted(zip(FEATURE_COLS, importance), key=lambda x: -x[1])
    for feat, imp in feat_imp[:10]:
        bar = "█" * int(imp * 200)
        print(f"  {feat:<30} {imp:.4f} {bar}")


if __name__ == "__main__":
    main()
