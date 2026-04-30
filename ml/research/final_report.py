import joblib
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score

def eval_bundled_model():
    model_path = Path("ml/models/predictor.pkl")
    data_path = Path("ml/research/research_data.pkl")
    
    if not model_path.exists() or not data_path.exists():
        print("Missing model or research data.")
        return

    # Bundled using joblib in bundle_elite.py
    artifact = joblib.load(model_path)

    with open(data_path, "rb") as f:
        data = pickle.load(f)
    
    val_df = data["val"]
    map_mapping = data["mappings"]["map"]
    map_id_to_name = {v: k for k, v in map_mapping.items()}
    
    results = []
    
    # We want to show Accuracy and Average Confidence
    print(f"{'Map':<15} | {'True Acc %':>10} | {'Confidence %':>12} | {'Lift %':>8}")
    print("-" * 60)
    
    for map_name, model_info in artifact["per_map_models"].items():
        map_id = map_mapping.get(map_name)
        if map_id is None: continue
            
        group = val_df[val_df['map'] == map_id]
        if group.empty: continue
            
        model = model_info["model"]
        feat_cols = model_info["feature_cols"]
        
        X = group[feat_cols].fillna(0)
        y = group["next_site"].values.astype(int)
        
        # Get Probs
        probs = model.predict_proba(X)
        y_pred = np.argmax(probs, axis=1)
        confidences = np.max(probs, axis=1)
        
        acc = accuracy_score(y, y_pred)
        avg_conf = np.mean(confidences)
        
        # Baseline: Most frequent site in this map's val set
        baseline = (group["next_site"].value_counts(normalize=True).max())
        
        results.append({
            "map": map_name,
            "acc": acc,
            "conf": avg_conf,
            "lift": acc - baseline,
            "samples": len(group)
        })
        
        print(f"{map_name:<15} | {acc:>9.1%} | {avg_conf:>11.1%} | {acc-baseline:>+7.1%}")

    if results:
        avg_acc = np.mean([r['acc'] for r in results])
        avg_conf = np.mean([r['conf'] for r in results])
        avg_lift = np.mean([r['lift'] for r in results])
        print("-" * 60)
        print(f"{'OVERALL':<15} | {avg_acc:>9.1%} | {avg_conf:>11.1%} | {avg_lift:>+7.1%}")

if __name__ == "__main__":
    eval_bundled_model()
