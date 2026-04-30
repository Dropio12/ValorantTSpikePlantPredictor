import joblib
import pickle
import pandas as pd
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import accuracy_score

def get_stats():
    model_path = Path("ml/models/predictor.pkl")
    data_path = Path("ml/research/research_data.pkl")
    
    artifact = joblib.load(model_path)
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    
    val_df = data["val"]
    map_mapping = data["mappings"]["map"]
    
    results = {}
    
    for map_name, model_info in artifact["per_map_models"].items():
        mid = map_mapping.get(map_name)
        group = val_df[val_df['map'] == mid]
        if group.empty: continue
            
        X = group[model_info["feature_cols"]].fillna(0)
        y = group["next_site"].values.astype(int)
        
        probs = model_info["model"].predict_proba(X)
        y_pred = np.argmax(probs, axis=1)
        
        acc = float(accuracy_score(y, y_pred))
        conf = float(np.mean(np.max(probs, axis=1)))
        base = float(group["next_site"].value_counts(normalize=True).max())
        
        results[map_name] = {
            "accuracy": acc,
            "confidence": conf,
            "baseline": base,
            "lift": acc - base
        }
        
    with open("ml/research/stats.json", "w") as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    get_stats()
