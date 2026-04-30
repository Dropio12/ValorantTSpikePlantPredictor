import joblib
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score

def eval_train_vs_val():
    model_path = Path("ml/models/predictor.pkl")
    data_path = Path("ml/research/research_data.pkl")
    
    artifact = joblib.load(model_path)
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    
    train_df = data["train"]
    val_df = data["val"]
    map_mapping = data["mappings"]["map"]
    
    print(f"{'Map':<15} | {'Train Acc':>10} | {'Val Acc':>10}")
    print("-" * 45)
    
    for map_name, model_info in artifact["per_map_models"].items():
        mid = map_mapping.get(map_name)
        tr_sub = train_df[train_df['map'] == mid]
        val_sub = val_df[val_df['map'] == mid]
        
        if tr_sub.empty or val_sub.empty: continue
            
        model = model_info["model"]
        cols = model_info["feature_cols"]
        
        # Train
        tr_preds = model.predict(tr_sub[cols].fillna(0))
        tr_acc = accuracy_score(tr_sub["next_site"], tr_preds)
        
        # Val
        val_preds = model.predict(val_sub[cols].fillna(0))
        val_acc = accuracy_score(val_sub["next_site"], val_preds)
        
        print(f"{map_name:<15} | {tr_acc:>9.1%} | {val_acc:>9.1%}")

if __name__ == "__main__":
    eval_train_vs_val()
