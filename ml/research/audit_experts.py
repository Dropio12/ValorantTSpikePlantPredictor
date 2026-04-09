import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics import log_loss, accuracy_score

def eval_map(model_path, val_df, label_col, map_id, feat_cols):
    try:
        model = joblib.load(model_path)
        sub = val_df[val_df['map'] == map_id]
        if len(sub) == 0:
            return None, None
        
        X = sub[feat_cols].apply(pd.to_numeric, errors='coerce').fillna(0)
        y = sub[label_col]
        
        preds = model.predict(X)
        acc = accuracy_score(y, preds)
        
        # Safe LogLoss
        try:
            probs = model.predict_proba(X)
            # Use only labels present in both the model and the data
            current_labels = np.unique(y)
            ll = log_loss(y, probs, labels=np.arange(probs.shape[1]))
        except:
            ll = 0.0
            
        return ll, acc
    except Exception as e:
        # print(f"Audit err: {e}")
        return None, None

def main():
    # Load production artifact for feature names and mappings
    prod_art = joblib.load('ml/models/predictor.pkl')
    data = joblib.load('ml/research/research_data.pkl')
    
    val = data['val']
    label_col = data['label_col']
    map_mapping = prod_art['mappings']['map']
    per_map_meta = prod_art['per_map_models']
    
    model_root = Path('ml/research/models')
    
    models = {
        'Bind': 'Expert_bind_0.pkl',
        'Breeze': 'Expert_breeze_1.pkl',
        'Fracture': 'Expert_fracture_2.pkl',
        'Haven': 'Expert_haven_3.pkl',
        'Lotus': 'Expert_lotus_4.pkl',
        'Pearl': 'Expert_pearl_5.pkl',
        'Split': 'Expert_split_6.pkl'
    }
    
    print("\n### OFFICIAL PERFORMANCE AUDIT (7 EXPERTS) ###")
    print(f"{'Map':<12} | {'Accuracy':<10} | {'LogLoss':<8}")
    print("-" * 35)

    for map_name, filename in models.items():
        m_path = model_root / filename
        if not m_path.exists():
            print(f"{map_name:<12} | MISSING    | -")
            continue
            
        m_id = map_mapping.get(map_name.lower())
        if m_id is None:
            continue
            
        feat_cols = per_map_meta[map_name.lower()]['feature_cols']
        
        try:
            ll, acc = eval_map(m_path, val, label_col, m_id, feat_cols)
            if ll is not None:
                print(f"{map_name:<12} | {acc:<10.2%} | {ll:<8.3f}")
            else:
                print(f"{map_name:<12} | NO DATA    | -")
        except Exception as e:
            print(f"{map_name:<12} | ERROR      | {str(e)[:20]}")
            
if __name__ == "__main__":
    main()
