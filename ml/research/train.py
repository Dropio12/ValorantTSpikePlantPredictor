import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import log_loss
import time
import os

# ---------------------------------------------------------------------------
# Researcher: DEEP RESEARCH SECTION
# ---------------------------------------------------------------------------

def get_features(df, config=None):
    """
    Feature Selection & Map Filtering.
    Heavily relies on pre-computed features from ml/features.py (including 5-round Temporal Memory).
    """
    df = df.copy()
    
    # Map filter support (MapExpert Mode)
    if config and config.get('map_id') is not None:
        df = df[df['map'] == config['map_id']]

    # Exclude non-feature columns and metadata
    exclude = ['next_site', 'match_id', 'round_num', 'map']
    features = [c for c in df.columns if c not in exclude]
    
    return df[features], df[LABEL_COL] if LABEL_COL in df.columns else None

def get_model(num_class, config=None):
    """Factory for XGBoost or Random Forest."""
    m_type = config.get('model_type', 'xgb') if config else 'xgb'
    n_jobs = config.get('n_jobs', os.cpu_count() - 2) if config else os.cpu_count() - 2
    
    if m_type == 'rf':
        params = {
            'n_estimators': 100,
            'max_depth': 10,
            'n_jobs': n_jobs,
            'random_state': 42
        }
        if config and 'hyperparams' in config:
            params.update(config['hyperparams'])
        return RandomForestClassifier(**params)
    else:
        params = {
            'objective': 'multi:softprob',
            'num_class': num_class,
            'eval_metric': 'mlogloss',
            'tree_method': 'hist',
            'device': 'cpu',
            'n_jobs': n_jobs,
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'random_state': 42
        }
        if config and 'hyperparams' in config:
            params.update(config['hyperparams'])
        return xgb.XGBClassifier(**params)

LABEL_COL = "next_site"

def run_experiment(config=None):
    config = config or {}
    data_path = Path(__file__).parent / "research_data.pkl"
    with open(data_path, "rb") as f:
        data = pickle.load(f)
        
    train_df, val_df = data["train"], data["val"]
    num_class = len(data["mappings"][data["label_col"]])
    
    X_train, y_train = get_features(train_df, config)
    X_val, y_val = get_features(val_df, config)
    
    # Re-apply map filter to labels if set in get_features via config
    if config.get('map_id') is not None:
        y_train = train_df.loc[X_train.index, data["label_col"]]
        y_val = val_df.loc[X_val.index, data["label_col"]]

    if len(X_train) == 0:
        return 999.0, 0.0

    start_time = time.time()
    model = get_model(num_class, config)
    model.fit(X_train, y_train)
    
    y_prob = model.predict_proba(X_val)
    
    # Ensure y_prob has all classes (pad with 0s if map-specific training missed a site)
    if y_prob.shape[1] < num_class:
        full_prob = np.zeros((y_prob.shape[0], num_class))
        # Find which classes are present in the model
        classes_present = model.classes_
        for i, class_idx in enumerate(classes_present):
            full_prob[:, int(class_idx)] = y_prob[:, i]
        y_prob = full_prob

    val_logloss = log_loss(y_val, y_prob, labels=range(num_class))
    
    # Save winning models if requested
    if config.get('save_model'):
        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)
        filename = f"{config.get('id', 'model')}_{config.get('map_id', 'global')}.pkl"
        with open(model_dir / filename, "wb") as f:
            pickle.dump(model, f)
            
    return val_logloss, time.time() - start_time

if __name__ == "__main__":
    # Internal baseline for script testing
    print("Running train.py internal test...")
    ll, dur = run_experiment()
    print(f"VAL LOGLOSS: {ll:.6f} ({dur:.2f}s)")


