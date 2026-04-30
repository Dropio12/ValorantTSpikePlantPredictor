import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedGroupKFold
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
    full_df = pd.concat([train_df, val_df]).reset_index(drop=True)
    num_class = len(data["mappings"][data["label_col"]])
    
    # Map filter support (MapExpert Mode)
    if config.get('map_id') is not None:
        full_df = full_df[full_df['map'] == config['map_id']]

    if len(full_df) == 0:
        return 999.0, 0.0

    X, y = get_features(full_df, config)
    groups = full_df['match_id']

    # StratifiedGroupKFold (n=5) to prevent match leakage
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    
    cv_losses = []
    start_time = time.time()
    
    # For HPO, we return the average log_loss across folds
    # If save_model is True, we train on the full set after validation
    
    for train_idx, test_idx in sgkf.split(X, y, groups=groups):
        X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[test_idx]
        y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[test_idx]

        model = get_model(num_class, config)
        model.fit(X_train_fold, y_train_fold)
        
        y_prob = model.predict_proba(X_val_fold)
        
        # Padding for missing classes in folds
        if y_prob.shape[1] < num_class:
            full_prob = np.zeros((y_prob.shape[0], num_class))
            classes_present = model.classes_
            for i, class_idx in enumerate(classes_present):
                full_prob[:, int(class_idx)] = y_prob[:, i]
            y_prob = full_prob

        fold_loss = log_loss(y_val_fold, y_prob, labels=range(num_class))
        cv_losses.append(fold_loss)

    avg_logloss = np.mean(cv_losses)
    
    # If final run (save_model=True), train on all data
    if config.get('save_model'):
        final_model = get_model(num_class, config)
        final_model.fit(X, y)
        
        model_dir = Path(__file__).parent / "models"
        model_dir.mkdir(exist_ok=True)
        filename = f"{config.get('id', 'model')}_{config.get('map_id', 'global')}.pkl"
        with open(model_dir / filename, "wb") as f:
            pickle.dump(final_model, f)
            
    return avg_logloss, time.time() - start_time

if __name__ == "__main__":
    # Internal baseline for script testing
    print("Running train.py internal test...")
    ll, dur = run_experiment()
    print(f"VAL LOGLOSS: {ll:.6f} ({dur:.2f}s)")


