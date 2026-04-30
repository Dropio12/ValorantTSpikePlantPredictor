import optuna
import pickle
import pandas as pd
import numpy as np
from pathlib import Path
import train  # Our advanced refactored trainer
import os

# ---------------------------------------------------------------------------
# DEEP RESEARCH: Optuna HPO Manager
# ---------------------------------------------------------------------------

def objective(trial, map_id, model_type):
    """Optuna objective function for a specific map and model type."""
    
    # Define Search Space (Expanded for V3 Tactical Lift)
    if model_type == 'xgb':
        hyperparams = {
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'n_estimators': trial.suggest_int('n_estimators', 200, 500), # Increased for complex tactical signals
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'gamma': trial.suggest_float('gamma', 0, 5), # Regularization for K-Fold
            'alpha': trial.suggest_float('alpha', 0, 10),
            'lambda': trial.suggest_float('lambda', 1, 10),
        }
    else: # RandomForest
        hyperparams = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 400),
            'max_depth': trial.suggest_int('max_depth', 5, 25),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 12),
        }

    config = {
        'map_id': map_id,
        'model_type': model_type,
        'hyperparams': hyperparams,
        'enable_eco_features': True,
        'enable_rolling_trends': True,
        'n_jobs': os.cpu_count() - 2 # Hardware Awareness: Leave 2 cores free
    }
    
    loss, _ = train.run_experiment(config)
    return loss

def run_deep_search(n_trials=500):
    """Run HPO studies for every map in the dataset."""
    data_path = Path(__file__).parent / "research_data.pkl"
    with open(data_path, "rb") as f:
        data = pickle.load(f)
    
    maps = data["mappings"]["map"]
    print(f"🚀 Starting Deep Research: {len(maps)} MapExperts...")
    
    all_results = {}
    
    for map_name, map_id in maps.items():
        print(f"\n--- Studying Map: {map_name} (ID: {map_id}) ---")
        
        # We try both XGB and RF to see which is better for this map (Ensemble start)
        best_map_loss = 999
        best_map_config = None
        
        for m_type in ['xgb', 'rf']:
            print(f"  Optimizing {m_type}...")
            study = optuna.create_study(direction="minimize")
            study.optimize(lambda t: objective(t, map_id, m_type), n_trials=n_trials)
            
            if study.best_value < best_map_loss:
                best_map_loss = study.best_value
                best_map_config = {
                    'model_type': m_type,
                    'params': study.best_params
                }
        
        print(f"  🏆 Map Best: {best_map_loss:.6f} ({best_map_config['model_type']})")
        all_results[map_name] = {
            'loss': best_map_loss,
            'config': best_map_config
        }
        
        # Save the WINNING MapExpert
        final_config = {
            'id': f"Expert_{map_name}",
            'map_id': map_id,
            'model_type': best_map_config['model_type'],
            'hyperparams': best_map_config['params'],
            'enable_eco_features': True,
            'enable_rolling_trends': True,
            'save_model': True
        }
        train.run_experiment(final_config)

    # Calculate Global Average
    avg_loss = np.mean([res['loss'] for res in all_results.values()])
    print(f"\n" + "="*60)
    print(f"🌍 DEEP RESEARCH RESULTS")
    print(f"Average MapExpert LogLoss: {avg_loss:.6f}")
    print("="*60)
    
    return all_results

if __name__ == "__main__":
    # Ensure optuna output is a bit cleaner
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    import sys
    trials = 150
    if len(sys.argv) > 1:
        trials = int(sys.argv[1])
    run_deep_search(n_trials=trials)
