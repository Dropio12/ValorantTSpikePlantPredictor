import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.metrics import log_loss
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------------------------------
# Constants (Stable, do not modify)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).parent.parent.parent
FEATURES_PATH = ROOT_DIR / "data" / "processed" / "features.csv"
RESEARCH_DATA_PATH = Path(__file__).parent / "research_data.pkl"
LABEL_COL = "next_site"

def load_and_split():
    """Stratified match-id split to prevent leakage."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}. Run features.py first.")

    df = pd.read_csv(FEATURES_PATH)
    
    # Identify categorical columns (object type)
    # We'll skip match_id as it's an ID, but encode others like 'map', 'last_site', etc.
    categorical_cols = [c for c in df.select_dtypes(include=['object']).columns 
                        if c not in ['match_id']]
    
    mappings = {}
    for col in categorical_cols:
        le = LabelEncoder()
        # Handle NAs or empty strings
        df[col] = df[col].astype(str)
        df[col] = le.fit_transform(df[col])
        mappings[col] = dict(zip(le.classes_, range(len(le.classes_))))
    
    # Stratified split by match_id
    match_ids = df["match_id"].unique()
    np.random.seed(42)
    np.random.shuffle(match_ids)
    
    train_n = int(len(match_ids) * 0.8)
    train_ids = set(match_ids[:train_n])
    val_ids = set(match_ids[train_n:])
    
    train_df = df[df["match_id"].isin(train_ids)].copy()
    val_df = df[df["match_id"].isin(val_ids)].copy()
    
    return train_df, val_df, mappings

def main():
    print(f"--- Preparing Research Data ---")
    train_df, val_df, mappings = load_and_split()
    
    data = {
        "train": train_df,
        "val": val_df,
        "label_col": LABEL_COL,
        "mappings": mappings
    }
    
    with open(RESEARCH_DATA_PATH, "wb") as f:
        pickle.dump(data, f)
        
    print(f"Saved {len(train_df)} train rows and {len(val_df)} val rows to {RESEARCH_DATA_PATH}")
    print(f"Encoded Columns: {list(mappings.keys())}")
    if LABEL_COL in mappings:
        print(f"Label Mapping: {mappings[LABEL_COL]}")
        
    print(f"Baseline Frequencies (Val):\n{val_df[LABEL_COL].value_counts(normalize=True)}")

if __name__ == "__main__":
    main()


