"""
Phase 3: Production Porter
Collects winning MapExpert models from ml/research/models/ 
and bundles them into the final deployment artifacts for the dashboard.
"""

import pickle
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import os

MODELS_DIR = Path(__file__).parent / "models"
RESEARCH_MODELS_DIR = Path(__file__).parent / "research" / "models"
DATA_PATH = Path(__file__).parent / "research" / "research_data.pkl"

def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Load Research Mappings/Metadata
    if not DATA_PATH.exists():
        print(f"[error] Missing research data: {DATA_PATH}")
        return
        
    with open(DATA_PATH, "rb") as f:
        research_data = pickle.load(f)
    
    mappings = research_data["mappings"]
    map_to_id = mappings["map"]
    all_maps = list(map_to_id.keys())
    
    # 2. Collect Experts
    per_map_experts = {}
    print(f"[porter] Collecting experts from {RESEARCH_MODELS_DIR}...")
    
    for map_name in all_maps:
        pattern = f"Expert_{map_name}"
        # Find file starting with Expert_{map_name}
        found_file = False
        for file in RESEARCH_MODELS_DIR.glob(f"{pattern}*.pkl"):
            print(f"  + Found expert for {map_name}: {file.name}")
            with open(file, "rb") as f:
                model = pickle.load(f)
            
            # MapExpert Ensemble Structure
            per_map_experts[map_name] = {
                "model": model,
                "label_encoder": None, # Use mapping['next_site'] from research_data
                "feature_cols": [c for c in research_data['train'].columns 
                               if c not in ['next_site', 'match_id', 'round_num', 'map']]
            }
            found_file = True
            break
        
        if not found_file:
            print(f"  ? No expert found for {map_name}, will fallback at runtime")

    # 3. Create Final Artifact
    # We maintain compatibility with original artifact structure for the dashboard
    final_artifact = {
        "per_map_models": per_map_experts,
        "site_mask": {
            "haven": ["A", "B", "C"],
            "lotus": ["A", "B", "C"],
            "abyss": ["A", "B", "C"],
            "bind": ["A", "B"],
            "ascent": ["A", "B"],
            "split": ["A", "B"],
            "fracture": ["A", "B"],
            "icebox": ["A", "B"],
            "sunset": ["A", "B"],
            "pearl": ["A", "B"],
            "breeze": ["A", "B"],
        },
        "mappings": mappings, # Full mappings (agent_atk, etc)
        "map_priors": {}, # Computed from train data if needed
        "version": "2.0-MapExpert-Ensemble"
    }

    out_path = MODELS_DIR / "predictor.pkl"
    joblib.dump(final_artifact, out_path)
    print(f"\n[success] Bundled {len(per_map_experts)} MapExperts into {out_path}")

if __name__ == "__main__":
    main()
