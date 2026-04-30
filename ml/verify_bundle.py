import joblib
from pathlib import Path

def main():
    model_path = Path("ml/models/predictor.pkl")
    print(f"Loading bundled model from {model_path}...")
    
    artifact = joblib.load(model_path)
    
    print(f"Version: {artifact.get('version', 'unknown')}")
    print(f"Maps contained: {list(artifact['per_map_models'].keys())}")
    
    # Check Haven (3 sites)
    haven = artifact['per_map_models'].get('haven')
    if haven:
        print("\nHaven Expert Check:")
        print(f"  Model Type: {type(haven['model'])}")
        print(f"  Feature Count: {len(haven['feature_cols'])}")
        print(f"  Label Classes: {haven['label_encoder'].classes_}")
        
    # Check Bind (2 sites)
    bind = artifact['per_map_models'].get('bind')
    if bind:
        print("\nBind Expert Check:")
        print(f"  Model Type: {type(bind['model'])}")
        print(f"  Label Classes: {bind['label_encoder'].classes_}")

    print("\n✅ BUNDLE VERIFICATION COMPLETE")

if __name__ == "__main__":
    main()
