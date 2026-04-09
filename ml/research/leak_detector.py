import pandas as pd
import numpy as np

def detect_leakage():
    df = pd.read_csv(r'c:\Users\anass\Desktop\ValoTsideReal\data\processed\features.csv')
    print(f"Total rows: {len(df)}")
    
    label = 'next_site'
    exclude = [label, 'match_id', 'map']
    
    correlations = []
    for col in df.columns:
        if col in exclude:
            continue
        try:
            # Check for high correlation with the target
            c = df[col].corr(df[label])
            correlations.append((col, c))
        except:
            continue
            
    correlations.sort(key=lambda x: abs(x[1]) if not np.isnan(x[1]) else 0, reverse=True)
    
    print("\nTOP CORRELATIONS WITH TARGET (next_site):")
    for col, corr in correlations[:20]:
        print(f"{col:<30} : {corr:.4f}")

if __name__ == "__main__":
    detect_leakage()
