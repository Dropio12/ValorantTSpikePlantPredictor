import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import log_loss
import xgboost as xgb

def forensic_test():
    with open(r'c:\Users\anass\Desktop\ValoTsideReal\ml\research\research_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    # Check Breeze
    df = data['train']
    df = df[df['map'] == 1]
    val = data['val'][data['val']['map'] == 1]
    
    label = 'next_site'
    features = [c for c in df.columns if c not in [label, 'match_id', 'map']]
    
    print(f"Testing {len(features)} features individually...")
    
    results = []
    for feat in features:
        X_t = pd.get_dummies(df[[feat]])
        X_v = pd.get_dummies(val[[feat]])
        
        # Align columns
        for col in X_t.columns:
            if col not in X_v.columns: X_v[col] = 0
        X_v = X_v[X_t.columns]

        model = xgb.XGBClassifier(n_estimators=10, max_depth=3)
        model.fit(X_t, df[label])
        
        prob = model.predict_proba(X_v)
        
        # Pad classes
        if prob.shape[1] < 3:
            full_prob = np.zeros((prob.shape[0], 3))
            for i, c_idx in enumerate(model.classes_):
                full_prob[:, int(c_idx)] = prob[:, i]
            prob = full_prob
            
        ll = log_loss(val[label], prob, labels=[0, 1, 2])
        results.append((feat, ll))
        
    results.sort(key=lambda x: x[1])
    print("\nLOGLOSS BY FEATURE:")
    for f, l in results[:10]:
        print(f"{f:<30}: {l:.6f}")

if __name__ == "__main__":
    forensic_test()
