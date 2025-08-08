# train_model.py (see README for usage)
import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV, train_test_split

DF_PATH = "Prototype.csv"  # place dataset here to retrain
OUT_PATH = "best_model.joblib"

def main():
    df = pd.read_csv(DF_PATH)
    df['prognosis'] = df['prognosis'].astype(str).str.strip()
    feature_cols = [c for c in df.columns if c.lower() != 'prognosis']
    X = df[feature_cols].fillna(0).astype(int)
    y = df['prognosis']
    label_to_int = {label: idx for idx, label in enumerate(sorted(y.unique()))}
    int_to_label = {v:k for k,v in label_to_int.items()}
    y_int = y.map(label_to_int)

    X_train, X_hold, y_train, y_hold = train_test_split(X, y_int, test_size=0.15, random_state=42, stratify=y_int)

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    param_grid = {'n_estimators':[100], 'max_depth':[None, 15], 'max_features':['sqrt'], 'min_samples_split':[2]}
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=skf, scoring='accuracy', n_jobs=-1)
    grid.fit(X_train, y_train)

    best_rf = grid.best_estimator_
    importances = best_rf.feature_importances_
    cols = feature_cols
    import numpy as np
    idx_sorted = np.argsort(importances)[::-1]
    top_k = max(5, int(0.30 * len(cols)))
    top_features = [cols[i] for i in idx_sorted[:top_k]]

    final = RandomForestClassifier(**grid.best_params_, random_state=42)
    final.fit(X[top_features], y_int)

    bundle = {'model': final, 'label_to_int': label_to_int, 'int_to_label': int_to_label, 'top_features': top_features}
    joblib.dump(bundle, OUT_PATH)
    print("Saved model bundle to", OUT_PATH)

if __name__ == "__main__":
    main()
