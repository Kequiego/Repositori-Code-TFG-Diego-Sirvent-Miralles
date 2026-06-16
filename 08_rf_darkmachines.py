"""
08_rf_darkmachines.py
======================
Model Random Forest sobre DarkMachines amb validació creuada 5-fold.

Utilitza els mateixos folds generats per 03_darkmachines_folds.py
(train amb submostreig, test complet) per a una comparació directa i
justa amb LightGBM (07_lgbm_darkmachines.py).

Resultat de referència (TFG Secció 3.5):
  LightGBM: AUC = 0.9544 ± 0.0044
  RF       : AUC = 0.9518 ± 0.0038

Sortida:
  - results/dm_rf_cv_results.csv
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, f1_score,
                              precision_score, recall_score, roc_curve)

SEED        = 42
N_FOLDS     = 5
DATA_DIR    = 'data'
RESULTS_DIR = 'results'

os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_COL = 'label'

RF_PARAMS = {
    'n_estimators'    : 200,
    'max_depth'       : None,
    'max_features'    : 'sqrt',
    'min_samples_leaf': 5,
    'class_weight'    : 'balanced',   # compensació addicional del desequilibri
    'n_jobs'          : -1,
    'random_state'    : SEED,
}


def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def get_feature_cols(df, mode='all'):
    ll_cols = [c for c in df.columns if c.startswith('ll_')]
    hl_cols = [c for c in df.columns if c.startswith('hl_')]
    if mode == 'll':
        return ll_cols
    if mode == 'hl':
        return hl_cols
    return ll_cols + hl_cols


if __name__ == '__main__':
    all_metrics = []

    for mode in ['ll', 'all']:
        print(f"\n{'='*50}")
        print(f"Random Forest — Mode: {mode.upper()}")
        print('='*50)

        for k in range(N_FOLDS):
            train_df = pd.read_csv(
                os.path.join(DATA_DIR, f'dm_train_fold_{k}.csv'),
                dtype='float32'
            )
            test_df = pd.read_csv(
                os.path.join(DATA_DIR, f'dm_test_fold_{k}.csv'),
                dtype='float32'
            )

            feat_cols = get_feature_cols(train_df, mode=mode)

            X_train = train_df[feat_cols].values.astype('float32')
            y_train = train_df[LABEL_COL].values.astype('int32')
            X_test  = test_df[feat_cols].values.astype('float32')
            y_test  = test_df[LABEL_COL].values.astype('int32')

            rf = RandomForestClassifier(**RF_PARAMS)
            rf.fit(X_train, y_train)

            y_score = rf.predict_proba(X_test)[:, 1]
            thresh  = youden_threshold(y_test, y_score)
            y_pred  = (y_score >= thresh).astype(int)

            metrics = {
                'fold'     : k,
                'mode'     : mode,
                'auc'      : roc_auc_score(y_test, y_score),
                'f1'       : f1_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall'   : recall_score(y_test, y_pred),
                'threshold': thresh,
            }
            print(f"  Fold {k} [{mode}]: AUC={metrics['auc']:.4f}  "
                  f"F1={metrics['f1']:.4f}  thresh={thresh:.3f}")
            all_metrics.append(metrics)

    results_df = pd.DataFrame(all_metrics)

    print("\n--- Resum Random Forest DarkMachines ---")
    for mode in ['ll', 'all']:
        subset = results_df[results_df['mode'] == mode]
        print(f"\n  Mode: {mode.upper()}")
        for col in ['auc', 'f1', 'precision', 'recall']:
            mu  = subset[col].mean()
            std = subset[col].std()
            print(f"    {col:10s}: {mu:.4f} ± {std:.4f}")

    out_path = os.path.join(RESULTS_DIR, 'dm_rf_cv_results.csv')
    results_df.to_csv(out_path, index=False)
    print(f"\nResultats guardats a: {out_path}")
