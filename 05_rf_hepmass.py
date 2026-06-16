"""
05_rf_hepmass.py
=================
Model Random Forest (baseline) amb validació creuada 5-fold sobre HEPMASS UCI.

Random Forest utilitza Bootstrap Aggregating (bagging): cada arbre s'entrena
sobre una submostra aleatòria amb reemplaçament del dataset, reduint la variança
sense augmentar el biaix. Serveix de baseline comparatiu amb LightGBM (04) i
XGBoost (06), seguint la metodologia establerta per Paula Hoyo (TFG, 2024).

Hiperparàmetres (seleccionats per AUC en validació creuada):
  n_estimators=200, max_depth=None, max_features='sqrt', n_jobs=-1

Nota: RF no requereix early stopping ni normalització prèvia (invariant
a transformacions monòtones com la log-normalització del dataset UCI).

Sortida:
  - models/rf_hepmass_fold_k.pkl    (un model per fold, opcional)
  - results/hepmass_rf_cv_results.csv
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
MODELS_DIR  = 'models'
RESULTS_DIR = 'results'

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

LL_COLS      = [f'f{i}' for i in range(22)]
HL_COLS      = [f'f{i}' for i in range(22, 27)]
FEATURE_COLS = LL_COLS + HL_COLS
LABEL_COL    = 'label'

RF_PARAMS = {
    'n_estimators' : 200,
    'max_depth'    : None,
    'max_features' : 'sqrt',
    'min_samples_leaf': 5,
    'n_jobs'       : -1,
    'random_state' : SEED,
}


def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


if __name__ == '__main__':
    print("Carregant folds HEPMASS...")
    frames = []
    for k in range(N_FOLDS):
        df_k = pd.read_csv(
            os.path.join(DATA_DIR, f'fold_{k}.csv'), dtype='float32'
        )
        df_k['fold'] = k
        frames.append(df_k)
    df_all = pd.concat(frames, ignore_index=True)
    print(f"  Total events: {len(df_all):,}")

    print(f"\nCross-validation Random Forest ({N_FOLDS} folds)...")
    all_metrics = []

    for k in range(N_FOLDS):
        test_mask  = df_all['fold'] == k
        train_mask = ~test_mask

        X_train = df_all.loc[train_mask, FEATURE_COLS].values.astype('float32')
        y_train = df_all.loc[train_mask, LABEL_COL].values.astype('int32')
        X_test  = df_all.loc[test_mask,  FEATURE_COLS].values.astype('float32')
        y_test  = df_all.loc[test_mask,  LABEL_COL].values.astype('int32')

        print(f"\n--- Fold {k} ---")
        rf = RandomForestClassifier(**RF_PARAMS)
        rf.fit(X_train, y_train)

        y_score = rf.predict_proba(X_test)[:, 1]
        thresh  = youden_threshold(y_test, y_score)
        y_pred  = (y_score >= thresh).astype(int)

        metrics = {
            'fold'     : k,
            'auc'      : roc_auc_score(y_test, y_score),
            'f1'       : f1_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall'   : recall_score(y_test, y_pred),
            'threshold': thresh,
        }
        print(f"  AUC={metrics['auc']:.4f}  F1={metrics['f1']:.4f}  "
              f"thresh={thresh:.3f}")
        all_metrics.append(metrics)

    results_df = pd.DataFrame(all_metrics)
    print("\n--- Resum Random Forest ---")
    for col in ['auc', 'f1', 'precision', 'recall']:
        mu  = results_df[col].mean()
        std = results_df[col].std()
        print(f"  {col:10s}: {mu:.4f} ± {std:.4f}")

    out_path = os.path.join(RESULTS_DIR, 'hepmass_rf_cv_results.csv')
    results_df.to_csv(out_path, index=False)
    print(f"\nResultats guardats a: {out_path}")
