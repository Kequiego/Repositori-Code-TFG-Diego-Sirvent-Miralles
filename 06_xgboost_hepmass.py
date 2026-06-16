"""
06_xgboost_hepmass.py
======================
Model XGBoost amb validació creuada 5-fold sobre HEPMASS UCI.

XGBoost (Chen & Guestrin, 2016) implementa Gradient Boosting amb arbres
que creixen nivell per nivell (level-wise), a diferència de LightGBM que
creix per fulla (leaf-wise). Tots dos ofereixen rendiments similars en
datasets moderats, però LightGBM és significativament més ràpid i menys
consumidor de memòria en datasets grans (≥1M events).

Temps de referència (HEPMASS, ~8M events, CPU):
  LightGBM : ~4 min 35 s
  XGBoost  : ~38 min 55 s   (≈8.5× més lent)

Hiperparàmetres (iguals als de LightGBM per a comparació justa):
  n_estimators=500, max_depth=6, learning_rate=0.05,
  subsample=0.8, colsample_bytree=0.8

Sortida:
  - results/hepmass_xgb_cv_results.csv
"""

import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import (roc_auc_score, f1_score,
                              precision_score, recall_score, roc_curve)

SEED        = 42
N_FOLDS     = 5
DATA_DIR    = 'data'
RESULTS_DIR = 'results'

os.makedirs(RESULTS_DIR, exist_ok=True)

LL_COLS      = [f'f{i}' for i in range(22)]
HL_COLS      = [f'f{i}' for i in range(22, 27)]
FEATURE_COLS = LL_COLS + HL_COLS
LABEL_COL    = 'label'

XGB_PARAMS = {
    'n_estimators'    : 500,
    'max_depth'       : 6,
    'learning_rate'   : 0.05,
    'subsample'       : 0.8,
    'colsample_bytree': 0.8,
    'eval_metric'     : 'auc',
    'early_stopping_rounds': 50,
    'use_label_encoder': False,
    'n_jobs'          : -1,
    'random_state'    : SEED,
    'verbosity'       : 0,
}


def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


if __name__ == '__main__':
    import time

    print("Carregant folds HEPMASS...")
    frames = []
    for k in range(N_FOLDS):
        df_k = pd.read_csv(
            os.path.join(DATA_DIR, f'fold_{k}.csv'), dtype='float32'
        )
        df_k['fold'] = k
        frames.append(df_k)
    df_all = pd.concat(frames, ignore_index=True)

    print(f"\nCross-validation XGBoost ({N_FOLDS} folds)...")
    all_metrics = []
    t0_total = time.time()

    for k in range(N_FOLDS):
        test_mask  = df_all['fold'] == k
        train_mask = ~test_mask

        X_train = df_all.loc[train_mask, FEATURE_COLS].values.astype('float32')
        y_train = df_all.loc[train_mask, LABEL_COL].values.astype('int32')
        X_test  = df_all.loc[test_mask,  FEATURE_COLS].values.astype('float32')
        y_test  = df_all.loc[test_mask,  LABEL_COL].values.astype('int32')

        print(f"\n--- Fold {k} ---")
        t0 = time.time()
        xgb = XGBClassifier(**XGB_PARAMS)
        xgb.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False
        )
        elapsed = time.time() - t0

        y_score = xgb.predict_proba(X_test)[:, 1]
        thresh  = youden_threshold(y_test, y_score)
        y_pred  = (y_score >= thresh).astype(int)

        metrics = {
            'fold'        : k,
            'auc'         : roc_auc_score(y_test, y_score),
            'f1'          : f1_score(y_test, y_pred),
            'precision'   : precision_score(y_test, y_pred, zero_division=0),
            'recall'      : recall_score(y_test, y_pred),
            'threshold'   : thresh,
            'n_trees'     : xgb.best_iteration,
            'time_sec'    : elapsed,
        }
        print(f"  AUC={metrics['auc']:.4f}  F1={metrics['f1']:.4f}  "
              f"temps={elapsed:.1f}s  trees={metrics['n_trees']}")
        all_metrics.append(metrics)

    total_time = time.time() - t0_total
    results_df = pd.DataFrame(all_metrics)

    print(f"\n--- Resum XGBoost (temps total: {total_time/60:.1f} min) ---")
    for col in ['auc', 'f1', 'precision', 'recall']:
        mu  = results_df[col].mean()
        std = results_df[col].std()
        print(f"  {col:10s}: {mu:.4f} ± {std:.4f}")

    out_path = os.path.join(RESULTS_DIR, 'hepmass_xgb_cv_results.csv')
    results_df.to_csv(out_path, index=False)
    print(f"\nResultats guardats a: {out_path}")
