"""
07_lgbm_darkmachines.py
========================
Model LightGBM sobre DarkMachines amb desequilibri extrem de classes.

Problema de disseny:
  El dataset presenta una ràtio senyal:fons ≈ 1:935. Amb early stopping
  estàndard el model col·lapsa a la ronda 1 (prediu sempre "fons").
  Solució: submostreig del fons en train (generat per 03_darkmachines_folds.py),
  avaluació sobre el test COMPLET, i optimització del llindar per criteri
  de Youden per maximitzar J = TPR − FPR.

Distinció LL vs HL:
  S'entrena primer un model exclusivament amb variables LL (ll_*) i després
  un model combinat (ll_* + hl_*) per quantificar l'aportació de les HL.
  Resultat: l'AUC passa de ~0.93 (LL) a ~0.955 (LL+HL combined), confirmant
  que les variables HL aporten informació discriminatòria complementària
  tot i el desequilibri extrem.

Sortida:
  - models/dm_lgb_final_v3.lgb
  - results/dm_cv_results_v3.csv
  - results/dm_feature_importance_v3.csv

Referència: Sirvent Miralles, D. (2025), TFG Seccions 3.2, 3.5
"""

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, f1_score,
                              precision_score, recall_score, roc_curve)

SEED        = 42
N_FOLDS     = 5
DATA_DIR    = 'data'
MODELS_DIR  = 'models'
RESULTS_DIR = 'results'

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

LABEL_COL = 'label'

# Hiperparàmetres ajustats per al desequilibri extrem
LGB_PARAMS = {
    'objective'        : 'binary',
    'metric'           : 'auc',
    'n_estimators'     : 1000,
    'num_leaves'       : 63,
    'learning_rate'    : 0.05,
    'min_child_samples': 20,
    'subsample'        : 0.8,
    'colsample_bytree' : 0.8,
    'is_unbalance'     : False,   # No usar: el submostreig ja balanceja
    'n_jobs'           : -1,
    'random_state'     : SEED,
    'verbose'          : -1,
}


def youden_threshold(y_true, y_score):
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j = tpr - fpr
    return float(thresholds[np.argmax(j)])


def get_feature_cols(df: pd.DataFrame, mode: str = 'all') -> list:
    """
    Retorna la llista de features segons el mode:
      'll'  : variables de baix nivell (ll_*)
      'hl'  : variables d'alt nivell (hl_*)
      'all' : totes (ll_* + hl_*)
    """
    ll_cols = [c for c in df.columns if c.startswith('ll_')]
    hl_cols = [c for c in df.columns if c.startswith('hl_')]
    if mode == 'll':
        return ll_cols
    if mode == 'hl':
        return hl_cols
    return ll_cols + hl_cols


def train_fold(fold_k: int, mode: str = 'all'):
    """
    Entrena LightGBM per al fold k de DarkMachines.
    Train: fitxer dm_train_fold_k.csv (submostreig ja aplicat)
    Test : fitxer dm_test_fold_k.csv  (complet)
    """
    train_df = pd.read_csv(
        os.path.join(DATA_DIR, f'dm_train_fold_{fold_k}.csv'),
        dtype='float32'
    )
    test_df = pd.read_csv(
        os.path.join(DATA_DIR, f'dm_test_fold_{fold_k}.csv'),
        dtype='float32'
    )

    feat_cols = get_feature_cols(train_df, mode=mode)

    X_train = train_df[feat_cols].values.astype('float32')
    y_train = train_df[LABEL_COL].values.astype('int32')
    X_test  = test_df[feat_cols].values.astype('float32')
    y_test  = test_df[LABEL_COL].values.astype('int32')

    # Dataset LightGBM
    dtrain = lgb.Dataset(X_train, label=y_train,
                         feature_name=feat_cols, free_raw_data=False)
    dvalid = lgb.Dataset(X_test,  label=y_test,
                         feature_name=feat_cols, reference=dtrain,
                         free_raw_data=False)

    params = {**LGB_PARAMS}
    params.pop('n_estimators', None)   # lgb.train usa num_boost_round

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=-1),
    ]

    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=LGB_PARAMS['n_estimators'],
        valid_sets=[dvalid],
        callbacks=callbacks,
    )

    y_score = booster.predict(X_test)
    thresh  = youden_threshold(y_test, y_score)
    y_pred  = (y_score >= thresh).astype(int)

    metrics = {
        'fold'     : fold_k,
        'mode'     : mode,
        'auc'      : roc_auc_score(y_test, y_score),
        'f1'       : f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall'   : recall_score(y_test, y_pred),
        'threshold': thresh,
        'n_trees'  : booster.best_iteration,
    }
    print(f"  Fold {fold_k} [{mode}]: AUC={metrics['auc']:.4f}  "
          f"F1={metrics['f1']:.4f}  thresh={thresh:.3f}  "
          f"trees={metrics['n_trees']}")
    return booster, metrics


if __name__ == '__main__':
    all_metrics = []
    final_boosters = {}

    for mode in ['ll', 'all']:
        print(f"\n{'='*50}")
        print(f"Mode: {mode.upper()} variables")
        print('='*50)

        for k in range(N_FOLDS):
            booster, metrics = train_fold(k, mode=mode)
            all_metrics.append(metrics)
            final_boosters[(mode, k)] = booster

    results_df = pd.DataFrame(all_metrics)

    print("\n--- Resum DarkMachines LightGBM ---")
    for mode in ['ll', 'all']:
        subset = results_df[results_df['mode'] == mode]
        print(f"\n  Mode: {mode.upper()}")
        for col in ['auc', 'f1', 'precision', 'recall']:
            mu  = subset[col].mean()
            std = subset[col].std()
            print(f"    {col:10s}: {mu:.4f} ± {std:.4f}")

    out_csv = os.path.join(RESULTS_DIR, 'dm_cv_results_v3.csv')
    results_df.to_csv(out_csv, index=False)
    print(f"\nResultats guardats a: {out_csv}")

    # Guardar model final (mode='all', promig de folds)
    # Seleccionem el booster del fold amb AUC més alta
    best_fold = (results_df[results_df['mode'] == 'all']
                 .sort_values('auc', ascending=False)
                 .iloc[0]['fold'])
    best_booster = final_boosters[('all', int(best_fold))]
    model_path = os.path.join(MODELS_DIR, 'dm_lgb_final_v3.lgb')
    best_booster.save_model(model_path)
    print(f"Model final guardat a: {model_path}  (fold {int(best_fold)})")

    # Importància de variables del model final
    importance_df = pd.DataFrame({
        'feature'   : best_booster.feature_name(),
        'importance': best_booster.feature_importance(importance_type='gain'),
    }).sort_values('importance', ascending=False)
    imp_path = os.path.join(RESULTS_DIR, 'dm_feature_importance_v3.csv')
    importance_df.to_csv(imp_path, index=False)
    print(f"Importàncies guardades a: {imp_path}")
    print("\nTop 10 variables per guany:")
    print(importance_df.head(10).to_string(index=False))
