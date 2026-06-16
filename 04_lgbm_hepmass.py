"""
04_lgbm_hepmass.py
===================
Model LightGBM parametritzat multi-massa sobre el dataset HEPMASS UCI.

Metodologia (seguint Baldi et al. 2016, arXiv:1601.07913):
  - Un únic model entrena simultàniament amb totes les masses
    (500, 750, 1000, 1250, 1500 GeV), usant el paràmetre θ (f26,
    massa normalitzada 0→1) com a feature addicional.
  - Per al fons SM, θ s'assigna aleatòriament seguint la distribució
    uniforme del senyal, tal com proposa Baldi et al.
  - Validació creuada estratificada 5-fold sobre els folds generats
    per 02_hepmass_folds.py.

Hiperparàmetres finals (seleccionats per AUC en validació):
  n_estimators=500, num_leaves=63, learning_rate=0.05,
  min_child_samples=50, subsample=0.8, colsample_bytree=0.8

Sortida:
  - models/hepmass_all_model.lgb          (model final, tots els folds)
  - results/hepmass_cv_results.csv        (mètriques per fold)

Referència: Baldi, P. et al. (2016), Eur. Phys. J. C 76, 235.
            Sirvent Miralles, D. (2025), TFG Seccions 3.3–3.5
"""

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import (roc_auc_score, f1_score,
                              precision_score, recall_score)

SEED         = 42
N_FOLDS      = 5
DATA_DIR     = 'data'
MODELS_DIR   = 'models'
RESULTS_DIR  = 'results'

os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Columnes del dataset HEPMASS
LL_COLS      = [f'f{i}' for i in range(22)]
HL_COLS      = [f'f{i}' for i in range(22, 27)]   # f26 = θ
FEATURE_COLS = LL_COLS + HL_COLS
LABEL_COL    = 'label'
THETA_COL    = 'f26'   # paràmetre de massa normalitzat [0, 1]

MASSES_GEV   = [500, 750, 1000, 1250, 1500]
THETA_VALUES = np.linspace(0, 1, len(MASSES_GEV))   # assignació uniforme

# Hiperparàmetres LightGBM
LGB_PARAMS = {
    'objective'        : 'binary',
    'metric'           : 'auc',
    'n_estimators'     : 500,
    'num_leaves'       : 63,
    'learning_rate'    : 0.05,
    'min_child_samples': 50,
    'subsample'        : 0.8,
    'colsample_bytree' : 0.8,
    'n_jobs'           : -1,
    'random_state'     : SEED,
    'verbose'          : -1,
}


def assign_theta_background(df_bkg: pd.DataFrame,
                             theta_values=THETA_VALUES,
                             seed: int = SEED) -> pd.DataFrame:
    """
    Assigna θ aleatòriament al fons SM seguint la distribució uniforme
    de les masses de senyal (Baldi et al. 2016, Secció II).
    """
    rng = np.random.default_rng(seed)
    df  = df_bkg.copy()
    df[THETA_COL] = rng.choice(theta_values, size=len(df))
    return df


def youden_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """
    Llindar òptim de classificació pel criteri de Youden:
      J* = argmax_t [ TPR(t) - FPR(t) ]
    Maximitza la suma de sensibilitat i especificitat.
    """
    from sklearn.metrics import roc_curve
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    j_scores = tpr - fpr
    return float(thresholds[np.argmax(j_scores)])


def train_fold(fold_k: int, df_all: pd.DataFrame):
    """
    Entrena LightGBM per al fold k usant els altres 4 folds com a train.
    Retorna les mètriques d'avaluació sobre el fold k (test).
    """
    test_mask  = df_all['fold'] == fold_k
    train_mask = ~test_mask

    df_train = df_all[train_mask].copy()
    df_test  = df_all[test_mask].copy()

    # Assignar θ al fons del train (el senyal ja té θ del dataset)
    bkg_mask_train = df_train[LABEL_COL] == 0
    df_train.loc[bkg_mask_train] = assign_theta_background(
        df_train[bkg_mask_train], seed=SEED + fold_k
    )

    X_train = df_train[FEATURE_COLS].values.astype('float32')
    y_train = df_train[LABEL_COL].values.astype('int32')
    X_test  = df_test[FEATURE_COLS].values.astype('float32')
    y_test  = df_test[LABEL_COL].values.astype('int32')

    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        callbacks=[lgb.early_stopping(50, verbose=False),
                   lgb.log_evaluation(period=-1)]
    )

    y_score = model.predict_proba(X_test)[:, 1]
    thresh  = youden_threshold(y_test, y_score)
    y_pred  = (y_score >= thresh).astype(int)

    metrics = {
        'fold'     : fold_k,
        'auc'      : roc_auc_score(y_test, y_score),
        'f1'       : f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, zero_division=0),
        'recall'   : recall_score(y_test, y_pred),
        'threshold': thresh,
        'n_trees'  : model.best_iteration_,
    }
    print(f"  Fold {fold_k}: AUC={metrics['auc']:.4f}  "
          f"F1={metrics['f1']:.4f}  thresh={thresh:.3f}  "
          f"trees={metrics['n_trees']}")
    return model, metrics


if __name__ == '__main__':
    # --- Carregar tots els folds ---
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

    # --- Cross-validation 5-fold ---
    print(f"\nIniciació cross-validation LightGBM ({N_FOLDS} folds)...")
    all_metrics = []
    models      = []

    for k in range(N_FOLDS):
        print(f"\n--- Fold {k} ---")
        model, metrics = train_fold(k, df_all)
        all_metrics.append(metrics)
        models.append(model)

    # --- Resum ---
    results_df = pd.DataFrame(all_metrics)
    for col in ['auc', 'f1', 'precision', 'recall']:
        mu  = results_df[col].mean()
        std = results_df[col].std()
        print(f"  {col:10s}: {mu:.4f} ± {std:.4f}")

    out_csv = os.path.join(RESULTS_DIR, 'hepmass_cv_results.csv')
    results_df.to_csv(out_csv, index=False)
    print(f"\nResultats guardats a: {out_csv}")

    # --- Model final: entrena sobre tots els folds ---
    print("\nEntrenament model final (tots els folds)...")
    df_final = df_all.copy()
    bkg_mask = df_final[LABEL_COL] == 0
    df_final.loc[bkg_mask] = assign_theta_background(df_final[bkg_mask])

    X_full = df_final[FEATURE_COLS].values.astype('float32')
    y_full = df_final[LABEL_COL].values.astype('int32')

    # Nombre d'arbres = mitjana dels folds
    best_n = int(results_df['n_trees'].mean())
    params_final = {**LGB_PARAMS, 'n_estimators': best_n}
    params_final.pop('metric', None)

    final_model = lgb.LGBMClassifier(**params_final)
    final_model.fit(X_full, y_full)

    model_path = os.path.join(MODELS_DIR, 'hepmass_all_model.lgb')
    final_model.booster_.save_model(model_path)
    print(f"Model final guardat a: {model_path}")
