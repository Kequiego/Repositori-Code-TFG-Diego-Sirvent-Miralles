"""
03_darkmachines_folds.py
=========================
Separació estratificada en 5 folds del dataset DarkMachines per a
validació creuada amb desequilibri extrem de classes (~1:935).

Problema específic de DarkMachines:
  - Fons SM  (ttbar): ~950,000 events
  - Senyal BSM (Z'→tt̄ tecnicolor ~2 TeV): ~1,016 events (ràtio ≈ 1:935)

Amb LightGBM i desequilibri extrem, l'early stopping col·lapsa a la ronda 1
perquè el model convergeix trivialment a "tot és fons". Solució implementada:
  - Submostreig del fons al conjunt d'entrenament (50k events fons + tot el senyal)
  - Avaluació en el conjunt de test COMPLET (sense submostreig) per a mètriques reals
  - Optimització del llindar de classificació pel criteri de Youden (J = TPR − FPR)

Referència tècnica: Sirvent Miralles (2025), TFG Secció 3.5
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED           = 42
N_FOLDS        = 5
N_BKG_TRAIN    = 50_000     # events de fons per fold d'entrenament (undersampling)
DATA_DIR       = 'data'
RESULTS_DIR    = 'results'

os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

rng = np.random.default_rng(SEED)


def load_darkmachines(data_dir: str) -> pd.DataFrame:
    """
    Carrega i combina els fitxers HL+LL de fons (ttbar) i senyal (zp_01..zp_05).
    Les variables LL i HL es fusionen per índex (els fitxers corresponen
    event-a-event dins del mateix dataset).
    """
    print("Carregant fons SM (ttbar)...")
    bkg_hl = pd.read_csv(os.path.join(data_dir, 'ttbar_HL.csv'), dtype='float32')
    bkg_ll = pd.read_csv(os.path.join(data_dir, 'ttbar_LL.csv'), dtype='float32')

    # Renombrament per evitar col·lisions de noms
    bkg_ll.columns = [f'll_{c}' if c != 'label' else c for c in bkg_ll.columns]
    bkg_hl.columns = [f'hl_{c}' if c != 'label' else c for c in bkg_hl.columns]

    bkg = pd.concat([bkg_ll, bkg_hl.drop(columns=['label'], errors='ignore')],
                    axis=1)
    bkg['label'] = 0

    print("Carregant senyal BSM (Z' tecnicolor, fitxers zp_01..zp_05)...")
    sig_frames = []
    for i in range(1, 6):
        ll_path = os.path.join(data_dir, f'zp_0{i}_LL.csv')
        hl_path = os.path.join(data_dir, f'zp_0{i}_HL.csv')
        if not os.path.exists(ll_path):
            print(f"  [avís] No trobat: {ll_path}")
            continue
        sig_ll = pd.read_csv(ll_path, dtype='float32')
        sig_ll.columns = [f'll_{c}' if c != 'label' else c for c in sig_ll.columns]
        if os.path.exists(hl_path):
            sig_hl = pd.read_csv(hl_path, dtype='float32')
            sig_hl.columns = [f'hl_{c}' if c != 'label' else c for c in sig_hl.columns]
            sig = pd.concat([sig_ll, sig_hl.drop(columns=['label'], errors='ignore')],
                            axis=1)
        else:
            sig = sig_ll
        sig['label'] = 1
        sig_frames.append(sig)

    sig_all = pd.concat(sig_frames, ignore_index=True)

    df = pd.concat([bkg, sig_all], ignore_index=True).reset_index(drop=True)
    print(f"\n  Fons SM : {(df['label']==0).sum():,} events")
    print(f"  Senyal  : {(df['label']==1).sum():,} events")
    print(f"  Ràtio desequilibri ≈ 1:{(df['label']==0).sum()//(df['label']==1).sum()}")
    return df


def split_and_undersample(df: pd.DataFrame):
    """
    Genera 5 folds estratificats. Per a cada fold:
      - Test  : porció completa (sense submostreig)
      - Train : tot el senyal + N_BKG_TRAIN events de fons aleatoris

    Guarda parelles (train_k.csv, test_k.csv) al directori DATA_DIR.
    """
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    X   = df.drop(columns=['label'])
    y   = df['label']

    fold_summaries = []

    for k, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        train_df_full = df.iloc[train_idx]
        test_df       = df.iloc[test_idx]

        # Submostreig del fons en train
        train_sig = train_df_full[train_df_full['label'] == 1]
        train_bkg = train_df_full[train_df_full['label'] == 0]

        n_bkg_available = len(train_bkg)
        n_sample        = min(N_BKG_TRAIN, n_bkg_available)
        train_bkg_sampled = train_bkg.sample(n=n_sample, random_state=SEED + k)

        train_df = pd.concat([train_sig, train_bkg_sampled]).sample(
            frac=1, random_state=SEED + k
        )

        # Guardar
        train_path = os.path.join(DATA_DIR, f'dm_train_fold_{k}.csv')
        test_path  = os.path.join(DATA_DIR, f'dm_test_fold_{k}.csv')
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path,  index=False)

        fold_summaries.append({
            'fold'          : k,
            'train_total'   : len(train_df),
            'train_signal'  : int((train_df['label']==1).sum()),
            'train_bkg'     : int((train_df['label']==0).sum()),
            'test_total'    : len(test_df),
            'test_signal'   : int((test_df['label']==1).sum()),
            'test_bkg'      : int((test_df['label']==0).sum()),
        })
        print(f"  Fold {k}: train={len(train_df):,} "
              f"(sig={len(train_sig):,}, bkg={n_sample:,}) | "
              f"test={len(test_df):,}")

    summary_df = pd.DataFrame(fold_summaries)
    summary_path = os.path.join(RESULTS_DIR, 'dm_fold_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nResum guardat a {summary_path}")
    return summary_df


if __name__ == '__main__':
    df = load_darkmachines(DATA_DIR)
    print(f"\nGenerant {N_FOLDS} folds amb undersampling (N_bkg_train={N_BKG_TRAIN:,})...")
    summary = split_and_undersample(df)
    print(summary.to_string(index=False))
