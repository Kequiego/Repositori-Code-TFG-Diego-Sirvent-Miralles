"""
02_hepmass_folds.py
====================
Separació estratificada en 5 folds del dataset HEPMASS UCI per a la
validació creuada dels models LightGBM, XGBoost i Random Forest.

El dataset HEPMASS conté ~10M d'events amb les columnes:
  - f0..f21  : 22 variables LL (log-normalitzades al repositori)
  - f22..f26 : 5 variables HL (mjj, mjjj, mlv, mjlv, mwwbb)
               f26 = θ (massa parametritzada normalitzada, 0..1)
  - label    : 1 = senyal BSM, 0 = fons SM

Nota: LightGBM és invariant a transformacions monòtones de les features
(les particions de l'arbre es conserven sota x → a·x + b), per tant
la log-normalització prèvia del dataset no afecta el resultat dels models
basats en arbres de decisió.

Sortida: data/fold_0.csv ... data/fold_4.csv
         Cada fitxer conté les columnes originals + 'fold' (0..4)
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED       = 42
N_FOLDS    = 5
CHUNK_SIZE = 100_000      # lectura per chunks per gestionar RAM limitada
DATA_DIR   = 'data'
RESULTS_DIR = 'results'

os.makedirs(DATA_DIR,    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Noms de columnes oficials del repositori HEPMASS UCI
# (28 features + label; l'últim fitxer inclou també la massa generadora)
LL_COLS = [f'f{i}' for i in range(22)]
HL_COLS = [f'f{i}' for i in range(22, 27)]   # f26 = θ (massa normalitzada)
FEATURE_COLS = LL_COLS + HL_COLS
LABEL_COL    = 'label'


def load_hepmass(path: str, nrows=None) -> pd.DataFrame:
    """
    Carrega el CSV de HEPMASS amb gestió de memòria.
    La primera columna del repositori UCI és la label (1/0).
    """
    # El fitxer UCI té el format: label, f0, f1, ..., f26
    # (la columna de massa generadora és l'última i pot estar absent en test)
    cols_full = [LABEL_COL] + FEATURE_COLS

    chunks = []
    reader = pd.read_csv(
        path,
        header=0,
        names=cols_full,
        dtype='float32',
        chunksize=CHUNK_SIZE,
        nrows=nrows
    )
    for chunk in reader:
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    print(f"  Carregat {path}: {len(df):,} events")
    return df


def split_folds(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED):
    """
    Assigna un índex de fold (0..n_folds-1) a cada event de forma
    estratificada respecte la label, garantint la mateixa proporció
    senyal/fons en cada fold.

    Retorna el DataFrame original amb una columna 'fold' afegida.
    """
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    df = df.copy()
    df['fold'] = -1

    for fold_idx, (_, test_idx) in enumerate(skf.split(df, df[LABEL_COL])):
        df.iloc[test_idx, df.columns.get_loc('fold')] = fold_idx

    return df


def save_folds(df: pd.DataFrame, out_dir: str = DATA_DIR):
    """
    Guarda cada fold com a fitxer CSV independent.
    fold_k.csv conté els events assignats al fold k.
    """
    for k in range(N_FOLDS):
        fold_df = df[df['fold'] == k].drop(columns=['fold'])
        out_path = os.path.join(out_dir, f'fold_{k}.csv')
        fold_df.to_csv(out_path, index=False)
        n_sig = (fold_df[LABEL_COL] == 1).sum()
        n_bkg = (fold_df[LABEL_COL] == 0).sum()
        print(f"  Fold {k}: {len(fold_df):,} events  "
              f"(senyal={n_sig:,}, fons={n_bkg:,})")


if __name__ == '__main__':
    train_path = os.path.join(DATA_DIR, 'training.csv.gz')

    print("Carregant HEPMASS training set...")
    df = load_hepmass(train_path)

    print(f"\nTotal events: {len(df):,}")
    print(f"  Senyal (label=1): {(df[LABEL_COL]==1).sum():,}")
    print(f"  Fons   (label=0): {(df[LABEL_COL]==0).sum():,}")

    print(f"\nGenerant {N_FOLDS} folds estratificats (seed={SEED})...")
    df = split_folds(df)

    print("\nGuardant folds...")
    save_folds(df)

    # Resum global
    summary = []
    for k in range(N_FOLDS):
        fold_df = pd.read_csv(os.path.join(DATA_DIR, f'fold_{k}.csv'),
                              usecols=[LABEL_COL], dtype='float32')
        summary.append({
            'fold': k,
            'n_total' : len(fold_df),
            'n_signal': int((fold_df[LABEL_COL]==1).sum()),
            'n_bkg'   : int((fold_df[LABEL_COL]==0).sum()),
        })
    summary_df = pd.DataFrame(summary)
    summary_path = os.path.join(RESULTS_DIR, 'hepmass_fold_summary.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"\nResum guardat a {summary_path}")
    print(summary_df.to_string(index=False))
