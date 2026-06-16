# BSM Signal Detection with Boosted Decision Trees
### TFG — Diego Sirvent Miralles, Universitat de València

Aquest repositori conté el codi desenvolupat per al Treball de Fi de Grau sobre la detecció de
senyal de Nova Física (BSM) mitjançant mètodes de Machine Learning aplicats a simulacions
Monte Carlo d'experiments tipus ATLAS/CERN.

---

## Estructura del repositori

```
tfg_bsm_classification/
│
├── 01_hl_variable_construction.py   # Càlcul de variables HL a partir de cinemàtica LL (DarkMachines)
├── 02_hepmass_folds.py              # Separació estratificada en 5 folds (HEPMASS UCI)
├── 03_darkmachines_folds.py         # Separació estratificada en 5 folds (DarkMachines, imbalanced)
├── 04_lgbm_hepmass.py               # Model LightGBM parametritzat multi-massa (HEPMASS)
├── 05_rf_hepmass.py                 # Model Random Forest 5-fold CV (HEPMASS)
├── 06_xgboost_hepmass.py            # Model XGBoost 5-fold CV (HEPMASS)
├── 07_lgbm_darkmachines.py          # Model LightGBM amb undersampling (DarkMachines)
├── 08_rf_darkmachines.py            # Model Random Forest (DarkMachines)
│
├── data/                            # Directori per als CSVs (no inclòs al repositori)
├── models/                          # Models entrenats (.lgb, .pkl)
└── results/                         # Mètriques i CSVs de resultats
```

## Datasets

- **HEPMASS UCI**: `training.csv.gz`, `test.csv.gz`
  Font: https://archive.ics.uci.edu/dataset/347/hepmass
  ~10M events, balancejat 50/50 senyal/fons, X→tt̄ semileptònic

- **DarkMachines**: `ttbar_HL.csv`, `ttbar_LL.csv`, `zp_01_HL.csv`...`zp_05_LL.csv`
  Font: LHCsimulationProject (DarkMachines community)
  Desequilibri extrem ~1:935 (senyal BSM : fons SM), Z'→tt̄ tecnicolor ~2 TeV

## Dependències

```
lightgbm>=4.0
xgboost>=2.0
scikit-learn>=1.3
shap>=0.44
numpy>=1.24
pandas>=2.0
```

## Referència principal

Baldi, P., Cranmer, K., Faucett, T., Sadowski, P., Whiteson, D. (2016).
*Parameterized neural networks for high-energy physics.*
Eur. Phys. J. C 76, 235. arXiv:1601.07913
