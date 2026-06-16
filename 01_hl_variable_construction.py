"""
01_hl_variable_construction.py
===============================
Càlcul de variables d'alt nivell (HL) a partir de les variables cinemàtiques
de baix nivell (LL) del dataset DarkMachines.

Les variables HL es reconstrueixen combinant quadrimoments dels objectes finals
seguint les fórmules de massa invariant estàndard en física d'altes energies.
Totes les magnituds del dataset DarkMachines estan en MeV; es converteixen a GeV.

Variables HL calculades:
  - m_jj      : massa invariant dels dos jets líders
  - m_jjj     : massa invariant dels tres jets líders
  - m_jb      : massa invariant del jet líder + b-jet líder
  - m_lv      : massa transversal leptó–MET
  - m_eff     : HT + MET  (energia efectiva total)
  - aplanarity: 3/2 * segon valor propi del tensor de moment
  - m_top     : massa invariant aproximada del top hadrònic (jjb)
  - m_wwbb    : massa invariant del sistema complet (dos W + dos b)
  
Referència: Sirvent Miralles, D. (2025), TFG Secció 3.1;
            DarkMachines Collaboration (LHCsimulationProject)
"""

import numpy as np
import pandas as pd

MEV_TO_GEV = 1e-3
SEED = 42


# ---------------------------------------------------------------------------
# Utilitats cinemàtiques
# ---------------------------------------------------------------------------

def invariant_mass(E_arr, px_arr, py_arr, pz_arr):
    """
    Massa invariant d'un sistema de N partícules a partir dels seus
    quadrimoments (E, px, py, pz) en les mateixes unitats.

    m^2 = (ΣE)^2 - |Σp|^2
    Retorna NaN si m^2 < 0 (cas non-físic per arrodoniment numèric).
    """
    E_tot  = np.sum(E_arr,  axis=0)
    px_tot = np.sum(px_arr, axis=0)
    py_tot = np.sum(py_arr, axis=0)
    pz_tot = np.sum(pz_arr, axis=0)
    m2 = E_tot**2 - px_tot**2 - py_tot**2 - pz_tot**2
    return np.where(m2 >= 0, np.sqrt(m2), np.nan)


def transverse_mass_lv(pt_l, met, dphi_l_met):
    """
    Massa transversal leptó–neutrí:
      m_T^lv = sqrt( 2 * pT^l * MET * (1 - cos(Δφ)) )
    """
    return np.sqrt(2 * pt_l * met * np.maximum(0.0, 1.0 - np.cos(dphi_l_met)))


def aplanarity(px_arr, py_arr, pz_arr):
    """
    Aplanaritat de l'esdeveniment: A = 3/2 * λ_2,
    on λ_2 és el segon valor propi (el menor dels dos no-nuls)
    del tensor de moment normalitzat M_ij = Σ p_i p_j / Σ|p|^2.

    Retorna un array d'una dimensió (un valor per event).
    """
    p2 = px_arr**2 + py_arr**2 + pz_arr**2          # (N_obj, N_events)
    norm = p2.sum(axis=0)                             # (N_events,)

    # Tensor de moment 3x3 per a cada event
    M = np.zeros((3, 3, px_arr.shape[1]))
    vecs = [px_arr, py_arr, pz_arr]
    for i in range(3):
        for j in range(3):
            M[i, j] = (vecs[i] * vecs[j]).sum(axis=0) / np.where(norm > 0, norm, 1.0)

    # Valors propis per a cada event
    M_T = np.moveaxis(M, -1, 0)   # (N_events, 3, 3)
    eigvals = np.linalg.eigvalsh(M_T)  # (N_events, 3), ordenats ascendent
    return 1.5 * eigvals[:, 1]         # λ_2 (segon valor propi)


def delta_phi(phi1, phi2):
    """Δφ corregit per wrapping en [-π, π]."""
    dphi = phi1 - phi2
    return np.where(dphi >  np.pi, dphi - 2*np.pi,
           np.where(dphi < -np.pi, dphi + 2*np.pi, dphi))


# ---------------------------------------------------------------------------
# Càlcul de quadrimoments a partir de (pT, η, φ, m=0 aprox.)
# ---------------------------------------------------------------------------

def pt_eta_phi_to_4vec(pt, eta, phi, m=0.0):
    """
    Converteix coordenades esfèriques (pT, η, φ) al quadrimoment cartesià.
    S'assumeix massa nul·la per a jets/leptons lleugers (bona aproximació).
    """
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    E  = np.sqrt(px**2 + py**2 + pz**2 + m**2)
    return E, px, py, pz


# ---------------------------------------------------------------------------
# Funció principal
# ---------------------------------------------------------------------------

def compute_hl_variables(df_ll: pd.DataFrame) -> pd.DataFrame:
    """
    Donat un DataFrame amb les variables LL de DarkMachines (en MeV),
    retorna un DataFrame amb les variables HL calculades (en GeV).

    Columnes LL esperades (convenció DarkMachines):
      j1_pT, j1_eta, j1_phi   (jet líder)
      j2_pT, j2_eta, j2_phi   (jet sublíder)
      j3_pT, j3_eta, j3_phi   (tercer jet)
      b1_pT, b1_eta, b1_phi   (b-jet líder)
      b2_pT, b2_eta, b2_phi   (b-jet sublíder)
      l1_pT, l1_eta, l1_phi   (leptó líder, 0 si absent)
      MET, MET_phi             (energia transversal perduda)
      HT                       (suma escalar de pT de jets)
    """
    df = df_ll.copy()

    # Conversió MeV → GeV
    mev_cols = [c for c in df.columns if c not in ('label', 'decay_channel')]
    df[mev_cols] = df[mev_cols] * MEV_TO_GEV

    hl = pd.DataFrame(index=df.index)

    # ---------- Quadrimoments bàsics ----------
    Ej1, pxj1, pyj1, pzj1 = pt_eta_phi_to_4vec(df['j1_pT'], df['j1_eta'], df['j1_phi'])
    Ej2, pxj2, pyj2, pzj2 = pt_eta_phi_to_4vec(df['j2_pT'], df['j2_eta'], df['j2_phi'])
    Ej3, pxj3, pyj3, pzj3 = pt_eta_phi_to_4vec(df['j3_pT'], df['j3_eta'], df['j3_phi'])
    Eb1, pxb1, pyb1, pzb1 = pt_eta_phi_to_4vec(df['b1_pT'], df['b1_eta'], df['b1_phi'])
    Eb2, pxb2, pyb2, pzb2 = pt_eta_phi_to_4vec(df['b2_pT'], df['b2_eta'], df['b2_phi'])

    # ---------- m_jj ----------
    hl['m_jj'] = invariant_mass(
        np.array([Ej1, Ej2]),
        np.array([pxj1, pxj2]),
        np.array([pyj1, pyj2]),
        np.array([pzj1, pzj2])
    )

    # ---------- m_jjj ----------
    hl['m_jjj'] = invariant_mass(
        np.array([Ej1, Ej2, Ej3]),
        np.array([pxj1, pxj2, pxj3]),
        np.array([pyj1, pyj2, pyj3]),
        np.array([pzj1, pzj2, pzj3])
    )

    # ---------- m_jb (jet líder + b-jet líder) ----------
    hl['m_jb'] = invariant_mass(
        np.array([Ej1, Eb1]),
        np.array([pxj1, pxb1]),
        np.array([pyj1, pyb1]),
        np.array([pzj1, pzb1])
    )

    # ---------- m_top (top hadrònic aproximat: jjb) ----------
    hl['m_top'] = invariant_mass(
        np.array([Ej1, Ej2, Eb1]),
        np.array([pxj1, pxj2, pxb1]),
        np.array([pyj1, pyj2, pyb1]),
        np.array([pzj1, pzj2, pzb1])
    )

    # ---------- m_lv (massa transversal leptó–MET) ----------
    # Només té sentit si hi ha leptó; posem NaN on l1_pT == 0
    has_lepton = df['l1_pT'] > 0
    dphi_lmet  = delta_phi(df['l1_phi'].values, df['MET_phi'].values)
    mt_lv = transverse_mass_lv(df['l1_pT'].values, df['MET'].values, dphi_lmet)
    hl['m_lv'] = np.where(has_lepton, mt_lv, np.nan)

    # ---------- m_eff (HT + MET) ----------
    hl['m_eff'] = df['HT'] + df['MET']

    # ---------- aplanaritat ----------
    # Usem jets + b-jets disponibles
    px_all = np.array([pxj1, pxj2, pxj3, pxb1, pxb2])
    py_all = np.array([pyj1, pyj2, pyj3, pyb1, pyb2])
    pz_all = np.array([pzj1, pzj2, pzj3, pzb1, pzb2])
    hl['aplanarity'] = aplanarity(px_all, py_all, pz_all)

    # ---------- m_wwbb (massa del sistema complet: jj + bb proxy de WWbb) ----------
    # Reconstrucció: dos jets llegers (→ W hadrònic), dos b-jets (→ bb del tt̄)
    hl['m_wwbb'] = invariant_mass(
        np.array([Ej1, Ej2, Eb1, Eb2]),
        np.array([pxj1, pxj2, pxb1, pxb2]),
        np.array([pyj1, pyj2, pyb1, pyb2]),
        np.array([pzj1, pzj2, pzb1, pzb2])
    )

    return hl


# ---------------------------------------------------------------------------
# Script principal
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import os

    DATA_DIR    = 'data'
    RESULTS_DIR = 'results'
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Carregant dades LL de DarkMachines...")
    ttbar_ll = pd.read_csv(os.path.join(DATA_DIR, 'ttbar_LL.csv'), dtype='float32')
    ttbar_ll['label'] = 0

    # Carrega tots els fitxers de senyal (zp_01 a zp_05)
    signal_frames = []
    for i in range(1, 6):
        fname = os.path.join(DATA_DIR, f'zp_0{i}_LL.csv')
        if os.path.exists(fname):
            df_s = pd.read_csv(fname, dtype='float32')
            df_s['label'] = 1
            signal_frames.append(df_s)
    zp_ll = pd.concat(signal_frames, ignore_index=True)

    df_all = pd.concat([ttbar_ll, zp_ll], ignore_index=True)
    print(f"  Fons SM : {(df_all['label']==0).sum():,} events")
    print(f"  Senyal  : {(df_all['label']==1).sum():,} events")

    # Càlcul de variables HL
    print("\nCalculant variables HL...")
    hl_df = compute_hl_variables(df_all.drop(columns=['label']))
    hl_df['label'] = df_all['label'].values

    out_path = os.path.join(RESULTS_DIR, 'darkmachines_HL_calculated.csv')
    hl_df.to_csv(out_path, index=False)
    print(f"Variables HL guardades a: {out_path}")

    # Estadística de cobertura (fracció d'events amb valor vàlid)
    print("\nCobertura per variable HL:")
    for col in hl_df.columns:
        if col == 'label':
            continue
        cov = hl_df[col].notna().mean() * 100
        print(f"  {col:15s}: {cov:.1f}%")
