#!/usr/bin/env python
# coding: utf-8
"""
dFBA de S. ruber con el modelo CarveMe + curacion SMIM (iSRU_CarveMe_SMIM).

Produce:
  (1) fenotipos de crecimiento con fuente unica de carbono (contraste con el
      piloto de fuentes de carbono),
  (2) trayectorias dFBA calibradas a mu_max y K del piloto, y su comparacion
      con la proxy logistica (validacion de la Sec. 3.4),
  (3) precios sombra de 12 sustratos a lo largo del cultivo (Figura 1),
  (4) prediccion dFBA para 2 y 7 g/L de extracto de levadura (contraste con
      la placa de calibracion).

SUPUESTOS (todos editables abajo y declarados en el manuscrito):
  - El extracto de levadura (YE) se representa por los aminoacidos con
    intercambio en el modelo, en cantidades equimolares; 1 g de YE aporta
    AA_MMOL_PER_G mmol de aminoacidos totales.
  - Captacion de cada aminoacido: Michaelis-Menten, v = s * VMAX * C/(KM + C).
    El factor s se calibra para que la tasa de crecimiento inicial en el
    medio del piloto (20 g/L de YE) sea mu_max = 0.0398 1/h.
  - Solo una fraccion f del YE es utilizable; f se calibra para que la
    biomasa final sea K = 0.2008 OD.
  - 1 OD600 = OD_TO_GDW gDW/L. Fase lag no modelada: la dFBA empieza en
    t = lambda = 21.1 h con X0 = 0.01 OD.
  - Medio mineral ilimitado, O2 ilimitado (agitacion), sirohemo en traza.

Uso:
  python3 dfba_isru.py MODEL.xml OUTDIR
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import cobra

MU_MAX, K_OD, LAG, X0_OD = 0.0398, 0.2008, 21.1, 0.01
ETA = (0.775, 1.139, 1.056)          # factores por replica del piloto
OD_TO_GDW = 0.4                      # gDW/L por unidad de OD (supuesto)
AA_MMOL_PER_G = 5.0                  # mmol aminoacidos por g de YE (supuesto)
VMAX, KM = 1.0, 0.1                  # mmol/gDW/h ; mM (supuestos)
YE_PILOT = 20.0                      # g/L (2 % p/v)
T_END, DT = 156.0, 1.0
SUPP = {'EX_glyc_e': 10.0, 'EX_pyr_e': 10.0}   # mM, como en el piloto (10 mM piruvato)

BASE = ['EX_h2o_e', 'EX_h_e', 'EX_pi_e', 'EX_nh4_e', 'EX_so4_e', 'EX_k_e',
        'EX_na1_e', 'EX_mg2_e', 'EX_ca2_e', 'EX_fe2_e', 'EX_fe3_e', 'EX_mn2_e',
        'EX_zn2_e', 'EX_cu2_e', 'EX_cobalt2_e', 'EX_mobd_e', 'EX_ni2_e',
        'EX_cl_e', 'EX_o2_e', 'EX_co2_e', 'EX_sel_e', 'EX_slnt_e']
AA_RE = (r'EX_(ala__L|arg__L|asn__L|asp__L|cys__L|gln__L|glu__L|gly|his__L|'
         r'ile__L|leu__L|lys__L|met__L|phe__L|pro__L|ser__L|thr__L|trp__L|'
         r'tyr__L|val__L)_e$')
HEAT = [('EX_arg__L_e', 'Arginine', 'Essential amino acids'),
        ('EX_asn__L_e', 'Asparagine', 'Essential amino acids'),
        ('EX_lys__L_e', 'Lysine', 'Essential amino acids'),
        ('EX_glu__L_e', 'Glutamate', 'Other amino acids'),
        ('EX_asp__L_e', 'Aspartate', 'Other amino acids'),
        ('EX_ala__L_e', 'Alanine', 'Other amino acids'),
        ('EX_ser__L_e', 'Serine', 'Other amino acids'),
        ('EX_pro__L_e', 'Proline', 'Other amino acids'),
        ('EX_glyc_e', 'Glycerol', 'Supplements and sugars'),
        ('EX_pyr_e', 'Pyruvate', 'Supplements and sugars'),
        ('EX_ac_e', 'Acetate', 'Supplements and sugars'),
        ('EX_glc__D_e', 'Glucose', 'Supplements and sugars')]


def load(path):
    m = cobra.io.read_sbml_model(path)
    aa = [r.id for r in m.exchanges if re.match(AA_RE, r.id)]
    return m, aa


def base_medium(m):
    for r in m.exchanges:
        r.lower_bound = 0.0
    for r in BASE:
        m.reactions.get_by_id(r).lower_bound = -1000.0
    m.reactions.EX_sheme_e.lower_bound = -0.01


def sole_carbon(m, aa):
    rows = []
    for ex, name, _ in HEAT + [('EX_lac__L_e', 'L-Lactate', '')]:
        for o2 in (True, False):
            with m:
                base_medium(m)
                if not o2:
                    m.reactions.EX_o2_e.lower_bound = 0
                m.reactions.get_by_id(ex).lower_bound = -10
                rows.append(dict(source=name, aerobic=o2,
                                 growth=m.slim_optimize(error_value=0.0)))
    for o2 in (True, False):
        with m:
            base_medium(m)
            if not o2:
                m.reactions.EX_o2_e.lower_bound = 0
            for ex in aa:
                m.reactions.get_by_id(ex).lower_bound = -10
            rows.append(dict(source='Amino acids (YE)', aerobic=o2,
                             growth=m.slim_optimize(error_value=0.0)))
    ess = []
    with m:
        base_medium(m)
        for ex in aa:
            m.reactions.get_by_id(ex).lower_bound = -10
        for ex in aa:
            with m:
                m.reactions.get_by_id(ex).lower_bound = 0
                if m.slim_optimize(error_value=0.0) < 1e-6:
                    ess.append(ex)
    return pd.DataFrame(rows), ess


def dfba(m, aa, ye_gl, s, f, eta=1.0, keep_prices=False, supp=None):
    """Euler explicito con paso DT. Devuelve trayectoria y precios sombra.
    supp: {intercambio: mM} suplementos (p. ej. glicerol, piruvato) con la
    misma cinetica de captacion que los aminoacidos."""
    C = {ex: f * ye_gl * AA_MMOL_PER_G / len(aa) for ex in aa}   # mM
    supp = supp or {}
    C.update(supp)
    subs = list(C)
    X = X0_OD * OD_TO_GDW
    t = LAG
    out, prices = [], []
    with m:
        base_medium(m)
        while t <= T_END + 1e-9:
            for ex in subs:
                m.reactions.get_by_id(ex).lower_bound = -eta * s * VMAX * C[ex] / (KM + C[ex])
            sol = m.optimize()
            mu = sol.objective_value if sol.status == 'optimal' else 0.0
            out.append(dict(t=t, X_od=X / OD_TO_GDW, mu=mu,
                            **{'C_' + ex: C[ex] for ex in subs}))
            if keep_prices:
                rc = sol.reduced_costs
                prices.append({ex: max(0.0, -rc[ex]) for ex, _, _ in HEAT})
            for ex in subs:
                v = sol.fluxes[ex] if sol.status == 'optimal' else 0.0
                C[ex] = max(0.0, C[ex] + v * X * DT)
            X = X * np.exp(mu * DT)
            t += DT
    return pd.DataFrame(out), pd.DataFrame(prices)


def logistic(t, eta=1.0):
    t = np.asarray(t)
    return K_OD / (1 + (K_OD / X0_OD - 1) * np.exp(-MU_MAX * eta * (t - LAG)))


def calibrate(m, aa):
    """s y f conjuntos: tasa inicial = mu_max y OD al final = K (eta = 1).
    Con todos los aminoacidos limitantes, mu es lineal en las cotas de
    captacion: mu = mu1 * cota / VMAX."""
    with m:
        base_medium(m)
        for ex in aa:
            m.reactions.get_by_id(ex).lower_bound = -VMAX
        mu1 = m.slim_optimize()

    def s_for(f):
        c0 = f * YE_PILOT * AA_MMOL_PER_G / len(aa)
        return MU_MAX / (mu1 * c0 / (KM + c0))
    lo, hi = 1e-6, 1.0
    for _ in range(30):
        f = np.sqrt(lo * hi)
        traj, _ = dfba(m, aa, YE_PILOT, s_for(f), f)
        if traj.X_od.iloc[-1] > K_OD:
            hi = f
        else:
            lo = f
    f = np.sqrt(lo * hi)
    return s_for(f), f, mu1


def main():
    path, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    m, aa = load(path)
    print('modelo:', m.id, len(m.reactions), 'reacciones,', len(m.metabolites),
          'metabolitos,', len(m.genes), 'genes;', len(aa), 'aminoacidos con intercambio')

    ph, ess = sole_carbon(m, aa)
    ph.to_csv(os.path.join(outdir, 'phenotypes_sole_carbon.csv'), index=False)
    print('auxotrofias:', ess)
    print(ph.pivot(index='source', columns='aerobic', values='growth').round(4))

    s, f, mu1 = calibrate(m, aa)
    print('calibracion: s=%.5f (mu con v=1: %.3f), fraccion utilizable f=%.5f' % (s, mu1, f))
    pd.Series(dict(s=s, f=f, mu_at_vmax=mu1, OD_TO_GDW=OD_TO_GDW,
                   AA_MMOL_PER_G=AA_MMOL_PER_G, VMAX=VMAX, KM=KM)).to_csv(
        os.path.join(outdir, 'calibration.csv'))

    # validacion por replica
    rows, trajs = [], []
    for i, eta in enumerate(ETA, 1):
        tr, _ = dfba(m, aa, YE_PILOT, s, f, eta=eta)
        lg = logistic(tr.t, eta)
        d = tr.X_od.values - lg
        rows.append(dict(replicate=i, eta=eta, MAD=np.mean(np.abs(d)),
                         RMSE=np.sqrt(np.mean(d ** 2)),
                         r=np.corrcoef(tr.X_od.values, lg)[0, 1],
                         final_dFBA=tr.X_od.iloc[-1], final_logistic=lg[-1]))
        tr['replicate'] = i
        trajs.append(tr)
    V = pd.DataFrame(rows)
    V.to_csv(os.path.join(outdir, 'validation_dfba_vs_logistic.csv'), index=False)
    pd.concat(trajs).to_csv(os.path.join(outdir, 'dfba_trajectories_pilot.csv'), index=False)
    print(V.round(4).to_string(index=False))
    print('MAD medio %.4f (%.1f%% de K), RMSE medio %.4f, r medio %.3f' % (
        V.MAD.mean(), 100 * V.MAD.mean() / K_OD, V.RMSE.mean(), V.r.mean()))

    # mapa de regimenes: medio del piloto + glicerol y piruvato (diseno de dos bloques)
    trs, pr = dfba(m, aa, YE_PILOT, s, f, keep_prices=True, supp=SUPP)
    pr.insert(0, 't', trs.t.values)
    pr.to_csv(os.path.join(outdir, 'shadow_prices.csv'), index=False)
    trs.to_csv(os.path.join(outdir, 'dfba_supplemented.csv'), index=False)
    print('con suplementos: OD final %.4f; precios sombra (inicio / fin):' % trs.X_od.iloc[-1])
    print(pr.iloc[[0, -1]].round(4).T.to_string())

    # prediccion para la placa (2 y 7 g/L)
    pl = []
    for ye in (2.0, 7.0):
        tr, _ = dfba(m, aa, ye, s, f)
        tr['ye_gL'] = ye
        pl.append(tr)
    P = pd.concat(pl)
    P.to_csv(os.path.join(outdir, 'dfba_plate_2_7gL.csv'), index=False)
    for ye, g in P.groupby('ye_gL'):
        print('YE %.0f g/L: OD final %.4f, mu inicial %.4f' % (ye, g.X_od.iloc[-1], g.mu.iloc[0]))


if __name__ == '__main__':
    main()
