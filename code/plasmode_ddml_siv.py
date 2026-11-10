#!/usr/bin/env python
# coding: utf-8
"""
Simulacion calibrada empiricamente (plasmode) para DDML-SIV.

Diferencias con el diseno de Major_v2.py (todo lo demas se reutiliza):
  1. Asignacion por CULTIVO: cada cultivo recibe una condicion de medio al
     inocularse (factorial 3 x 2 x 2: extracto de levadura en 3 niveles =
     bloque H^(X); glicerol y piruvato presentes/ausentes = bloque H^(R)),
     fija durante todo el cultivo, como en el experimento planificado.
  2. Deriva latente EMPIRICA: el componente variable en el tiempo a_it de
     eta_it se toma de las trayectorias reales de los 30 pocillos de la placa
     piloto (log-OD crudo, menos la tendencia comun de la placa y la media
     del pocillo, suavizado en 9 h), muestreadas cada 3 h desde un
     desplazamiento inicial aleatorio. Alternativa parametrica: AR(1) con
     phi = 0.7 y sd 0.1 (la del estudio principal), para aislar el efecto
     de la calibracion.
  3. Centrado del instrumento: con la media de las predicciones del MISMO
     modelo del fold evaluado en los cultivos de entrenamiento (no en los de
     prueba). Con pocos cultivos por fold el centrado con la media del
     propio fold elimina una fraccion grande de la variacion entre cultivos.

Compatible con Python >= 3.6 (numpy >= 1.17).

Uso:
  # 1) Construir la matriz de deriva a partir de la placa (una vez)
  python3 plasmode_ddml_siv.py calibrate --plate placa_YE_08-14oct_formato_largo.csv \
      --out drift_empirical_plate.csv
  # 2) Correr un escenario
  python3 plasmode_ddml_siv.py run --drift empirical --drift-file drift_empirical_plate.csv \
      --n-units 15 --rho 0.9 --strength strong --reps 500 --jobs 8 --out pm_emp_n15.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import skewnorm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import Major_v2 as M  # noqa: E402

T_PERIODS = 50          # lecturas cada 3 h -> 147 h
STEP_H = 3              # separacion entre lecturas (h)
P_CONTR = 5
PI_YE = 1.06            # misma sd del indice de crecimiento que el diseno principal
KAPPA_SUP = 0.735       # misma sd del indice de regimen que el diseno principal


# ----------------------------------------------------------------------
# 1. Calibracion: deriva por pocillo desde la placa cruda
# ----------------------------------------------------------------------
def build_drift(plate_csv, t_min=5.0, smooth=9):
    """Deviaciones por pocillo a partir de la placa cruda.

    Si el CSV trae una columna `condition` (p. ej. '2 g/L', '7 g/L', 'blank'),
    se excluyen los blancos y a cada pocillo se le resta la mediana de su
    condicion en cada tiempo; si no, la mediana de toda la placa. Luego se
    resta la media del pocillo y se suaviza con una media movil centrada.
    """
    L = pd.read_csv(plate_csv)
    w = L.pivot_table(index="time_h", columns="well", values="od_raw")
    w = w[w.index >= t_min].sort_index()
    y = np.log(w.clip(lower=1e-3))
    if "condition" in L.columns:
        cond = L.drop_duplicates("well").set_index("well")["condition"]
        cols = [c for c in y if str(cond[c]).lower() != "blank"]
        r = y[cols].copy()
        for k in sorted(set(cond[cols])):
            cc = [c for c in cols if cond[c] == k]
            r[cc] = y[cc].sub(y[cc].median(axis=1), axis=0)
        common = y[cols].median(axis=1)
    else:
        common = y.median(axis=1)
        r = y.sub(common, axis=0)
    r = r - r.mean()
    drift = r.rolling(smooth, center=True, min_periods=1).mean()
    noise = r - drift
    info = dict(cycles=len(w), wells=r.shape[1],
                level_sd=float(y[r.columns].mean().std()),
                drift_sd=float(drift.values.std()),
                noise_sd=float(noise.values.std()),
                common_change=float(common.iloc[-1] - common.iloc[0]))
    return drift, info


# ----------------------------------------------------------------------
# 2. DGP calibrado
# ----------------------------------------------------------------------
def design_conditions(N, rng):
    """Factorial 3 x 2 x 2 asignado al azar a N cultivos (balanceado)."""
    grid = np.array([(ye, g, p) for ye in (-1.0, 0.0, 1.0)
                     for g in (0.0, 1.0) for p in (0.0, 1.0)])
    reps = int(np.ceil(N / len(grid)))
    cond = np.tile(grid, (reps, 1))[:N]
    return cond[rng.permutation(N)]


def draw_drift(N, T, rng, kind, drift_mat=None, phi=0.7, sd=0.1):
    if kind == "ar1":
        a = np.zeros((N, T))
        e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), size=(N, T))
        a[:, 0] = rng.normal(0, sd, N)
        for t in range(1, T):
            a[:, t] = phi * a[:, t - 1] + e[:, t]
        return a
    D = drift_mat
    span = (T - 1) * STEP_H
    max_off = D.shape[0] - 1 - span
    if max_off < 0:
        raise ValueError("La placa es demasiado corta para T=%d" % T)
    wells = rng.integers(0, D.shape[1], N)
    offs = rng.integers(0, max_off + 1, N)
    return np.stack([D[o:o + span + 1:STEP_H, w] for w, o in zip(wells, offs)])


def simulate_calibrated(N, rho, strength, drift_kind, drift_mat, seed):
    rng = np.random.default_rng(seed)
    T = T_PERIODS
    n = N * T
    unit = np.repeat(np.arange(N), T)
    s = 1.0 if strength == "strong" else 1.0 / np.sqrt(n)

    eta_i = skewnorm.rvs(M.ETA_ALPHA, loc=M.ETA_XI, scale=M.ETA_OMEGA,
                         size=N, random_state=rng)
    a = draw_drift(N, T, rng, drift_kind, drift_mat)
    eta = (eta_i[:, None] + a).ravel()

    cond = design_conditions(N, rng)
    H = np.repeat(cond, T, axis=0)                       # fija por cultivo
    HX, HR = H[:, 0], H[:, 1:]

    W1 = rng.uniform(-0.15, 0.15, n)
    W2 = rng.binomial(1, 0.5, n).astype(float)
    W3 = rng.normal(0, 0.03, n)
    W4 = np.repeat(rng.normal(0, 0.05, N), T)
    t_idx = np.tile(np.arange(T), N).astype(float)
    W5 = (t_idx - t_idx.mean()) / t_idx.std()
    W = np.column_stack([W1, W2, W3, W4, W5])
    W = (W - W.mean(0)) / W.std(0)

    Theta = (M.KAPPA0 + HR @ np.full(2, KAPPA_SUP) + M.KAPPA_ETA * eta
             + rng.logistic(0, 1, n))
    I_plus = (Theta > 0).astype(float)
    I_zero = 1.0 - I_plus

    X = (M.MU_MAX * eta * np.exp(s * PI_YE * HX
                                 + W @ np.full(P_CONTR, M.GAMMA_W)))
    g_eta = rho * (eta - eta.mean())
    Y = (M.BETA0_TRUE * I_zero + M.BETA1_TRUE * X * I_plus
         + W @ np.full(P_CONTR, M.BETA2_TRUE) + g_eta
         + rng.normal(0, M.SIGMA_V, n))
    return dict(Y=Y, X=X, H=H, W=W, I_plus=I_plus, I_zero=I_zero,
                unit=unit, n=n)


# ----------------------------------------------------------------------
# 3. DDML-SIV con centrado por entrenamiento
# ----------------------------------------------------------------------
def fit_ddml_siv_culture(d, K=5, epochs=250, seed=0, groups=None):
    n = d["n"]
    rng = np.random.default_rng(seed)
    folds, K = M.unit_folds(d["unit"], K, rng)
    J = d["H"]
    Jl = np.column_stack([np.ones(n), J])
    PW = M.control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    used = []
    for k in range(K):
        te, tr = folds == k, folds != k
        p_tr = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[tr])
        p_te = M.logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        pred, diag = M.fit_first_stage(J[tr], d["X"][tr], epochs=epochs,
                                       seed=seed + 101 * k)
        Z_te = np.column_stack([1 - p_te, pred(J[te]) * p_te])
        Z_tr = np.column_stack([1 - p_tr, pred(J[tr]) * p_tr])
        Zt[te] = Z_te - Z_tr.mean(0)
        Yt[te] = Y[te] - M.ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - M.ridge_fit_predict(PW[tr], D[tr], PW[te])
        used.append(diag["used_net"])
    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    e = Yt - Dt @ theta
    V = M.iv_sandwich(Zt, Dt, e, groups)
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    def partial_F(dep, j):
        b = np.linalg.lstsq(Zt, dep, rcond=None)[0]
        u = dep - Zt @ b
        Vb = M.iv_sandwich(Zt, Zt, u, groups)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf
    F_X, F_R = partial_F(Dt[:, 1], 1), partial_F(Dt[:, 0], 0)
    ar = M.ar_projection_ci(Zt, Dt, Yt, theta, se, groups)
    return theta[1], se[1], ar, (F_X, F_R), float(np.mean(used))


def one_rep(args_tuple):
    r, a, drift_mat = args_tuple
    d = simulate_calibrated(a.n_units, a.rho, a.strength, a.drift,
                            drift_mat, a.seed0 + r)
    groups = d["unit"]
    z = 1.96
    rows = []
    for name, fn in (("OLS", M.fit_ols), ("FE-OLS", M.fit_fe_ols),
                     ("2SLS", M.fit_2sls)):
        b, s = fn(d, groups)
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(b - z * s <= M.BETA1_TRUE <= b + z * s),
                         len_wald=2 * z * s))
    b, s, (cov_ar, len_ar, _), (FX, FR), used = fit_ddml_siv_culture(
        d, K=a.K, epochs=a.epochs, seed=a.seed0 + r, groups=groups)
    rows.append(dict(rep=r, estimator="DDML-SIV", beta1=b, se=s,
                     cov_wald=float(b - z * s <= M.BETA1_TRUE <= b + z * s),
                     len_wald=2 * z * s, cov_ar=cov_ar, len_ar=len_ar,
                     firstF=FX, firstF_R=FR, used_net=used))
    return rows


def summarize(df):
    out = []
    for est, g in df.groupby("estimator", sort=False):
        err = g["beta1"] - M.BETA1_TRUE
        row = dict(estimator=est, reps=len(g),
                   med_bias=err.median(), mad=err.abs().median(),
                   rmse=np.sqrt((err ** 2).mean()),
                   cov_wald=g["cov_wald"].mean(),
                   len_wald=g["len_wald"].median())
        if est == "DDML-SIV":
            row.update(cov_ar=g["cov_ar"].mean(),
                       len_ar=g["len_ar"].median(),
                       ar_unbounded=np.isinf(g["len_ar"]).mean(),
                       F_X=g["firstF"].median(), F_R=g["firstF_R"].median(),
                       used_net=g["used_net"].mean())
        out.append(row)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------
# 4. CLI
# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("calibrate")
    c.add_argument("--plate", required=True)
    c.add_argument("--out", default="drift_empirical_plate.csv")
    r = sub.add_parser("run")
    r.add_argument("--drift", choices=["empirical", "ar1"], default="empirical")
    r.add_argument("--drift-file", default="drift_empirical_plate.csv")
    r.add_argument("--n-units", type=int, default=15)
    r.add_argument("--rho", type=float, default=0.9)
    r.add_argument("--strength", choices=["strong", "weak"], default="strong")
    r.add_argument("--reps", type=int, default=500)
    r.add_argument("--K", type=int, default=5)
    r.add_argument("--epochs", type=int, default=250)
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--seed0", type=int, default=20261014)
    r.add_argument("--out", required=True)
    a = p.parse_args()

    if a.cmd == "calibrate":
        drift, info = build_drift(a.plate)
        drift.to_csv(a.out)
        for k, v in info.items():
            print("%-14s %s" % (k, v))
        return
    if a.cmd != "run":
        p.print_help()
        return

    drift_mat = None
    if a.drift == "empirical":
        drift_mat = pd.read_csv(a.drift_file, index_col=0).values
    done = set()
    if os.path.exists(a.out):
        done = set(pd.read_csv(a.out)["rep"].unique())
    todo = [(i, a, drift_mat) for i in range(a.reps) if i not in done]
    print("Replicas pendientes: %d" % len(todo), flush=True)

    def write(rows):
        df = pd.DataFrame(rows)
        df.to_csv(a.out, mode="a", header=not os.path.exists(a.out),
                  index=False)

    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, rows in enumerate(pool.imap_unordered(one_rep, todo)):
                write(rows)
                if (i + 1) % 25 == 0:
                    print("  %d/%d" % (i + 1, len(todo)), flush=True)
    else:
        for i, t in enumerate(todo):
            write(one_rep(t))
            if (i + 1) % 25 == 0:
                print("  %d/%d" % (i + 1, len(todo)), flush=True)

    df = pd.read_csv(a.out).drop_duplicates(subset=["rep", "estimator"])
    print(summarize(df).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
