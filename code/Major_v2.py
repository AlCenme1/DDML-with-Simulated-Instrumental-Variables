#!/usr/bin/env python
# coding: utf-8
"""
DDML-SIV (version corregida) -- OLS, FE-OLS, 2SLS y DDML-SIV.

Correcciones respecto de la version anterior:
  1. Score ortogonal PLIV (Chernozhukov et al. 2018, s4.2): el instrumento,
     el tratamiento y el resultado se residualizan sobre los CONTROLES W,
     no sobre H*. La version previa proyectaba sobre H*, eliminando la
     variacion identificadora (matriz casi singular -> RMSE/IC explosivos).
  2. Cross-fitting agrupado por unidad (cultivo): evita que la red aprenda
     eta_i via W4 (constante por unidad) y contamine el instrumento.
  3. I0 (regimen) tratado como endogeno, instrumentado con 1 - P(I+|H,W).
  4. Instrumentos debiles reales tambien en el primer paso no lineal
     (pi1, pi2 escalados); gamma (efecto de W) desacoplado de pi.
  5. Ancho de red M ~ n_k^0.4 (coherente con M = O(n^varsigma), varsigma<1/2)
     y early stopping.
  6. Inferencia robusta a identificacion debil: IC Anderson-Rubin (Hotelling)
     sobre el score ortogonal, invertido por proyeccion (conservador).
  7. Metricas robustas (mediana, MAD): IV exactamente identificado no tiene
     momentos finitos, asi que media/RMSE pueden explotar.
  8. Benchmark FE-OLS y heterogeneidad opcionalmente variable en el tiempo.
  9. Checkpointing por replica (CSV) y ejecucion por linea de comandos.

Compatible con Python >= 3.6.

Ejemplo:
  nohup python3 Major_v2.py --n-units 40 --t-periods 50 --rho 0.9 \
      --first-stage linear --strength weak --reps 150 --jobs 8 \
      --out res_lin_weak_n2000_rho09.csv > log_lin_weak.txt 2>&1 &
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import skewnorm, f as f_dist

# ----------------------------------------------------------------------
# 1. Calibracion
# ----------------------------------------------------------------------
MU_MAX = 0.0398
ETA_ALPHA, ETA_XI, ETA_OMEGA = -0.52, 1.0, 0.1862

BETA0_TRUE = 0.5
BETA1_TRUE = 1.0
BETA2_TRUE = 0.2
SIGMA_V = 0.1

Q_INSTR = 12
P_CONTR = 5
KAPPA0, KAPPA_ETA, KAPPA_H = -0.5, 0.8, 0.3

PI_LIN = 0.5            # fuerza base, primer paso lineal
PI1_NL, PI2_NL = 0.3, 0.1   # fuerza base, primer paso no lineal
GAMMA_W = 0.1           # efecto de W sobre X (fijo, NO depende de la fuerza)


# ----------------------------------------------------------------------
# 2. DGP
# ----------------------------------------------------------------------
class DGPConfig(object):
    """Configuracion del DGP (clase simple: compatible con Python 3.6)."""
    def __init__(self, n_units, t_periods, rho, first_stage="linear",
                 strength="strong", eta_tv=0.0, h_sd=0.1, pi_mult=1.0,
                 design="split", seed=None):
        self.n_units = n_units
        self.t_periods = t_periods
        self.rho = rho
        self.first_stage = first_stage      # 'linear' o 'nonlinear'
        self.strength = strength            # 'strong' o 'weak'
        self.eta_tv = eta_tv                # sd de la deriva AR(1) de eta
        self.h_sd = h_sd                    # sd de las desviaciones de H*
        self.pi_mult = pi_mult              # multiplicador de la fuerza de pi
        self.design = design                # 'split' o 'shared'
        self.seed = seed


def strength_scale(strength, n):
    if strength == "strong":
        return 1.0
    if strength == "weak":
        return 1.0 / np.sqrt(n)
    raise ValueError("strength debe ser 'strong' o 'weak', no %r" % strength)


def simulate_panel(cfg):
    if cfg.first_stage not in ("linear", "nonlinear"):
        raise ValueError("first_stage debe ser 'linear' o 'nonlinear', no %r"
                         % cfg.first_stage)
    rng = np.random.default_rng(cfg.seed)
    N, T = cfg.n_units, cfg.t_periods
    n = N * T
    unit = np.repeat(np.arange(N), T)
    s = strength_scale(cfg.strength, n) * cfg.pi_mult

    eta_i = skewnorm.rvs(ETA_ALPHA, loc=ETA_XI, scale=ETA_OMEGA,
                         size=N, random_state=rng)
    eta = np.repeat(eta_i, T).astype(float)
    if cfg.eta_tv > 0:
        # componente AR(1) variable en el tiempo: FE ya no elimina la endogeneidad
        phi = 0.7
        u = np.zeros((N, T))
        e = rng.normal(0, cfg.eta_tv * np.sqrt(1 - phi ** 2), size=(N, T))
        u[:, 0] = rng.normal(0, cfg.eta_tv, N)
        for t in range(1, T):
            u[:, t] = phi * u[:, t - 1] + e[:, t]
        eta = eta + u.ravel()

    H = rng.normal(0.0, cfg.h_sd, size=(n, Q_INSTR))

    W1 = rng.uniform(-0.15, 0.15, n)
    W2 = rng.binomial(1, 0.5, n).astype(float)
    W3 = rng.normal(0, 0.03, n)
    W4 = np.repeat(rng.normal(0, 0.05, N), T)
    t_idx = np.tile(np.arange(T), N).astype(float)
    W5 = (t_idx - t_idx.mean()) / t_idx.std()
    W = np.column_stack([W1, W2, W3, W4, W5])
    W = (W - W.mean(0)) / W.std(0)

    # Bloques de instrumentos. 'shared' = diseno del paper (los 12 mueven X y
    # el regimen). 'split' = H[:, :6] mueve X dentro del regimen (p.ej.
    # perturbaciones del sustrato limitante) y H[:, 6:] mueve el regimen
    # (metabolitos no limitantes). Sin esta separacion ambos instrumentos
    # cargan P(I+|H) y beta1 queda debilmente identificado.
    half = Q_INSTR // 2
    kap = np.full(Q_INSTR, KAPPA_H)
    piw = np.ones(Q_INSTR)
    if cfg.design == "split":
        kap[:half] = 0.0
        kap[half:] *= np.sqrt(2.0)
        piw[half:] = 0.0
        piw[:half] *= np.sqrt(2.0)
    elif cfg.design != "shared":
        raise ValueError("design debe ser 'split' o 'shared'")
    Theta_it = (KAPPA0 + H @ kap + KAPPA_ETA * eta
                + rng.logistic(0, 1, n))
    I_plus = (Theta_it > 0).astype(float)
    I_zero = 1.0 - I_plus

    gamma = np.full(P_CONTR, GAMMA_W)
    if cfg.first_stage == "linear":
        mu = MU_MAX * eta * np.exp(H @ (PI_LIN * s * piw) + W @ gamma)
    else:
        mu = (MU_MAX * eta
              * (1.0 + np.tanh(H @ (PI1_NL * s * piw))
                 * np.exp(H @ (PI2_NL * s * piw)))
              * np.exp(W @ gamma))
    X = mu

    g_eta = cfg.rho * (eta - eta.mean())
    Y = (BETA0_TRUE * I_zero + BETA1_TRUE * X * I_plus
         + W @ np.full(P_CONTR, BETA2_TRUE) + g_eta
         + rng.normal(0, SIGMA_V, n))

    return dict(Y=Y, X=X, H=H, W=W, I_plus=I_plus, I_zero=I_zero,
                unit=unit, n=n)


# ----------------------------------------------------------------------
# 3. Utilidades de regresion e inferencia
# ----------------------------------------------------------------------
def ridge_fit_predict(Xtr, ytr, Xte, ridge=1e-8):
    A = Xtr.T @ Xtr
    A = A + ridge * (np.trace(A) / A.shape[0] + 1e-12) * np.eye(A.shape[0])
    coef = np.linalg.solve(A, Xtr.T @ ytr)
    return Xte @ coef


def logistic_fit_predict(Xtr, ytr, Xte, ridge=1e-3, iters=60):
    b = np.zeros(Xtr.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(Xtr @ b, -30, 30)))
        w = p * (1 - p) + 1e-9
        grad = Xtr.T @ (ytr - p) - ridge * b
        Hm = (Xtr * w[:, None]).T @ Xtr + ridge * np.eye(len(b))
        step = np.linalg.solve(Hm, grad)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return 1.0 / (1.0 + np.exp(-np.clip(Xte @ b, -30, 30)))


def control_basis(W):
    """Base para E[. | W]: intercepto, W lineal y curvatura del tiempo (W5^2).
    Se evitan cuadrados/interacciones de W4 (constante por cultivo): con
    cross-fitting por unidad extrapolan a la unidad retenida y AMPLIFICAN el
    ruido del residuo. La ortogonalidad de Neyman tolera error de primer
    orden en r, l, m."""
    n = W.shape[0]
    return np.column_stack([np.ones(n), W, W[:, 4] ** 2])


def group_sums(g, groups):
    """Suma filas de g (n x q) por grupo -> (G x q)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    out = np.zeros((len(uniq), g.shape[1]))
    np.add.at(out, inv, g)
    return out


def iv_sandwich(Zt, Dt, e, groups=None):
    """Varianza sandwich de theta = (Zt'Dt)^-1 Zt'Yt (exactamente identificado
    o sobreidentificado via 2SLS ya proyectado). Cluster si groups."""
    n = Zt.shape[0]
    J = Zt.T @ Dt / n
    g = Zt * e[:, None]
    if groups is not None:
        s = group_sums(g, groups)
        G = s.shape[0]
        Om = s.T @ s / n * (G / max(G - 1, 1))
    else:
        Om = g.T @ g / n
    Jinv = np.linalg.pinv(J)
    return Jinv @ Om @ Jinv.T / n


def linear_iv(Y, D, Zinst, Xexog, groups=None):
    """2SLS general: endogenas D, instrumentos excluidos Zinst, exogenas Xexog.
    Devuelve coeficientes (orden [D, Xexog]) y su covarianza."""
    R = np.column_stack([D, Xexog])
    Zfull = np.column_stack([Zinst, Xexog])
    Pz = np.linalg.pinv(Zfull.T @ Zfull)
    Rhat = Zfull @ (Pz @ (Zfull.T @ R))
    coef = np.linalg.pinv(Rhat.T @ R) @ (Rhat.T @ Y)
    e = Y - R @ coef
    V = iv_sandwich(Rhat, R, e, groups)
    return coef, V


# ----------------------------------------------------------------------
# 4. Estimadores clasicos
# ----------------------------------------------------------------------
def fit_ols(d, groups=None):
    one = np.ones(d["n"])
    R = np.column_stack([d["I_zero"], d["X"] * d["I_plus"], one, d["W"]])
    coef, V = linear_iv(d["Y"], R[:, :0], np.empty((d["n"], 0)), R, groups)
    return coef[1], np.sqrt(V[1, 1])


def fit_fe_ols(d, groups=None):
    """Within (efectos fijos por cultivo)."""
    unit = d["unit"]
    M = np.column_stack([d["Y"], d["I_zero"], d["X"] * d["I_plus"], d["W"]])
    means = group_sums(M, unit) / np.bincount(unit)[:, None]
    Md = M - means[unit]
    y, R = Md[:, 0], Md[:, 1:]
    keep = R.std(0) > 1e-10          # W4 y W5 promediado pueden anularse
    R = R[:, keep]
    coef, V = linear_iv(y, R[:, :0], np.empty((d["n"], 0)), R, groups)
    return coef[1], np.sqrt(V[1, 1])


def fit_2sls(d, groups=None):
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Xex = np.column_stack([np.ones(d["n"]), d["W"]])
    coef, V = linear_iv(d["Y"], D, d["H"], Xex, groups)
    return coef[1], np.sqrt(V[1, 1])


# ----------------------------------------------------------------------
# 5. Red ReLU del primer paso (Ec. ERM) con Ridge adaptativa
# ----------------------------------------------------------------------
class ShallowReLUNet:
    def __init__(self, in_dim, hidden, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, 1))
        self.b2 = np.zeros(1)
        p = in_dim * hidden + 2 * hidden + 1
        self._m, self._v, self._t = np.zeros(p), np.zeros(p), 0

    def forward(self, J):
        Z1 = J @ self.W1 + self.b1
        A1 = np.maximum(Z1, 0.0)
        return (A1 @ self.W2 + self.b2).ravel(), (J, Z1, A1)

    def param_vector(self):
        return np.concatenate([self.W1.ravel(), self.b1, self.W2.ravel(), self.b2])

    def set_params(self, th):
        d, h = self.W1.shape
        i = 0
        self.W1 = th[i:i + d * h].reshape(d, h); i += d * h
        self.b1 = th[i:i + h].copy(); i += h
        self.W2 = th[i:i + h].reshape(h, 1); i += h
        self.b2 = th[i:i + 1].copy()

    def per_sample_grads(self, cache):
        J, Z1, A1 = cache
        n = A1.shape[0]
        db1 = (Z1 > 0).astype(float) * self.W2.ravel()[None, :]
        dW1 = np.einsum("nk,nm->nkm", J, db1).reshape(n, -1)
        return np.concatenate([dW1, db1, A1, np.ones((n, 1))], axis=1)

    def adam_step(self, J, y, lr, ups, clip=10.0, b1=0.9, b2=0.999, eps=1e-8):
        pred, cache = self.forward(J)
        resid = y - pred
        G = self.per_sample_grads(cache)
        th = self.param_vector()
        grad = -2.0 / len(y) * (G * resid[:, None]).sum(0) + 2.0 * ups * th
        nrm = np.linalg.norm(grad)
        if nrm > clip:
            grad *= clip / nrm
        self._t += 1
        self._m = b1 * self._m + (1 - b1) * grad
        self._v = b2 * self._v + (1 - b2) * grad ** 2
        mh = self._m / (1 - b1 ** self._t)
        vh = self._v / (1 - b2 ** self._t)
        self.set_params(th - lr * mh / (np.sqrt(vh) + eps))
        return resid, G


def auto_width(n_train):
    # M = O(n^varsigma), varsigma < 1/2 (Teorema de precision del primer paso)
    return int(max(4, round(n_train ** 0.4)))


def fit_first_stage(Jtr, Xtr, hidden=0, epochs=250, lr=1e-2, c_lambda=1.1,
                    alpha=0.05, pilot_frac=0.3, val_frac=0.15, seed=0,
                    ups_cap=50.0, penalty="adaptive"):
    n, d = Jtr.shape
    if hidden <= 0:
        hidden = auto_width(n)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_pilot = max(20, int(pilot_frac * n))
    pilot, rest = idx[:n_pilot], idx[n_pilot:]
    n_val = max(10, int(val_frac * len(rest)))
    val, main = rest[:n_val], rest[n_val:]
    n_k = len(main)

    xm, xs = Xtr.mean(), Xtr.std() + 1e-12
    y = (Xtr - xm) / xs
    net = ShallowReLUNet(d, hidden, seed=seed)

    # (1) piloto sin penalizar -> estimacion factible de gamma_j
    for _ in range(max(1, epochs // 2)):
        net.adam_step(Jtr[pilot], y[pilot], lr, 0.0)
    pred_p, cache_p = net.forward(Jtr[pilot])
    Gp = net.per_sample_grads(cache_p)
    gamma_j = (Gp ** 2 * ((y[pilot] - pred_p) ** 2)[:, None]).mean(0)

    # (2) ajuste principal, Gamma_j recalculado cada epoca (IRLS) + early stop
    lam_n = c_lambda * np.sqrt(n_k) * np.sqrt(
        max(np.log(2 * hidden ** 2 / (np.pi * alpha ** 2)), 1e-6))
    best_val, best_th, ups = np.inf, net.param_vector(), np.zeros(1)
    for _ in range(epochs):
        pred_m, cache_m = net.forward(Jtr[main])
        Gm = net.per_sample_grads(cache_m)
        Gamma_j = (Gm ** 2 * ((y[main] - pred_m) ** 2)[:, None]).mean(0) + 1e-6
        if penalty == "adaptive":
            ups = np.clip((lam_n / n_k) * (gamma_j / Gamma_j), 0.0, ups_cap)
        elif penalty == "uniform":
            ups = np.full_like(gamma_j, lam_n / n_k)
        else:  # "none"
            ups = np.zeros_like(gamma_j)
        net.adam_step(Jtr[main], y[main], lr, ups)
        vloss = np.mean((y[val] - net.forward(Jtr[val])[0]) ** 2)
        if vloss < best_val:
            best_val, best_th = vloss, net.param_vector()
    net.set_params(best_th)

    # Resguardo: si la red no supera a una proyeccion ridge lineal en la
    # muestra de validacion (fallo de entrenamiento), se usa la lineal.
    # Ambas son funciones solo de (H*, W): la ortogonalidad no se altera.
    tr_lin = np.concatenate([pilot, main])
    Jl_all = np.column_stack([np.ones(n), Jtr])
    lin_val = ridge_fit_predict(Jl_all[tr_lin], y[tr_lin], Jl_all[val], ridge=1e-4)
    lin_mse = float(np.mean((y[val] - lin_val) ** 2))
    use_net = best_val <= lin_mse
    coef_lin = None
    if not use_net:
        A = Jl_all.T @ Jl_all
        A += 1e-4 * np.trace(A) / A.shape[0] * np.eye(A.shape[0])
        coef_lin = np.linalg.solve(A, Jl_all.T @ y)

    th = net.param_vector()
    diag = dict(theta_norm=float(np.linalg.norm(th)),
                active_frac=float(np.mean(np.abs(th) > 1e-3)),
                ups_mean=float(ups.mean()), hidden=hidden,
                val_mse=float(best_val), lin_val_mse=lin_mse,
                used_net=float(use_net))

    def predict(Jte):
        if use_net:
            out = net.forward(Jte)[0]
        else:
            out = np.column_stack([np.ones(len(Jte)), Jte]) @ coef_lin
        return out * xs + xm
    return predict, diag


# ----------------------------------------------------------------------
# 6. DDML-SIV corregido (score PLIV, cross-fitting por unidad)
# ----------------------------------------------------------------------
def unit_folds(unit, K, rng):
    units = np.unique(unit)
    K = min(K, len(units))
    perm = rng.permutation(units)
    fold_of = np.empty(units.max() + 1, dtype=int)
    fold_of[perm] = np.arange(len(perm)) % K
    return fold_of[unit], K


def ar_projection_ci(Zt, Dt, Yt, theta, se, groups, level=0.95,
                     n_b1=241, n_b0=121, truth_b1=BETA1_TRUE):
    """IC Anderson-Rubin para beta1 (robusto a identificacion debil):
    {b1 : min_b0 AR(b0, b1) <= c}. Estadistico Hotelling sobre el score
    ortogonal (exacto en muestras finitas bajo normalidad de las sumas)."""
    q = Zt.shape[1]
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        m = inv.max() + 1
    else:
        inv, m = None, Zt.shape[0]
    if m - q < 1:
        return np.nan, np.nan, np.nan
    crit = f_dist.ppf(level, q, m - q)

    half0 = max(3.0, 20 * se[0])

    def b0_grid_for(b1):
        # candidatos: estimador conjunto y soluciones IV de un instrumento
        r = Yt - Dt[:, 1] * b1
        cands = [theta[0]]
        for j in range(q):
            den = Zt[:, j] @ Dt[:, 0]
            if abs(den) > 1e-12:
                cands.append((Zt[:, j] @ r) / den)
        # union de grillas finas alrededor de cada candidato: un unico rango
        # [min, max] puede ser enorme y dejar la grilla sin resolucion cerca
        # del minimo verdadero
        return np.concatenate([np.linspace(c - half0, c + half0, n_b0)
                               for c in cands if np.isfinite(c)])

    def profile(b1):
        b0_grid = b0_grid_for(b1)
        nb = len(b0_grid)
        E = Yt[:, None] - Dt[:, [1]] * b1 - Dt[:, [0]] * b0_grid[None, :]
        S0, S1 = Zt[:, [0]] * E, Zt[:, [1]] * E       # n x nb
        if inv is not None:
            A0 = np.zeros((m, nb)); np.add.at(A0, inv, S0); S0 = A0
            A1 = np.zeros((m, nb)); np.add.at(A1, inv, S1); S1 = A1
        mu0, mu1 = S0.mean(0), S1.mean(0)
        c00 = ((S0 - mu0) ** 2).sum(0) / (m - 1)
        c11 = ((S1 - mu1) ** 2).sum(0) / (m - 1)
        c01 = ((S0 - mu0) * (S1 - mu1)).sum(0) / (m - 1)
        det = c00 * c11 - c01 ** 2 + 1e-300
        T2 = m * (mu0 ** 2 * c11 - 2 * mu0 * mu1 * c01 + mu1 ** 2 * c00) / det
        Fst = (m - q) / (q * (m - 1)) * T2
        return Fst.min()

    covered = float(profile(truth_b1) <= crit)
    half1 = max(5.0, 20 * se[1])
    b1_grid = np.linspace(theta[1] - half1, theta[1] + half1, n_b1)
    acc = np.array([profile(b) <= crit for b in b1_grid])
    if acc[0] or acc[-1]:
        length = np.inf                  # conjunto no acotado: identificacion debil
    else:
        length = acc.sum() * (b1_grid[1] - b1_grid[0])
    return covered, length, crit


def kclass_fuller(Zinst, Dt, Yt, groups, kind="fuller1", alpha=1.0):
    """Estimador k-class (2SLS, LIML, Fuller(1)) sobre datos ya ortogonalizados
    (PLIV): Dt, Yt residuos sobre W; Zinst instrumentos centrados. Con
    sobreidentificacion (columnas de Zinst > columnas de Dt); con
    identificacion exacta coincide con 2SLS."""
    n, L = Zinst.shape
    PZ = Zinst @ np.linalg.pinv(Zinst.T @ Zinst) @ Zinst.T
    Dh = PZ @ Dt
    if kind == "2sls":
        k = 1.0
    else:
        Wm = np.column_stack([Yt, Dt])
        MZ = Wm - PZ @ Wm
        k = float(np.min(np.real(np.linalg.eigvals(
            np.linalg.solve(MZ.T @ Wm, Wm.T @ Wm)))))
        if kind == "fuller1":
            k -= alpha / (n - L - 1)
    Dk = (1.0 - k) * Dt + k * Dh
    b = np.linalg.solve(Dk.T @ Dt, Dk.T @ Yt)
    V = iv_sandwich(Dk, Dt, Yt - Dt @ b, groups)
    return b[1], float(np.sqrt(max(V[1, 1], 0.0)))


def fit_ddml_siv(d, K=5, hidden=0, epochs=250, seed=0, groups=None,
                 do_ar=True, instr_on="H", penalty="adaptive", extras=None):
    n = d["n"]
    rng = np.random.default_rng(seed)
    folds, K = unit_folds(d["unit"], K, rng)

    # Instrumentos simulados: funciones SOLO de H* (metabolitos). W entra solo
    # como control. Incluir W (en particular W4, constante por cultivo) en el
    # instrumento introduce una componente a nivel de cultivo que se
    # correlaciona por azar con eta_i en muestras con pocos cultivos.
    J = d["H"] if instr_on == "H" else np.column_stack([d["H"], d["W"]])
    Jl = np.column_stack([np.ones(n), J])
    PW = control_basis(d["W"])
    D = np.column_stack([d["I_zero"], d["X"] * d["I_plus"]])
    Y = d["Y"]

    Zhat = np.zeros((n, 2))
    Zx = np.zeros((n, 5)) if extras is not None else None
    Zt, Dt, Yt = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)
    diags = []

    # instrumentos simulados optimos, fuera de fold y por unidad
    # f0(J) = E[X | J] como en el paper (no E[X*I+ | J], que es mucho mas
    # ruidoso); el instrumento optimo aproximado de X*I+ es f_hat * p_hat.
    for k in range(K):
        te, tr = folds == k, folds != k
        p_te = logistic_fit_predict(Jl[tr], d["I_plus"][tr], Jl[te])
        pred, diag = fit_first_stage(J[tr], d["X"][tr], hidden=hidden,
                                     epochs=epochs, seed=seed + 101 * k,
                                     penalty=penalty)
        Zhat[te, 0] = 1.0 - p_te
        Zhat[te, 1] = pred(J[te]) * p_te
        if Zx is not None:
            f_te = pred(J[te])
            Zx[te] = np.column_stack([1.0 - p_te, f_te * p_te, f_te, p_te,
                                      f_te * (1.0 - p_te)])
            Zx[te] -= Zx[te].mean(0)      # centrado con la media del propio fold
        diags.append(diag)

    # residualizacion sobre los CONTROLES W (score PLIV)
    for k in range(K):
        te, tr = folds == k, folds != k
        Yt[te] = Y[te] - ridge_fit_predict(PW[tr], Y[tr], PW[te])
        Dt[te] = D[te] - ridge_fit_predict(PW[tr], D[tr], PW[te])
        if instr_on == "H":
            # H* es independiente de W por diseno => r(W) = E[Z|W] es constante.
            # Se centra con la media del PROPIO fold: cada fold usa una red
            # distinta y su nivel (intercepto) difiere; centrar con la media de
            # otros folds deja un desplazamiento c_k comun a todos los cultivos
            # del fold que, bajo instrumentos debiles, domina el instrumento y
            # rompe la independencia de los scores entre cultivos (AR invalido).
            # Es valido porque Z_hat depende solo de H*, independiente de eps.
            Zt[te] = Zhat[te] - Zhat[te].mean(0)
        else:
            Zt[te] = Zhat[te] - ridge_fit_predict(PW[tr], Zhat[tr], PW[te])

    if extras is not None:
        extras.update(Zx=Zx, Dt=Dt, Yt=Yt, Hc=d["H"] - d["H"].mean(0))
    theta = np.linalg.solve(Zt.T @ Dt, Zt.T @ Yt)
    e = Yt - Dt @ theta
    V = iv_sandwich(Zt, Dt, e, groups)
    se = np.sqrt(np.clip(np.diag(V), 0, None))

    # F PARCIAL de cada instrumento dado el otro (robusto por cluster si
    # groups). Mide la fuerza especifica del instrumento que identifica cada
    # parametro: el de X*I+ (identifica beta1) y el del regimen (beta0).
    # Un F conjunto sobre ambos instrumentos quedaria dominado por el del
    # regimen, que no se debilita en el escenario 'weak'.
    def partial_F(dep, j):
        b = np.linalg.lstsq(Zt, dep, rcond=None)[0]
        u = dep - Zt @ b
        Vb = iv_sandwich(Zt, Zt, u, groups)
        return float(b[j] ** 2 / Vb[j, j]) if Vb[j, j] > 0 else np.inf
    firstF = partial_F(Dt[:, 1], 1)       # instrumento de X*I+
    firstF_R = partial_F(Dt[:, 0], 0)     # instrumento del regimen

    ar = (np.nan, np.nan, np.nan)
    if do_ar:
        ar = ar_projection_ci(Zt, Dt, Yt, theta, se, groups)
    return theta[1], se[1], ar, (firstF, firstF_R), diags


# ----------------------------------------------------------------------
# 7. Una replica
# ----------------------------------------------------------------------
def one_rep(args_tuple):
    r, a = args_tuple
    cfg = DGPConfig(a.n_units, a.t_periods, a.rho, a.first_stage,
                    a.strength, a.eta_tv, a.h_sd, a.pi_mult, a.design,
                    seed=a.seed0 + r)
    d = simulate_panel(cfg)
    groups = d["unit"] if a.se == "cluster" else None
    rows = []

    for name, fn in (("OLS", fit_ols), ("FE-OLS", fit_fe_ols),
                     ("2SLS", fit_2sls)):
        b, s = fn(d, groups)
        lo, hi = b - 1.96 * s, b + 1.96 * s
        rows.append(dict(rep=r, estimator=name, beta1=b, se=s,
                         cov_wald=float(lo <= BETA1_TRUE <= hi),
                         len_wald=hi - lo))

    ex = {} if a.extra else None
    b, s, (cov_ar, len_ar, _), (F1, F1R), diags = fit_ddml_siv(
        d, K=a.K, hidden=a.hidden, epochs=a.epochs, seed=a.seed0 + r,
        groups=groups, do_ar=not a.no_ar, instr_on=a.instr_on,
        penalty=a.penalty, extras=ex)
    if ex and a.dev:
        # variantes candidatas (desarrollo, semillas distintas a las de las tablas)
        Z5, Z3 = ex["Zx"], ex["Zx"][:, :3]
        for nm, Zi, al in (("F5-a1", Z5, 1.0), ("F5-a4", Z5, 4.0),
                           ("F5-a10", Z5, 10.0), ("F3-a1", Z3, 1.0),
                           ("F3-a4", Z3, 4.0)):
            bb, ss = kclass_fuller(Zi, ex["Dt"], ex["Yt"], groups, "fuller1", al)
            rows.append(dict(rep=r, estimator="DDML-" + nm, beta1=bb, se=ss,
                             cov_wald=float(abs(bb - BETA1_TRUE) <= 1.96 * ss),
                             len_wald=3.92 * ss))
    elif ex:
        # DDML-F5: 5 instrumentos construidos (cross-fitted) + Fuller(1)
        # DDML-F+: los 5 construidos aumentados con las perturbaciones crudas
        for nm, Zi in (("DDML-F5", ex["Zx"]),
                       ("DDML-F+", np.column_stack([ex["Zx"], ex["Hc"]]))):
            bb, ss = kclass_fuller(Zi, ex["Dt"], ex["Yt"], groups, "fuller1")
            rows.append(dict(rep=r, estimator=nm, beta1=bb, se=ss,
                             cov_wald=float(abs(bb - BETA1_TRUE) <= 1.96 * ss),
                             len_wald=3.92 * ss))
    lo, hi = b - 1.96 * s, b + 1.96 * s
    # diagnosticos de theta solo sobre los folds donde la red fue la elegida
    net_d = [x for x in diags if x["used_net"] > 0.5]

    def avg(key):
        return np.mean([x[key] for x in net_d]) if net_d else np.nan
    rows.append(dict(rep=r, estimator="DDML-SIV", beta1=b, se=s,
                     cov_wald=float(lo <= BETA1_TRUE <= hi), len_wald=hi - lo,
                     cov_ar=cov_ar, len_ar=len_ar, firstF=F1, firstF_R=F1R,
                     theta_norm=avg("theta_norm"),
                     active_frac=avg("active_frac"),
                     ups_mean=avg("ups_mean"),
                     used_net=np.mean([x["used_net"] for x in diags]),
                     hidden=diags[0]["hidden"]))
    return rows


# ----------------------------------------------------------------------
# 8. Resumen
# ----------------------------------------------------------------------
def dedupe(df):
    n0 = len(df)
    df = df.drop_duplicates(subset=["rep", "estimator"], keep="first")
    if len(df) < n0:
        print("AVISO: se eliminaron %d filas duplicadas (dos procesos escribieron "
              "en el mismo CSV)." % (n0 - len(df)), flush=True)
    return df


def summarize(df, n, rho):
    out = []
    for est, g in df.groupby("estimator", sort=False):
        err = g["beta1"] - BETA1_TRUE
        row = dict(n=n, rho=rho, estimator=est, reps=len(g),
                   beta1_mean=g["beta1"].mean(),
                   bias_mean=err.mean(),
                   bias_median=err.median(),
                   rmse=np.sqrt((err ** 2).mean()),
                   mad=np.median(np.abs(err)),
                   emp_se=g["beta1"].std(),
                   cov_wald=g["cov_wald"].mean(),
                   len_wald_med=g["len_wald"].median())
        if est == "DDML-SIV" and "cov_ar" in g and g["cov_ar"].notna().any():
            row.update(cov_ar=g["cov_ar"].mean(),
                       len_ar_med=g["len_ar"].median(),
                       ar_unbounded=np.mean(np.isinf(g["len_ar"])),
                       firstF_med=g["firstF"].median(),
                       firstF_R_med=(g["firstF_R"].median()
                                     if "firstF_R" in g else np.nan))
        out.append(row)
    return pd.DataFrame(out)


def theta_summary(df):
    g = df[df["estimator"] == "DDML-SIV"]
    return dict(hidden=int(g["hidden"].iloc[0]),
                mean_theta_norm=g["theta_norm"].mean(),
                sd_theta_norm=g["theta_norm"].std(),
                mean_active_fraction=g["active_frac"].mean(),
                mean_adaptive_ridge_weight=g["ups_mean"].mean(),
                share_folds_using_network=g["used_net"].mean())


# ----------------------------------------------------------------------
# 9. CLI con checkpointing
# ----------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser(description="Monte Carlo DDML-SIV corregido")
    p.add_argument("--n-units", type=int, default=20)
    p.add_argument("--t-periods", type=int, default=50)
    p.add_argument("--rho", type=float, default=0.9)
    p.add_argument("--first-stage", choices=["linear", "nonlinear"],
                   default="nonlinear")
    p.add_argument("--strength", choices=["strong", "weak"], default="strong")
    p.add_argument("--eta-tv", type=float, default=0.0,
                   help="sd de heterogeneidad AR(1) variable en el tiempo")
    p.add_argument("--h-sd", type=float, default=0.1,
                   help="sd de H* (0.1 = diseno del paper)")
    p.add_argument("--pi-mult", type=float, default=1.0,
                   help="multiplicador de la fuerza base de los instrumentos")
    p.add_argument("--design", choices=["split", "shared"], default="split",
                   help="split: bloques de instrumentos para X y para el regimen")
    p.add_argument("--instr-on", choices=["H", "HW"], default="H",
                   help="H: instrumentos funcion solo de H* (recomendado); HW: de (H*,W)")
    p.add_argument("--penalty", choices=["adaptive", "uniform", "none"],
                   default="adaptive", help="penalizacion del primer paso (Tabla 8)")
    p.add_argument("--extra", action="store_true",
                   help="agrega DDML-F5 y DDML-F+ (k-class Fuller sobreidentificado)")
    p.add_argument("--dev", action="store_true",
                   help="con --extra: variantes candidatas (alpha de Fuller, L=3) para desarrollo")
    p.add_argument("--reps", type=int, default=150)
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--hidden", type=int, default=0, help="0 = automatico n^0.4")
    p.add_argument("--epochs", type=int, default=250)
    p.add_argument("--se", choices=["hc", "cluster"], default="cluster")
    p.add_argument("--no-ar", action="store_true")
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", type=str, default="mc_results.csv")
    return p.parse_args()


def main():
    a = parse()
    n = a.n_units * a.t_periods
    if a.n_units < 2:
        sys.exit("Se necesitan al menos 2 unidades para cross-fitting por unidad.")

    lock = a.out + ".lock"
    if os.path.exists(lock):
        alive = False
        try:
            pid = int(open(lock).read().strip())
            os.kill(pid, 0)
            alive = True
        except PermissionError:
            alive = True           # existe, pero pertenece a otro usuario
        except (ValueError, ProcessLookupError, OSError):
            alive = False          # candado huerfano
        if alive:
            sys.exit("Otro proceso (PID %d) ya esta escribiendo en %s. "
                     "Detenlo o usa otro --out." % (pid, a.out))
    open(lock, "w").write(str(os.getpid()))

    done = set()
    if os.path.exists(a.out):
        prev = pd.read_csv(a.out)
        done = set(prev["rep"].unique())
        print("Reanudando: %d replicas ya en %s" % (len(done), a.out), flush=True)
    todo = [r for r in range(a.reps) if r not in done]

    def write(rows):
        pd.DataFrame(rows).to_csv(a.out, mode="a", index=False,
                                  header=not os.path.exists(a.out))

    tasks = [(r, a) for r in todo]
    if a.jobs > 1:
        from multiprocessing import Pool
        with Pool(a.jobs) as pool:
            for i, rows in enumerate(pool.imap_unordered(one_rep, tasks), 1):
                write(rows)
                print("replica %d/%d lista" % (len(done) + i, a.reps), flush=True)
    else:
        for i, t in enumerate(tasks, 1):
            write(one_rep(t))
            print("replica %d/%d lista" % (len(done) + i, a.reps), flush=True)

    try:
        os.remove(lock)
    except OSError:
        pass
    df = dedupe(pd.read_csv(a.out))
    pd.set_option("display.width", 200)
    print("\n", summarize(df, n, a.rho).to_string(index=False))
    print("\nDiagnosticos de theta (primer paso):")
    for k, v in theta_summary(df).items():
        print("  %s: %s" % (k, v))


if __name__ == "__main__":
    main()
