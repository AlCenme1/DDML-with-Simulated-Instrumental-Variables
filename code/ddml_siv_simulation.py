"""
DDML-SIV: replicacion del modelo estructural y de los tres estimadores
(OLS, 2SLS, DDML-SIV) descritos en el paper de Salinibacter ruber /
regimenes metabolicos endogenos.

Incluye, a peticion explicita, diagnosticos del vector de parametros
theta de la red ReLU del programa ERM (Ec. eq:ERM), que el paper
actualmente NO reporta en ninguna parte de la seccion de resultados:
norma de theta, fraccion de parametros "activos" bajo la penalizacion
Ridge adaptativa, y la trayectoria de la funcion de perdida durante el
entrenamiento.

Nota de notacion: el paper reutiliza el simbolo theta para tres objetos
distintos (precio sombra theta_{m,it}, propension de regimen theta_it,
y el vector de pesos de la red theta en la Ec. ERM). Aqui, para evitar
esa colision, el vector de pesos de la red se llama explicitamente
`theta_net` en el codigo y `THETA_NET` en los diagnosticos impresos.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import skewnorm
from dataclasses import dataclass
from typing import Literal

# ----------------------------------------------------------------------
# 1. Constantes de calibracion (Seccion "Kinetic calibration")
# ----------------------------------------------------------------------
MU_MAX = 0.0398          # h^-1
K_CAP = 0.2008           # OD600 (no usado directamente en el DGP reducido)
LAMBDA_LAG = 21.1        # h
X0 = 0.01                # OD600
ETA_ALPHA, ETA_XI, ETA_OMEGA = -0.52, 1.0, 0.1862   # eta_i ~ SkewNormal

BETA0_TRUE = 0.5
BETA1_TRUE = 1.0
BETA2_TRUE = 0.2
SIGMA_V = 0.1

Q_INSTR = 12     # numero de instrumentos simulados (Tabla instrumentos)
P_CONTR = 5      # numero de controles exogenos W

KAPPA0, KAPPA_ETA, KAPPA_H = -0.5, 0.8, 0.3


# ----------------------------------------------------------------------
# 2. Proceso generador de datos (Seccion "Generative design")
# ----------------------------------------------------------------------
@dataclass
class DGPConfig:
    n_units: int
    t_periods: int
    rho: float
    pi_strength: float
    first_stage: Literal["linear", "nonlinear"] = "linear"
    seed: int | None = None


def simulate_panel(cfg: DGPConfig) -> dict:
    rng = np.random.default_rng(cfg.seed)
    N, T = cfg.n_units, cfg.t_periods
    n = N * T

    eta_i = skewnorm.rvs(ETA_ALPHA, loc=ETA_XI, scale=ETA_OMEGA,
                          size=N, random_state=rng)
    eta = np.repeat(eta_i, T)

    # instrumentos simulados H* (ya como desviaciones estandarizadas)
    H = rng.normal(0.0, 0.1, size=(n, Q_INSTR))

    # controles exogenos W (cinco componentes, Seccion correspondiente)
    W1 = rng.uniform(-0.15, 0.15, n)
    W2 = rng.binomial(1, 0.5, n).astype(float)
    W3 = rng.normal(0, 0.03, n)
    W4 = np.repeat(rng.normal(0, 0.05, N), T)
    t_idx = np.tile(np.arange(T), N).astype(float)
    W5 = (t_idx - t_idx.mean()) / t_idx.std()
    W = np.column_stack([W1, W2, W3, W4, W5])
    W = (W - W.mean(0)) / W.std(0)

    # regimen metabolico: propension latente (aqui renombrada Theta_it
    # en los comentarios para no colisionar con theta_net de la red)
    kappa_H_vec = np.full(Q_INSTR, KAPPA_H)
    Theta_it = KAPPA0 + H @ kappa_H_vec + KAPPA_ETA * eta + \
        rng.logistic(0, 1, n)
    I_plus = (Theta_it > 0).astype(float)
    I_zero = 1.0 - I_plus

    # regresor generado X_it
    pi_vec = np.full(Q_INSTR, cfg.pi_strength)
    gamma_vec = np.full(P_CONTR, cfg.pi_strength)
    if cfg.first_stage == "linear":
        mu_it = MU_MAX * eta * np.exp(H @ pi_vec + W @ gamma_vec)
    else:
        pi1 = np.full(Q_INSTR, 0.3)
        pi2 = np.full(Q_INSTR, 0.1)
        mu_it = MU_MAX * eta * (1.0 + np.tanh(H @ pi1) * np.exp(H @ pi2)) \
            * np.exp(W @ gamma_vec)
    X_it = mu_it

    # ecuacion estructural con endogeneidad g(eta)
    g_eta = cfg.rho * (eta - eta.mean())
    upsilon = rng.normal(0, SIGMA_V, n)
    beta2_vec = np.full(P_CONTR, BETA2_TRUE)
    Y = BETA0_TRUE * I_zero + BETA1_TRUE * X_it * I_plus \
        + W @ beta2_vec + g_eta + upsilon

    return dict(Y=Y, X=X_it, H=H, W=W, I_plus=I_plus, I_zero=I_zero, eta=eta)


# ----------------------------------------------------------------------
# 3. OLS (ignora la endogeneidad)
# ----------------------------------------------------------------------
def fit_ols(data: dict):
    XI = data["X"] * data["I_plus"]
    Z = np.column_stack([data["I_zero"], XI, data["W"]])
    beta, *_ = np.linalg.lstsq(Z, data["Y"], rcond=None)
    resid = data["Y"] - Z @ beta
    n, k = Z.shape
    sigma2 = resid @ resid / (n - k)
    cov = sigma2 * np.linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(cov))
    return beta[1], se[1]


# ----------------------------------------------------------------------
# 4. 2SLS con H* (y W) como instrumentos excluidos
# ----------------------------------------------------------------------
def fit_2sls(data: dict):
    XI = data["X"] * data["I_plus"]
    Z = np.column_stack([data["I_zero"], XI, data["W"]])
    Instr = np.column_stack([data["I_zero"], data["H"], data["W"]])
    proj, *_ = np.linalg.lstsq(Instr, XI, rcond=None)
    XI_hat = Instr @ proj
    Z_hat = np.column_stack([data["I_zero"], XI_hat, data["W"]])
    beta, *_ = np.linalg.lstsq(Z_hat, data["Y"], rcond=None)
    resid = data["Y"] - Z @ beta
    n, k = Z.shape
    sigma2 = resid @ resid / (n - k)
    cov = sigma2 * np.linalg.inv(Z_hat.T @ Z_hat)
    se = np.sqrt(np.diag(cov))
    return beta[1], se[1]


# ----------------------------------------------------------------------
# 5. Red ReLU de una capa oculta, backprop manual + Ridge adaptativa
#    (Ec. eq:ERM). Aqui theta_net = (W1, b1, W2, b2), explicito.
# ----------------------------------------------------------------------
class ShallowReLUNet:
    def __init__(self, in_dim: int, hidden: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        # inicializacion He, como en el paper (He2015)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden))
        self.b1 = np.zeros(hidden)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden), size=(hidden, 1))
        self.b2 = np.zeros(1)
        # buffers de Adam (momentos de 1er y 2do orden)
        n_params = in_dim * hidden + hidden + hidden + 1
        self._adam_m = np.zeros(n_params)
        self._adam_v = np.zeros(n_params)
        self._adam_t = 0

    def forward(self, J: np.ndarray):
        Z1 = J @ self.W1 + self.b1          # (n, hidden)
        A1 = np.maximum(Z1, 0.0)            # ReLU
        pred = (A1 @ self.W2 + self.b2).ravel()
        cache = (J, Z1, A1)
        return pred, cache

    def param_vector(self) -> np.ndarray:
        return np.concatenate([self.W1.ravel(), self.b1.ravel(),
                                self.W2.ravel(), self.b2.ravel()])

    def per_sample_param_grads(self, cache):
        """
        Gradiente EXACTO de pred_i respecto de cada parametro theta_j,
        para cada muestra i (matriz n x n_params). Se usa para construir
        gamma_j y Gamma_j de la penalizacion Ridge adaptativa sin caja
        negra de autodiff.
        """
        J, Z1, A1 = cache
        n, hidden = A1.shape
        d = J.shape[1]
        active = (Z1 > 0).astype(float)     # mascara ReLU (n, hidden)

        # dpred/dW2[m]  = A1[:, m]
        dW2 = A1                                              # (n, hidden)
        # dpred/db2     = 1
        db2 = np.ones((n, 1))
        # dpred/db1[m]  = W2[m] * active[:, m]
        db1 = active * self.W2.ravel()[None, :]               # (n, hidden)
        # dpred/dW1[k,m]= W2[m] * active[:, m] * J[:, k]
        dW1 = np.einsum("nk,nm->nkm", J, db1).reshape(n, d * hidden)

        grads = np.concatenate([dW1, db1, dW2, db2], axis=1)   # (n, n_params)
        return grads

    def gradient_step(self, J, resid, lr, upsilon_j, clip_fn=None,
                       beta1=0.9, beta2=0.999, eps=1e-8):
        """Un paso de Adam sobre MSE + Ridge adaptativa (theta_net)."""
        n = J.shape[0]
        pred, cache = self.forward(J)
        grads = self.per_sample_param_grads(cache)             # (n, p)
        # gradiente de la perdida de datos: -2/n * sum_i resid_i * grad_i
        data_grad = -2.0 / n * (grads * resid[:, None]).sum(axis=0)

        theta = self.param_vector()
        ridge_grad = 2.0 * upsilon_j * theta

        full_grad = data_grad + ridge_grad
        if clip_fn is not None:
            full_grad = clip_fn(full_grad)

        # --- paso de Adam ---
        self._adam_t += 1
        self._adam_m = beta1 * self._adam_m + (1 - beta1) * full_grad
        self._adam_v = beta2 * self._adam_v + (1 - beta2) * (full_grad ** 2)
        m_hat = self._adam_m / (1 - beta1 ** self._adam_t)
        v_hat = self._adam_v / (1 - beta2 ** self._adam_t)
        theta_new = theta - lr * m_hat / (np.sqrt(v_hat) + eps)

        self._set_params(theta_new)
        return pred

    def _set_params(self, theta: np.ndarray):
        d, hidden = self.W1.shape
        i = 0
        self.W1 = theta[i:i + d * hidden].reshape(d, hidden); i += d * hidden
        self.b1 = theta[i:i + hidden]; i += hidden
        self.W2 = theta[i:i + hidden].reshape(hidden, 1); i += hidden
        self.b2 = theta[i:i + 1]


def fit_first_stage_adaptive_ridge(Jtr, Xtr, hidden=16, epochs=200,
                                    lr=1e-2, c_lambda=1.1, alpha=0.05,
                                    pilot_frac=0.3, seed=0,
                                    grad_clip=10.0, upsilon_cap=50.0):
    """
    Ajuste del primer paso (Ec. eq:ERM) con penalizacion Ridge adaptativa
    Upsilon = diag(gamma_j / Gamma_j).

    Esquema de dos etapas:
      (1) Ajuste piloto (sin penalizar) en una submuestra separada de la
          muestra de entrenamiento, para obtener un proxy estable de
          gamma_j (numerador poblacional).
      (2) Ajuste principal en el resto de los datos, recalculando
          Gamma_j (version empirica, con los parametros ACTUALES) en
          cada epoca -- un esquema tipo IRLS.

    Devuelve la red ajustada y un diccionario de diagnosticos de
    theta_net, que el paper no reporta actualmente.
    """
    n, d = Jtr.shape
    n_pilot = max(20, int(pilot_frac * n))
    idx = np.random.default_rng(seed).permutation(n)
    pilot_idx, main_idx = idx[:n_pilot], idx[n_pilot:]
    n_k = len(main_idx)

    # estandarizar el objetivo: X_it esta en escala ~1e-2 (tasa de
    # crecimiento), mientras J (H*, W) esta en escala O(0.1-1); sin
    # esto la inicializacion He y el paso de descenso quedan mal
    # calibrados y el termino Ridge adaptativo puede explotar.
    x_mean, x_std = Xtr.mean(), Xtr.std() + 1e-12
    Xtr_std = (Xtr - x_mean) / x_std

    net = ShallowReLUNet(d, hidden, seed=seed)

    def clip(g, c=grad_clip):
        norm = np.linalg.norm(g)
        return g if norm <= c else g * (c / norm)

    # ---- (1) ajuste piloto, sin penalizacion ----
    for _ in range(epochs // 2):
        pred_p, cache_p = net.forward(Jtr[pilot_idx])
        resid_p = Xtr_std[pilot_idx] - pred_p
        net.gradient_step(Jtr[pilot_idx], resid_p, lr, upsilon_j=0.0,
                           clip_fn=clip)

    pred_p, cache_p = net.forward(Jtr[pilot_idx])
    xi_pilot = Xtr_std[pilot_idx] - pred_p
    grads_pilot = net.per_sample_param_grads(cache_p)
    # gamma_j = E[(d_theta_j F)^2 * xi^2], estimado en la submuestra piloto
    gamma_j = (grads_pilot ** 2 * (xi_pilot ** 2)[:, None]).mean(axis=0)

    # ---- (2) ajuste principal con Ridge adaptativa (IRLS) ----
    lam_n = c_lambda * np.sqrt(n_k) * np.sqrt(
        max(np.log(2 * hidden ** 2 / (np.pi * alpha ** 2)), 1e-6))
    loss_history = []

    for epoch in range(epochs):
        pred_m, cache_m = net.forward(Jtr[main_idx])
        resid_m = Xtr_std[main_idx] - pred_m
        grads_m = net.per_sample_param_grads(cache_m)
        Gamma_j = (grads_m ** 2 * (resid_m ** 2)[:, None]).mean(axis=0) + 1e-6
        upsilon_j = np.clip((lam_n / n_k) * (gamma_j / Gamma_j),
                             0.0, upsilon_cap)

        net.gradient_step(Jtr[main_idx], resid_m, lr, upsilon_j,
                           clip_fn=clip)
        loss_history.append(float((resid_m ** 2).mean()))

    theta_net = net.param_vector()
    diagnostics = dict(
        theta_net=theta_net,
        theta_norm=float(np.linalg.norm(theta_net)),
        n_active=int(np.sum(np.abs(theta_net) > 1e-3)),
        n_params=theta_net.size,
        lambda_n=float(lam_n),
        final_train_loss=loss_history[-1],
        loss_history=loss_history,
        upsilon_mean=float(upsilon_j.mean()),
        upsilon_range=(float(upsilon_j.min()), float(upsilon_j.max())),
        x_mean=float(x_mean),
        x_std=float(x_std),
    )
    return net, diagnostics


# ----------------------------------------------------------------------
# 6. DDML-SIV: cross-fitting de K folds + segunda etapa cerrada
# ----------------------------------------------------------------------
def fit_ddml_siv(data: dict, K=5, hidden=16, epochs=200, seed=0):
    n = len(data["Y"])
    rng = np.random.default_rng(seed)
    folds = rng.permutation(n) % K

    J = np.column_stack([data["H"], data["W"]])
    Xtreat = data["X"] * data["I_plus"]

    H_hat = np.zeros(n)
    diagnostics_per_fold = []

    for k in range(K):
        test_idx = np.where(folds == k)[0]
        train_idx = np.where(folds != k)[0]
        net, diag = fit_first_stage_adaptive_ridge(
            J[train_idx], Xtreat[train_idx], hidden=hidden,
            epochs=epochs, seed=seed + k)
        pred_test_std, _ = net.forward(J[test_idx])
        # deshacer la estandarizacion aplicada al objetivo en el ajuste
        H_hat[test_idx] = pred_test_std * diag["x_std"] + diag["x_mean"]
        diagnostics_per_fold.append(diag)

    # proyeccion Pi(H*): OLS de H_hat sobre sigma(H*)
    Instr = np.column_stack([np.ones(n), data["H"]])
    proj, *_ = np.linalg.lstsq(Instr, H_hat, rcond=None)
    Pi_hat = Instr @ proj
    resid_h = H_hat - Pi_hat

    XI = Xtreat
    Z = np.column_stack([data["I_zero"], XI, data["W"]])
    Instr_full = np.column_stack([data["I_zero"], resid_h, data["W"]])

    A = Instr_full.T @ Z
    b = Instr_full.T @ data["Y"]
    beta_hat = np.linalg.solve(A, b)

    resid_y = data["Y"] - Z @ beta_hat
    meat = (Instr_full * resid_y[:, None]).T @ (Instr_full * resid_y[:, None])
    A_inv = np.linalg.inv(A)
    V = A_inv @ meat @ A_inv.T
    se_beta1 = np.sqrt(V[1, 1])

    return beta_hat[1], se_beta1, diagnostics_per_fold


# ----------------------------------------------------------------------
# 7. Motor Monte Carlo
# ----------------------------------------------------------------------
def run_monte_carlo(n_units, t_periods, rho, first_stage, strength,
                     n_reps=30, K=5, hidden=16, epochs=150, seed0=0):
    n = n_units * t_periods
    pi_strength = 0.5 if strength == "strong" else 0.5 / np.sqrt(n)
    rows = []
    theta_norms, active_fracs, upsilon_means = [], [], []

    for r in range(n_reps):
        cfg = DGPConfig(n_units, t_periods, rho, pi_strength,
                         first_stage, seed=seed0 + r)
        data = simulate_panel(cfg)

        b_ols, se_ols = fit_ols(data)
        b_2sls, se_2sls = fit_2sls(data)
        b_ddml, se_ddml, diags = fit_ddml_siv(
            data, K=K, hidden=hidden, epochs=epochs, seed=seed0 + r)

        for est, b, se in [("OLS", b_ols, se_ols),
                            ("2SLS", b_2sls, se_2sls),
                            ("DDML-SIV", b_ddml, se_ddml)]:
            ci_low, ci_high = b - 1.96 * se, b + 1.96 * se
            rows.append(dict(n=n, rho=rho, estimator=est, beta1_hat=b,
                              bias=b - BETA1_TRUE,
                              covered=(ci_low <= BETA1_TRUE <= ci_high),
                              length_ci=ci_high - ci_low))

        theta_norms.append(np.mean([d["theta_norm"] for d in diags]))
        active_fracs.append(np.mean([d["n_active"] / d["n_params"]
                                      for d in diags]))
        upsilon_means.append(np.mean([d["upsilon_mean"] for d in diags]))

    df = pd.DataFrame(rows)
    summary = (df.groupby(["n", "rho", "estimator"])
                 .agg(beta1_hat=("beta1_hat", "mean"),
                      bias=("bias", "mean"),
                      rmse=("bias", lambda x: np.sqrt((x ** 2).mean())),
                      emp_se=("beta1_hat", "std"),
                      coverage=("covered", "mean"),
                      length_ci=("length_ci", "mean"))
                 .reset_index())

    # ---- diagnosticos de theta_net (lo que el paper no reporta) ----
    theta_report = dict(
        mean_theta_norm=float(np.mean(theta_norms)),
        sd_theta_norm=float(np.std(theta_norms)),
        mean_active_fraction=float(np.mean(active_fracs)),
        mean_adaptive_ridge_weight=float(np.mean(upsilon_means)),
    )
    return summary, theta_report


if __name__ == "__main__":
    summary, theta_report = run_monte_carlo(
        n_units=20, t_periods=50, rho=0.9, first_stage="nonlinear",
        strength="strong", n_reps=30, K=5, hidden=16, epochs=150)

    print(summary.to_string(index=False))
    print("\nDiagnosticos de theta_net (red del primer stage), "
          "promediados sobre folds y replicaciones:")
    for k, v in theta_report.items():
        print(f"  {k}: {v:.4f}")
