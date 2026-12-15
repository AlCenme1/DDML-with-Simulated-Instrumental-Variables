"""Primera etapa de DDML-SIV (Ec. ERM del manuscrito) sin matrices n x p.

Reproduce exactamente `Major_v2.fit_first_stage` (misma red ReLU de una capa
oculta, mismo piloto, misma penalizacion Ridge adaptativa con Gamma_j
recalculado en cada epoca, mismo early stopping y misma alternativa lineal),
pero calcula el gradiente y las cantidades
    gamma_j, Gamma_j = media_i [ (d F / d theta_j)^2 * residuo_i^2 ]
con productos matriciales, sin construir la matriz de gradientes por
observacion. Mismos numeros hasta el redondeo; unas 4 veces mas rapido.
"""
import numpy as np

import Major_v2 as M


class FastNet(M.ShallowReLUNet):
    def grad_and_gamma(self, J, y):
        """Gradiente de la perdida cuadratica media y media de G^2 r^2."""
        pred, (J_, Z1, A1) = self.forward(J)
        r = y - pred
        n = len(y)
        db1 = (Z1 > 0) * self.W2.ravel()[None, :]          # n x h
        dr = db1 * r[:, None]
        g = np.concatenate([
            (J_.T @ dr).ravel(), dr.sum(0), A1.T @ r, [r.sum()]]) * (-2.0 / n)
        r2 = r ** 2
        d2 = db1 ** 2 * r2[:, None]
        gam = np.concatenate([
            ((J_ ** 2).T @ d2).ravel(), d2.sum(0), (A1 ** 2).T @ r2,
            [r2.sum()]]) / n
        return g, gam, pred

    def adam_grad(self, grad, lr, ups, clip=10.0, b1=0.9, b2=0.999, eps=1e-8):
        th = self.param_vector()
        grad = grad + 2.0 * ups * th
        nrm = np.linalg.norm(grad)
        if nrm > clip:
            grad *= clip / nrm
        self._t += 1
        self._m = b1 * self._m + (1 - b1) * grad
        self._v = b2 * self._v + (1 - b2) * grad ** 2
        mh = self._m / (1 - b1 ** self._t)
        vh = self._v / (1 - b2 ** self._t)
        self.set_params(th - lr * mh / (np.sqrt(vh) + eps))


def fit_first_stage(Jtr, Xtr, hidden=0, epochs=250, lr=1e-2, c_lambda=1.1,
                    alpha=0.05, pilot_frac=0.3, val_frac=0.15, seed=0,
                    ups_cap=50.0, penalty="adaptive"):
    n, d = Jtr.shape
    if hidden <= 0:
        hidden = M.auto_width(n)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_pilot = max(20, int(pilot_frac * n))
    pilot, rest = idx[:n_pilot], idx[n_pilot:]
    n_val = max(10, int(val_frac * len(rest)))
    val, main = rest[:n_val], rest[n_val:]
    n_k = len(main)

    xm, xs = Xtr.mean(), Xtr.std() + 1e-12
    y = (Xtr - xm) / xs
    net = FastNet(d, hidden, seed=seed)
    Jp, yp, Jm, ym, Jv, yv = (Jtr[pilot], y[pilot], Jtr[main], y[main],
                              Jtr[val], y[val])

    for _ in range(max(1, epochs // 2)):
        g, _, _ = net.grad_and_gamma(Jp, yp)
        net.adam_grad(g, lr, 0.0)
    _, gamma_j, _ = net.grad_and_gamma(Jp, yp)

    lam_n = c_lambda * np.sqrt(n_k) * np.sqrt(
        max(np.log(2 * hidden ** 2 / (np.pi * alpha ** 2)), 1e-6))
    best_val, best_th, ups = np.inf, net.param_vector(), np.zeros(1)
    for _ in range(epochs):
        g, Gamma_j, _ = net.grad_and_gamma(Jm, ym)
        Gamma_j = Gamma_j + 1e-6
        if penalty == "adaptive":
            ups = np.clip((lam_n / n_k) * (gamma_j / Gamma_j), 0.0, ups_cap)
        elif penalty == "uniform":
            ups = np.full_like(gamma_j, lam_n / n_k)
        else:
            ups = np.zeros_like(gamma_j)
        net.adam_grad(g, lr, ups)
        vloss = np.mean((yv - net.forward(Jv)[0]) ** 2)
        if vloss < best_val:
            best_val, best_th = vloss, net.param_vector()
    net.set_params(best_th)

    tr_lin = np.concatenate([pilot, main])
    Jl_all = np.column_stack([np.ones(n), Jtr])
    lin_val = M.ridge_fit_predict(Jl_all[tr_lin], y[tr_lin], Jl_all[val],
                                  ridge=1e-4)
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
