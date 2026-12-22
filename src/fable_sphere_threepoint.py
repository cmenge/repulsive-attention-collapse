#!/usr/bin/env python3
"""Three-point certificates on spheres S^{d-1}, d >= 3, for the self-attention model with repulsive score.

Model (V = I, M = -I, beta >= 0): clusters x_1..x_K on S^{d-1}, weights w_i > 0, t_ij = <x_i, x_j>,
    x_i' = (1/W0) P_i sum_j w_j exp(-beta t_ij) x_j,   P_i = I - x_i x_i^T          (USA; SA has the same equilibria).
Energy Hessian form Q_X, translation trace S_tr = sum_u Q_X(P e_u) = sum_ij W_ij F_{d,beta}(t_ij).

The method (three-point certificates: add a multiple of the stationarity equations to a stability test and
check one inequality on triples) is the method of A. Dunkley for the circle,
https://github.com/adriandunkley/Attention-Sync-Threshold-Lean (2026-12-06). This program applies it to spheres.

Notation of the certificate function. For a triple with Gram entries (a, b, c) = (t_12, t_13, t_23):
    P(a, b, c) = h(a) B(a; b, c) + h(b) B(b; a, c) + h(c) B(c; a, b),      h(t) = exp(-beta t),
    B(x; y, z) = 2 F_d(x) + 2 cw q(x; y, z) + K(y) (z - x y) + K(z) (y - x z),    K(t) = k0 + k1 t,
    q(x; y, z) = (1/2) [beta (1-x)^2 (y+z)^2 - 2 (1-x) + (y^2+z^2)(2-x) - 2 x y z].
At an equilibrium:  6 [ W0 S_tr + cw sum_k w_k Q_X(P x_k) ] = sum_{i,j,k} w_i w_j w_k P(t_ij, t_ik, t_jk).
  cw = 0, K = -1           : plain translation trace, proof by hand for 0 <= beta <= d - 2  (Theorem A).
  cw = c*(d), K = K_d      : weighted translation trace tr(Q (W0 I + c* Sigma_w)), certified with Arb for
                             d - 2 <= beta <= beta_c(d) = d(d-1)/(d+1), one d at a time           (Theorem B).

Subcommands:
  check      formulas and identities at random configurations and at equilibria found by Newton's method
  symbolic   exact algebra (sympy): hand-proof decomposition, conditions at (1,1,1) and (0,0,0), tight points
  lp         linear programs on grids: plain three-point certificate and weighted-trace certificate
  planar     sanity check for d = 2 on planar triples (circle threshold 2/3)
  certify    certified verification with Arb ball arithmetic (python-flint); options --controls, --leaves-dir DIR.
             For each d: Step 0 in exact arithmetic on the code of P_val and P_all; Steps V, T, E; bulk search;
             audit of the list of closed boxes (leaves) that proves the cover and tests each closing rule again.
  controls   controls C0 to C8 of the verifier (also with 'certify --controls')
  audit      audit of leaf files that 'certify --leaves-dir' wrote (option --leaves-file F ...)
  search     search for equilibria in (d-2, beta_c) and test of their instability (numerical)
  fourpoint  small four-point LP probe for d = 3 (numerical)
  larged     multi-start maximization of the certificate function for d up to 200 (numerical)
  all        check, symbolic, lp, planar, certify (d = 3..8) with controls, search, fourpoint, larged

The subcommands "certify", "controls" and "audit" need python-flint (Arb); "certify" needs sympy too.
The other subcommands need numpy, scipy, sympy.

Deterministic (fixed seeds). Numerical output of "lp", "planar", "search", "fourpoint" is observation, not proof.
"""
import argparse
import hashlib
import itertools
import math
import os
import sys
import time
from fractions import Fraction

import numpy as np

# =====================================================================================================
# Part 1. Floating-point formulas
# =====================================================================================================

def F_d(t, d, beta):
    """F_{d,beta}(t) = (1 - t) [beta (1 - t^2) - (d - 2 - t)]"""
    return (1 - t) * (beta * (1 - t * t) - (d - 2 - t))


def family_float(d):
    """Parameters (c*, k0, k1) of the weighted-trace certificate, as floats."""
    c = d * (3 * d - 1) / ((d - 1) * (d * d + 2 * d - 1))
    k1 = -(3 * d - 1) / (d + 1) * (2 * d / (d - 1) + c)
    k0 = -c * (d - 2) + k1 / d
    return c, k0, k1


def q_dens(x, y, z, beta):
    return 0.5 * (beta * (1 - x) ** 2 * (y + z) ** 2 - 2 * (1 - x) + (y * y + z * z) * (2 - x) - 2 * x * y * z)


def P_float(a, b, c, d, beta, cw, Kf):
    """Certificate function for a general kernel Kf (numpy)."""
    h = lambda t: np.exp(-beta * t)
    Bf = lambda x, y, z: 2 * F_d(x, d, beta) + 2 * cw * q_dens(x, y, z, beta) + Kf(y) * (z - x * y) + Kf(z) * (y - x * z)
    return h(a) * Bf(a, b, c) + h(b) * Bf(b, a, c) + h(c) * Bf(c, a, b)


def rand_sphere(rng, K, d):
    X = rng.normal(size=(K, d))
    return X / np.linalg.norm(X, axis=1)[:, None]


def hess_form(X, w, beta, V):
    """Q_X(v), formula of the Track 1 paper (proof of Lemma 'gradient', part 2)."""
    T = X @ X.T
    W = np.outer(w, w) * np.exp(-beta * T)
    VX = V @ X.T
    n2 = np.sum(V * V, axis=1)
    return 0.5 * np.sum(W * (beta * (VX + VX.T) ** 2 - 2 * (V @ V.T) + (n2[:, None] + n2[None, :]) * T))


def energy(X, w, beta):
    T = X @ X.T
    return np.sum(np.outer(w, w) * (np.exp(-beta * T) - 1)) / (2 * beta)


def trans_matrix(X, w, beta):
    """d x d matrix Qm with u^T Qm u = Q_X(P u)."""
    K, d = X.shape
    T = X @ X.T
    W = np.outer(w, w) * np.exp(-beta * T)
    S = X[:, None, :] + X[None, :, :]
    Qm = 0.5 * beta * np.einsum('ij,iju,ijv->uv', W * (1 - T) ** 2, S, S)
    Qm -= np.sum(W * (1 - T)) * np.eye(d)
    Qm += np.einsum('i,iu,iv->uv', np.sum(W * (2 - T), axis=1), X, X)
    Qm -= np.einsum('ij,iu,jv->uv', W * T, X, X)
    return Qm


def full_hessian_min(X, w, beta):
    """Smallest eigenvalue of the Riemannian Hessian of the cluster energy (tangent coordinates)."""
    K, d = X.shape
    T = X @ X.T
    W = np.outer(w, w) * np.exp(-beta * T)
    np.fill_diagonal(W, 0.0)
    M = np.zeros((K * d, K * d))
    for i in range(K):
        M[i * d:(i + 1) * d, i * d:(i + 1) * d] = beta * np.einsum('j,ju,jv->uv', W[i], X, X) + np.sum(W[i] * T[i]) * np.eye(d)
        for j in range(K):
            if j != i:
                M[i * d:(i + 1) * d, j * d:(j + 1) * d] = W[i, j] * (beta * np.outer(X[j], X[i]) - np.eye(d))
    E = np.zeros((K * d, K * (d - 1)))
    for i in range(K):
        Qf, _ = np.linalg.qr(np.c_[X[i], np.eye(d)])
        E[i * d:(i + 1) * d, i * (d - 1):(i + 1) * (d - 1)] = Qf[:, 1:d]
    H = E.T @ M @ E
    return np.linalg.eigvalsh(0.5 * (H + H.T))[0]


def newton_equilibrium(X, w, beta, iters=80, tol=1e-13):
    """Newton's method for sum_{j != i} w_j h(t_ij) x_j = lam_i x_i, |x_i| = 1 (least-squares steps)."""
    K, d = X.shape
    lam = None
    for _ in range(iters):
        T = X @ X.T
        Hm = np.exp(-beta * T) * w[None, :]
        np.fill_diagonal(Hm, 0.0)
        Y = Hm @ X
        if lam is None:
            lam = np.sum(Y * X, axis=1)
        R = Y - lam[:, None] * X
        cons = np.sum(X * X, axis=1) - 1
        res = np.sqrt(np.sum(R * R) + np.sum(cons * cons))
        if res < tol * w.sum():
            break
        J = np.zeros((K * d + K, K * d + K))
        for i in range(K):
            J[i * d:(i + 1) * d, i * d:(i + 1) * d] = -beta * np.einsum('j,ju,jv->uv', Hm[i], X, X) - lam[i] * np.eye(d)
            for j in range(K):
                if j != i:
                    J[i * d:(i + 1) * d, j * d:(j + 1) * d] = Hm[i, j] * (np.eye(d) - beta * np.outer(X[j], X[i]))
            J[i * d:(i + 1) * d, K * d + i] = -X[i]
            J[K * d + i, i * d:(i + 1) * d] = 2 * X[i]
        step = np.linalg.lstsq(J, -np.r_[R.ravel(), cons], rcond=1e-11)[0]
        dX = step[:K * d].reshape(K, d)
        sn = np.linalg.norm(dX)
        sc = min(1.0, 0.5 / sn) if sn > 0 else 1.0
        X = X + sc * dX
        lam = lam + sc * step[K * d:]
        X = X / np.linalg.norm(X, axis=1)[:, None]
    T = X @ X.T
    Hm = np.exp(-beta * T) * w[None, :]
    Y = Hm @ X
    G = Y - np.sum(Y * X, axis=1)[:, None] * X
    return X, np.linalg.norm(G) / w.sum()


def find_equilibria(rng, d, K, beta_range, count, max_tries, weights="mixed"):
    """Non-collapsed equilibria with pairwise distinct clusters, found from random starts."""
    out = []
    tries = 0
    while len(out) < count and tries < max_tries:
        tries += 1
        beta = float(rng.uniform(*beta_range))
        if weights == "mixed" and rng.uniform() < 0.5:
            w = np.exp(rng.uniform(-3, 3, size=K))
        else:
            w = rng.uniform(0.3, 2.0, size=K)
        X, res = newton_equilibrium(rand_sphere(rng, K, d), w, beta)
        if not np.isfinite(res) or res > 1e-12:
            continue
        T = X @ X.T
        if T[~np.eye(K, dtype=bool)].max() > 1 - 1e-6:
            continue
        out.append((X, w, beta, res))
    return out, tries


# =====================================================================================================
# Part 2. Subcommand "check"
# =====================================================================================================

def cmd_check(args):
    rng = np.random.default_rng(20261222)
    print("== check: formulas at random configurations ==")
    worst = 0.0
    for _ in range(200):
        d = int(rng.integers(2, 7)); K = int(rng.integers(2, 9)); beta = float(rng.uniform(-1, 4))
        if abs(beta) < 1e-3:
            beta = 0.3
        X = rand_sphere(rng, K, d); w = rng.uniform(0.2, 2.0, size=K)
        direct = 0.0
        for u in range(d):
            e = np.zeros(d); e[u] = 1
            direct += hess_form(X, w, beta, e[None, :] - (X @ e)[:, None] * X)
        T = X @ X.T
        pair = np.sum(np.outer(w, w) * np.exp(-beta * T) * F_d(T, d, beta))
        worst = max(worst, abs(direct - pair) / (1 + abs(direct)), abs(np.trace(trans_matrix(X, w, beta)) - pair) / (1 + abs(pair)))
    print(f"  S_tr: Hessian form summed over P e_u, pair formula, trace of the d x d matrix: max rel. difference {worst:.2e}")
    worst = 0.0
    for _ in range(50):
        d = int(rng.integers(2, 6)); K = int(rng.integers(2, 7)); beta = float(rng.uniform(0.2, 3))
        X = rand_sphere(rng, K, d); w = rng.uniform(0.2, 2.0, size=K)
        V = rng.normal(size=(K, d)); V -= np.sum(V * X, axis=1)[:, None] * X
        n = np.linalg.norm(V, axis=1)[:, None]
        Eg = lambda s: energy(np.cos(n * s) * X + np.sin(n * s) * V / n, w, beta)
        eps = 1e-4
        fd = (Eg(eps) - 2 * Eg(0) + Eg(-eps)) / eps ** 2
        worst = max(worst, abs(hess_form(X, w, beta, V) - fd) / (1 + abs(fd)))
    print(f"  Q_X(v) against the second difference of the energy along geodesics: max rel. difference {worst:.2e}")
    worst = 0.0
    for _ in range(30):
        d = int(rng.integers(2, 6)); K = int(rng.integers(2, 7)); beta = float(rng.uniform(0.1, 3))
        X = rand_sphere(rng, K, d); w = rng.uniform(0.2, 2, size=K); T = X @ X.T
        Qm = trans_matrix(X, w, beta)
        for k in range(K):
            direct = hess_form(X, w, beta, X[k][None, :] - T[:, k][:, None] * X)
            worst = max(worst, abs(direct - X[k] @ Qm @ X[k]) / (1 + abs(direct)))
        J = sum(w[k] * X[k] @ Qm @ X[k] for k in range(K))
        www = w[:, None, None] * w[None, :, None] * w[None, None, :]
        A = T[:, :, None]; B = T[:, None, :]; C = T[None, :, :]
        J2 = np.sum(www * np.exp(-beta * A) * q_dens(A, B, C, beta))
        worst = max(worst, abs(J - J2) / (1 + abs(J)))
    print(f"  Q_X(P x_k) = x_k^T Qm x_k and sum_k w_k Q_X(P x_k) = triple sum of h q: max rel. difference {worst:.2e}")

    print("== check: identities at equilibria (Newton's method, random weights) ==")
    kernels = {"1": lambda t: 1 + 0 * t, "t": lambda t: t, "t^3-2t^2": lambda t: t ** 3 - 2 * t ** 2,
               "cos(3t)": lambda t: np.cos(3 * t), "exp(t)/(2+t)": lambda t: np.exp(t) / (2 + t)}
    w_id = w_P = w_L = w_nu = w_ext = 0.0
    max_L1 = -np.inf; max_S = -np.inf; n_eq = 0; max_res = 0.0; n_low = 0
    for d in (3, 4):
        bc = d * (d - 1) / (d + 1)
        cw, k0, k1 = family_float(d)
        for K in range(4, 11):
            eqs, tries = find_equilibria(rng, d, K, (0.05, 1.3 * bc), args.per_case, 60 * args.per_case)
            for X, w, beta, res in eqs:
                n_eq += 1; max_res = max(max_res, res)
                T = X @ X.T; W0 = w.sum()
                W = np.outer(w, w) * np.exp(-beta * T)
                N1 = np.sum(W * (1 - T))
                S = np.sum(W * F_d(T, d, beta))
                www = w[:, None, None] * w[None, :, None] * w[None, None, :]
                A = T[:, :, None] + 0 * T[None, :, :]; B = T[:, None, :] + 0 * T[:, :, None]; C = T[None, :, :] + 0 * T[:, :, None]
                h = np.exp(-beta * T)
                for Kf in kernels.values():
                    KT = Kf(T)
                    core = T[None, :, :] - T[:, :, None] * T[:, None, :]          # t_jk - t_ij t_ik
                    ident = np.einsum('ijk,ik,ij,ijk->', www, KT, h, core)
                    scale = np.einsum('ijk,ik,ij,ijk->', www, np.abs(KT), h, np.abs(core))
                    w_id = max(w_id, abs(ident) / scale)
                    trip = np.sum(www * P_float(A, B, C, d, beta, 0.0, Kf))
                    w_P = max(w_P, abs(6 * W0 * S - trip) / (scale + abs(6 * W0 * S)))
                # lemma: W0 L1 = (1/2) sum www (phi_ij - phi_ik)(t_ij - t_ik), L1 = sum W (1-t) t
                phi = h * (1 - T)
                L1 = np.sum(W * (1 - T) * T)
                rhs = 0.5 * np.sum(www * (phi[:, :, None] - phi[:, None, :]) * (T[:, :, None] - T[:, None, :]))
                w_L = max(w_L, abs(W0 * L1 - rhs) / (W0 * N1))
                w_nu = max(w_nu, np.linalg.norm(np.sum(W * (1 - T), axis=1) @ X) / N1)
                max_L1 = max(max_L1, L1 / N1)
                if beta <= d - 2:
                    n_low += 1; max_S = max(max_S, S / N1)
                # weighted trace identity
                Qm = trans_matrix(X, w, beta)
                trA = W0 * np.trace(Qm) + cw * np.trace(Qm @ ((X.T * w) @ X))
                trip = np.sum(www * P_float(A, B, C, d, beta, cw, lambda t: k0 + k1 * t))
                w_ext = max(w_ext, abs(6 * trA - trip) / (W0 * N1))
    print(f"  equilibria: {n_eq} (d = 3, 4; 4 to 10 clusters; beta in (0.05, 1.3 beta_c)); max residual {max_res:.1e}")
    print(f"  three-point identity sum www K(t_ik) h(t_ij) (t_jk - t_ij t_ik) = 0, five kernels: max |sum| / scale = {w_id:.2e}")
    print(f"  6 W0 S_tr = sum www P (plain trace, five kernels): max rel. difference {w_P:.2e}")
    print(f"  sum_i nu_i x_i = 0: max norm / N1 = {w_nu:.2e}")
    print(f"  Lemma 2 identity W0 L1 = (1/2) sum www (phi_ij - phi_ik)(t_ij - t_ik): max difference / (W0 N1) = {w_L:.2e}")
    print(f"  Lemma 2 sign: max L1 / N1 = {max_L1:+.5f} (must be < 0)")
    print(f"  Theorem A: {n_low} equilibria with beta <= d - 2: max S_tr / N1 = {max_S:+.5f} (must be < 0)")
    print(f"  6 tr(Qm (W0 I + c* Sigma_w)) = sum www P (weighted trace, kernel K_d): max difference / (W0 N1) = {w_ext:.2e}")


# =====================================================================================================
# Part 3. Subcommand "symbolic" (sympy)
# =====================================================================================================

def cmd_symbolic(args):
    import sympy as sp
    a, b, c, be, dd, cw, k0, k1, t = sp.symbols('a b c beta d c_w k0 k1 t', real=True)
    h = lambda x: sp.exp(-be * x)
    F = lambda x: (1 - x) * (be * (1 - x ** 2) - (dd - 2 - x))
    q = lambda x, y, z: sp.Rational(1, 2) * (be * (1 - x) ** 2 * (y + z) ** 2 - 2 * (1 - x) + (y ** 2 + z ** 2) * (2 - x) - 2 * x * y * z)

    def Pgen(Kf, cwv):
        Bf = lambda x, y, z: 2 * F(x) + 2 * cwv * q(x, y, z) + Kf(y) * (z - x * y) + Kf(z) * (y - x * z)
        return h(a) * Bf(a, b, c) + h(b) * Bf(b, a, c) + h(c) * Bf(c, a, b)

    print("== symbolic: Theorem A (kernel K = -1, plain trace) ==")
    P1 = Pgen(lambda x: -1, 0)
    phi = lambda x: h(x) * (1 - x)
    dec = -(2 * (dd - 2 - be) * (phi(a) + phi(b) + phi(c)) + 2 * be * (a ** 2 * phi(a) + b ** 2 * phi(b) + c ** 2 * phi(c))
            + (phi(a) - phi(b)) * (b - a) + (phi(a) - phi(c)) * (c - a) + (phi(b) - phi(c)) * (c - b))
    print("  P = -[2(d-2-beta) sum phi + 2 beta sum a^2 phi(a) + sum_pairs (phi(a)-phi(b))(b-a)]:",
          sp.simplify(sp.expand(P1 - dec)) == 0)
    print("  phi'(t) = -exp(-beta t) (beta (1 - t) + 1):", sp.simplify(sp.diff(phi(t), t) + sp.exp(-be * t) * (be * (1 - t) + 1)) == 0)

    print("== symbolic: plain trace, general kernel K: structure at (1,1,1), on (t,t,1) and at (0,0,0) ==")
    Kf = sp.Function('K')
    Pg = Pgen(lambda x: Kf(x), 0)
    edge = sp.simplify(Pg.subs({a: t, b: t, c: 1}) - 2 * h(t) * (1 - t) * (2 * be * (1 - t ** 2) - 2 * (dd - 2 - t) + Kf(t) * (1 + t)))
    print("  P(t,t,1) = 2 h(t)(1-t)[2 beta(1-t^2) - 2(d-2-t) + K(t)(1+t)]:", edge == 0)
    gV = sp.simplify(sp.diff(Pg, a).subs({a: 1, b: 1, c: 1}).doit() - 2 * sp.exp(-be) * (dd - 3 - Kf(1)))
    print("  dP/da at (1,1,1) = 2 exp(-beta)(d - 3 - K(1)):", gV == 0)
    v0 = sp.simplify(Pg.subs({a: 0, b: 0, c: 0}) - 6 * (be - (dd - 2)))
    print("  P(0,0,0) = 6 (beta - (d - 2)) for each K:", v0 == 0)
    g0 = sp.simplify(sp.diff(Pg, a).subs({a: 0, b: 0, c: 0}).doit().subs(dd, be + 2) - (2 + 2 * Kf(0)))
    print("  at beta = d-2: dP/da (0,0,0) = 2 + 2 K(0):", g0 == 0)
    Haa = sp.simplify(sp.diff(Pg, a, 2).subs({a: 0, b: 0, c: 0}).doit().subs(dd, be + 2) + 4 * (1 + 2 * be))
    K1 = sp.Symbol('K1')
    Hab = sp.diff(Pg, a, b).subs({a: 0, b: 0, c: 0}).doit().subs(dd, be + 2)
    Hab = Hab.subs(sp.Derivative(Kf(a), a).subs(a, 0), K1).subs(sp.Subs(sp.Derivative(Kf(a), a), a, 0), K1)
    Hab = sp.simplify(Hab.replace(lambda e: isinstance(e, sp.Subs), lambda e: K1))
    print("  at beta = d-2: d2P/da2 (0,0,0) = -4(1 + 2 beta):", Haa == 0)
    print("  at beta = d-2: d2P/da db (0,0,0) =", sp.simplify(Hab), " (with K1 = K'(0); equals 2 K1 - 2(1+beta) K(0))")
    print("  so with K(0) = -1 the Hessian eigenvalues are 4(K'(0) - beta) and -2 K'(0) - 6 - 10 beta")

    print("== symbolic: weighted trace, linear kernel: exact tight points at beta_c(d) ==")
    Pl = Pgen(lambda x: k0 + k1 * x, cw)
    R = be * (1 - t ** 2) - (dd - 2) + t + cw * (2 * be * t ** 2 * (1 - t) - 1 + 2 * t ** 2) + (k0 + k1 * t) * t
    RE = 2 * (be * (1 - t ** 2) - (dd - 2) + t) + (1 + t) * (cw * (be * (1 - t ** 2) + t) + k0 + k1 * t)
    print("  P(t,t,t) = 6 h(t)(1-t) R(t):", sp.simplify(Pl.subs({a: t, b: t, c: t}) - 6 * h(t) * (1 - t) * R) == 0)
    print("  P(1,t,t) = 2 h(t)(1-t) R_E(t):", sp.simplify(Pl.subs({a: 1, b: t, c: t}) - 2 * h(t) * (1 - t) * RE) == 0)
    cs = dd * (3 * dd - 1) / ((dd - 1) * (dd ** 2 + 2 * dd - 1))
    k1s = -(3 * dd - 1) / (dd + 1) * (2 * dd / (dd - 1) + cs)
    k0s = -cs * (dd - 2) + k1s / dd
    sub = {cw: cs, k0: k0s, k1: k1s, be: dd * (dd - 1) / (dd + 1)}
    vals = [sp.simplify(e.subs(sub).subs(t, -1 / dd)) for e in (R, sp.diff(R, t), RE, sp.diff(RE, t))]
    print("  for symbolic d, at t0 = -1/d, beta = beta_c: R, R', R_E, R_E' =", vals)
    sol = sp.solve([e.subs(be, dd * (dd - 1) / (dd + 1)).subs(t, -1 / dd) for e in (R, sp.diff(R, t), RE, sp.diff(RE, t))], [cw, k0, k1], dict=True)
    print("  the four conditions have the unique solution (c*, k0, k1):",
          len(sol) == 1 and all(sp.simplify(sol[0][s] - v) == 0 for s, v in ((cw, cs), (k0, k0s), (k1, k1s))))
    for d in args.dims:
        subd = {dd: d}
        csd, k0d, k1d = [sp.nsimplify(e.subs(subd)) for e in (cs, k0s, k1s)]
        Pd = Pl.subs(sub).subs(subd)
        t0 = -sp.Rational(1, d)
        Tp = {a: t0, b: t0, c: t0}; Ep = {a: 1, b: t0, c: t0}
        HT = sp.Matrix(3, 3, lambda i, j: sp.diff(Pd, (a, b, c)[i], (a, b, c)[j]).subs(Tp))
        ev = sorted(set(round(float(sp.re(sp.N(e, 12))), 4) for e in HT.eigenvals().keys()))
        Pa = sp.N(sp.diff(Pd, a).subs(Ep), 8); Pbb = sp.diff(Pd, b, b).subs(Ep); Pbc = sp.diff(Pd, b, c).subs(Ep)
        print(f"  d={d}: beta_c={sp.Rational(d*(d-1), d+1)}, c*={csd}, k0={k0d}, k1={k1d}; Hess(T) eigenvalues {ev}; "
              f"E: P_a={Pa}, P_bb+P_bc={sp.N(Pbb + Pbc, 8)}, -2P_a+(P_bb-P_bc)(1-t0^2)={sp.N(-2 * sp.diff(Pd, a).subs(Ep) + (Pbb - Pbc) * (1 - t0 ** 2), 8)}")


# =====================================================================================================
# Part 4. Subcommands "lp" and "planar"
# =====================================================================================================

def grid_points(N):
    """Chebyshev-Lobatto grid in (a, b, g); c = a b + sqrt((1-a^2)(1-b^2)) g covers the elliptope."""
    g = np.cos(np.arange(N + 1) * np.pi / N)
    A, B, G = np.meshgrid(g, g, g, indexing="ij")
    a = A.ravel(); b = B.ravel(); gg = G.ravel()
    c = np.clip(a * b + np.sqrt(np.clip((1 - a * a) * (1 - b * b), 0, None)) * gg, -1, 1)
    return a, b, c


def lp_three(d, beta, N, Q, weighted, pts=None):
    """max margin m with P + m delta <= 0 on the grid; K = Chebyshev polynomial of degree Q; weight cw >= -1 if weighted."""
    from numpy.polynomial import chebyshev as Ch
    from scipy.optimize import linprog
    a, b, c = grid_points(N) if pts is None else pts
    h = lambda t: np.exp(-beta * t)
    P0 = 2 * (h(a) * F_d(a, d, beta) + h(b) * F_d(b, d, beta) + h(c) * F_d(c, d, beta))
    PJ = 2 * (h(a) * q_dens(a, b, c, beta) + h(b) * q_dens(b, a, c, beta) + h(c) * q_dens(c, a, b, beta))
    cols = []
    for qd in range(Q + 1):
        e = np.zeros(Q + 1); e[qd] = 1.0
        Kq = lambda t, e=e: Ch.chebval(t, e)
        cols.append((Kq(a) * h(b) + Kq(b) * h(a)) * (c - a * b) + (Kq(a) * h(c) + Kq(c) * h(a)) * (b - a * c)
                    + (Kq(b) * h(c) + Kq(c) * h(b)) * (a - b * c))
    dl = (1 - a) + (1 - b) + (1 - c)
    A_ub = np.hstack([np.stack(cols, 1), PJ[:, None], dl[:, None]])
    bounds = [(None, None)] * (Q + 1) + [((-1.0, None) if weighted else (0.0, 0.0))] + [(None, 50.0)]
    res = linprog(np.r_[np.zeros(Q + 2), -1.0], A_ub=A_ub, b_ub=-P0, bounds=bounds, method="highs")
    return (res.x[-1], res.x[Q + 1]) if res.status == 0 else (float("nan"), float("nan"))


def grid_margin(d, beta, cw, Kf, N, pts=None):
    a, b, c = grid_points(N) if pts is None else pts
    P = P_float(a, b, c, d, beta, cw, Kf)
    dl = (1 - a) + (1 - b) + (1 - c)
    ok = dl > 1e-9
    r = P[ok] / dl[ok]
    i = int(np.argmax(r))
    return -r[i], (a[ok][i], b[ok][i], c[ok][i])


def cmd_lp(args):
    N, Q = args.grid, args.degree
    print(f"== lp: plain three-point certificate (translation trace), grid {N + 1}^3, kernel degree {Q} ==")
    print("   margin m: P + m delta <= 0 on the grid, delta = 3 - a - b - c. Bound from the orthonormal triple: m <= 2 (d - 2 - beta).")
    for d in args.dims:
        bmin = 0.5 * (d - 2 + math.sqrt((d - 2) ** 2 - 1))
        row = []
        for beta in (bmin, 0.5 * (bmin + d - 2), d - 2 - 0.02, d - 2, d - 2 + 0.05):
            m, _ = lp_three(d, beta, N, Q, weighted=False)
            mc, pt = grid_margin(d, beta, 0.0, lambda t: -1 + 0 * t, N)
            row.append(f"beta={beta:.4f}: LP {m:+.4f}, K=-1 {mc:+.4f}, bound {2 * (d - 2 - beta):+.4f}")
        print(f"  d={d} (beta_min={bmin:.4f}): " + " | ".join(row))
    print(f"== lp: weighted-trace certificate, grid {N + 1}^3 ==")
    print("   LP over (kernel of degree 1, weight cw >= -1), then the fixed family (c*, K_d) of this program.")
    for d in args.dims:
        bc = d * (d - 1) / (d + 1)
        cw, k0, k1 = family_float(d)
        row = []
        for beta in (d - 2, 0.5 * (d - 2 + bc), bc - 0.02, bc, bc + 0.02):
            m, cv = lp_three(d, beta, N, 1, weighted=True)
            mf, _ = grid_margin(d, beta, cw, lambda t: k0 + k1 * t, N)
            row.append(f"beta={beta:.4f}: LP {m:+.4f} (cw={cv:.3f}), family {mf:+.4f}")
        print(f"  d={d} (beta_c={bc:.4f}, c*={cw:.4f}): " + " | ".join(row))


def cmd_planar(args):
    """d = 2: only planar triples occur (c = cos(th1 - th2)). The plain three-point LP must give the circle threshold 2/3."""
    d = 2
    n = args.planar_grid
    th = (np.arange(n) + 0.5) * 2 * np.pi / n
    T1, T2 = np.meshgrid(th, th, indexing="ij")
    pts = (np.cos(T1).ravel(), np.cos(T2).ravel(), np.cos(T1 - T2).ravel())
    # exact equal triangle and its degenerate triple are added to the constraint set
    tri = (np.r_[pts[0], -0.5, 1.0], np.r_[pts[1], -0.5, -0.5], np.r_[pts[2], -0.5, -0.5])
    print(f"== planar: d = 2, planar triples on a {n} x {n} angle grid plus the triples of the equal triangle ==")
    print("   plain translation trace, polynomial kernel K(t) of degree 8 (this is an odd sine polynomial K(cos x) sin x on the circle):")
    for beta in (0.3, 0.5, 0.6, 0.65, 2 / 3, 0.68, 0.70, 0.80):
        m, _ = lp_three(d, beta, 0, 8, weighted=False, pts=tri)
        print(f"   beta={beta:.4f}: LP margin {m:+.5f}")
    # identity at the equal triangle (3 clusters, equal weights), for each kernel: P(T) + 3 P(E) = 18 psi(-1/2)
    worst = 0.0
    rngp = np.random.default_rng(2)
    for _ in range(20):
        beta = float(rngp.uniform(0.1, 1.2)); co = rngp.normal(size=4)
        Kf = lambda t, co=co: co[0] + co[1] * t + co[2] * t * t + co[3] * t ** 3
        lhs = P_float(-0.5, -0.5, -0.5, 2, beta, 0.0, Kf) + 3 * P_float(1.0, -0.5, -0.5, 2, beta, 0.0, Kf)
        worst = max(worst, abs(lhs - 81 / 4 * math.exp(beta / 2) * (beta - 2 / 3)))
    print(f"   identity P(T) + 3 P(E) = 18 psi(-1/2) = (81/4) exp(beta/2)(beta - 2/3) for 20 random cubic kernels: max deviation {worst:.2e}")
    print("   so no kernel gives P <= 0 on planar triples for beta > 2/3.")
    cw, k0, k1 = family_float(2)
    print(f"   weighted-trace family for d = 2: c*={cw:.5f}, K(t) = {k0:.5f} + {k1:.5f} t (numerical; planar triples, then the full elliptope)")
    for beta in (0.16, 0.2, 0.3, 0.5, 0.6, 2 / 3, 0.68):
        m1, _ = grid_margin(d, beta, cw, lambda t: k0 + k1 * t, 0, pts=tri)
        m2, _ = grid_margin(d, beta, cw, lambda t: k0 + k1 * t, 60)
        print(f"   beta={beta:.4f}: margin on planar triples {m1:+.5f}; on the full elliptope {m2:+.5f}")


# =====================================================================================================
# Part 5. Certified verification with Arb (python-flint)
# =====================================================================================================

class Family:
    """Exact rational parameters of the weighted-trace certificate for dimension d."""

    def __init__(self, d, c=None, k0=None, k1=None):
        from flint import fmpq
        cs = fmpq(d * (3 * d - 1), (d - 1) * (d * d + 2 * d - 1))
        k1s = -fmpq(3 * d - 1, d + 1) * (fmpq(2 * d, d - 1) + cs)
        k0s = -cs * (d - 2) + k1s / d
        self.d = d
        self.c = cs if c is None else c
        self.k0 = k0s if k0 is None else k0
        self.k1 = k1s if k1 is None else k1
        self.bc = fmpq(d * (d - 1), d + 1)
        self.t0 = fmpq(-1, d)


# generic formulas: the arguments can be arb balls, fmpq numbers, floats or Jet objects
def B_fun(x, y, z, beta, p):
    s = y + z; q2 = y * y + z * z; om = 1 - x
    return (2 * om * (beta * (1 - x * x) - (p.d - 2) + x)
            + p.c * (beta * om * om * s * s - 2 * om + q2 * (2 - x) - 2 * x * y * z)
            + p.k0 * s * om + p.k1 * (2 * y * z - x * q2))


def B_dx(x, y, z, beta, p):
    s = y + z; q2 = y * y + z * z; om = 1 - x
    return (-2 * (beta * (1 - x * x) - (p.d - 2) + x) + 2 * om * (1 - 2 * beta * x)
            + p.c * (-2 * beta * om * s * s + 2 - q2 - 2 * y * z) - p.k0 * s - p.k1 * q2)


def B_dy(x, y, z, beta, p):
    om = 1 - x
    return p.c * (2 * beta * om * om * (y + z) + 2 * y * (2 - x) - 2 * x * z) + p.k0 * om + p.k1 * (2 * z - 2 * x * y)


def B_dbeta(x, y, z, beta, p):
    om = 1 - x; s = y + z
    return 2 * om * (1 - x * x) + p.c * om * om * s * s


def P_val(a, b, c, beta, p, exp):
    return exp(-beta * a) * B_fun(a, b, c, beta, p) + exp(-beta * b) * B_fun(b, a, c, beta, p) + exp(-beta * c) * B_fun(c, a, b, beta, p)


def P_all(a, b, c, beta, p, exp):
    """P and its partial derivatives with respect to a, b, c, beta (hand-coded)."""
    ha = exp(-beta * a); hb = exp(-beta * b); hc = exp(-beta * c)
    Ba = B_fun(a, b, c, beta, p); Bb = B_fun(b, a, c, beta, p); Bc = B_fun(c, a, b, beta, p)
    val = ha * Ba + hb * Bb + hc * Bc
    da = ha * (B_dx(a, b, c, beta, p) - beta * Ba) + hb * B_dy(b, a, c, beta, p) + hc * B_dy(c, a, b, beta, p)
    db = hb * (B_dx(b, a, c, beta, p) - beta * Bb) + ha * B_dy(a, b, c, beta, p) + hc * B_dy(c, b, a, beta, p)
    dc = hc * (B_dx(c, a, b, beta, p) - beta * Bc) + ha * B_dy(a, c, b, beta, p) + hb * B_dy(b, c, a, beta, p)
    dbe = (ha * (B_dbeta(a, b, c, beta, p) - a * Ba) + hb * (B_dbeta(b, a, c, beta, p) - b * Bb)
           + hc * (B_dbeta(c, a, b, beta, p) - c * Bc))
    return val, da, db, dc, dbe


class Jet:
    """Second-order forward-mode automatic differentiation over arb balls (value, gradient, Hessian)."""
    __slots__ = ("v", "g", "H", "n")

    def __init__(self, v, g, H):
        self.v = v; self.g = g; self.H = H; self.n = len(g)

    @staticmethod
    def var(x, i, n):
        from flint import arb
        return Jet(x, [arb(1) if j == i else arb(0) for j in range(n)], [[arb(0)] * n for _ in range(n)])

    def _lift(self, o):
        from flint import arb
        if isinstance(o, Jet):
            return o
        return Jet(o if isinstance(o, arb) else arb(o), [arb(0)] * self.n, [[arb(0)] * self.n for _ in range(self.n)])

    def __add__(self, o):
        o = self._lift(o); n = self.n
        return Jet(self.v + o.v, [self.g[i] + o.g[i] for i in range(n)],
                   [[self.H[i][j] + o.H[i][j] for j in range(n)] for i in range(n)])
    __radd__ = __add__

    def __neg__(self):
        n = self.n
        return Jet(-self.v, [-x for x in self.g], [[-self.H[i][j] for j in range(n)] for i in range(n)])

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) + (-self)

    def __mul__(self, o):
        o = self._lift(o); n = self.n
        return Jet(self.v * o.v, [self.g[i] * o.v + self.v * o.g[i] for i in range(n)],
                   [[self.H[i][j] * o.v + self.g[i] * o.g[j] + self.g[j] * o.g[i] + self.v * o.H[i][j] for j in range(n)]
                    for i in range(n)])
    __rmul__ = __mul__

    def chain(self, f0, f1, f2):
        n = self.n
        return Jet(f0, [f1 * self.g[i] for i in range(n)],
                   [[f1 * self.H[i][j] + f2 * self.g[i] * self.g[j] for j in range(n)] for i in range(n)])


def jexp(x):
    if isinstance(x, Jet):
        e = x.v.exp()
        return x.chain(e, e, e)
    return x.exp()


def jsin(x):
    s = x.v.sin(); c = x.v.cos()
    return x.chain(s, c, -s)


def jcos(x):
    s = x.v.sin(); c = x.v.cos()
    return x.chain(c, -s, -c)


def aexp(x):
    return x.exp()


class Jet1:
    """First-order forward-mode automatic differentiation over arb balls (value and gradient)."""
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = v; self.g = g

    @staticmethod
    def var(x, i, n):
        from flint import arb
        return Jet1(x, [arb(1) if j == i else arb(0) for j in range(n)])

    def _lift(self, o):
        from flint import arb
        if isinstance(o, Jet1):
            return o
        return Jet1(o if isinstance(o, arb) else arb(o), [arb(0)] * len(self.g))

    def __add__(self, o):
        o = self._lift(o)
        return Jet1(self.v + o.v, [x + y for x, y in zip(self.g, o.g)])
    __radd__ = __add__

    def __neg__(self):
        return Jet1(-self.v, [-x for x in self.g])

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) + (-self)

    def __mul__(self, o):
        o = self._lift(o)
        return Jet1(self.v * o.v, [x * o.v + self.v * y for x, y in zip(self.g, o.g)])
    __rmul__ = __mul__


def jexp1(x):
    if isinstance(x, Jet1):
        e = x.v.exp()
        return Jet1(e, [e * gi for gi in x.g])
    return x.exp()


# ---- exact arithmetic for Step 0 (no floating point, no balls) ----

def to_fraction(o):
    """Exact python Fraction of an int, a Fraction or a flint fmpq."""
    if isinstance(o, Fraction):
        return o
    if isinstance(o, int):
        return Fraction(o)
    if hasattr(o, "p") and hasattr(o, "q"):
        return Fraction(int(o.p), int(o.q))
    raise TypeError(f"no exact conversion of {type(o)}")


class ExpSum:
    """Exact number sum_k q_k exp(l_k) with rational q_k and l_k (python Fractions). Terms with q_k = 0 are removed.
    If no term is left, the number is 0. (Only this direction is used. It needs no theorem on exponentials.)"""
    __slots__ = ("t",)

    def __init__(self, terms=None):
        self.t = {l: q for l, q in (terms or {}).items() if q != 0}

    @staticmethod
    def lift(o):
        return o if isinstance(o, ExpSum) else ExpSum({Fraction(0): to_fraction(o)})

    def __add__(self, o):
        if isinstance(o, EJet):
            return NotImplemented
        o = ExpSum.lift(o); t = dict(self.t)
        for l, q in o.t.items():
            t[l] = t.get(l, 0) + q
        return ExpSum(t)
    __radd__ = __add__

    def __neg__(self):
        return ExpSum({l: -q for l, q in self.t.items()})

    def __sub__(self, o):
        if isinstance(o, EJet):
            return NotImplemented
        return self + (-ExpSum.lift(o))

    def __rsub__(self, o):
        return ExpSum.lift(o) + (-self)

    def __mul__(self, o):
        if isinstance(o, EJet):
            return NotImplemented
        o = ExpSum.lift(o); t = {}
        for l1, q1 in self.t.items():
            for l2, q2 in o.t.items():
                t[l1 + l2] = t.get(l1 + l2, 0) + q1 * q2
        return ExpSum(t)
    __rmul__ = __mul__

    def is_zero(self):
        return not self.t

    def rational(self):
        """The value as a Fraction if the number has no exponential part; else None."""
        if all(l == 0 for l in self.t):
            return self.t.get(Fraction(0), Fraction(0))
        return None

    def __float__(self):
        return float(sum(float(q) * math.exp(float(l)) for l, q in self.t.items()))


class EJet:
    """Exact first-order automatic differentiation: the value and each partial derivative are ExpSum numbers."""
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = v; self.g = g

    @staticmethod
    def var(x, i, n):
        return EJet(ExpSum.lift(x), [ExpSum.lift(1 if j == i else 0) for j in range(n)])

    def _lift(self, o):
        return o if isinstance(o, EJet) else EJet(ExpSum.lift(o), [ExpSum() for _ in self.g])

    def __add__(self, o):
        o = self._lift(o)
        return EJet(self.v + o.v, [x + y for x, y in zip(self.g, o.g)])
    __radd__ = __add__

    def __neg__(self):
        return EJet(-self.v, [-x for x in self.g])

    def __sub__(self, o):
        return self + (-self._lift(o))

    def __rsub__(self, o):
        return self._lift(o) + (-self)

    def __mul__(self, o):
        o = self._lift(o)
        return EJet(self.v * o.v, [x * o.v + self.v * y for x, y in zip(self.g, o.g)])
    __rmul__ = __mul__


def eexp(x):
    """Exact exponential of a rational number, or of an EJet with rational value and rational gradient."""
    if isinstance(x, EJet):
        v = x.v.rational(); g = [gi.rational() for gi in x.g]
        if v is None or any(gi is None for gi in g):
            raise ValueError("the exact exponential needs a rational argument")
        e = ExpSum({v: Fraction(1)})
        return EJet(e, [e * gi for gi in g])
    v = ExpSum.lift(x).rational()
    if v is None:
        raise ValueError("the exact exponential needs a rational argument")
    return ExpSum({v: Fraction(1)})


class QPoly:
    """Polynomial in one variable with Fraction coefficients."""
    __slots__ = ("c",)

    def __init__(self, c):
        c = [Fraction(x) for x in c]
        while c and c[-1] == 0:
            c.pop()
        self.c = c

    @staticmethod
    def lift(o):
        return o if isinstance(o, QPoly) else QPoly([to_fraction(o)])

    def __add__(self, o):
        o = QPoly.lift(o); n = max(len(self.c), len(o.c))
        return QPoly([(self.c[i] if i < len(self.c) else 0) + (o.c[i] if i < len(o.c) else 0) for i in range(n)])
    __radd__ = __add__

    def __neg__(self):
        return QPoly([-x for x in self.c])

    def __sub__(self, o):
        return self + (-QPoly.lift(o))

    def __rsub__(self, o):
        return QPoly.lift(o) + (-self)

    def __mul__(self, o):
        o = QPoly.lift(o); out = [Fraction(0)] * (len(self.c) + len(o.c))
        for i, x in enumerate(self.c):
            for j, y in enumerate(o.c):
                out[i + j] += x * y
        return QPoly(out)
    __rmul__ = __mul__

    def is_zero(self):
        return not self.c


class ExactFamily:
    """The parameters of a Family object as python Fractions (exact algebra on the code path of B_fun, P_val, P_all)."""

    def __init__(self, p):
        self.d = p.d
        self.c = to_fraction(p.c); self.k0 = to_fraction(p.k0); self.k1 = to_fraction(p.k1)
        self.bc = to_fraction(p.bc); self.t0 = to_fraction(p.t0)


def step0_linked(p):
    """Step 0 for the function that 'certify' uses (the code of B_fun, P_val and P_all), in exact arithmetic.
    The derivatives of P_val come from exact automatic differentiation (class EJet). Result: dict with
      'T'    : P(T) = 0 and dP/da = dP/db = dP/dc = 0 at T = (t0,t0,t0), beta = beta_c
      'E'    : P(E) = 0 and dP/db = dP/dc = 0 at E = (1,t0,t0), beta = beta_c
      'V'    : P(1,1,1) = 0 for each beta: P(1,1,1) = exp(-beta) * (a polynomial in beta), and the polynomial is 0
      'grad' : at T, at E and at 8 more rational points (a,b,c,beta) the value and the four hand-coded
               derivatives of P_all are equal to the value and the exact derivatives of P_val
      'PaE'  : dP/da at E (float, for the log only)"""
    pf = ExactFamily(p); bc = pf.bc; t0 = pf.t0; one = Fraction(1)
    a, b, c = [EJet.var(t0, i, 3) for i in range(3)]
    JT = P_val(a, b, c, bc, pf, eexp)
    okT = JT.v.is_zero() and all(g.is_zero() for g in JT.g)
    a, b, c = [EJet.var(x, i, 3) for i, x in enumerate((one, t0, t0))]
    JE = P_val(a, b, c, bc, pf, eexp)
    okE = JE.v.is_zero() and JE.g[1].is_zero() and JE.g[2].is_zero()
    polyV = P_val(1, 1, 1, QPoly([0, 1]), pf, lambda x: 1)     # the three exponential factors are all exp(-beta)
    okV = QPoly.lift(polyV).is_zero()
    lo = Fraction(p.d - 2); F = Fraction
    pts = [(t0, t0, t0, bc), (one, t0, t0, bc), (F(1, 2), F(-1, 3), F(1, 5), bc - F(1, 7)), (F(-3, 4), F(2, 5), F(-1, 6), lo),
           (F(9, 10), F(7, 8), F(4, 5), (lo + bc) / 2), (F(0), F(0), F(0), bc), (F(-1), F(-1), one, lo),
           (F(1, 3), F(-2, 7), F(5, 9), bc), (F(-1, 5), F(-1, 5), F(-1, 5), bc - F(1, 100)), (one, F(-1, 2), F(-1, 2), bc)]
    okG = True
    for pt in pts:
        A4 = [EJet.var(v, i, 4) for i, v in enumerate(pt)]
        J = P_val(A4[0], A4[1], A4[2], A4[3], pf, eexp)
        H = P_all(pt[0], pt[1], pt[2], pt[3], pf, eexp)
        okG = okG and (ExpSum.lift(H[0]) - J.v).is_zero() and all((ExpSum.lift(H[1 + i]) - J.g[i]).is_zero() for i in range(4))
    return {"T": bool(okT), "E": bool(okE), "V": bool(okV), "grad": bool(okG), "PaE": float(JE.g[0]), "points": len(pts)}


def derivative_identities(p):
    """Exact algebra with sympy on the code path: for symbolic a, b, c, beta the value of P_all is P_val and the four
    hand-coded derivatives of P_all are the derivatives of P_val. Returns True or False, or None if sympy is not there."""
    try:
        import sympy as sp
    except Exception:
        return None
    a, b, c, be = sp.symbols('a b c beta', real=True)

    class _S:
        pass
    ps = _S(); ps.d = p.d
    for name in ("c", "k0", "k1"):
        fr = to_fraction(getattr(p, name))
        setattr(ps, name, sp.Rational(fr.numerator, fr.denominator))
    val = P_val(a, b, c, be, ps, sp.exp)
    hand = P_all(a, b, c, be, ps, sp.exp)
    ok = sp.expand(hand[0] - val) == 0
    for h_, v in zip(hand[1:], (a, b, c, be)):
        ok = ok and sp.expand(h_ - sp.diff(val, v)) == 0
    return bool(ok)


def ball(lo, hi):
    """arb ball that contains the interval [lo, hi] (exact rational end points)."""
    from flint import arb
    m = (arb(lo) + arb(hi)) / 2
    r = (arb(hi) - arb(lo)) / 2
    return arb(m.mid(), (r + m.rad()).upper())


def negdef(H):
    """True if each symmetric matrix inside the ball matrix H is negative definite (leading minors of -H are positive)."""
    n = len(H)
    M = [[-H[i][j] for j in range(n)] for i in range(n)]
    if not (M[0][0] > 0):
        return False
    d2 = M[0][0] * M[1][1] - M[0][1] * M[0][1]
    if not (d2 > 0):
        return False
    if n == 2:
        return True
    d3 = (M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[1][2]) - M[0][1] * (M[0][1] * M[2][2] - M[1][2] * M[0][2])
          + M[0][2] * (M[0][1] * M[1][2] - M[1][1] * M[0][2]))
    return bool(d3 > 0)


def cover(box, test, scale, max_visits):
    """The test must be True on each box of a cover of 'box' (bisection of one coordinate at a time).
    Returns (ok, number of leaf boxes)."""
    stack = [box]; leaves = 0; visits = 0
    while stack:
        bx = stack.pop(); visits += 1
        if test(bx):
            leaves += 1
            continue
        if visits > max_visits:
            return False, leaves
        k = max(range(len(bx)), key=lambda i: (bx[i][1] - bx[i][0]) / scale[i])
        lo, hi = bx[k]; mid = (lo + hi) / 2
        b1 = list(bx); b1[k] = (lo, mid)
        b2 = list(bx); b2[k] = (mid, hi)
        stack.append(b1); stack.append(b2)
    return True, leaves


def quick_reject(box, test, samples=96, seed=0):
    """Speed only, no part of the proof: True if the test fails on one of some very small sample boxes of 'box'.
    Then the region is too large and the (slow) cover is not started."""
    from flint import fmpq
    rng = np.random.default_rng(seed)
    den = 2 ** 20
    for _ in range(samples):
        bx = []
        for lo, hi in box:
            k = int(rng.integers(0, den))
            x = lo + (hi - lo) * fmpq(k, den)
            bx.append((x, x + (hi - lo) * fmpq(1, den)))
        if not test(bx):
            return True
    return False


def test_T_hessian(p, beta):
    def test(bx):
        a, b, c = [Jet.var(ball(lo, hi), i, 3) for i, (lo, hi) in enumerate(bx)]
        return negdef(P_val(a, b, c, beta, p, jexp).H)
    return test


def test_E_hessian(p, beta):
    """G(eps, b; eta) = P(cos eps, b, b cos eps + eta sin eps): Hessian in (eps, b) on a box, eta a parameter ball."""
    def test(bx):
        (e0, e1), (b0, b1), (h0, h1) = bx
        eps = Jet.var(ball(e0, e1), 0, 2); b = Jet.var(ball(b0, b1), 1, 2); eta = ball(h0, h1)
        ce = jcos(eps); se = jsin(eps)
        return negdef(P_val(ce, b, b * ce + se * eta, beta, p, jexp).H)
    return test


def test_grad_a_pos(p):
    def test(bx):
        a, b, c, be = [ball(lo, hi) for lo, hi in bx]
        return bool(P_all(a, b, c, be, p, aexp)[1] > 0)
    return test


def test_mono(p):
    """dP/dbeta > 0 on the box, or the box is outside the elliptope."""
    def test(bx):
        a, b, c, be = [ball(lo, hi) for lo, hi in bx]
        if 1 + 2 * a * b * c - a * a - b * b - c * c < 0:
            return True
        return bool(P_all(a, b, c, be, p, aexp)[4] > 0)
    return test


def float_inward(lo_q, hi_q):
    """Floats (tl, th) with lo_q <= tl and th <= hi_q, checked with exact rational arithmetic."""
    fl = lambda q: Fraction(int(q.p), int(q.q))
    tl = float(fl(lo_q)); th = float(fl(hi_q))
    while Fraction(tl) < fl(lo_q):
        tl = math.nextafter(tl, math.inf)
    while Fraction(th) > fl(hi_q):
        th = math.nextafter(th, -math.inf)
    return tl, th


class Regions:
    """The three local regions (as inner float approximations) that the bulk search leaves out."""

    def __init__(self, p, rV, rT, aE, rE, use_TE=True):
        from flint import fmpq
        self.v_lo = float_inward(1 - rV, fmpq(1))[0]
        self.t_lo, self.t_hi = float_inward(p.t0 - rT, p.t0 + rT)
        self.e_alo = float_inward(aE, fmpq(1))[0]
        self.e_blo, self.e_bhi = float_inward(p.t0 - rE, p.t0 + rE)
        self.use_TE = use_TE

    def covered(self, m, r):
        alo = m[0] - r[0]; blo = m[1] - r[1]; clo = m[2] - r[2]
        ahi = m[0] + r[0]; bhi = m[1] + r[1]; chi = m[2] + r[2]
        if alo >= self.v_lo and blo >= self.v_lo and clo >= self.v_lo:
            return 1
        if self.use_TE:
            if (alo >= self.t_lo and blo >= self.t_lo and clo >= self.t_lo
                    and ahi <= self.t_hi and bhi <= self.t_hi and chi <= self.t_hi):
                return 2
            if alo >= self.e_alo and blo >= self.e_blo and bhi <= self.e_bhi:
                return 3
        return 0


def bulk(p, blo, bhi, reg, maxdepth=90, maxboxes=2 * 10 ** 6, witness=False, leaves=None):
    """Branch and bound on boxes (a, b, c, s) with beta = blo + s (bhi - blo), s in [0, 1] (blo, bhi exact rationals).
    Mid points and radii are dyadic numbers, so each bisection is exact in binary floating point (the depth of
    one coordinate stays below 50). Each box is closed by one of: no point with a >= b >= c; inside a local
    region; outside the elliptope (det < 0); P < 0 by direct evaluation; P < 0 by the mean value form.
    Else the box is bisected. Status: 'ok', 'fail' (a certified point of the elliptope with P > 0) or 'undecided'.
    If 'leaves' is a list, each closed box is added to it as (rule, mid point, radius). The function audit_leaves
    then proves the cover of the root box from this list. The audit does not use the order of the search."""
    from flint import arb, fmpq
    stat = dict(ok_P=0, out_E=0, out_sym=0, cov=[0, 0, 0, 0], maxdepth=0, maxsplit=0, boxes=0, status="ok", witness=None)
    b0 = arb(blo); bw = arb(bhi) - arb(blo)
    root = arb(0.5, 0.5)
    stat["beta_ok"] = bool((b0 + root * bw).contains(arb(blo))) and bool((b0 + root * bw).contains(arb(bhi)))
    stack = [([0.0, 0.0, 0.0, 0.5], [1.0, 1.0, 1.0, 0.5], 0, (0, 0, 0, 0))]
    one = arb(1)
    while stack:
        m, r, dep, ns = stack.pop()
        stat["boxes"] += 1
        if dep > stat["maxdepth"]:
            stat["maxdepth"] = dep
        if m[0] + r[0] < m[1] - r[1] or m[1] + r[1] < m[2] - r[2]:
            if leaves is not None:
                leaves.append(("unordered", tuple(m), tuple(r)))
            stat["out_sym"] += 1
            continue
        cv = reg.covered(m, r)
        if cv:
            if leaves is not None:
                leaves.append((("", "V", "T", "E")[cv], tuple(m), tuple(r)))
            stat["cov"][cv] += 1
            continue
        A = arb(m[0], r[0]); B = arb(m[1], r[1]); C = arb(m[2], r[2]); BE = b0 + arb(m[3], r[3]) * bw
        if one + 2 * A * B * C - A * A - B * B - C * C < 0:
            if leaves is not None:
                leaves.append(("outside", tuple(m), tuple(r)))
            stat["out_E"] += 1
            continue
        val, da, db, dc, dbe = P_all(A, B, C, BE, p, aexp)
        if val < 0:
            if leaves is not None:
                leaves.append(("direct", tuple(m), tuple(r)))
            stat["ok_P"] += 1
            continue
        am = arb(m[0]); bm = arb(m[1]); cm = arb(m[2]); bem = b0 + arb(m[3]) * bw
        vm = P_val(am, bm, cm, bem, p, aexp)
        ca = da.abs_upper() * r[0]; cb = db.abs_upper() * r[1]; cc = dc.abs_upper() * r[2]
        cbe = (dbe * bw).abs_upper() * r[3]
        if vm + ca + cb + cc + cbe < 0:
            if leaves is not None:
                leaves.append(("meanvalue", tuple(m), tuple(r)))
            stat["ok_P"] += 1
            continue
        if witness:
            # candidate points: the mid point, and the mid point moved into the elliptope along c
            cands = [m[2]]
            sfl = math.sqrt(max(0.0, (1 - m[0] * m[0]) * (1 - m[1] * m[1])))
            if sfl > 1e-12:
                cands.append(m[0] * m[1] + sfl * min(0.999, max(-0.999, (m[2] - m[0] * m[1]) / sfl)))
            for cf in cands:
                cw_ = arb(cf)
                if (m[0] >= m[1] >= cf and (one + 2 * am * bm * cw_ - am * am - bm * bm - cw_ * cw_) > 0
                        and P_val(am, bm, cw_, bem, p, aexp) > 0):
                    fr = Fraction(m[3])
                    beta_q = blo + fmpq(fr.numerator, fr.denominator) * (bhi - blo)
                    stat["status"] = "fail"; stat["witness"] = ((m[0], m[1], cf, beta_q), str(P_val(am, bm, cw_, bem, p, aexp)))
                    return stat
        if dep >= maxdepth or max(ns) >= 50 or stat["boxes"] > maxboxes:
            stat["status"] = "undecided"
            if stat["witness"] is None:
                stat["witness"] = (tuple(m), tuple(r), str(val))
            if witness and stat["boxes"] <= maxboxes:
                continue                      # witness mode: go on with the search for a point with P > 0
            return stat
        contrib = [float(ca), float(cb), float(cc), float(cbe)]
        k = max(range(4), key=lambda i: contrib[i])
        if contrib[k] == 0.0:
            k = max(range(4), key=lambda i: r[i])
        hw = r[k] / 2
        ns2 = list(ns); ns2[k] += 1
        if ns2[k] > stat["maxsplit"]:
            stat["maxsplit"] = ns2[k]
        for sgn in (-1, 1):
            m2 = list(m); r2 = list(r); m2[k] = m[k] + sgn * hw; r2[k] = hw
            stack.append((m2, r2, dep + 1, tuple(ns2)))
    return stat


RULES = ("unordered", "V", "T", "E", "outside", "direct", "meanvalue")


def leaves_to_integers(leaves):
    """Exact integer form of the leaves of 'bulk'. Returns (K, L): L is a list of (rule, lo, hi) with lists lo, hi of
    four integers; the unit is 2^-K. The coordinates are (a, b, c, s). Fraction(float) is exact."""
    fr = []; K = 0
    for rule, m, r in leaves:
        lo = [Fraction(m[i]) - Fraction(r[i]) for i in range(4)]
        hi = [Fraction(m[i]) + Fraction(r[i]) for i in range(4)]
        for x in lo + hi:
            dn = x.denominator
            if dn & (dn - 1):
                raise ValueError("a leaf coordinate is not a dyadic number")
            K = max(K, dn.bit_length() - 1)
        fr.append((rule, lo, hi))
    S = 1 << K
    return K, [(rule, [int(x * S) for x in lo], [int(x * S) for x in hi]) for rule, lo, hi in fr]


def audit_leaves(p, blo, bhi, rV, rT, aE, rE, K, L, use_TE=True, retest_arb=True):
    """Audit of a leaf list in exact integer form (unit 2^-K). The audit does not use the order of the search.
      (1) each leaf is a box with positive widths inside the root box [-1,1]^3 x [0,1] of (a, b, c, s);
      (2) the interiors of two different leaves have no common point (test of each pair, 64-bit integers);
      (3) the sum of the exact volumes of the leaves is the volume of the root box (python integers).
    (1), (2), (3) prove that the leaves cover the root box: the union of the leaves is a closed set of full measure.
      (4) the audit tests the closing rule of each leaf again from the integer data:
          exact rational tests for 'unordered' (no point with a >= b >= c) and for the regions 'V', 'T', 'E';
          new Arb evaluations on balls made from the exact rational end points for 'outside' (det < 0),
          'direct' (value of P_all < 0) and 'meanvalue' (P_val(mid) + sum_i sup|dP/dx_i| rad_i < 0 with the
          hand-coded gradient of P_all in (a, b, c, beta); this is the rule of the search).
    For information only (not a condition of the audit): res['mv_ad_ok'] is the number of 'meanvalue' leaves that
    close also when the gradient comes from automatic differentiation of P_val (class Jet1). That enclosure is
    wider, so a leaf that does not close with it is not an error."""
    from flint import arb, fmpq
    S = 1 << K; n = len(L)
    res = {"leaves": n, "K": K, "counts": {rule: 0 for rule in RULES}, "fails": {rule: 0 for rule in RULES}, "mv_ad_ok": 0}
    known = all(rule in RULES for rule, _, _ in L)
    root_lo = [-S, -S, -S, 0]; root_hi = [S, S, S, S]
    res["inside"] = K <= 60 and known and all(all(root_lo[i] <= lo[i] < hi[i] <= root_hi[i] for i in range(4)) for _, lo, hi in L)
    vol = sum((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) * (hi[3] - lo[3]) for _, lo, hi in L)
    res["volume_ok"] = vol == (2 * S) ** 3 * S
    res["volume_ratio"] = str(Fraction(vol, (2 * S) ** 3 * S))
    pairs = -1
    if res["inside"] and n > 0:
        LO = np.array([lo for _, lo, _ in L], dtype=np.int64); HI = np.array([hi for _, _, hi in L], dtype=np.int64)
        total = 0
        for s0 in range(0, n, 256):
            lo_c = LO[s0:s0 + 256, None, :]; hi_c = HI[s0:s0 + 256, None, :]
            ov = np.all((lo_c < HI[None, :, :]) & (LO[None, :, :] < hi_c), axis=2)
            total += int(ov.sum()) - ov.shape[0]          # each leaf intersects itself
        pairs = total // 2
    res["overlap_pairs"] = pairs
    q = lambda k: fmpq(k, S)
    t0 = p.t0; bw = bhi - blo
    for rule, lo, hi in L:
        if rule not in RULES:
            continue
        res["counts"][rule] += 1
        if rule == "unordered":
            ok = hi[0] < lo[1] or hi[1] < lo[2]
        elif rule == "V":
            ok = all(q(lo[i]) >= 1 - rV for i in range(3))
        elif rule == "T":
            ok = use_TE and all(q(lo[i]) >= t0 - rT and q(hi[i]) <= t0 + rT for i in range(3))
        elif rule == "E":
            ok = use_TE and q(lo[0]) >= aE and q(lo[1]) >= t0 - rE and q(hi[1]) <= t0 + rE
        elif not retest_arb:
            continue
        else:
            be_lo = blo + q(lo[3]) * bw; be_hi = blo + q(hi[3]) * bw
            X = [ball(q(lo[i]), q(hi[i])) for i in range(3)] + [ball(be_lo, be_hi)]
            if rule == "outside":
                ok = bool(1 + 2 * X[0] * X[1] * X[2] - X[0] * X[0] - X[1] * X[1] - X[2] * X[2] < 0)
            elif rule == "direct":
                ok = bool(P_all(X[0], X[1], X[2], X[3], p, aexp)[0] < 0)
            else:
                H = P_all(X[0], X[1], X[2], X[3], p, aexp)
                J = P_val(*[Jet1.var(X[i], i, 4) for i in range(4)], p, jexp1)
                mid = [(q(lo[i]) + q(hi[i])) / 2 for i in range(3)] + [(be_lo + be_hi) / 2]
                rad = [(q(hi[i]) - q(lo[i])) / 2 for i in range(3)] + [(be_hi - be_lo) / 2]
                vm = P_val(arb(mid[0]), arb(mid[1]), arb(mid[2]), arb(mid[3]), p, aexp)
                bound = vm; bound_ad = vm
                for i in range(4):
                    bound = bound + H[1 + i].abs_upper() * arb(rad[i])
                    bound_ad = bound_ad + J.g[i].abs_upper() * arb(rad[i])
                ok = bool(bound < 0)
                if bool(bound_ad < 0):
                    res["mv_ad_ok"] += 1
        if not ok:
            res["fails"][rule] += 1
    res["retest_arb"] = retest_arb
    res["rule_failures"] = sum(res["fails"].values())
    res["ok"] = bool(res["inside"] and res["volume_ok"] and pairs == 0 and res["rule_failures"] == 0 and n > 0)
    return res


def audit_line(res):
    cn = res["counts"]
    return (f"audit of the leaf list: {res['leaves']} leaves (unordered {cn['unordered']}, V {cn['V']}, T {cn['T']}, E {cn['E']},"
            f" outside {cn['outside']}, direct {cn['direct']}, mean value {cn['meanvalue']}); unit 2^-{res['K']};"
            f" each leaf inside the root box: {res['inside']}; pairs of leaves with common interior points: {res['overlap_pairs']};"
            f" volume sum / root volume = {res['volume_ratio']}; rules tested again"
            f" ({'all rules' if res['retest_arb'] else 'exact rules only'}), failures: {res['rule_failures']}; cover proved: {res['ok']}"
            + (f"; for information: {res['mv_ad_ok']} of {cn['meanvalue']} mean value leaves close also with the wider gradient enclosure"
               f" from automatic differentiation" if res['retest_arb'] else ""))


def write_leaves(fname, d, blo, bhi, rV, rT, e0, aE, rE, K, L):
    """Text file: one header line with the data of the run, then one line for each leaf: rule and eight integers
    lo_a lo_b lo_c lo_s hi_a hi_b hi_c hi_s in units of 2^-K."""
    with open(fname, "w") as f:
        f.write(f"# leaves of fable_sphere_threepoint.py bulk search; root box [-1,1]^3 x [0,1] in (a,b,c,s); beta = blo + s (bhi - blo)\n")
        f.write(f"d={d} K={K} blo={blo} bhi={bhi} rV={rV} rT={rT} eps0={e0} aE={aE} rE={rE} leaves={len(L)}\n")
        for rule, lo, hi in L:
            f.write(rule + " " + " ".join(str(x) for x in lo + hi) + "\n")


def read_leaves(fname):
    from flint import fmpq
    with open(fname) as f:
        lines = f.read().split("\n")
    head = dict(tok.split("=", 1) for tok in lines[1].split())

    def rq(sv):
        fr = Fraction(sv)
        return fmpq(fr.numerator, fr.denominator)
    L = []
    for ln in lines[2:]:
        if not ln.strip():
            continue
        tk = ln.split()
        v = [int(x) for x in tk[1:]]
        L.append((tk[0], v[:4], v[4:]))
    return (int(head["d"]), int(head["K"]), rq(head["blo"]), rq(head["bhi"]), rq(head["rV"]), rq(head["rT"]),
            rq(head["aE"]), rq(head["rE"]), int(head["leaves"]), L)


SIZE_LADDER = [  # (rV, rT, eps0, rE) candidates, from large to small regions
    (4, 10, 8, 16), (4, 10, 10, 20), (4, 16, 10, 20), (4, 24, 10, 32), (8, 32, 16, 32), (8, 48, 16, 32),
    (8, 48, 16, 64), (8, 48, 32, 64), (8, 64, 32, 64), (16, 96, 32, 128), (16, 96, 64, 128), (16, 128, 64, 256),
]


def exact_tight_checks(p):
    """R(t0) = R'(t0) = R_E(t0) = R_E'(t0) = 0 in exact rational arithmetic (beta = beta_c)."""
    t = p.t0; be = p.bc; d = p.d
    K = p.k0 + p.k1 * t
    R = be * (1 - t * t) - (d - 2) + t + p.c * (2 * be * t * t * (1 - t) - 1 + 2 * t * t) + K * t
    Rp = -2 * be * t + 1 + p.c * (4 * be * t - 6 * be * t * t + 4 * t) + p.k0 + 2 * p.k1 * t
    RE = 2 * (be * (1 - t * t) - (d - 2) + t) + (1 + t) * (p.c * (be * (1 - t * t) + t) + K)
    REp = 2 * (-2 * be * t + 1) + (p.c * (be * (1 - t * t) + t) + K) + (1 + t) * (p.c * (-2 * be * t + 1) + p.k1)
    return R == 0 and Rp == 0 and RE == 0 and REp == 0


def certify_dimension(d, verbose=True, p=None, beta_lo=None, beta_hi=None, sizes=None, use_TE=True, witness=False,
                      maxboxes=2 * 10 ** 6, local_budget=60000, leaves_dir=None, keep_leaves=False):
    """All certified steps for one dimension d. Returns (ok, log dict).
    ok is True only if: Step 0 is true in exact arithmetic for the code of P_val and P_all; the local steps V, T, E
    pass; the bulk search ends with status 'ok'; and the audit of the leaf list proves the cover of the root box."""
    from flint import arb, fmpq
    t_start = time.time()
    p = p or Family(d)
    blo = fmpq(d - 2) if beta_lo is None else beta_lo
    bhi = p.bc if beta_hi is None else beta_hi
    bc = arb(p.bc)
    log = {"d": d, "c": str(p.c), "k0": str(p.k0), "k1": str(p.k1), "beta": f"[{blo}, {bhi}]"}
    # Steps T and E prove P <= 0 at beta_c and use dP/dbeta > 0 to go down. They say nothing for beta > beta_c.
    log["range_ok"] = bool(blo <= bhi) and (bool(bhi <= p.bc) or not use_TE)
    if not log["range_ok"]:
        log["local"] = "refused: the beta range is not inside (-inf, beta_c] (Steps T and E need beta <= beta_c)"
        return False, log
    log["exact_tight"] = exact_tight_checks(p)
    s0 = step0_linked(p)
    log["step0"] = s0
    log["deriv_sym"] = derivative_identities(p)
    log["step0_ok"] = bool(log["exact_tight"] and s0["T"] and s0["E"] and s0["V"] and s0["grad"] and log["deriv_sym"] is True)
    chosen = None
    for (iV, iT, iE, iR) in (sizes or SIZE_LADDER):
        rV, rT, e0, rE = fmpq(1, iV), fmpq(1, iT), fmpq(1, iE), fmpq(1, iR)
        boxT = [(p.t0 - rT, p.t0 + rT)] * 3
        boxE = [(fmpq(0), e0), (p.t0 - rE, p.t0 + rE), (fmpq(-1), fmpq(1))]
        boxV = [(1 - rV, fmpq(1))] * 3 + [(blo, bhi)]
        if (quick_reject(boxT, test_T_hessian(p, bc)) or quick_reject(boxE, test_E_hessian(p, bc))
                or quick_reject(boxV, test_grad_a_pos(p))):
            continue
        okT, nT = cover(boxT, test_T_hessian(p, bc), [rT] * 3, local_budget)
        if not okT:
            continue
        okE, nE = cover(boxE, test_E_hessian(p, bc), [e0, rE, fmpq(1, 2)], local_budget)
        if not okE:
            continue
        okV, nV = cover(boxV, test_grad_a_pos(p), [rV] * 3 + [bhi - blo + fmpq(1, 10 ** 6)], local_budget)
        if not okV:
            continue
        chosen = (rV, rT, e0, rE, nT, nE, nV)
        break
    if chosen is None:
        log["local"] = "no size of the ladder passed"
        return False, log
    rV, rT, e0, rE, nT, nE, nV = chosen
    aE = 1 - e0 * e0 / 2 + e0 ** 4 / 24                      # rational, cos(eps0) < aE
    log["cos(eps0)<aE"] = bool(arb(e0).cos() < arb(aE))
    bmax = max(abs(p.t0 - rE), abs(p.t0 + rE))
    dev = arb(bmax) * (1 - arb(aE)) + (1 - arb(aE) * arb(aE)).sqrt()   # |c - b| <= |b|(1-a) + sqrt(1-a^2) on the E-region
    cpad = fmpq(int(math.ceil(float(dev.upper()) * 1024)) + 1, 1024)
    log["cpad_ok"] = bool(dev < arb(cpad))
    okTm, nTm = cover([(p.t0 - rT, p.t0 + rT)] * 3 + [(blo, bhi)], test_mono(p), [rT] * 3 + [bhi - blo + fmpq(1, 10 ** 6)], local_budget)
    c_lo = max(fmpq(-1), p.t0 - rE - cpad); c_hi = min(fmpq(1), p.t0 + rE + cpad)
    okEm, nEm = cover([(aE, fmpq(1)), (p.t0 - rE, p.t0 + rE), (c_lo, c_hi), (blo, bhi)], test_mono(p),
                      [1 - aE, rE, c_hi - c_lo, bhi - blo + fmpq(1, 10 ** 6)], local_budget)
    log.update({"rV": str(rV), "rT": str(rT), "eps0": str(e0), "aE": str(aE), "rE": str(rE), "cpad": str(cpad),
                "T_hessian": True, "T_leaves": nT, "E_hessian": True, "E_leaves": nE, "V_gradient": True, "V_leaves": nV,
                "T_monotone": okTm, "Tm_leaves": nTm, "E_monotone": okEm, "Em_leaves": nEm})
    reg = Regions(p, rV, rT, aE, rE, use_TE=use_TE)
    leaves = []
    st = bulk(p, blo, bhi, reg, maxboxes=maxboxes, witness=witness, leaves=leaves)
    log["beta_ball_covers"] = st["beta_ok"]
    log.update({"bulk": st["status"], "boxes": st["boxes"], "ok_P": st["ok_P"], "out_E": st["out_E"], "out_sym": st["out_sym"],
                "cov_V_T_E": st["cov"][1:], "maxdepth": st["maxdepth"], "maxsplit": st["maxsplit"], "witness": st["witness"]})
    aud = None; leaf_file = None
    if st["status"] == "ok":
        K, L = leaves_to_integers(leaves)
        aud = audit_leaves(p, blo, bhi, rV, rT, aE, rE, K, L, use_TE=use_TE)
        if keep_leaves:
            log["leaves_int"] = (K, L)
        if leaves_dir:
            leaf_file = os.path.join(leaves_dir, f"leaves_d{d}.txt")
            write_leaves(leaf_file, d, blo, bhi, rV, rT, e0, aE, rE, K, L)
            with open(leaf_file, "rb") as f:
                log["leaf_file_sha256"] = hashlib.sha256(f.read()).hexdigest()
    log["audit"] = aud
    log["seconds"] = round(time.time() - t_start, 1)
    ok = bool(log["step0_ok"] and log["cos(eps0)<aE"] and log["cpad_ok"] and okTm and okEm and log["beta_ball_covers"]
              and st["status"] == "ok" and aud is not None and aud["ok"])
    if verbose:
        print(f"  d={d}: c*={p.c}, K(t)={p.k0}+({p.k1})t, beta in [{blo}, {bhi}]")
        print(f"     exact double roots of R and R_E at t0=-1/d: {log['exact_tight']}")
        print(f"     Step 0 on the code of P_val, exact arithmetic: P(T) = 0 and grad P(T) = 0: {s0['T']}; P(E) = 0 and dP/db(E) = dP/dc(E) = 0: {s0['E']};"
              f" P(V) = 0 for each beta: {s0['V']}; dP/da(E) = {s0['PaE']:+.6f}")
        print(f"     derivatives of P_all against the exact derivatives of P_val: at {s0['points']} rational points: {s0['grad']};"
              f" as expressions in (a, b, c, beta), sympy: {log['deriv_sym']}")
        print(f"     V-box [1-{rV},1]^3: dP/da > 0 for all beta: True ({nV} boxes)")
        print(f"     T-box radius {rT}: Hessian negative definite at beta_c: True ({nT} boxes); dP/dbeta > 0: {okTm} ({nTm} boxes)")
        print(f"     E-region a >= {aE} (eps <= {e0}, cos(eps0) < aE: {log['cos(eps0)<aE']}), |b-t0| <= {rE}: Hessian in (eps,b) negative definite"
              f" at beta_c: True ({nE} boxes); dP/dbeta > 0 on the superset with c-padding {cpad} (covers: {log['cpad_ok']}): {okEm} ({nEm} boxes)")
        print(f"     bulk: status {st['status']}; boxes {st['boxes']}; P<0: {st['ok_P']}; outside elliptope: {st['out_E']}; unordered: {st['out_sym']};"
              f" in V/T/E regions: {st['cov'][1:]}; max depth {st['maxdepth']}; most bisections of one coordinate {st['maxsplit']} (< 50);"
              f" root beta ball contains both end points: {log['beta_ball_covers']}")
        print("     " + (audit_line(aud) if aud is not None else "audit of the leaf list: not run (the bulk search did not end with status ok)"))
        if leaf_file:
            print(f"     leaf file {leaf_file}: sha256 {log['leaf_file_sha256']}")
        print(f"     RESULT d={d}: {'CERTIFIED' if ok else 'NOT CERTIFIED'}  ({log['seconds']} s)", flush=True)
    return ok, log


def certified_positive_point(p, pt, beta):
    """Certified P > 0 at an exact rational point of the elliptope (det > 0)."""
    from flint import arb
    a, b, c = [arb(x) for x in pt]
    det = 1 + 2 * a * b * c - a * a - b * b - c * c
    val = P_val(a, b, c, arb(beta), p, aexp)
    return bool(det >= 0) and bool(val > 0), val


def cmd_certify(args):
    from flint import arb, fmpq, ctx
    ctx.prec = args.prec
    print(f"== certify: Arb ball arithmetic, precision {ctx.prec} bits ==")
    print("   Claim for each d: for d-2 <= beta <= beta_c(d) and each (a,b,c) in the elliptope, P <= 0;")
    print("   P = 0 only at (1,1,1) and, for beta = beta_c, at T = (t0,t0,t0) and the permutations of E = (1,t0,t0), t0 = -1/d.")
    print("   CERTIFIED needs: Step 0 (exact), Steps V, T, E (Arb), bulk status ok (Arb), and the audit of the leaf list (cover proved).")
    if args.leaves_dir:
        os.makedirs(args.leaves_dir, exist_ok=True)
    results = {}
    for d in args.dims:
        ok, log = certify_dimension(d, leaves_dir=args.leaves_dir)
        results[d] = ok
    print("   summary:", ", ".join(f"d={d}: {'certified' if ok else 'NOT certified'}" for d, ok in results.items()))
    if args.controls:
        cmd_controls(args)


def cmd_audit(args):
    """Audit of leaf files that 'certify --leaves-dir' wrote. This proves the cover of the bulk search from the file."""
    from flint import ctx
    ctx.prec = args.prec
    print(f"== audit: leaf files of the bulk search, Arb precision {ctx.prec} bits ==")
    for fname in args.leaves_file:
        d, K, blo, bhi, rV, rT, aE, rE, nl, L = read_leaves(fname)
        p = Family(d)
        res = audit_leaves(p, blo, bhi, rV, rT, aE, rE, K, L)
        with open(fname, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        print(f"  {fname}: d={d}, beta in [{blo}, {bhi}]; sha256 {sha}; number of leaves as in the header: {nl == len(L)}")
        print("     " + audit_line(res), flush=True)


def cmd_controls(args):
    from flint import arb, fmpq, ctx
    ctx.prec = args.prec
    print("== controls ==")
    d = 3
    p = Family(d)
    sizes = [(4, 10, 8, 16)]
    toq = lambda x: fmpq(Fraction(float(x)).numerator, Fraction(float(x)).denominator)
    # C0: the verifier on the true family with the fixed region sizes of the controls; the leaf list is kept for C8
    ok0, log0 = certify_dimension(d, verbose=False, sizes=sizes, keep_leaves=True)
    print(f"  C0 (reference: true family, d=3, region sizes of the controls): certified = {ok0}")
    # C1: tests the bulk search: without the local regions at T and E it must not finish
    ok, log = certify_dimension(d, verbose=False, sizes=sizes, use_TE=False, maxboxes=150000)
    print(f"  C1 (tests the bulk search; d=3, T-box and E-region not left out): bulk status '{log['bulk']}' after {log['boxes']} boxes;"
          f" certified = {ok} (expected: status not 'ok', certified False)")
    # C2: tests Step 0 and the local steps with a wrong family. The verifier stops before the bulk search.
    print("  C2 tests Step 0 and the local steps with a wrong family (d=3). The verifier stops before the bulk search.")
    print("     The witness is a separate computation: grid search in floating point, then Arb at an exact rational point.")
    for name, pw, beta_w in (("cw = 1 in place of 6/7", Family(d, c=fmpq(1)), fmpq(3, 2)),
                             ("k1 = -7 in place of -54/7", Family(d, k1=fmpq(-7)), fmpq(3, 2)),
                             ("K = -1, cw = 0 (kernel of Theorem A) at beta = 5/4", Family(d, c=fmpq(0), k0=fmpq(-1), k1=fmpq(0)), fmpq(5, 4))):
        ok, log = certify_dimension(d, verbose=False, p=pw, sizes=sizes, maxboxes=150000)
        s0 = log.get("step0", {})
        a, b, c = grid_points(40)
        det = 1 + 2 * a * b * c - a * a - b * b - c * c
        fl = lambda q: float(Fraction(int(q.p), int(q.q)))
        Pg = P_float(a, b, c, d, fl(beta_w), fl(pw.c), lambda t: fl(pw.k0) + fl(pw.k1) * t)
        Pg[det < 1e-3] = -np.inf
        i = int(np.argmax(Pg))
        pt = [toq(a[i]), toq(b[i]), toq(c[i])]
        okw, val = certified_positive_point(pw, pt, beta_w)
        print(f"  C2 ({name}): certified = {ok}; Step 0: P(T) and grad P(T) zero: {s0.get('T')}; P(E), dP/db(E), dP/dc(E) zero: {s0.get('E')};"
              f" formulas R, R_E: {log.get('exact_tight')}; local steps: {log.get('local', 'passed')}; bulk search reached: {'bulk' in log}")
        print(f"      witness (a,b,c) = ({a[i]:.6f}, {b[i]:.6f}, {c[i]:.6f}), beta = {beta_w}: P = {val}; certified point of the elliptope with P > 0: {okw}")
    # C2b: tests the bulk search alone: with the local regions of the true family left out it must find a point with P > 0
    def bulk_only(pw, blo, bhi):
        reg = Regions(pw, fmpq(1, 4), fmpq(1, 10), fmpq(97537, 98304), fmpq(1, 16), use_TE=True)
        return bulk(pw, blo, bhi, reg, maxdepth=44, maxboxes=400000, witness=True)
    for name, pw, blo_w, bhi_w in (("cw = 1 in place of 6/7, beta in [1, 3/2]", Family(d, c=fmpq(1)), fmpq(1), fmpq(3, 2)),
                                   ("true family, beta in [3/2 + 1/50, 3/2 + 1/25]", p, fmpq(3, 2) + fmpq(1, 50), fmpq(3, 2) + fmpq(1, 25))):
        st = bulk_only(pw, blo_w, bhi_w)
        okw = False; val = None; wit = None
        if st["status"] == "fail":
            wit = st["witness"][0]
            okw, val = certified_positive_point(pw, [toq(wit[0]), toq(wit[1]), toq(wit[2])], wit[3])
        print(f"  C2b (tests the bulk search alone, {name}): status '{st['status']}' after {st['boxes']} boxes; witness (a,b,c,beta) = {wit};"
              f" P at the witness = {val}; certified point of the elliptope with P > 0: {okw}")
    # C3: beta above beta_c
    bhi = p.bc + fmpq(1, 50)
    okw, val = certified_positive_point(p, [p.t0] * 3, bhi)
    print(f"  C3 (d=3, beta = 3/2 + 1/50): P(T) = {val}; certified P(T) > 0: {okw}")
    ok, log = certify_dimension(d, verbose=False, sizes=sizes, beta_lo=p.bc + fmpq(1, 100), beta_hi=bhi)
    print(f"     verifier on beta in [3/2 + 1/100, 3/2 + 1/50]: certified = {ok}; {log.get('local')}")
    ok, log = certify_dimension(d, verbose=False, sizes=sizes, beta_lo=p.bc + fmpq(1, 100), beta_hi=bhi, use_TE=False, maxboxes=150000)
    print(f"     the same range, bulk search with no local regions at T and E: certified = {ok}; bulk status '{log.get('bulk')}' after {log.get('boxes')} boxes")
    # C4: plain three-point certificate above d - 2: P(0,0,0) = 6 (beta - (d-2)) for each kernel
    for (k0v, k1v) in ((fmpq(-1), fmpq(0)), (fmpq(-3), fmpq(5)), (fmpq(7, 2), fmpq(-9))):
        pk = Family(3, c=fmpq(0), k0=k0v, k1=k1v)
        okw, val = certified_positive_point(pk, [fmpq(0)] * 3, fmpq(11, 10))
        print(f"  C4 (d=3, beta=11/10, cw=0, K(t)={k0v}+({k1v})t): P(0,0,0) = {val}; certified > 0: {okw}")
    # C5: enclosures and derivative formulas, several d. Limits: 1e-15 against automatic differentiation (both in Arb,
    # 80 bits), 1e-6 against central differences with step 1e-5 (the differences have an error of order step^2).
    lim_ad, lim_fd = 1e-15, 1e-6
    for dd in (3, 5, 8, 12, 20):
        pd_ = Family(dd); rng = np.random.default_rng(100 + dd)
        bcf = dd * (dd - 1) / (dd + 1)
        bad = 0; n = 0; dev_ad = 0.0; dev_fd = 0.0
        for _ in range(60):
            m = rng.uniform(-0.9, 0.9, size=3); r = rng.uniform(0.001, 0.1, size=3)
            be = float(rng.uniform(dd - 2, bcf)); rb = float(rng.uniform(0.0, 0.05))
            enc = P_all(arb(m[0], r[0]), arb(m[1], r[1]), arb(m[2], r[2]), arb(be, rb), pd_, aexp)
            for _ in range(5):
                x = m + r * rng.uniform(-1, 1, size=3); bx = be + rb * rng.uniform(-1, 1)
                vals = P_all(arb(float(x[0])), arb(float(x[1])), arb(float(x[2])), arb(float(bx)), pd_, aexp)
                for e, v in zip(enc, vals):
                    n += 1
                    if not e.overlaps(v) or not e.contains(v.mid()):
                        bad += 1
            X = [arb(float(m[i])) for i in range(3)] + [arb(be)]
            J = P_val(*[Jet1.var(X[i], i, 4) for i in range(4)], pd_, jexp1)
            H = P_all(X[0], X[1], X[2], X[3], pd_, aexp)
            hstep = arb(1e-5)
            for i in range(4):
                dev_ad = max(dev_ad, float((J.g[i] - H[1 + i]).abs_upper()) / (1 + float(J.g[i].abs_upper())))
                Xp = list(X); Xm = list(X); Xp[i] = X[i] + hstep; Xm[i] = X[i] - hstep
                fd = (P_val(Xp[0], Xp[1], Xp[2], Xp[3], pd_, aexp) - P_val(Xm[0], Xm[1], Xm[2], Xm[3], pd_, aexp)) / (2 * hstep)
                dev_fd = max(dev_fd, float((fd - H[1 + i]).abs_upper()) / (1 + float(fd.abs_upper())))
        passed = bad == 0 and dev_ad <= lim_ad and dev_fd <= lim_fd
        print(f"  C5 (d={dd}): {n} sample values of (P, dP/da, dP/db, dP/dc, dP/dbeta) in random boxes: {bad} outside the ball enclosure;"
              f" hand-coded derivatives (a, b, c, beta) at 60 points: max relative deviation from automatic differentiation {dev_ad:.2e}"
              f" (limit {lim_ad:.0e}), from central differences {dev_fd:.2e} (limit {lim_fd:.0e}): {'PASS' if passed else 'FAIL'}")
    # C6: local test must fail on a region that is too large
    okT, nT = cover([(p.t0 - fmpq(1, 2), p.t0 + fmpq(1, 2))] * 3, test_T_hessian(p, arb(p.bc)), [fmpq(1, 2)] * 3, 3000)
    print(f"  C6 (tests Step T): Hessian test on a T-box of radius 1/2 (too large): passes = {okT} (expected False)")
    # C7: float cross-check of the family on a grid, and K = -1 on the cube
    for dd in (3, 4, 5):
        cw, k0, k1 = family_float(dd); bcf = dd * (dd - 1) / (dd + 1)
        mg = min(grid_margin(dd, be, cw, lambda t: k0 + k1 * t, 48)[0] for be in np.linspace(dd - 2, bcf, 6))
        g = np.linspace(-1, 1, 41); A, B, C = np.meshgrid(g, g, g, indexing="ij")
        mx = max(np.max(P_float(A, B, C, dd, be, 0.0, lambda t: -1 + 0 * t)) for be in np.linspace(0, dd - 2, 5))
        print(f"  C7 (floats, d={dd}): family: min grid margin over beta in [d-2, beta_c] = {mg:+.5f} (must be >= 0 up to grid effects);"
              f" K=-1: max P on the cube grid for beta in [0, d-2] = {mx:+.2e} (must be <= 0)")
    # C8: tests the audit: a damaged leaf list must fail (exact parts of the audit only)
    if ok0:
        K, L = log0["leaves_int"]
        rV, rT, e0, rE = [fmpq(1, x) for x in sizes[0]]
        aE = 1 - e0 * e0 / 2 + e0 ** 4 / 24
        run = lambda LL: audit_leaves(p, fmpq(d - 2), p.bc, rV, rT, aE, rE, K, LL, retest_arb=False)
        i_dir = next(i for i, x in enumerate(L) if x[0] in ("direct", "meanvalue"))
        i_big = max(range(len(L)), key=lambda i: L[i][2][0] - L[i][1][0])
        rule_b, lo_b, hi_b = L[i_big]
        hi_s = list(hi_b); hi_s[0] = (lo_b[0] + hi_b[0]) // 2
        cases = (("list not changed", L),
                 ("one leaf removed", L[:i_dir] + L[i_dir + 1:]),
                 ("one leaf two times", L + [L[i_dir]]),
                 ("one leaf made smaller", L[:i_big] + [(rule_b, lo_b, hi_s)] + L[i_big + 1:]),
                 ("rule of one 'P < 0' leaf changed to 'unordered'", L[:i_dir] + [("unordered", L[i_dir][1], L[i_dir][2])] + L[i_dir + 1:]))
        for name, LL in cases:
            res = run(LL)
            print(f"  C8 (tests the audit; {name}): cover proved = {res['ok']}; volume sum / root volume = {res['volume_ratio']};"
                  f" pairs with common interior points: {res['overlap_pairs']}; failures of the exact rule tests: {res['rule_failures']}")
    else:
        print("  C8: not run (C0 is not certified)")


# =====================================================================================================
# Part 6. Subcommand "search" (numerical falsification attempt)
# =====================================================================================================

def cmd_search(args):
    rng = np.random.default_rng(args.seed)
    print("== search: equilibria with beta in (d-2, beta_c), random and log-uniform weights (numerical) ==")
    for d in args.dims:
        bc = d * (d - 1) / (d + 1)
        cw, k0, k1 = family_float(d)
        rows = []
        for K in range(d + 1, args.kmax + 1):
            eqs, _ = find_equilibria(rng, d, K, (d - 2, bc), args.per_case, 40 * args.per_case)
            for X, w, beta, res in eqs:
                T = X @ X.T; W0 = w.sum()
                W = np.outer(w, w) * np.exp(-beta * T)
                N1 = np.sum(W * (1 - T))
                Qm = trans_matrix(X, w, beta)
                trA = W0 * np.trace(Qm) + cw * np.trace(Qm @ ((X.T * w) @ X))
                rows.append((np.trace(Qm) / N1, trA / (W0 * N1), full_hessian_min(X, w, beta) / N1,
                             np.linalg.eigvalsh(Qm)[0] / N1, np.linalg.matrix_rank(X, tol=1e-7) == d))
        if not rows:
            print(f"  d={d}: no equilibrium found"); continue
        R = np.array(rows, dtype=float)
        print(f"  d={d}: {len(R)} equilibria (K = {d + 1}..{args.kmax}); full rank: {int(R[:, 4].sum())}")
        print(f"     max S_tr/N1 = {R[:, 0].max():+.5f}; max tr(Qm A)/(W0 N1) = {R[:, 1].max():+.5f};"
              f" max lambda_min(Qm)/N1 = {R[:, 3].max():+.5f}; max lambda_min(Hessian)/N1 = {R[:, 2].max():+.5f}  (all must be < 0)")
    # the equal simplex just above and below beta_c
    for d in args.dims:
        V = np.eye(d + 1) - 1.0 / (d + 1)
        U, s, _ = np.linalg.svd(V)
        X = U[:, :d] * s[:d]; X /= np.linalg.norm(X, axis=1)[:, None]
        w = np.ones(d + 1); bc = d * (d - 1) / (d + 1)
        cw, _, _ = family_float(d)
        vals = []
        for beta in (bc - 0.05, bc, bc + 0.05):
            Qm = trans_matrix(X, w, beta)
            vals.append(f"beta={beta:.3f}: S_tr={np.trace(Qm):+.4f}, tr(Qm A)={(d + 1) * np.trace(Qm) + cw * np.trace(Qm @ (X.T @ X)):+.4f},"
                        f" lambda_min(Hess)={full_hessian_min(X, w, beta):+.4f}")
        print(f"  d={d}, equal simplex: " + " | ".join(vals))


# =====================================================================================================
# Part 7. Subcommand "fourpoint" (numerical probe, d = 3)
# =====================================================================================================

def four_configs(rng, n):
    unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    L = [unit(rng.normal(size=(n, 4, 3)))]
    X = unit(rng.normal(size=(n // 2, 4, 3))); X[:, 3] = X[:, 2]; L.append(X)
    X = unit(rng.normal(size=(n // 6, 4, 3))); X[:, 2] = X[:, 0]; X[:, 3] = X[:, 1]; L.append(X)
    X = unit(rng.normal(size=(n // 6, 4, 3))); X[:, 2] = X[:, 1]; X[:, 3] = X[:, 1]; L.append(X)
    for s in (0.3, 0.1, 0.03):
        base = unit(rng.normal(size=(n // 6, 1, 3)))
        L.append(unit(base + s * rng.normal(size=(n // 6, 4, 3))))
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / np.sqrt(3)
    L.append(tet[None])
    for s in (0.3, 0.1, 0.03, 0.01):
        L.append(unit(tet[None] + s * rng.normal(size=(n // 6, 4, 3))))
    for idx in ([0, 1, 2, 2], [0, 1, 1, 1], [0, 0, 1, 1]):
        L.append(tet[idx][None])
        L.append(unit(tet[idx][None] + 0.05 * rng.normal(size=(n // 12, 4, 3))))
    E = np.eye(3)
    X = np.zeros((n // 3, 4, 3)); X[:, :3] = E[None]; X[:, 3] = unit(rng.normal(size=(n // 3, 3))); L.append(X)
    for idx in ([0, 1, 2, 2], [0, 1, 2, 0]):
        L.append(E[idx][None])
    L.append(unit(np.concatenate([np.repeat(E[None], n // 6, 0), unit(rng.normal(size=(n // 6, 1, 3)))], 1)
                  + 0.1 * rng.normal(size=(n // 6, 4, 3))))
    th = rng.uniform(0, 2 * np.pi, size=(n // 3, 4))
    L.append(np.stack([np.cos(th), np.sin(th), 0 * th], -1))
    X = unit(rng.normal(size=(n // 6, 4, 3))); X[:, 1] = -X[:, 0]; L.append(X)
    X = unit(rng.normal(size=(n // 6, 4, 3))); X[:, 1] = -X[:, 0]; X[:, 3] = -X[:, 2]; L.append(X)
    return np.concatenate(L, 0)


def four_build(X, beta, monos, d=3):
    """Symmetrized four-point function: sum over the 24 orders (i,j,k,l) of
    psi(t_ij) + K(t_ik, t_il, t_kl) h(t_ij) (t_jk - t_ij t_ik), K = sum of monomials p^a q^b r^c."""
    T = np.clip(np.einsum('mia,mja->mij', X, X), -1, 1)
    M = X.shape[0]
    P0 = np.zeros(M); C = np.zeros((M, len(monos)))
    h = np.exp(-beta * T); psi = h * F_d(T, d, beta)
    for (i, j, k, l) in itertools.permutations(range(4)):
        P0 += psi[:, i, j]
        f = h[:, i, j] * (T[:, j, k] - T[:, i, j] * T[:, i, k])
        pw = T[:, i, k]; qw = T[:, i, l]; rw = T[:, k, l]
        for n, (al, bb, ga) in enumerate(monos):
            C[:, n] += pw ** al * qw ** bb * rw ** ga * f
    dl = sum(1 - T[:, a_, b_] for a_ in range(4) for b_ in range(a_ + 1, 4))
    return P0, C, dl, T


def cmd_fourpoint(args):
    from scipy.optimize import linprog
    d = 3
    print("== fourpoint: LP probe for d = 3, plain translation trace, multiplier u_i = sum_kl w_k w_l K(t_ik, t_il, t_kl) x_k ==")
    print("   constraints: sampled four-point configurations on S^2 (random, coincident points, near collapse, tetrahedron and")
    print("   neighbours, orthonormal triple plus a point, planar, antipodal). Margin m: P4 + m delta4 <= 0. Numerical observation only.")
    X = four_configs(np.random.default_rng(5), args.four_samples)
    Xpool = four_configs(np.random.default_rng(99), 3 * args.four_samples)
    Xval = four_configs(np.random.default_rng(2026), 3 * args.four_samples)
    print(f"   {X.shape[0]} sample configurations; pool of {Xpool.shape[0]} configurations for {args.four_rounds} rounds of added violated points;")
    print(f"   {Xval.shape[0]} validation configurations that the LP does not see. 'LP' = margin of the last LP, 'val' = margin of its kernel on the validation set.")
    for D, label in ((0, "three-point kernel K(t_ik) of degree 3 inside the four-point inequality"), (2, "degree 2"), (3, "degree 3")):
        if D == 0:
            monos = [(i, 0, 0) for i in range(4)]
        else:
            monos = [(i, j, k) for i in range(D + 1) for j in range(D + 1 - i) for k in range(D + 1 - i - j)]
        out = []
        worst15 = None
        for beta in args.four_betas:
            Xs = X
            m_lp = m_val = float("nan")
            for rnd in range(args.four_rounds + 1):
                P0, C, dl, T = four_build(Xs, beta, monos)
                res = linprog(np.r_[np.zeros(len(monos)), -1.0], A_ub=np.hstack([C, dl[:, None]]), b_ub=-P0,
                              bounds=[(-200, 200)] * len(monos) + [(None, 10.0)], method="highs")
                if res.status != 0:
                    break
                m_lp = res.x[-1]
                if rnd < args.four_rounds:
                    P0t, Ct, dlt, Tt = four_build(Xpool, beta, monos)
                    viol = np.argsort(-(P0t + Ct @ res.x[:-1] + m_lp * dlt))[:400]
                    Xs = np.concatenate([Xs, Xpool[viol]], 0)
            if res.status == 0:
                P0v, Cv, dlv, Tv = four_build(Xval, beta, monos)
                val = P0v + Cv @ res.x[:-1]
                ok = dlv > 1e-9
                r = val[ok] / dlv[ok]
                i = int(np.argmax(r)); m_val = -r[i]
                if abs(beta - 1.5) < 1e-9:
                    slack = -(P0 + C @ res.x[:-1] + dl * m_lp)
                    worst15 = [np.round(T[j][np.triu_indices(4, 1)], 3) for j in np.argsort(slack)[:4]]
            out.append(f"beta={beta}: LP {m_lp:+.4f}, val {m_val:+.4f}")
        print(f"   {label} ({len(monos)} coefficients): " + " | ".join(out))
        if worst15 is not None:
            print("      active sample configurations at beta = 1.5 (t12 t13 t14 t23 t24 t34):", "; ".join(str(wv) for wv in worst15))
    print("   Note: the LP value is an upper bound of the true margin of the class (samples only).")


def cmd_larged(args):
    """Numerical observation for large d: multi-start maximization of P / (phi(a)+phi(b)+phi(c)) on the elliptope."""
    from scipy.optimize import minimize
    print("== larged: weighted-trace family (c*, K_d), maximum of P / (phi(a)+phi(b)+phi(c)) on the elliptope (numerical) ==")
    print("   phi(t) = exp(-beta t)(1 - t); coordinates (a, b, g) with c = a b + g sqrt((1-a^2)(1-b^2)), g in [-1, 1];")
    print("   L-BFGS-B from 400 start points for each (d, beta). A value < 0 supports P < 0; the value at beta_c must be 0 (tight points).")
    for d in args.dims:
        rng = np.random.default_rng(args.seed)
        cw, k0, k1 = family_float(d); bc = d * (d - 1) / (d + 1)
        Kf = lambda t: k0 + k1 * t
        out = []
        for beta in (d - 2, d - 2 + 0.5 * (bc - d + 2), bc - 1e-3, bc):
            def f(v):
                a, b, g = v
                c = a * b + math.sqrt(max((1 - a * a) * (1 - b * b), 0.0)) * g
                dl = math.exp(-beta * a) * (1 - a) + math.exp(-beta * b) * (1 - b) + math.exp(-beta * c) * (1 - c)
                return -float(P_float(a, b, c, d, beta, cw, Kf)) / max(dl, 1e-300)
            best = -math.inf; bp = None
            for sidx in range(400):
                if sidx % 3 == 0:
                    v0 = rng.uniform(-1, 1, size=3)
                elif sidx % 3 == 1:
                    v0 = np.clip(np.r_[rng.normal(0, 3.0 / d, size=2), rng.uniform(-1, 1)], -1, 1)
                else:
                    v0 = np.clip(np.r_[1 - abs(rng.normal(0, 0.05)), rng.normal(0, 3.0 / d), rng.uniform(-1, 1)], -1, 1)
                res = minimize(f, v0, bounds=[(-1, 1)] * 3, method="L-BFGS-B")
                a, b, g = res.x
                c = a * b + math.sqrt(max((1 - a * a) * (1 - b * b), 0.0)) * g
                if 3 - a - b - c < 1e-6:
                    continue
                if -res.fun > best:
                    best = -res.fun; bp = (a, b, c)
            out.append(f"beta={beta:.5f}: {best:+.3e} at ({bp[0]:+.4f}, {bp[1]:+.4f}, {bp[2]:+.4f})")
        print(f"  d={d}: " + " | ".join(out), flush=True)


# =====================================================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "symbolic", "lp", "planar", "certify", "controls", "audit", "search", "fourpoint", "larged", "all"])
    ap.add_argument("--dims", type=int, nargs="+", default=None, help="dimensions d")
    ap.add_argument("--controls", action="store_true", help="with 'certify': run the controls too")
    ap.add_argument("--prec", type=int, default=80, help="Arb precision in bits")
    ap.add_argument("--leaves-dir", default=None, help="with 'certify': write the leaf list of each d to this directory")
    ap.add_argument("--leaves-file", nargs="+", default=None, help="with 'audit': leaf files to audit")
    ap.add_argument("--grid", type=int, default=28, help="grid parameter N of the LP (N+1 points for each coordinate)")
    ap.add_argument("--degree", type=int, default=8, help="kernel degree of the plain LP")
    ap.add_argument("--planar-grid", type=int, default=90)
    ap.add_argument("--per-case", type=int, default=6, help="equilibria for each (d, K)")
    ap.add_argument("--kmax", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--four-samples", type=int, default=6000)
    ap.add_argument("--four-rounds", type=int, default=2)
    ap.add_argument("--four-betas", type=float, nargs="+", default=[1.0, 1.2, 1.3, 1.4, 1.45, 1.5, 1.55])
    args = ap.parse_args()
    np.set_printoptions(precision=5, suppress=True, linewidth=200)
    t0 = time.time()
    cmd = args.command
    if cmd == "check":
        cmd_check(args)
    elif cmd == "symbolic":
        args.dims = args.dims or [2, 3, 4, 5, 6, 8, 12, 20]
        cmd_symbolic(args)
    elif cmd == "lp":
        args.dims = args.dims or [3, 4, 5, 6, 7, 8]
        cmd_lp(args)
    elif cmd == "planar":
        cmd_planar(args)
    elif cmd == "certify":
        args.dims = args.dims or [3, 4, 5, 6, 7, 8]
        cmd_certify(args)
    elif cmd == "controls":
        cmd_controls(args)
    elif cmd == "audit":
        if not args.leaves_file:
            ap.error("audit needs --leaves-file")
        cmd_audit(args)
    elif cmd == "search":
        args.dims = args.dims or [3, 4]
        cmd_search(args)
    elif cmd == "fourpoint":
        cmd_fourpoint(args)
    elif cmd == "larged":
        args.dims = args.dims or [3, 8, 12, 20, 35, 50, 100, 200]
        cmd_larged(args)
    elif cmd == "all":
        dims = args.dims
        cmd_check(args)
        args.dims = dims or [2, 3, 4, 5, 6, 8, 12, 20]; cmd_symbolic(args)
        args.dims = dims or [3, 4, 5, 6, 7, 8]; cmd_lp(args)
        cmd_planar(args)
        args.dims = dims or [3, 4, 5, 6, 7, 8]; args.controls = True; cmd_certify(args)
        args.dims = dims or [3, 4]; cmd_search(args)
        cmd_fourpoint(args)
        args.dims = dims or [3, 8, 12, 20, 35, 50, 100, 200]; cmd_larged(args)
    print(f"[{cmd}: {time.time() - t0:.1f} s]")


if __name__ == "__main__":
    main()
