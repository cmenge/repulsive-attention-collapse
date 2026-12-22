#!/usr/bin/env python3
"""
The end point beta = -2/3 of the synchronization problem on the circle, for n divisible by 3.

Model (1):  x_i' = -(1/n) sum_j f(x_i - x_j),   f(t) = sin(t) exp(beta cos t).

Context.  Polyanskiy, Rigollet, Yao (arXiv:2507.22857): the equal triangle of three clusters
is stable for beta < -2/3.  A. Dunkley (https://github.com/adriandunkley/Attention-Sync-Threshold-Lean):
conditional synchronization for beta > -2/3; the end point is left open there.
This program belongs to the report results/circle_endpoint.md.  An AI model wrote the program
and the report.  No person has checked them.

The program has two kinds of commands.

  symbolic   exact checks with sympy (the facts at the equal triangle, the form of the
             equations near the triangle, the reduced system of three clusters, its polar
             form, the cubic term of the energy and the two rates of the blown-up equilibria)
  control    numerical observation: starts with a mirror symmetry go to the triangle at
             beta = -2/3; the distance decreases like 1/t (the test of the criterion)
  global     numerical observation: random starts on the torus, three values of beta
  local      numerical observation: random starts near the triangle, three values of beta
  ring       numerical observation: the reduced system (n = 3), a ring of starts round
             the triangle; where does the exit direction change?
  scan       numerical observation: a line of starts across the set that goes to the
             triangle (n = 3, 6, 12); the exit direction changes one time on the line

All random choices have fixed seeds.  The numerical commands give observations, not proofs.
The symbolic command checks identities; the proofs are in the report.

Run for example:
  PYTHONDONTWRITEBYTECODE=1 python3 src/fable_circle_endpoint.py symbolic
  PYTHONDONTWRITEBYTECODE=1 python3 src/fable_circle_endpoint.py local --beta m23 --n 3,6
The names of the beta values are: m70 = -0.70, m23 = -2/3, m63 = -0.63.
"""

import argparse
import math
import sys
import time

import numpy as np

T0 = 2.0 * math.pi / 3.0
BETAS = {"m70": -0.70, "m23": -2.0 / 3.0, "m63": -0.63}
BETA_NAMES = {"m70": "-0.70", "m23": "-2/3", "m63": "-0.63"}
SEED = 20261222

# 3c = |f''(t0)| / (2 sqrt 6) at beta = -2/3; the reduced system has rho' = -3c rho^2 on
# the three incoming rays (checked by the command "symbolic").
THREE_C = 5.0 * math.sqrt(2.0) * math.exp(1.0 / 3.0) / 24.0


# ----------------------------------------------------------------------------------------
# numerical kernel
# ----------------------------------------------------------------------------------------

def rhs(x, beta):
    """Right side of model (1) for a batch x of shape (N, n)."""
    c = np.cos(x)
    s = np.sin(x)
    cd = c[:, :, None] * c[:, None, :] + s[:, :, None] * s[:, None, :]   # cos(x_i - x_j)
    sd = s[:, :, None] * c[:, None, :] - c[:, :, None] * s[:, None, :]   # sin(x_i - x_j)
    return -(sd * np.exp(beta * cd)).mean(axis=2)


def rk4(x, beta, h, steps):
    """Classical Runge-Kutta method of order 4 with the fixed step h."""
    for _ in range(steps):
        k1 = rhs(x, beta)
        k2 = rhs(x + 0.5 * h * k1, beta)
        k3 = rhs(x + 0.5 * h * k2, beta)
        k4 = rhs(x + h * k3, beta)
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


def order1(x):
    """|mean of exp(i x)|; it is 1 exactly for a synchronized state."""
    return np.abs(np.exp(1j * x).mean(axis=1))


E1 = math.sqrt(2.0 / 3.0) * np.array([1.0, -0.5, -0.5])
E2 = math.sqrt(2.0 / 3.0) * np.array([0.0, math.sqrt(3.0) / 2.0, -math.sqrt(3.0) / 2.0])


def tri_coords(x):
    """Coordinates relative to the nearest equal triangle.

    The phase of the third harmonic gives the corners.  Each token goes to the nearest
    corner.  Returns
      ok    the three clusters have n/3 tokens each
      rho   Euclidean norm of the three gap deviations (alpha_1, alpha_2, alpha_3)
      phi   polar angle, alpha_k = rho sqrt(2/3) cos(phi - 2 pi (k-1)/3)
      zmax  largest distance of a token from the mean of its cluster
    """
    N, n = x.shape
    psi = np.angle(np.exp(3j * x).mean(axis=1)) / 3.0
    d = (x - psi[:, None]) / T0
    k = np.rint(d)
    dev = (d - k) * T0
    lab = np.mod(k, 3).astype(int)
    ok = np.ones(N, dtype=bool)
    means = np.zeros((N, 3))
    zmax = np.zeros(N)
    for c in range(3):
        mask = lab == c
        cnt = mask.sum(axis=1)
        ok &= cnt * 3 == n
        mu = (dev * mask).sum(axis=1) / np.maximum(cnt, 1)
        means[:, c] = mu
        zmax = np.maximum(zmax, np.abs((dev - mu[:, None]) * mask).max(axis=1))
    al = np.stack([means[:, 1] - means[:, 0], means[:, 2] - means[:, 1],
                   means[:, 0] - means[:, 2]], axis=1)
    rho = np.sqrt((al ** 2).sum(axis=1))
    phi = np.arctan2(al @ E2, al @ E1)
    return ok, rho, phi, zmax


def triangle_state(n):
    m = n // 3
    return np.repeat(np.array([0.0, T0, 2.0 * T0]), m)


def gap_point(rho, phi):
    """Cluster positions (y_0, y_1, y_2) with the gap deviations of polar form (rho, phi)."""
    al = rho * (math.cos(phi) * E1 + math.sin(phi) * E2)      # alpha_1, alpha_2, alpha_3
    y0 = 0.0
    y1 = y0 + T0 + al[0]
    y2 = y1 + T0 + al[1]
    return np.array([y0, y1, y2])


def parse_list(text, conv):
    return [conv(t) for t in text.split(",") if t]


# ----------------------------------------------------------------------------------------
# command: symbolic
# ----------------------------------------------------------------------------------------

def cmd_symbolic(args):
    import sympy as sp

    passed = [0, 0]

    def check(name, cond):
        passed[1] += 1
        ok = bool(cond)
        passed[0] += ok
        print("  [%s] %s" % ("ok" if ok else "FAIL", name))

    def is_zero(e):
        e = sp.simplify(e)
        if e == 0:
            return True
        return sp.simplify(sp.expand_trig(sp.expand(e))) == 0

    t, s, be = sp.symbols("t s beta", real=True)
    f = sp.sin(t) * sp.exp(be * sp.cos(t))
    t0 = 2 * sp.pi / 3
    B = sp.Rational(-2, 3)
    f1 = sp.diff(f, t)
    f2 = sp.diff(f, t, 2)

    print("S1. The function f at beta = -2/3")
    check("f'(t) = exp(beta cos t) (cos t - beta sin^2 t)",
          is_zero(f1 - sp.exp(be * sp.cos(t)) * (sp.cos(t) - be * sp.sin(t) ** 2)))
    check("f'(0) = exp(beta)  (it is exp(-2/3), not 1, at beta = -2/3)",
          is_zero(f1.subs(t, 0) - sp.exp(be)))
    check("f'(2 pi/3) = -(3 beta + 2) exp(-beta/2)/4", is_zero(f1.subs(t, t0) + (3 * be + 2) * sp.exp(-be / 2) / 4))
    check("f'(2 pi/3) = 0 at beta = -2/3", is_zero(f1.subs({t: t0, be: B})))
    f2v = sp.simplify(f2.subs({t: t0, be: B}))
    check("f''(2 pi/3) = -(5 sqrt 3/6) exp(1/3) at beta = -2/3", is_zero(f2v + 5 * sp.sqrt(3) * sp.exp(sp.Rational(1, 3)) / 6))
    check("f(2 pi/3) = (sqrt 3/2) exp(1/3) at beta = -2/3",
          is_zero(f.subs({t: t0, be: B}) - sp.sqrt(3) * sp.exp(sp.Rational(1, 3)) / 2))
    print("     f''(2 pi/3) = %s = %.12f" % (f2v, float(f2v)))
    lam = sp.exp(B) / 3
    print("     lambda = exp(-2/3)/3 = %.12f" % float(lam))

    print("S2. The equal triangle with n/3 tokens at each corner, beta = -2/3, exact")
    fB = f.subs(be, B)
    f1B = f1.subs(be, B)
    for n in (3, 6, 9, 12):
        m = n // 3
        pos = [sp.Integer(0)] * m + [t0] * m + [2 * t0] * m
        force = [sp.simplify(-sum(fB.subs(t, pos[i] - pos[j]) for j in range(n)) / n) for i in range(n)]
        check("n = %d: each force is zero (stationary state)" % n, all(v == 0 for v in force))
        H = sp.zeros(n, n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    H[i, j] = sp.simplify(f1B.subs(t, pos[i] - pos[j])) / n
            H[i, i] = -sum(H[i, j] for j in range(n) if j != i)
        # H is the Hessian of En (Lemma F of the report circle_certified_certificates.md)
        cl = [[i for i in range(n) if i // m == k] for k in range(3)]
        null_ok = all(sp.simplify(H * sp.Matrix([1 if i in c else 0 for i in range(n)])) == sp.zeros(n, 1) for c in cl)
        check("n = %d: the three cluster vectors are in the null space of Hess En" % n, null_ok)
        trans_ok = True
        ntrans = 0
        for c in cl:
            for i in c[1:]:
                w = sp.zeros(n, 1)
                w[c[0]] = 1
                w[i] = -1
                ntrans += 1
                trans_ok &= sp.simplify(H * w + lam * w) == sp.zeros(n, 1)
        check("n = %d: Hess En w = -(exp(-2/3)/3) w for %d independent vectors w with sum zero in each cluster"
              % (n, ntrans), trans_ok and ntrans == n - 3)
        vs = sp.symbols("v0:%d" % n, real=True)
        v = sp.Matrix(vs)
        Q = -sp.Rational(2, n) * (v.T * H * v)[0, 0]
        Qexp = sp.exp(B) / n ** 2 * sum((vs[i] - vs[j]) ** 2 for c in cl for i in c for j in c)
        check("n = %d: Q(v) = (exp(-2/3)/n^2) sum over ordered pairs in one cluster of (v_i - v_j)^2" % n,
              sp.simplify(sp.expand(Q - Qexp)) == 0)

    print("S3. The equations in the coordinates (y, z): x_i = y_k + z_i for i in cluster k (general beta)")
    for n in (6, 9):
        m = n // 3
        ys = sp.symbols("y0:3", real=True)
        zs = sp.symbols("z0:%d" % n, real=True)
        lab = [i // m for i in range(n)]
        xs = [ys[lab[i]] + zs[i] for i in range(n)]
        F = [-sum(f.subs(t, xs[i] - xs[j]) for j in range(n)) / n for i in range(n)]
        zero = {z: 0 for z in zs}
        F0 = [sp.simplify(e.subs(zero)) for e in F]
        check("n = %d: for z = 0 the tokens of one cluster have the same velocity (C is invariant)" % n,
              all(is_zero(F0[i] - F0[lab[i] * m]) for i in range(n)))
        red = [-(sum(f.subs(t, ys[k] - ys[l]) for l in range(3))) / 3 for k in range(3)]
        check("n = %d: on C the cluster positions obey y_k' = -(1/3) sum_l f(y_k - y_l)" % n,
              all(is_zero(F0[k * m] - red[k]) for k in range(3)))
        M = sp.Matrix(n, n, lambda i, j: sp.diff(F[i], zs[j]).subs(zero))
        P = sp.zeros(3, n)
        for k in range(3):
            for j in range(n):
                P[k, j] = sum(M[i, j] for i in range(n) if lab[i] == k) / m
        basis = []
        for k in range(3):
            idx = [i for i in range(n) if lab[i] == k]
            for i in idx[1:]:
                w = sp.zeros(n, 1)
                w[idx[0]] = 1
                w[i] = -1
                basis.append(w)
        check("n = %d: d(y')/dz = 0 at z = 0 on the space Z, for each y and each beta (thus h = O(|z|^2))" % n,
              all(is_zero(e) for w in basis for e in (P * w)))
        tri = {ys[0]: 0, ys[1]: t0, ys[2]: 2 * t0, be: B}
        Mt = M.subs(tri).applyfunc(sp.simplify)
        Pt = P.subs(tri).applyfunc(sp.simplify)
        okz = True
        for w in basis:
            dz = Mt * w - sp.Matrix([sum(Pt[lab[i], j] * w[j] for j in range(n)) for i in range(n)])
            okz &= sp.simplify(dz + lam * w) == sp.zeros(n, 1)
        check("n = %d: at the triangle and beta = -2/3, d(z')/dz = -(exp(-2/3)/3) Id on Z" % n, okz)

    print("S4. The reduced system of three clusters of mass 1/3 (beta = -2/3)")
    a, b, c = sp.symbols("a b c", real=True)
    ys = sp.symbols("y0:3", real=True)
    fgen = lambda u: f.subs(t, u)
    red = [-(sum(fgen(ys[k] - ys[l]) for l in range(3))) / 3 for k in range(3)]
    sub = {ys[0]: 0, ys[1]: a, ys[2]: a + b}
    da = sp.simplify((red[1] - red[0]).subs(sub))
    db = sp.simplify((red[2] - red[1]).subs(sub))
    cc = 2 * sp.pi - a - b
    check("a' = (1/3)(f(b) + f(c) - 2 f(a)) with c = 2 pi - a - b",
          is_zero(da - (fgen(b) + fgen(cc) - 2 * fgen(a)) / 3))
    check("b' = (1/3)(f(a) + f(c) - 2 f(b))", is_zero(db - (fgen(a) + fgen(cc) - 2 * fgen(b)) / 3))
    # gap deviations, second order terms
    eps, A1, A2 = sp.symbols("epsilon A1 A2", real=True)
    A3 = -A1 - A2
    fa = lambda u: fB.subs(t, t0 + eps * u)
    field = [-(fa(A) - (fa(A1) + fa(A2) + fa(A3)) / 3) for A in (A1, A2, A3)]
    absf2 = -f2v
    okq = True
    for A, e in zip((A1, A2, A3), field):
        ser = sp.series(e, eps, 0, 3).removeO()
        want = absf2 / 2 * (A ** 2 - (A1 ** 2 + A2 ** 2 + A3 ** 2) / 3) * eps ** 2
        okq &= sp.simplify(sp.expand(ser - want)) == 0
    check("alpha_k' = (|f''(t0)|/2) (alpha_k^2 - mean of alpha_l^2) + O(|alpha|^3); no linear term", okq)
    # polar form
    rho, phi = sp.symbols("rho phi", real=True)
    al = [rho * sp.sqrt(sp.Rational(2, 3)) * sp.cos(phi - 2 * sp.pi * k / 3) for k in range(3)]
    check("the polar form has alpha_1 + alpha_2 + alpha_3 = 0 and |alpha| = rho",
          is_zero(sum(al)) and is_zero(sum(x ** 2 for x in al) - rho ** 2))
    q = [absf2 / 2 * (x ** 2 - sum(y ** 2 for y in al) / 3) for x in al]      # quadratic part
    e1 = [sp.sqrt(sp.Rational(2, 3)) * v for v in (1, -sp.Rational(1, 2), -sp.Rational(1, 2))]
    e2 = [sp.sqrt(sp.Rational(2, 3)) * v for v in (0, sp.sqrt(3) / 2, -sp.sqrt(3) / 2)]
    u1 = sum(x * y for x, y in zip(al, e1))
    u2 = sum(x * y for x, y in zip(al, e2))
    check("u_1 = rho cos phi and u_2 = rho sin phi in the orthonormal basis (e_1, e_2)",
          is_zero(u1 - rho * sp.cos(phi)) and is_zero(u2 - rho * sp.sin(phi)))
    du1 = sum(x * y for x, y in zip(q, e1))
    du2 = sum(x * y for x, y in zip(q, e2))
    c3 = 5 * sp.sqrt(2) * sp.exp(sp.Rational(1, 3)) / 24        # 3c
    Rhat0 = sp.simplify((sp.cos(phi) * du1 + sp.sin(phi) * du2) / rho ** 2)
    Phat0 = sp.simplify((sp.cos(phi) * du2 - sp.sin(phi) * du1) / rho ** 2)
    check("rho'/rho^2 -> 3c cos(3 phi) with 3c = 5 sqrt(2) exp(1/3)/24 = |f''(t0)|/(2 sqrt 6)",
          is_zero(Rhat0 - c3 * sp.cos(3 * phi)) and is_zero(c3 - absf2 / (2 * sp.sqrt(6))))
    check("phi'/rho -> -3c sin(3 phi)", is_zero(Phat0 + c3 * sp.sin(3 * phi)))
    print("     3c = %.12f, 1/(3c) = %.12f" % (float(c3), float(1 / c3)))
    for k, ph in enumerate((sp.pi / 3, sp.pi, 5 * sp.pi / 3)):
        r_rate = Rhat0.subs(phi, ph)
        p_rate = sp.diff(Phat0, phi).subs(phi, ph)
        check("incoming direction phi = %s: radial rate -3c, angular rate +9c, quotient -3" % ph,
              is_zero(r_rate + c3) and is_zero(p_rate - 3 * c3) and is_zero(p_rate / r_rate + 3))
    for k, ph in enumerate((sp.Integer(0), 2 * sp.pi / 3, 4 * sp.pi / 3)):
        check("outgoing direction phi = %s: radial rate +3c, angular rate -9c" % ph,
              is_zero(Rhat0.subs(phi, ph) - c3) and is_zero(sp.diff(Phat0, phi).subs(phi, ph) + 3 * c3))
    # the isosceles rays
    sdot = (fB.subs(t, t0 - 2 * s) - fB.subs(t, t0 + s)) / 3
    full = [-(fB.subs(t, t0 + A) - (fB.subs(t, t0 - 2 * s) + 2 * fB.subs(t, t0 + s)) / 3) for A in (-2 * s, s, s)]
    check("the line alpha = (-2s, s, s) is invariant, and s' = (1/3)(f(t0 - 2s) - f(t0 + s))",
          is_zero(full[1] - full[2]) and is_zero(full[1] - sdot) and is_zero(full[0] + 2 * sdot))
    ser = sp.series(sdot, s, 0, 3).removeO()
    check("s' = -(|f''(t0)|/2) s^2 + O(s^3): s decreases to 0 for small s > 0",
          sp.simplify(ser + absf2 / 2 * s ** 2) == 0)
    check("on this line rho = sqrt(6) s and phi = pi (for s > 0)",
          is_zero((u1.subs({phi: sp.pi})) + rho) and is_zero(sp.sqrt(6) * sp.sqrt(sp.Rational(2, 3)) / 2 - 1))

    # the energy on the cluster manifold and its cubic term
    Gf = (sp.exp(be) - sp.exp(be * sp.cos(t))) / be
    check("G(t) = (exp(beta) - exp(beta cos t))/beta has G' = f and G(0) = 0",
          is_zero(sp.diff(Gf, t) - f) and Gf.subs(t, 0) == 0)
    GB = Gf.subs(be, B)
    for n in (3, 6):
        m = n // 3
        pos = [sp.Integer(0)] * m + [a] * m + [a + b] * m
        En = -sum(GB.subs(t, pos[i] - pos[j]) for i in range(n) for j in range(n)) / (2 * n)
        Wab = GB.subs(t, a) + GB.subs(t, b) + GB.subs(t, 2 * sp.pi - a - b)
        check("n = %d: on the cluster manifold En = -(n/9) (G(a) + G(b) + G(c))" % n,
              is_zero(En + sp.Rational(n, 9) * Wab))
    Wser = sp.series(sum(GB.subs(t, t0 + eps * A) for A in (A1, A2, A3)), eps, 0, 4).removeO()
    Wwant = 3 * GB.subs(t, t0) + f2v / 6 * (A1 ** 3 + A2 ** 3 + A3 ** 3) * eps ** 3
    check("G(a) + G(b) + G(c) = 3 G(t0) + (f''(t0)/6) (alpha_1^3 + alpha_2^3 + alpha_3^3) + O(|alpha|^4)",
          sp.simplify(sp.expand(Wser - Wwant)) == 0)
    check("alpha_1^3 + alpha_2^3 + alpha_3^3 = 3 alpha_1 alpha_2 alpha_3 if the sum of the alpha_k is zero",
          sp.expand(A1 ** 3 + A2 ** 3 + A3 ** 3 - 3 * A1 * A2 * A3) == 0)
    check("in the polar form alpha_1^3 + alpha_2^3 + alpha_3^3 = rho^3 cos(3 phi)/sqrt(6)",
          is_zero(sum(x ** 3 for x in al) - rho ** 3 * sp.cos(3 * phi) / sp.sqrt(6)))
    check("thus En = En(triangle) + (n/9) c rho^3 cos(3 phi) + O(rho^4) on the cluster manifold, c = |f''(t0)|/(6 sqrt 6)",
          is_zero(-f2v / 6 / sp.sqrt(6) - c3 / 3))
    check("d/ds cos(3 phi) = 9c (1 - cos^2(3 phi)) at rho = 0 (with d phi/ds = -3c sin(3 phi))",
          is_zero(-3 * sp.sin(3 * phi) * Phat0 - 3 * c3 * (1 - sp.cos(3 * phi) ** 2)))

    print("S5. Numerical spectrum of Hess En at the triangle (numpy), beta = -2/3")
    for n in (3, 6, 9, 12):
        x = triangle_state(n)
        d = x[:, None] - x[None, :]
        fp = np.exp(BETAS["m23"] * np.cos(d)) * (np.cos(d) + (2.0 / 3.0) * np.sin(d) ** 2)
        Hn = fp / n
        np.fill_diagonal(Hn, 0.0)
        np.fill_diagonal(Hn, -Hn.sum(axis=1))
        ev = np.sort(np.linalg.eigvalsh(Hn))
        nz = int((np.abs(ev) < 1e-12).sum())
        rest = ev[np.abs(ev) >= 1e-12]
        print("     n = %2d: %d eigenvalues with |value| < 1e-12; the other %d are in [%.12f, %.12f]"
              % (n, nz, len(rest), rest.min() if len(rest) else float("nan"), rest.max() if len(rest) else float("nan")))
        check("n = %d: 3 zero eigenvalues and n - 3 eigenvalues equal to -exp(-2/3)/3 (to 1e-12)" % n,
              nz == 3 and (len(rest) == 0 or np.abs(rest + math.exp(-2.0 / 3.0) / 3.0).max() < 1e-12))

    print("S6. An analytic function on the circle with a degenerate critical point that attracts an arc")
    th = sp.symbols("theta", real=True)
    E = sp.sin(th) ** 3
    dE = sp.diff(E, th)
    check("E = sin^3(theta): E'(0) = E''(0) = 0, E'''(0) = 6 (not a local maximum)",
          dE.subs(th, 0) == 0 and sp.diff(E, th, 2).subs(th, 0) == 0 and sp.diff(E, th, 3).subs(th, 0) == 6)
    check("E' = 3 sin^2(theta) cos(theta) > 0 at theta = -pi/4 (and on all of (-pi/2, 0))",
          is_zero(dE - 3 * sp.sin(th) ** 2 * sp.cos(th)) and dE.subs(th, -sp.pi / 4) > 0)

    print("RESULT: %d of %d symbolic checks pass" % (passed[0], passed[1]))
    return 0 if passed[0] == passed[1] else 1


# ----------------------------------------------------------------------------------------
# command: control
# ----------------------------------------------------------------------------------------

def cmd_control(args):
    beta = BETAS["m23"]
    print("Positive control at beta = -2/3: starts with a mirror symmetry (x -> -x with an exchange of tokens).")
    print("Theory of the report: the short gap is between the clusters 1 and 2; the state goes to the triangle;")
    print("rho(t) t 3c -> 1 with 3c = %.6f; cos(3 phi) = -1." % THREE_C)
    h = 0.5
    cases = [
        ("n = 3, isosceles, short gap", np.array([[0.0, T0 + 0.05, -(T0 + 0.05)]])),
        ("n = 6, mirror start, short gap", np.array([[0.03, -0.03, T0 + 0.07, T0 - 0.00, -(T0 + 0.07), -(T0 - 0.00)]])),
        ("n = 12, mirror start, short gap", np.array([[0.05, -0.05, 0.02, -0.02,
                                                        T0 + 0.10, T0 + 0.06, T0 + 0.01, T0 - 0.03,
                                                        -(T0 + 0.10), -(T0 + 0.06), -(T0 + 0.01), -(T0 - 0.03)]])),
        ("n = 6, mirror start, long gap (must leave)", np.array([[0.03, -0.03, T0 - 0.07, T0 + 0.00, -(T0 - 0.07), -(T0 + 0.00)]])),
    ]
    for name, x in cases:
        print(name)
        print("  %10s %14s %12s %12s %12s %10s" % ("t", "rho", "rho t 3c", "cos(3 phi)", "zmax", "|mean e^ix|"))
        tcur = 0.0
        for T in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
            x = rk4(x, beta, h, int(round((T - tcur) / h)))
            tcur = T
            ok, rho, phi, zm = tri_coords(x)
            R = order1(x)[0]
            if not ok[0] or R > 1 - 1e-9:
                print("  %10.0f  the state is not near a triangle; |mean e^ix| = %.12f" % (T, R))
                break
            print("  %10.0f %14.6e %12.6f %12.6f %12.3e %10.3e" % (T, rho[0], rho[0] * T * THREE_C, math.cos(3 * phi[0]), zm[0], R))
    return 0


# ----------------------------------------------------------------------------------------
# command: global
# ----------------------------------------------------------------------------------------

GLOBAL_N = {3: 200000, 6: 100000, 9: 50000, 12: 30000}
GLOBAL_T = [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800]


def cmd_global(args):
    h = 0.25
    batch = 5000
    print("Random starts, uniform on the torus. RK4, step %.2f. A run is 'synchronized' when |mean e^ix| > 1 - 1e-9." % h)
    print("'At the triangle': three clusters of n/3 tokens, rho < 1e-9 and zmax < 1e-9 (the run stops).")
    print("'Near a triangle': three clusters of n/3 tokens, rho < 0.3, zmax < 0.05, not yet at the triangle.")
    for bname in parse_list(args.beta, str):
        beta = BETAS[bname]
        for n in parse_list(args.n, int):
            N = int(args.N) if args.N else GLOBAL_N[n]
            rng = np.random.default_rng(SEED + 1000 * n + list(BETAS).index(bname))
            t_start = time.time()
            surv = []
            synced = 0
            for b0 in range(0, N, batch):
                x = rng.uniform(0.0, 2.0 * math.pi, (min(batch, N - b0), n))
                x = rk4(x, beta, h, int(round(GLOBAL_T[0] / h)))
                sy = order1(x) > 1 - 1e-9
                synced += int(sy.sum())
                surv.append(x[~sy])
            x = np.concatenate(surv, axis=0)
            at_tri = 0
            print("beta = %s, n = %d, N = %d" % (BETA_NAMES[bname], n, N))
            print("  %8s %12s %16s %14s %8s   %s" % ("T", "synchronized", "at the triangle", "near triangle", "other", "detail of the runs near a triangle"))
            tcur = GLOBAL_T[0]
            for T in GLOBAL_T:
                if T > tcur and len(x):
                    x = rk4(x, beta, h, int(round((T - tcur) / h)))
                    tcur = T
                detail = ""
                if len(x):
                    sy = order1(x) > 1 - 1e-9
                    ok, rho, phi, zm = tri_coords(x)
                    cv = ok & (rho < 1e-9) & (zm < 1e-9) & ~sy
                    near = ok & (rho < 0.3) & (zm < 0.05) & ~sy & ~cv
                    other = ~sy & ~cv & ~near
                    synced += int(sy.sum())
                    at_tri += int(cv.sum())
                    n_near, n_other = int(near.sum()), int(other.sum())
                    if n_near:
                        detail = "rho: min %.2e, median %.2e, max %.2e; cos(3 phi) < 0 for %d" % (
                            rho[near].min(), np.median(rho[near]), rho[near].max(), int((np.cos(3 * phi[near]) < 0).sum()))
                    x = x[~sy & ~cv]
                else:
                    n_near = n_other = 0
                print("  %8d %12d %16d %14d %8d   %s" % (T, synced, at_tri, n_near, n_other, detail))
                if len(x) == 0:
                    break
            print("  end: synchronized %d, at the triangle %d, not decided %d (of %d); time %.0f s"
                  % (synced, at_tri, len(x), N, time.time() - t_start), flush=True)
    return 0


# ----------------------------------------------------------------------------------------
# command: local
# ----------------------------------------------------------------------------------------

LOCAL_TAU = [2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0]
LOCAL_EPS = {3: [0.3, 0.1, 0.03, 0.01, 0.003, 0.001], 6: [0.3, 0.1, 0.03, 0.01, 0.003, 0.001],
             9: [0.3, 0.1, 0.03, 0.01, 0.003], 12: [0.3, 0.1, 0.03, 0.01, 0.003]}


def local_run(beta, n, N, eps, h, seed):
    """Starts: triangle + (uniform point of the ball of radius eps in R^n).
    Returns the counts at the checkpoints tau = eps t."""
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal((N, n))
    xi /= np.linalg.norm(xi, axis=1)[:, None]
    rad = rng.uniform(0.0, 1.0, N) ** (1.0 / n)
    x = triangle_state(n)[None, :] + eps * rad[:, None] * xi
    tcur = 0.0
    left = conv = sync_after = 0
    rows = []
    for tau in LOCAL_TAU:
        T = tau / eps
        while tcur < T - 1e-9 and len(x):
            steps = max(1, int(min(200, round((T - tcur) / h))))
            x = rk4(x, beta, h, steps)
            tcur += steps * h
            ok, rho, phi, zm = tri_coords(x)
            out = (~ok) | (rho > 0.5)
            cv = ok & (rho < 1e-10) & (zm < 1e-10)
            if out.any():
                y = rk4(x[out], beta, 0.25, 1600)          # 400 more time units
                sync_after += int((order1(y) > 1 - 1e-9).sum())
            left += int(out.sum())
            conv += int(cv.sum())
            x = x[~out & ~cv]
        if len(x):
            ok, rho, phi, zm = tri_coords(x)
            med = (np.median(rho) / eps, int((np.cos(3 * phi) < 0).sum()))
        else:
            med = (float("nan"), 0)
        rows.append((tau, len(x), left, sync_after, conv, med[0], med[1]))
        if len(x) == 0:
            break
    return rows


def cmd_local(args):
    h = float(args.h)
    print("Starts near the triangle: triangle + uniform point of the ball of radius eps in R^n. RK4, step %.2f." % h)
    print("A run 'left' when rho > 0.5 or the clusters do not have n/3 tokens each; it is then followed for 400 time units.")
    print("A run is 'at the triangle' when rho < 1e-10 and zmax < 1e-10. 'Remaining' = not left and not at the triangle.")
    print("tau = eps t. Columns: remaining | left | of these synchronized | at the triangle.")
    for bname in parse_list(args.beta, str):
        beta = BETAS[bname]
        for n in parse_list(args.n, int):
            N = int(args.N)
            eps_list = parse_list(args.eps, float) if args.eps else LOCAL_EPS[n]
            print("beta = %s, n = %d, N = %d" % (BETA_NAMES[bname], n, N))
            table = {}
            for eps in eps_list:
                t_start = time.time()
                seed = SEED + 7919 * n + int(round(1e6 * eps)) + 31 * list(BETAS).index(bname)
                rows = local_run(beta, n, N, eps, h, seed)
                table[eps] = rows
                for (tau, rem, left, sa, conv, med, ninc) in rows:
                    print("  eps %-6g tau %6.1f  T %9.0f | %5d | %5d | %5d | %5d |  median rho/eps %.3g, cos(3 phi) < 0 for %d"
                          % (eps, tau, tau / eps, rem, left, sa, conv, med, ninc))
                print("  eps %-6g time %.0f s" % (eps, time.time() - t_start), flush=True)
            print("  Summary: fraction of remaining runs (rows: eps; columns: tau = %s)" % ", ".join("%g" % v for v in LOCAL_TAU))
            for eps in eps_list:
                d = {r[0]: r[1] for r in table[eps]}
                last = table[eps][-1]
                vals = []
                for tau in LOCAL_TAU:
                    vals.append("%7.4f" % (d[tau] / N) if tau in d else "%7.4f" % 0.0)
                print("    eps %-6g %s   end: left %d (synchronized %d), at the triangle %d, remaining %d"
                      % (eps, " ".join(vals), last[2], last[3], last[4], last[1]))
    return 0


# ----------------------------------------------------------------------------------------
# commands: ring and scan
# ----------------------------------------------------------------------------------------

def exit_info(x, beta, h, tmax, rho_out=0.5, every=4):
    """Integrate the batch until rho > rho_out. The test is done after each block of
    'every' steps. Returns exit time, exit angle, smallest rho seen at the tests."""
    N = x.shape[0]
    t_exit = np.full(N, np.inf)
    phi_exit = np.full(N, np.nan)
    rho_min = np.full(N, np.inf)
    idx = np.arange(N)
    tcur = 0.0
    while len(idx) and tcur < tmax:
        x = rk4(x, beta, h, every)
        tcur += every * h
        ok, rho, phi, zm = tri_coords(x)
        rho_min[idx] = np.minimum(rho_min[idx], np.where(ok, rho, np.inf))
        out = (~ok) | (rho > rho_out)
        if out.any():
            t_exit[idx[out]] = tcur
            phi_exit[idx[out]] = np.where(ok[out], phi[out], np.nan)
            x = x[~out]
            idx = idx[~out]
    return t_exit, phi_exit, rho_min


def exit_label(phi_exit):
    """0, 1, 2 for the outgoing directions 0, 2 pi/3, 4 pi/3; -1 if there is no exit."""
    lab = np.full(len(phi_exit), -1)
    good = ~np.isnan(phi_exit)
    lab[good] = np.mod(np.rint(phi_exit[good] / T0), 3).astype(int)
    return lab


def cmd_ring(args):
    h = 0.25
    K = int(args.K)
    print("Reduced system (n = 3, three tokens). Ring of %d starts at rho_0, angles phi = (k + 1/2) 2 pi/%d. RK4, step %.2f." % (K, K, h))
    print("Exit: rho > 0.5. Exit label: the nearest of the directions 0, 2 pi/3, 4 pi/3.")
    for bname in parse_list(args.beta, str):
        beta = BETAS[bname]
        for rho0 in (0.05, 0.01):
            ang = (np.arange(K) + 0.5) * 2.0 * math.pi / K
            x = np.array([gap_point(rho0, a) for a in ang])
            t_exit, phi_exit, rho_min = exit_info(x, beta, h, tmax=float(args.tmax))
            lab = exit_label(phi_exit)
            ch = [k for k in range(K) if lab[k] != lab[(k + 1) % K]]
            print("beta = %s, rho_0 = %g: starts without exit before t = %g: %d; label counts (0, 1, 2): %s"
                  % (BETA_NAMES[bname], rho0, float(args.tmax), int((lab < 0).sum()), [int((lab == j).sum()) for j in range(3)]))
            print("  the label changes at %d places; between the angles (in units of pi): %s"
                  % (len(ch), ", ".join("%.4f..%.4f" % (ang[k] / math.pi, ang[(k + 1) % K] / math.pi) for k in ch)))
            fin = np.isfinite(t_exit)
            if fin.any():
                k_max = int(np.argmax(np.where(fin, t_exit, -1)))
                print("  longest exit time %.1f at phi = %.4f pi; largest deviation of an exit angle from its direction: %.3f rad"
                      % (t_exit[k_max], ang[k_max] / math.pi, np.nanmax(np.abs(phi_exit - T0 * np.rint(phi_exit / T0)))))
    return 0


def scan_start(n, rho0, s, z0):
    y = gap_point(rho0, math.pi + s)
    m = n // 3
    return np.repeat(y, m) + z0


def cmd_scan(args):
    beta = BETAS["m23"]
    h = 0.5
    rho0 = 0.05
    G = 200
    print("Line of starts across the set that goes to the triangle, beta = -2/3. RK4, step %.2f." % h)
    print("Start: clusters at the gap point (rho_0 = %g, phi = pi + s), plus a fixed vector z_0 with sum zero in each cluster." % rho0)
    print("Grid: %d values of s from -0.5 to 0.53 (s = 0 is not a grid point). Exit: rho > 0.5, tested each 2 time units." % G)
    print("Label 1: exit along 2 pi/3. Label 2: exit along 4 pi/3. Label -1: no exit.")
    for n in parse_list(args.n, int):
        m = n // 3
        nlines = 1 if n == 3 else int(args.lines)
        for j in range(nlines):
            rng = np.random.default_rng(SEED + 100 * n + j)
            zdir = rng.standard_normal(n)
            for k in range(3):
                zdir[k * m:(k + 1) * m] -= zdir[k * m:(k + 1) * m].mean()
            zdir = zdir / max(np.linalg.norm(zdir), 1e-300)
            norms = [0.0] if n == 3 else [float(args.z), 0.5 * float(args.z)]
            sstars = []
            for znorm in norms:
                z0 = zdir * znorm
                sgrid = np.linspace(-0.5, 0.53, G)
                x = np.array([scan_start(n, rho0, s, z0) for s in sgrid])
                t_exit, phi_exit, rho_min = exit_info(x, beta, h, tmax=20000.0)
                lab = exit_label(phi_exit)
                ch = [k for k in range(G - 1) if lab[k] != lab[k + 1]]
                print("n = %d, direction %d, |z_0| = %g: labels on the grid: %s; changes of the label: %d"
                      % (n, j, znorm, {int(v): int((lab == v).sum()) for v in np.unique(lab)}, len(ch)))
                if len(ch) != 1:
                    print("  more or less than one change: no bisection")
                    continue
                lo, hi = sgrid[ch[0]], sgrid[ch[0] + 1]
                lab_lo = lab[ch[0]]
                pts = []
                for it in range(int(args.bisect)):
                    mid = 0.5 * (lo + hi)
                    te, pe, rm = exit_info(np.array([scan_start(n, rho0, mid, z0)]), beta, h, tmax=4.0e5)
                    lb = exit_label(pe)[0]
                    pts.append((mid, te[0], rm[0], lb))
                    if lb < 0:
                        print("  bisection stops: no exit before t = 4e5 at s = %.15f" % mid)
                        break
                    if lb == lab_lo:
                        lo = mid
                    else:
                        hi = mid
                sstar = 0.5 * (lo + hi)
                sstars.append(sstar)
                print("  s* = %+.12f (width of the last interval %.1e)" % (sstar, hi - lo))
                sel = [(abs(p[0] - sstar), p[1], p[2]) for p in pts if 1e-7 < abs(p[0] - sstar) < 1e-2 and np.isfinite(p[1])]
                if len(sel) >= 4:
                    d = np.log(np.array([v[0] for v in sel]))
                    st = np.polyfit(d, np.log(np.array([v[1] for v in sel])), 1)[0]
                    sr = np.polyfit(d, np.log(np.array([v[2] for v in sel])), 1)[0]
                    print("  fit on %d points with 1e-7 < |s - s*| < 1e-2: exit time ~ |s - s*|^(%.3f), smallest rho ~ |s - s*|^(%.3f)"
                          % (len(sel), st, sr))
                for p in pts[::4]:
                    print("    s - s* = %+.3e  exit time %10.1f  smallest rho %.3e  label %d" % (p[0] - sstar, p[1], p[2], p[3]))
                sys.stdout.flush()
            if len(sstars) == 2 and sstars[1] != 0.0:
                print("  quotient s*(|z_0| = %g) / s*(|z_0| = %g) = %.4f  (4 if s* is quadratic in |z_0|)"
                      % (norms[0], norms[1], sstars[0] / sstars[1]))
    return 0


# ----------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("symbolic")
    sub.add_parser("control")
    p = sub.add_parser("global")
    p.add_argument("--beta", default="m70,m23,m63")
    p.add_argument("--n", default="3,6,9,12")
    p.add_argument("--N", default="")
    p = sub.add_parser("local")
    p.add_argument("--beta", default="m70,m23,m63")
    p.add_argument("--n", default="3,6,9,12")
    p.add_argument("--N", default="1000")
    p.add_argument("--eps", default="")
    p.add_argument("--h", default="0.5")
    p = sub.add_parser("ring")
    p.add_argument("--beta", default="m70,m23,m63")
    p.add_argument("--K", default="720")
    p.add_argument("--tmax", default="5000")
    p = sub.add_parser("scan")
    p.add_argument("--n", default="3,6,12")
    p.add_argument("--lines", default="2")
    p.add_argument("--z", default="0.05")
    p.add_argument("--bisect", default="24")
    args = ap.parse_args(argv)
    return {"symbolic": cmd_symbolic, "control": cmd_control, "global": cmd_global,
            "local": cmd_local, "ring": cmd_ring, "scan": cmd_scan}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
