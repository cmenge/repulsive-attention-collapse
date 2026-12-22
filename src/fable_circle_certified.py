#!/usr/bin/env python
"""Independent certified check of the three-point certificates for the circle model.

Model:  x_i' = -sum_j w_j f(x_i - x_j),   f(t) = sin(t) exp(beta cos t).

Source of the method and of the kernels (priority belongs to this source):
  A. Dunkley, "Three-point certificates for self-attention dynamics on the circle",
  https://github.com/adriandunkley/Attention-Sync-Threshold-Lean,
  commit cfbe87dba9d58a4f1f4459661b4b0d5d80962c56, file certificates/certificates.json.
This program is an independent verification.  It does not import or run code of that source.

Notation.  g(t) = f'(t) (1 - cos t).  K(t) = sum_m k_m sin(m t) with rational k_m.
Three-point kernel (definition):
    P_K(p1, p2, p3) = sum over the six orderings (i, j, k) of  g(p_i - p_j) + K(p_i - p_k) f(p_i - p_j).
Gap function, for a + b + c = 2 pi:
    S(a, b, c) = 2 (g(a) + g(b) + g(c)) - K(a)(f(b) + f(c)) - K(b)(f(a) + f(c)) - K(c)(f(a) + f(b)).
P_K(0, a, a + b) = S(a, b, 2 pi - a - b).

Coordinates: a = pi u, b = pi v, c = pi (2 - u - v).  The fundamental domain is the rational triangle
    F = {(u, v): 0 <= u <= v, u + 2 v <= 2}   with corners V = (0, 0), (0, 1), T = (2/3, 2/3).

Claim that the program certifies for one row (kernel K, beta range):
    for each beta in the range and each point of F except V:  S < 0.

All certified inequalities are inequalities between Arb balls (python-flint).  A comparison of
balls is true only if it is true for all points of the balls.  Boxes, beta ranges and kernel
coefficients are exact rationals.  pi enters only as an Arb ball.

Two engines compute the enclosures.  They share only the Arb library and the box logic.
    formula      gap function S, derivatives from formulas derived by hand
    definition   the definition of P_K at (0, a, a + b), derivatives by automatic differentiation

Subcommands:
    verify      certify rows of the table (default: all 11 rows, engine formula)
    controls    show that the verifier and the audits fail when they must
    crosscheck  compare the Arb enclosures with 50-digit mpmath values of an independent formula
    symbolic    exact identities with sympy
    identities  the three-point identity at stationary states found by Newton iteration
    margins     numerical observation (floating point): margins at the ends of the ranges
    compare     compare the frozen kernels of this file with a certificates.json file

The logical argument is in results/circle_certified_certificates.md.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import sys
import time
from fractions import Fraction as Fr

from flint import arb, fmpq, ctx
import flint

PREC_BITS = 96
ctx.prec = PREC_BITS
PI = arb.pi()
UNIT = arb(0, 1)          # a ball that contains [-1, 1]


def set_precision(bits):
    global PI
    ctx.prec = bits
    PI = arb.pi()


# Frozen kernels.  Copied from certificates/certificates.json of the commit named above.
# (type, beta_lo, beta_hi, numerators of k_1, k_2, ..., common denominator)
ROWS = [
    ("endpoint", Fr(-2, 3), Fr(-630000, 1000000), (-26, -26, 17), 18),
    ("regular", Fr(-630000, 1000000), Fr(-430000, 1000000), (-203, -198), 100),
    ("regular", Fr(-430000, 1000000), Fr(70000, 1000000), (-97, -70), 100),
    ("regular", Fr(70000, 1000000), Fr(570000, 1000000), (-101, -24), 100),
    ("regular", Fr(570000, 1000000), Fr(1070000, 1000000), (-122, -14), 100),
    ("regular", Fr(1070000, 1000000), Fr(1570000, 1000000), (-86, -32), 100),
    ("regular", Fr(1570000, 1000000), Fr(2070000, 1000000), (-66, -42), 100),
    ("regular", Fr(2070000, 1000000), Fr(2570000, 1000000), (-51, -50), 100),
    ("regular", Fr(2570000, 1000000), Fr(3070000, 1000000), (-24, -63), 100),
    ("regular", Fr(3070000, 1000000), Fr(3570000, 1000000), (-6, -58, -9), 100),
    ("regular", Fr(3570000, 1000000), Fr(4000000, 1000000), (12, -59, -15), 100),
]

TWO_THIRDS = Fr(2, 3)


# --------------------------------------------------------------------------------------------
# Part 1a.  Engine "formula": f, g, K at one angle and the gap function S.  The code is generic:
# the same lines run with Arb balls, with sympy expressions and with mpmath numbers (`be`).
# --------------------------------------------------------------------------------------------
class ArbBackend:
    @staticmethod
    def sin_cos(x):
        return x.sin_cos()

    @staticmethod
    def exp(x):
        return x.exp()


class Jet:
    """Values at one angle: f, f', f'', g, g', g'', K, K', K'', and d/dbeta of f and g."""
    __slots__ = ("f", "f1", "f2", "g", "g1", "g2", "K", "K1", "K2", "fb", "gb")


def jet(th, beta, kc, order, wbeta, be=ArbBackend):
    """kc: list of coefficients k_1, k_2, ... (None for a coefficient that is zero)."""
    J = Jet()
    s, c = be.sin_cos(th)
    E = be.exp(beta * c)
    s2 = s * s
    omc = 1 - c
    q1 = c - beta * s2                              # f' = E q1
    f1 = E * q1
    J.f = s * E
    J.f1 = f1
    J.g = f1 * omc
    K = K1 = K2 = 0
    for m, km in enumerate(kc, 1):
        if km is None:
            continue
        sm, cm = (s, c) if m == 1 else be.sin_cos(m * th)
        K = K + km * sm
        if order >= 1:
            K1 = K1 + (m * km) * cm
        if order >= 2:
            K2 = K2 - (m * m * km) * sm
    J.K, J.K1, J.K2 = K, K1, K2
    if wbeta:
        J.fb = c * J.f                              # d f / d beta
        J.gb = (c * f1 - E * s2) * omc              # d g / d beta
    if order >= 1:
        q2 = beta * beta * s2 - 3 * beta * c - 1    # f'' = E s q2
        f2 = E * s * q2
        J.f2 = f2
        J.g1 = f2 * omc + f1 * s
        if order >= 2:
            f3 = E * (q1 * q2 + s2 * (2 * beta * beta * c + 3 * beta))
            J.g2 = f3 * omc + 2 * f2 * s + f1 * c
    return J


def S_val(A, B, C):
    return 2 * (A.g + B.g + C.g) - A.K * (B.f + C.f) - B.K * (A.f + C.f) - C.K * (A.f + B.f)


def S_dbeta(A, B, C):
    return 2 * (A.gb + B.gb + C.gb) - A.K * (B.fb + C.fb) - B.K * (A.fb + C.fb) - C.K * (A.fb + B.fb)


def S_d1(P, Q, C):
    """dS/d(angle of P) with c = 2 pi - a - b.  P = A, Q = B gives dS/da."""
    return (2 * (P.g1 - C.g1) - P.K1 * (Q.f + C.f) + P.K * C.f1 - Q.K * (P.f1 - C.f1)
            + C.K1 * (P.f + Q.f) - C.K * P.f1)


def S_d2(P, Q, C):
    """Second derivative in the angle of P, with c = 2 pi - a - b."""
    return (2 * (P.g2 + C.g2) - P.K2 * (Q.f + C.f) + 2 * P.K1 * C.f1 - P.K * C.f2
            - Q.K * (P.f2 + C.f2) - C.K2 * (P.f + Q.f) + 2 * C.K1 * P.f1 - C.K * P.f2)


def S_d11(A, B, C):
    """Mixed second derivative d^2 S / da db, with c = 2 pi - a - b."""
    return (2 * C.g2 - A.K1 * (B.f1 - C.f1) - A.K * C.f2 - B.K1 * (A.f1 - C.f1) - B.K * C.f2
            - C.K2 * (A.f + B.f) + C.K1 * (A.f1 + B.f1))


# --------------------------------------------------------------------------------------------
# Part 1b.  Engine "definition": P_K from its definition, automatic differentiation.
# --------------------------------------------------------------------------------------------
def kernel_definition(p, beta, kc, sin_cos, exp):
    """P_K(p[0], p[1], p[2]): the sum over the six orderings (i, j, k) of
    g(p_i - p_j) + K(p_i - p_k) f(p_i - p_j).  Generic in the number type."""
    F, G, KK = {}, {}, {}
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            th = p[i] - p[j]
            s, c = sin_cos(th)
            E = exp(beta * c)
            F[i, j] = s * E
            G[i, j] = E * (c - beta * s * s) * (1 - c)
            K = 0
            for m, km in enumerate(kc, 1):
                if km is None:
                    continue
                K = K + km * (s if m == 1 else sin_cos(m * th)[0])
            KK[i, j] = K
    total = 0
    for (i, j, k) in itertools.permutations(range(3)):
        total = total + G[i, j] + KK[i, k] * F[i, j]
    return total


class AD:
    """Value, gradient and (optional) Hessian (upper triangle) of a function of n variables."""
    __slots__ = ("v", "d", "h")

    def __init__(self, v, d, h=None):
        self.v, self.d, self.h = v, d, h

    @staticmethod
    def pairs(n):
        return [(i, j) for i in range(n) for j in range(i, n)]

    def __add__(self, o):
        if isinstance(o, AD):
            h = None if self.h is None else [x + y for x, y in zip(self.h, o.h)]
            return AD(self.v + o.v, [x + y for x, y in zip(self.d, o.d)], h)
        return AD(self.v + o, self.d, self.h)

    __radd__ = __add__

    def __neg__(self):
        return AD(-self.v, [-x for x in self.d], None if self.h is None else [-x for x in self.h])

    def __sub__(self, o):
        return self + (-o)

    def __rsub__(self, o):
        return (-self) + o

    def __mul__(self, o):
        if isinstance(o, AD):
            n = len(self.d)
            d = [self.d[i] * o.v + self.v * o.d[i] for i in range(n)]
            h = None
            if self.h is not None:
                h = [self.h[t] * o.v + self.v * o.h[t] + self.d[i] * o.d[j] + self.d[j] * o.d[i]
                     for t, (i, j) in enumerate(AD.pairs(n))]
            return AD(self.v * o.v, d, h)
        return AD(self.v * o, [x * o for x in self.d], None if self.h is None else [x * o for x in self.h])

    __rmul__ = __mul__

    def compose(self, h0, h1, h2):
        """The function t -> H(self) for a scalar function H with enclosures h0, h1, h2 of
        H, H', H'' on the ball of the value."""
        n = len(self.d)
        d = [h1 * x for x in self.d]
        h = None
        if self.h is not None:
            h = [h2 * self.d[i] * self.d[j] + h1 * self.h[t] for t, (i, j) in enumerate(AD.pairs(n))]
        return AD(h0, d, h)


def ad_sin_cos(x):
    if isinstance(x, AD):
        s, c = x.v.sin_cos()
        return x.compose(s, c, -s), x.compose(c, -s, -c)
    return x.sin_cos()


def ad_exp(x):
    if isinstance(x, AD):
        e = x.v.exp()
        return x.compose(e, e, e)
    return x.exp()


# --------------------------------------------------------------------------------------------
# Part 2.  Balls from exact rationals.
# --------------------------------------------------------------------------------------------
def qa(q):
    """A ball that contains the rational number q."""
    q = Fr(q)
    return arb(fmpq(q.numerator, q.denominator))


def ball(lo, hi):
    """A ball that contains the interval [lo, hi] with rational end points."""
    lo, hi = Fr(lo), Fr(hi)
    if lo == hi:
        return qa(lo)
    return qa((lo + hi) / 2) + qa((hi - lo) / 2) * UNIT


def kernel_coeffs(knum, scale):
    return [None if n == 0 else qa(Fr(n, scale)) for n in knum]


def fup(x):
    """Float upper bound of |x| (for heuristics and reports only)."""
    return float(x.abs_upper())


class FormulaEngine:
    name = "formula"

    @staticmethod
    def _jets(kc, u0, u1, v0, v1, b0, b1, order, wbeta):
        a, b, c = PI * ball(u0, u1), PI * ball(v0, v1), PI * ball(2 - u1 - v1, 2 - u0 - v0)
        beta = ball(b0, b1)
        return (jet(a, beta, kc, order, wbeta), jet(b, beta, kc, order, wbeta),
                jet(c, beta, kc, order, wbeta))

    @staticmethod
    def first(kc, u0, u1, v0, v1, b0, b1):
        """Enclosures of S, dS/da, dS/db, dS/dbeta on the box."""
        A, B, C = FormulaEngine._jets(kc, u0, u1, v0, v1, b0, b1, 1, True)
        return S_val(A, B, C), S_d1(A, B, C), S_d1(B, A, C), S_dbeta(A, B, C)

    @staticmethod
    def value(kc, u, v, b):
        A, B, C = FormulaEngine._jets(kc, u, u, v, v, b, b, 0, False)
        return S_val(A, B, C)

    @staticmethod
    def hessian(kc, u0, u1, v0, v1, b0, b1):
        A, B, C = FormulaEngine._jets(kc, u0, u1, v0, v1, b0, b1, 2, False)
        return S_d2(A, B, C), S_d11(A, B, C), S_d2(B, A, C)

    @staticmethod
    def dbeta(kc, u0, u1, v0, v1, b0, b1):
        A, B, C = FormulaEngine._jets(kc, u0, u1, v0, v1, b0, b1, 0, True)
        return S_dbeta(A, B, C)


class DefinitionEngine:
    name = "definition"

    @staticmethod
    def first(kc, u0, u1, v0, v1, b0, b1):
        one, zero = arb(1), arb(0)
        a = AD(PI * ball(u0, u1), [one, zero, zero])
        b = AD(PI * ball(v0, v1), [zero, one, zero])
        beta = AD(ball(b0, b1), [zero, zero, one])
        S = kernel_definition([0, a, a + b], beta, kc, ad_sin_cos, ad_exp)
        return S.v, S.d[0], S.d[1], S.d[2]

    @staticmethod
    def value(kc, u, v, b):
        a, bb = PI * qa(u), PI * qa(v)
        return kernel_definition([0, a, a + bb], qa(b), kc, ad_sin_cos, ad_exp)

    @staticmethod
    def hessian(kc, u0, u1, v0, v1, b0, b1):
        one, zero = arb(1), arb(0)
        a = AD(PI * ball(u0, u1), [one, zero], [zero, zero, zero])
        b = AD(PI * ball(v0, v1), [zero, one], [zero, zero, zero])
        S = kernel_definition([0, a, a + b], ball(b0, b1), kc, ad_sin_cos, ad_exp)
        return S.h[0], S.h[1], S.h[2]

    @staticmethod
    def dbeta(kc, u0, u1, v0, v1, b0, b1):
        return DefinitionEngine.first(kc, u0, u1, v0, v1, b0, b1)[3]


ENGINES = {"formula": FormulaEngine, "definition": DefinitionEngine}


# --------------------------------------------------------------------------------------------
# Part 3.  Certified tests on boxes.
# --------------------------------------------------------------------------------------------
def box_enclosures(eng, kc, u0, u1, v0, v1, b0, b1):
    """Returns five balls: the enclosure of S on the box; S at the centre of the box; and the
    three terms of the mean value form.  Each term is (enclosure of a partial derivative on the
    box) x (half width of the box in that variable) x [-1, 1].  The half width in a is pi times
    the half width in u."""
    S, Sa, Sb, Sbeta = eng.first(kc, u0, u1, v0, v1, b0, b1)
    Sc = eng.value(kc, (u0 + u1) / 2, (v0 + v1) / 2, (b0 + b1) / 2)
    ea = Sa * (PI * qa((u1 - u0) / 2)) * UNIT
    eb = Sb * (PI * qa((v1 - v0) / 2)) * UNIT
    ebeta = Sbeta * qa((b1 - b0) / 2) * UNIT
    return S, Sc, ea, eb, ebeta


def test_negative(eng, kc, u0, u1, v0, v1, b0, b1):
    """Test S < 0 on the box [u0,u1] x [v0,v1] x [b0,b1] (coordinates u, v, beta).

    Returns ("N", upper bound)        S < 0 is certified on the whole box;
            ("W", lower bound)        S > 0 is certified at the centre of the box;
            ("U", e_space, e_beta)    no decision.
    Two certified tests.  (1) Direct enclosure of S on the box.  (2) Mean value form in the three
    variables (a, b, beta) about the centre m:
        S(x) = S(m) + dS/da(xi) (a - a_m) + dS/db(xi) (b - b_m) + dS/dbeta(xi) (beta - beta_m),
    xi on the segment from m to x; the box is convex, thus xi is in the box.
    """
    S, Sc, ea, eb, ebeta = box_enclosures(eng, kc, u0, u1, v0, v1, b0, b1)
    if S < 0:
        return ("N", float(S.upper()))
    bound = Sc + ea + eb + ebeta
    if bound < 0:
        return ("N", float(bound.upper()))
    if Sc > 0:
        return ("W", float(Sc.lower()))
    return ("U", fup(ea) + fup(eb), fup(ebeta))


def negdef(H):
    """Ball test: H_aa < 0 and H_aa H_bb - H_ab^2 > 0."""
    haa, hab, hbb = H
    return bool(haa < 0) and bool(haa * hbb - hab * hab > 0)


def certainly_not_negdef(H):
    haa, hab, hbb = H
    return bool(haa > 0) or bool(haa * hbb - hab * hab < 0)


def hessian_negative_definite(eng, kc, box, b0, b1, max_evals=20000, min_width=Fr(1, 3 << 14)):
    """Certify: the Hessian of S in (a, b) is negative definite at each point of box x [b0, b1].
    The sub-boxes come from bisection; their union is box x [b0, b1].
    Returns (ok, number of evaluations)."""
    stack = [(box[0], box[1], box[2], box[3], b0, b1)]
    n = 0
    while stack:
        u0, u1, v0, v1, c0, c1 = stack.pop()
        n += 1
        if n > max_evals:
            return False, n
        if negdef(eng.hessian(kc, u0, u1, v0, v1, c0, c1)):
            continue
        um, vm, cm = (u0 + u1) / 2, (v0 + v1) / 2, (c0 + c1) / 2
        if certainly_not_negdef(eng.hessian(kc, um, um, vm, vm, cm, cm)):
            return False, n
        if c1 > c0:
            n += 1
            if negdef(eng.hessian(kc, u0, u1, v0, v1, cm, cm)):
                stack += [(u0, u1, v0, v1, c0, cm), (u0, u1, v0, v1, cm, c1)]   # the width in beta is the problem
                continue
        if u1 - u0 < min_width:
            if c1 > c0 and c1 - c0 > (b1 - b0) / 4096:
                stack += [(u0, u1, v0, v1, c0, cm), (u0, u1, v0, v1, cm, c1)]
                continue
            return False, n
        stack += [(u0, um, v0, vm, c0, c1), (um, u1, v0, vm, c0, c1),
                  (u0, um, vm, v1, c0, c1), (um, u1, vm, v1, c0, c1)]
    return True, n


def dbeta_negative(eng, kc, box, b0, b1, max_evals=20000, min_width=Fr(1, 3 << 14)):
    """Certify: dS/dbeta < 0 at each point of box x [b0, b1].  Returns (ok, evaluations)."""
    stack = [(box[0], box[1], box[2], box[3], b0, b1)]
    n = 0
    while stack:
        u0, u1, v0, v1, c0, c1 = stack.pop()
        n += 1
        if n > max_evals:
            return False, n
        D = eng.dbeta(kc, u0, u1, v0, v1, c0, c1)
        if D < 0:
            continue
        if D > 0 or u1 - u0 < min_width:
            return False, n
        um, vm, cm = (u0 + u1) / 2, (v0 + v1) / 2, (c0 + c1) / 2
        for (x0, x1) in ((u0, um), (um, u1)):
            for (y0, y1) in ((v0, vm), (vm, v1)):
                stack += [(x0, x1, y0, y1, c0, cm), (x0, x1, y0, y1, cm, c1)]
    return True, n


# --------------------------------------------------------------------------------------------
# Part 4.  The cover of F x [beta_lo, beta_hi].
# A cell (k, i, j) is the square [i/d, (i+1)/d] x [j/d, (j+1)/d], d = 3 * 2^k, in (u, v).
# The six cells of level 0 cover the root rectangle [0, 2/3] x [0, 1], which contains F.
# A beta piece (l, m) is [lo + w m, lo + w (m + 1)], w = (hi - lo) / 2^l.
# A leaf is (k, i, j, l, m, status).  Status: "N" certified negative, "S" inside a special box,
# "O" the cell does not meet F.
# --------------------------------------------------------------------------------------------
def cell_box(k, i, j):
    d = 3 << k
    return Fr(i, d), Fr(i + 1, d), Fr(j, d), Fr(j + 1, d)


def beta_piece(lo, hi, l, m):
    w = (hi - lo) / (1 << l)
    return lo + w * m, lo + w * (m + 1)


def cell_outside_F(u0, u1, v0, v1):
    """Exact test: the closed box does not meet F = {0 <= u <= v, u + 2v <= 2}.
    For u0 >= 0 the box meets F if and only if u0 <= v1 and u0 + 2 v0 <= 2 (take u = u0)."""
    return u0 > v1 or u0 + 2 * v0 > 2


def inside(box, special):
    return special[0] <= box[0] and box[1] <= special[1] and special[2] <= box[2] and box[3] <= special[3]


def certified_positive(eng, kc, lo, open_lo, points):
    """Search a certified counterexample in a list of points (u, v, beta) of the root rectangle.
    The three gaps of a point are positive or zero.  The point of F with the same three gaps is
    (uf, vf).  S is evaluated at that point.  A value S > 0 proves that (uf, vf) is not V.
    Returns None or ((uf, vf, beta), lower bound of S)."""
    for (u, v, b) in points:
        if open_lo and b <= lo:
            continue                                # beta = lo is not in the range
        uf, vf, _ = sorted([u, v, 2 - u - v])
        val = eng.value(kc, uf, vf, b)
        if val > 0:
            return (uf, vf, b), float(val.lower())
    return None


def certify_region(eng, kc, lo, hi, specials, kmax=13, lmax=12, max_evals=400000, open_lo=False):
    """Depth-first subdivision.  Returns a dict with ok, the leaves and counters.
    If the result is not ok, the reason is "witness" (a certified counterexample), "budget" or
    "depth" (no decision)."""
    stack = [(0, i, j, 0, 0) for i in (1, 0) for j in (2, 1, 0)]
    leaves = []
    evals = 0
    worst = -1e300
    deepest_k = deepest_l = 0
    while stack:
        k, i, j, l, m = stack.pop()
        box = cell_box(k, i, j)
        if cell_outside_F(*box):
            leaves.append((k, i, j, l, m, "O"))
            continue
        if any(inside(box, s) for (_, s) in specials):
            leaves.append((k, i, j, l, m, "S"))
            continue
        b0, b1 = beta_piece(lo, hi, l, m)
        evals += 1
        res = test_negative(eng, kc, box[0], box[1], box[2], box[3], b0, b1)
        if res[0] == "N":
            leaves.append((k, i, j, l, m, "N"))
            worst = max(worst, res[1])
            deepest_k, deepest_l = max(deepest_k, k), max(deepest_l, l)
            continue
        if res[0] == "W":
            centre = ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2, (b0 + b1) / 2)
            w = certified_positive(eng, kc, lo, open_lo, [centre])
            if w is not None:
                return dict(ok=False, reason="witness", witness=w[0], value=w[1], evals=evals)
            res = ("U", 1.0, 0.0)
        if evals >= max_evals:
            return dict(ok=False, reason="budget", evals=evals)
        e_space, e_beta = res[1], res[2]
        if (e_beta > e_space and l < lmax) or (k >= kmax and l < lmax and b1 > b0):
            stack += [(k, i, j, l + 1, 2 * m + 1), (k, i, j, l + 1, 2 * m)]
        elif k < kmax:
            stack += [(k + 1, 2 * i + di, 2 * j + dj, l, m) for di in (1, 0) for dj in (1, 0)]
        else:
            # Depth limit.  The search came to a point where S is near zero.  Test the corners.
            corners = [(u, v, b) for u in box[0:2] for v in box[2:4] for b in (b0, b1)]
            w = certified_positive(eng, kc, lo, open_lo, corners)
            if w is not None:
                return dict(ok=False, reason="witness", witness=w[0], value=w[1], evals=evals)
            return dict(ok=False, reason="depth", evals=evals, cell=(k, i, j, l, m))
    return dict(ok=True, leaves=leaves, evals=evals, worst=worst, deepest_k=deepest_k, deepest_l=deepest_l)


def audit_cover(leaves, specials):
    """Exact audit, integers and rationals only.  It does not use the search order.

    (a) Each leaf is a cell x beta piece of the root rectangle x [lo, hi].
    (b) The leaves have disjoint interiors.
    (c) Counted in atoms (cells of the deepest level x beta pieces of the deepest level), the
        leaves have as many atoms as the root rectangle x [lo, hi].
    (a), (b), (c) imply that each atom lies in a leaf, thus the leaves cover the root x [lo, hi].
    (d) Each "O" leaf does not meet F.  Each "S" leaf lies in a special box.
    Returns (ok, message, counts)."""
    counts = {"N": 0, "S": 0, "O": 0}
    by_cell = {}
    kmax = max(x[0] for x in leaves)
    lmax = max(x[3] for x in leaves)
    total = 0
    seen = set()
    for (k, i, j, l, m, st) in leaves:
        if not (k >= 0 and l >= 0 and 0 <= i < (2 << k) and 0 <= j < (3 << k) and 0 <= m < (1 << l)):
            return False, "a leaf lies outside the root", counts
        if st not in counts:
            return False, "unknown status", counts
        if (k, i, j, l, m) in seen:
            return False, "a leaf occurs twice", counts
        seen.add((k, i, j, l, m))
        total += (1 << (2 * (kmax - k))) * (1 << (lmax - l))
        by_cell.setdefault((k, i, j), []).append((l, m))
        counts[st] += 1
        box = cell_box(k, i, j)
        if st == "O" and not cell_outside_F(*box):
            return False, "an O leaf meets F", counts
        if st == "S" and not any(inside(box, s) for (_, s) in specials):
            return False, "an S leaf is not in a special box", counts
    # (b): two leaves overlap if and only if their cells are nested and their beta pieces are nested.
    for (k, i, j, l, m, st) in leaves:
        for kk in range(k + 1):
            anc = (kk, i >> (k - kk), j >> (k - kk))
            for (l2, m2) in by_cell.get(anc, ()):
                if kk == k and (l2, m2) == (l, m):
                    continue
                nested = ((m >> (l - l2)) == m2) if l2 <= l else ((m2 >> (l2 - l)) == m)
                if nested:
                    return False, "two leaves overlap", counts
    if total != 6 * (1 << (2 * kmax)) * (1 << lmax):
        return False, "the leaves do not fill the root", counts
    return True, "cover is exact", counts


def audit_ranges(rows, lo_expected, hi_expected):
    """Exact audit of the union of the beta ranges.  If lo_1 < hi_1 = lo_2 < hi_2 = ... then
    (lo_1, hi_1] u [lo_2, hi_2] u ... = (lo_1, hi_last]."""
    if rows[0][1] != lo_expected or rows[-1][2] != hi_expected:
        return False
    if not all(r[1] < r[2] for r in rows):
        return False
    return all(rows[t][2] == rows[t + 1][1] for t in range(len(rows) - 1))


def endpoint_relations(knum, scale):
    """Exact: K(2 pi/3) = 0 and K'(2 pi/3) = 5 for K = sum (k_m/scale) sin(m t).
    sin(2 pi m/3) = 0, s, -s for m = 0, 1, 2 mod 3 (s = sqrt(3)/2); cos(2 pi m/3) = 1, -1/2, -1/2."""
    r1 = sum(Fr(n, scale) * (1 if m % 3 == 1 else -1 if m % 3 == 2 else 0) for m, n in enumerate(knum, 1))
    r2 = sum(Fr(n, scale) * m * (1 if m % 3 == 0 else Fr(-1, 2)) for m, n in enumerate(knum, 1))
    return r1 == 0 and r2 == 5


# --------------------------------------------------------------------------------------------
# Part 5.  One row.
# --------------------------------------------------------------------------------------------
KV_TRY = (2, 3, 4, 5, 6, 7)          # half side of the square at V: r = 1/(3 * 2^k), in units of pi
KR_TRY = (4, 5, 6, 7)                # size of the boxes at T and E: rho = 1/(3 * 2^k)


def special_box(name, rho):
    if name == "T":
        return (TWO_THIRDS - rho, TWO_THIRDS, TWO_THIRDS - rho, TWO_THIRDS + rho)
    return (Fr(0), rho, TWO_THIRDS - rho, TWO_THIRDS + rho)


def verify_row(args):
    """Certify one row.  args = (label, type, lo, hi, knum, scale, options)."""
    label, typ, lo, hi, knum, scale, opt = args
    set_precision(opt.get("prec", PREC_BITS))
    eng = ENGINES[opt.get("engine", "formula")]
    hb = opt.get("hess_budget", 20000)
    t0 = time.time()
    kc = kernel_coeffs(knum, scale)
    out = dict(label=label, type=typ, lo=str(lo), hi=str(hi), k=list(knum), scale=scale, ok=False,
               prec=ctx.prec, engine=eng.name, evals=0)
    specials = []
    hess_evals = 0

    def fail(reason):
        out.update(reason=reason, seconds=time.time() - t0, hess_evals=hess_evals)
        return out

    # Square at V: Hessian negative definite for each beta in [lo, hi].
    for kv in KV_TRY:
        r = Fr(1, 3 << kv)
        ok, n = hessian_negative_definite(eng, kc, (Fr(0), r, Fr(0), r), lo, hi, max_evals=hb)
        hess_evals += n
        if ok:
            out["r_V"] = str(r)
            specials.append(("V", (Fr(0), r, Fr(0), r)))
            break
    else:
        return fail("no square at V with a negative definite Hessian")
    if typ == "endpoint":
        if lo != -TWO_THIRDS:
            return fail("an endpoint row must start at -2/3")
        if not endpoint_relations(knum, scale):
            return fail("the exact relations K(2pi/3) = 0, K'(2pi/3) = 5 do not hold")
        for name in ("T", "E"):
            for kr in KR_TRY:
                rho = Fr(1, 3 << kr)
                box = special_box(name, rho)
                ok1, n1 = hessian_negative_definite(eng, kc, box, lo, lo, max_evals=hb)   # beta = -2/3
                hess_evals += n1
                if not ok1:
                    continue
                ok2, n2 = dbeta_negative(eng, kc, box, lo, hi, max_evals=hb)             # all beta
                hess_evals += n2
                if ok2:
                    out["rho_" + name] = str(rho)
                    specials.append((name, box))
                    break
            else:
                return fail("no box at %s" % name)
    out["hess_evals"] = hess_evals
    res = certify_region(eng, kc, lo, hi, specials, kmax=opt.get("kmax", 13), lmax=opt.get("lmax", 12),
                         max_evals=opt.get("max_evals", 400000), open_lo=(typ == "endpoint"))
    out["evals"] = res["evals"]
    if not res["ok"]:
        out["reason"] = res["reason"]
        if "witness" in res:
            out["witness"] = [str(x) for x in res["witness"]]
            out["witness_value_lower_bound"] = res["value"]
        out["seconds"] = time.time() - t0
        return out
    leaves = res["leaves"]
    ok, msg, counts = audit_cover(leaves, specials)
    h = hashlib.sha256()
    for leaf in sorted(leaves):
        h.update(repr(leaf).encode())
    out.update(ok=ok, audit=msg, leaves=len(leaves), neg_leaves=counts["N"], special_leaves=counts["S"],
               outside_leaves=counts["O"], worst_upper_bound=res["worst"], deepest_k=res["deepest_k"],
               deepest_l=res["deepest_l"], leaves_sha256=h.hexdigest(), seconds=time.time() - t0)
    if opt.get("return_leaves"):
        out["_leaves"] = leaves
        out["_specials"] = specials
    return out


def print_row(o):
    print("row %s  type %s  beta range %s%s, %s]  k = %s / %d  engine %s" % (
        o["label"], o["type"], "(" if o["type"] == "endpoint" else "[", o["lo"], o["hi"], o["k"], o["scale"],
        o["engine"]))
    if "r_V" in o:
        r = Fr(o["r_V"])
        print("   square at V: half side r = %s (in units of pi; %.4f rad)" % (r, float(r) * math.pi))
    for nm in ("T", "E"):
        if "rho_" + nm in o:
            r = Fr(o["rho_" + nm])
            print("   box at %s: rho = %s (in units of pi; %.4f rad)" % (nm, r, float(r) * math.pi))
    if o["ok"]:
        print("   CERTIFIED.  Hessian and beta-derivative evaluations: %d.  Box tests: %d." % (o["hess_evals"], o["evals"]))
        print("   leaves: %d  (certified negative %d, in special boxes %d, outside F %d);  deepest cell level %d, deepest beta level %d"
              % (o["leaves"], o["neg_leaves"], o["special_leaves"], o["outside_leaves"], o["deepest_k"], o["deepest_l"]))
        print("   largest certified upper bound of S on a leaf: %.3e;  audit: %s;  leaves sha256 %s"
              % (o["worst_upper_bound"], o["audit"], o["leaves_sha256"][:16]))
    else:
        print("   NOT CERTIFIED.  reason: %s.  Hessian evaluations %d, box tests %d." % (
            o.get("reason"), o.get("hess_evals", 0), o.get("evals", 0)))
        if "witness" in o:
            print("   certified counterexample: (u, v, beta) = (%s), S >= %.6e > 0" % (
                ", ".join(o["witness"]), o["witness_value_lower_bound"]))
    print("   time %.1f s, precision %d bits" % (o["seconds"], o["prec"]), flush=True)


def run_rows(tasks, workers):
    if workers <= 1 or len(tasks) <= 1:
        return [verify_row(t) for t in tasks]
    from multiprocessing import Pool
    with Pool(min(workers, len(tasks), 3)) as pool:
        return pool.map(verify_row, tasks, chunksize=1)


def versions():
    return "python %s, python-flint %s, FLINT %s" % (sys.version.split()[0], flint.__version__, flint.__FLINT_VERSION__)


def cmd_verify(a):
    t0 = time.time()
    print("%s, precision %d bits, engine %s" % (versions(), a.prec, a.engine))
    idx = [int(x) for x in a.rows.split(",")]
    opt = dict(prec=a.prec, kmax=a.kmax, lmax=a.lmax, max_evals=a.max_evals, engine=a.engine,
               hess_budget=a.hess_budget, return_leaves=bool(a.dump_leaves))
    tasks = [(str(t),) + ROWS[t - 1] + (opt,) for t in idx]
    res = run_rows(tasks, a.workers)
    for o in res:
        print_row(o)
    sel = [ROWS[t - 1] for t in idx]
    all_ok = all(o["ok"] for o in res)
    print("range audit (exact rationals): the 11 rows are contiguous from -2/3 to 4: %s" % audit_ranges(ROWS, Fr(-2, 3), Fr(4)))
    if all(idx[t] + 1 == idx[t + 1] for t in range(len(idx) - 1)):
        ok_r = audit_ranges(sel, sel[0][1], sel[-1][2])
        left = "(" if sel[0][0] == "endpoint" else "["
        print("rows %s: contiguous %s; union of the ranges = %s%s, %s] = %s%.6f, %.6f]" % (
            a.rows, ok_r, left, sel[0][1], sel[-1][2], left, float(sel[0][1]), float(sel[-1][2])))
        all_ok = all_ok and ok_r
    print("total: %d rows, %d certified, Hessian and beta-derivative evaluations %d, box tests %d, negative leaves %d, wall time %.1f s" % (
        len(res), sum(o["ok"] for o in res), sum(o.get("hess_evals", 0) for o in res),
        sum(o.get("evals", 0) for o in res), sum(o.get("neg_leaves", 0) for o in res), time.time() - t0))
    print("RESULT: %s" % ("ALL SELECTED ROWS CERTIFIED" if all_ok else "FAILED"))
    if a.dump_leaves:
        for o in res:
            if o["ok"]:
                data = dict(row=o["label"], k=o["k"], scale=o["scale"], beta_lo=o["lo"], beta_hi=o["hi"],
                            cell="(k, i, j) = [i/d, (i+1)/d] x [j/d, (j+1)/d], d = 3 * 2^k, coordinates u = a/pi, v = b/pi",
                            beta_piece="(l, m) = [lo + w m, lo + w (m+1)], w = (hi - lo) / 2^l",
                            special_boxes=[[nm] + [str(x) for x in bx] for (nm, bx) in o["_specials"]],
                            leaves=[list(x) for x in o["_leaves"]])
                json.dump(data, open("%s_row%s.json" % (a.dump_leaves, o["label"]), "w"))
    for o in res:
        o.pop("_leaves", None)
        o.pop("_specials", None)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    return 0 if all_ok else 1


# --------------------------------------------------------------------------------------------
# Part 6.  Floating point helpers (numerical observation only; never used for a certified claim).
# --------------------------------------------------------------------------------------------
def np_S(kq, u, v, beta):
    import numpy as np
    a, b = np.pi * u, np.pi * v
    c = 2 * np.pi - a - b

    def f(t):
        return np.sin(t) * np.exp(beta * np.cos(t))

    def g(t):
        return np.exp(beta * np.cos(t)) * (np.cos(t) - beta * np.sin(t) ** 2) * (1 - np.cos(t))

    def K(t):
        return sum(k * np.sin(m * t) for m, k in enumerate(kq, 1))

    return 2 * (g(a) + g(b) + g(c)) - K(a) * (f(b) + f(c)) - K(b) * (f(a) + f(c)) - K(c) * (f(a) + f(b))


def grid_F(D):
    """Integer pairs (i, j) with (i/D, j/D) in F, without V."""
    import numpy as np
    I, J = np.meshgrid(np.arange(0, 2 * D // 3 + 1), np.arange(0, D + 1), indexing="ij")
    keep = (I <= J) & (I + 2 * J <= 2 * D) & (I + J > 0)
    return I[keep], J[keep]


def find_witness(knum, scale, lo, hi, open_lo, D=384, nbeta=65):
    """Search a point of F (not V) and a beta of the range with S > 0.  The search uses floating
    point.  The result is certified with Arb balls by both engines at an exact rational point.
    Returns None or (u, v, beta, lower bound formula engine, lower bound definition engine)."""
    import numpy as np
    kq = [n / scale for n in knum]
    I, J = grid_F(D)
    u, v = I / D, J / D
    best = None
    ts = [Fr(t, nbeta - 1) for t in range(nbeta)]
    if open_lo:
        ts = [Fr(1, 4096), Fr(1, 1024), Fr(1, 256)] + ts[1:]
    for t in ts:
        beta = lo + (hi - lo) * t
        vals = np_S(kq, u, v, float(beta))
        n = int(np.argmax(vals))
        if best is None or vals[n] > best[0]:
            best = (float(vals[n]), Fr(int(I[n]), D), Fr(int(J[n]), D), beta)
    if best is None or best[0] <= 0:
        return None
    _, uq, vq, bq = best
    kc = kernel_coeffs(knum, scale)
    s1 = FormulaEngine.value(kc, uq, vq, bq)
    s2 = DefinitionEngine.value(kc, uq, vq, bq)
    if s1 > 0 and s2 > 0:
        return (uq, vq, bq, float(s1.lower()), float(s2.lower()))
    return None


def cmd_margins(a):
    """Numerical observation: eps = -max S/delta on a grid of F at the two ends of each range.
    delta = (1 - cos a) + (1 - cos b) + (1 - cos c).  The first row uses beta = -2/3 + 1e-4 at the left."""
    import numpy as np
    I, J = grid_F(a.grid)
    u, v = I / a.grid, J / a.grid
    aa, bb = np.pi * u, np.pi * v
    delta = (1 - np.cos(aa)) + (1 - np.cos(bb)) + (1 - np.cos(aa + bb))
    print("numerical observation (floating point, grid 1/%d in units of pi): eps = -max S/delta" % a.grid)
    rng = np.random.default_rng(a.seed)
    for t, (typ, lo, hi, knum, scale) in enumerate(ROWS, 1):
        kq = [n / scale for n in knum]
        bl = float(lo) + (1e-4 if typ == "endpoint" else 0.0)
        e0 = -np.max(np_S(kq, u, v, bl) / delta)
        e1 = -np.max(np_S(kq, u, v, float(hi)) / delta)
        # random points of F x range: v uniform in [0, 1], u uniform in [0, min(v, 2 - 2v)]
        rv = rng.uniform(0, 1, a.samples)
        ru = rng.uniform(0, 1, a.samples) * np.minimum(rv, 2 - 2 * rv)
        rb = rng.uniform(bl, float(hi), a.samples)
        ra, rbb = np.pi * ru, np.pi * rv
        rd = (1 - np.cos(ra)) + (1 - np.cos(rbb)) + (1 - np.cos(ra + rbb))
        keep = rd > 1e-9
        er = -np.max(np_S(kq, ru[keep], rv[keep], rb[keep]) / rd[keep])
        print("  row %2d  beta %+.6f: eps = %.4f   beta %+.6f: eps = %.4f   %d random points of F x range: eps = %.4f" % (
            t, bl, e0, float(hi), e1, int(keep.sum()), er))
    return 0


# --------------------------------------------------------------------------------------------
# Part 7.  Controls: the verifier and the audits must fail on wrong input.
# --------------------------------------------------------------------------------------------
def cmd_controls(a):
    t0 = time.time()
    print("%s, precision %d bits" % (versions(), a.prec))
    print("A control FAILS in one of these ways:")
    print("  witness   a rational point of F (not V) and a rational beta of the range with a certified S > 0;")
    print("            this proves that the kernel is not a certificate on the range")
    print("  exact     an exact rational relation is false, or no special box passes the Hessian test;")
    print("            the verifier stops, and this alone is not a proof that the kernel is wrong")
    print("  budget    the box budget or the depth limit is reached (no decision)")
    print("A second, separate search then looks for a witness.  Both engines certify it.")
    r2, r3 = ROWS[1], ROWS[2]
    cases = [
        ("C1 threshold kernel K0 with k_3 = 18/18 (correct: 17/18), range (-2/3, -0.63]",
         "endpoint", Fr(-2, 3), Fr(-63, 100), (-26, -26, 18), 18),
        ("C2 kernel of row 2 with reversed signs, range of row 2",
         "regular", r2[1], r2[2], tuple(-n for n in r2[3]), r2[4]),
        ("C3 threshold kernel K0 on a range below the threshold, [-0.70, -0.69]",
         "regular", Fr(-70, 100), Fr(-69, 100), ROWS[0][3], ROWS[0][4]),
        ("C4 kernel of row 2 with k_1 halved (-203/200), range of row 2",
         "regular", r2[1], r2[2], (-203, 2 * r2[3][1]), 200),
        ("C5 kernel of row 2 on its range moved down by 0.05, [-0.68, -0.48]",
         "regular", Fr(-68, 100), Fr(-48, 100), r2[3], r2[4]),
        ("C6 threshold kernel K0 on a longer range, (-2/3, -0.55]",
         "endpoint", Fr(-2, 3), Fr(-55, 100), ROWS[0][3], ROWS[0][4]),
        ("C7 kernel of row 3 on the range of row 2",
         "regular", r2[1], r2[2], r3[3], r3[4]),
    ]
    opt = dict(prec=a.prec, max_evals=a.max_evals, hess_budget=3000, engine=a.engine)
    n_fail = 0
    for (name, typ, lo, hi, knum, scale) in cases:
        print(name)
        o = verify_row((name.split()[0], typ, lo, hi, knum, scale, opt))
        print("   verifier (engine %s): %s%s   [Hessian evaluations %d, box tests %d, %.1f s]" % (
            o["engine"], "CERTIFIED (the control did NOT fail)" if o["ok"] else "fails; reason: ",
            "" if o["ok"] else o["reason"], o.get("hess_evals", 0), o.get("evals", 0), o["seconds"]))
        if "witness" in o:
            print("   witness from the verifier: (u, v, beta) = (%s), S >= %.6e" % (", ".join(o["witness"]), o["witness_value_lower_bound"]))
        w = find_witness(knum, scale, lo, hi, typ == "endpoint")
        if w is None:
            print("   witness search: no certified positive value found")
        else:
            print("   witness search: (u, v, beta) = (%s, %s, %s) = (%.6f, %.6f, %.6f); certified S >= %.6e (formula engine), S >= %.6e (definition engine)"
                  % (w[0], w[1], w[2], float(w[0]), float(w[1]), float(w[2]), w[3], w[4]))
        n_fail += (not o["ok"])
    print("controls of the verifier: %d of %d fail" % (n_fail, len(cases)))

    # Controls of the audits.
    print("A1-A5 controls of the cover audit and of the range audit (row 1, exact arithmetic)")
    opt2 = dict(prec=a.prec, return_leaves=True, engine="formula")
    o = verify_row(("1",) + ROWS[0] + (opt2,))
    leaves, specials = o["_leaves"], o["_specials"]
    base = audit_cover(leaves, specials)
    print("   unchanged cover: %s (%s)" % (base[0], base[1]))
    iN = [t for t, x in enumerate(leaves) if x[5] == "N"]
    n_bad = 0
    # A1: one certified leaf removed
    L = list(leaves); del L[iN[len(iN) // 2]]
    r = audit_cover(L, specials); n_bad += (not r[0])
    print("   A1 one leaf removed: audit %s (%s)" % (r[0], r[1]))
    # A2: status of a leaf that meets F changed to "O"
    L = list(leaves); x = L[iN[len(iN) // 3]]; L[iN[len(iN) // 3]] = x[:5] + ("O",)
    r = audit_cover(L, specials); n_bad += (not r[0])
    print("   A2 status N changed to O: audit %s (%s)" % (r[0], r[1]))
    # A3: a leaf replaced by its parent cell (overlap with other leaves)
    L = list(leaves); x = max((y for y in leaves if y[5] == "N"), key=lambda y: y[0])
    L[L.index(x)] = (x[0] - 1, x[1] >> 1, x[2] >> 1, x[3], x[4], "N")
    r = audit_cover(L, specials); n_bad += (not r[0])
    print("   A3 a leaf replaced by its parent cell: audit %s (%s)" % (r[0], r[1]))
    # A4: status of a leaf outside the special boxes changed to "S"
    L = list(leaves); x = L[iN[0]]; L[iN[0]] = x[:5] + ("S",)
    r = audit_cover(L, specials); n_bad += (not r[0])
    print("   A4 status N changed to S: audit %s (%s)" % (r[0], r[1]))
    # A5: a gap between two beta ranges
    rows = list(ROWS); rows[1] = (rows[1][0], rows[1][1] + Fr(1, 10 ** 6)) + rows[1][2:]
    r5 = audit_ranges(rows, Fr(-2, 3), Fr(4)); n_bad += (not r5)
    print("   A5 range of row 2 starts at -0.629999: range audit %s" % r5)
    print("controls of the audits: %d of 5 fail" % n_bad)
    print("time %.1f s" % (time.time() - t0))
    ok = (n_fail == len(cases)) and n_bad == 5 and base[0]
    print("RESULT: %s" % ("ALL CONTROLS FAIL AS REQUIRED" if ok else "A CONTROL DID NOT FAIL"))
    return 0 if ok else 1


# --------------------------------------------------------------------------------------------
# Part 8.  Cross-check of the enclosures with mpmath (50 digits) and an independent formula.
# --------------------------------------------------------------------------------------------
def build_oracle(mutate=False):
    """mpmath functions for P_K(0, a, a+b) and its derivatives.  The expression is the definition
    (six terms, written out).  sympy differentiates it.  `mutate` drops one of the six terms."""
    import sympy as sp
    a, b, be, k1, k2, k3 = sp.symbols("a b beta k1 k2 k3", real=True)

    def f(t):
        return sp.sin(t) * sp.exp(be * sp.cos(t))

    def g(t):
        return sp.exp(be * sp.cos(t)) * (sp.cos(t) - be * sp.sin(t) ** 2) * (1 - sp.cos(t))

    def K(t):
        return k1 * sp.sin(t) + k2 * sp.sin(2 * t) + k3 * sp.sin(3 * t)

    def term(p, q, r):
        return g(p - q) + K(p - r) * f(p - q)

    p, q, r = sp.Integer(0), a, a + b
    terms = [term(p, q, r), term(p, r, q), term(q, p, r), term(q, r, p), term(r, p, q), term(r, q, p)]
    if mutate:
        terms = terms[:-1]
    P = sum(terms)
    exprs = dict(S=P, Sa=sp.diff(P, a), Sb=sp.diff(P, b), Sbeta=sp.diff(P, be),
                 Saa=sp.diff(P, a, 2), Sab=sp.diff(P, a, b), Sbb=sp.diff(P, b, 2))
    return {name: sp.lambdify((a, b, be, k1, k2, k3), e, "mpmath") for name, e in exprs.items()}


def cmd_crosscheck(a):
    import random
    import mpmath as mp
    t0 = time.time()
    mp.mp.dps = 50
    set_precision(a.prec)
    rnd = random.Random(a.seed)
    oracle, twin = build_oracle(False), build_oracle(True)
    names = ("S", "Sa", "Sb", "Sbeta", "Saa", "Sab", "Sbb")
    print("%s, mpmath %s (50 digits), precision %d bits, seed %d" % (versions(), mp.__version__, a.prec, a.seed))

    def mpq(q):
        return mp.mpf(q.numerator) / mp.mpf(q.denominator)

    def to_ball(x):
        return arb(mp.nstr(x, 48, strip_zeros=False)) + arb(0, 1e-40)

    def engine_values(eng, kc, u0, u1, v0, v1, b0, b1):
        S, Sa, Sb, Sbeta = eng.first(kc, u0, u1, v0, v1, b0, b1)
        Saa, Sab, Sbb = eng.hessian(kc, u0, u1, v0, v1, b0, b1)
        return dict(S=S, Sa=Sa, Sb=Sb, Sbeta=Sbeta, Saa=Saa, Sab=Sab, Sbb=Sbb)

    for mode, wmax in (("points", 0), ("small boxes", 10 ** 8), ("boxes", 10 ** 5)):
        stats = {e: dict(tests=0, inside=0, twin_outside=0, max_rad=0.0, mv_tests=0, mv_inside=0) for e in ENGINES}
        for trial in range(a.n):
            typ, lo, hi, knum, scale = ROWS[rnd.randrange(len(ROWS))]
            kc = kernel_coeffs(knum, scale)
            kq = [mp.mpf(n) / scale for n in knum] + [mp.mpf(0)] * (3 - len(knum))
            D = 10 ** 6
            uc, vc = Fr(rnd.randrange(0, 2 * D), 3 * D), Fr(rnd.randrange(0, 3 * D), 3 * D)
            bc = lo + (hi - lo) * Fr(rnd.randrange(0, D + 1), D)
            if mode == "points":
                box = (uc, uc, vc, vc, bc, bc)
                samples = [(uc, vc, bc)]
            else:
                # half widths up to 0.02 ("boxes") or up to 0.00002 ("small boxes")
                hu, hv, hb = (Fr(rnd.randrange(1, 2000), wmax) for _ in range(3))
                box = (uc - hu, uc + hu, vc - hv, vc + hv, bc - hb, bc + hb)
                samples = [(uc, vc, bc)] + [
                    (uc + hu * Fr(rnd.randrange(-D, D + 1), D), vc + hv * Fr(rnd.randrange(-D, D + 1), D),
                     bc + hb * Fr(rnd.randrange(-D, D + 1), D)) for _ in range(4)]
            if mode != "points":                       # the corners of the box: extreme for the mean value form
                samples += [(x, y, z) for x in box[0:2] for y in box[2:4] for z in box[4:6]]
            for ename, eng in ENGINES.items():
                enc = engine_values(eng, kc, *box)
                _, Sc, ea, eb, ebeta = box_enclosures(eng, kc, *box)
                mv = Sc + ea + eb + ebeta                # the mean value enclosure of S on the box
                st = stats[ename]
                for (uq, vq, bq) in samples:
                    args = (mp.pi * mpq(uq), mp.pi * mpq(vq), mpq(bq), kq[0], kq[1], kq[2])
                    st["mv_tests"] += 1
                    st["mv_inside"] += bool(mv.overlaps(to_ball(oracle["S"](*args))))
                    for nm in names:
                        st["tests"] += 1
                        st["inside"] += bool(enc[nm].overlaps(to_ball(oracle[nm](*args))))
                        st["twin_outside"] += (not enc[nm].overlaps(to_ball(twin[nm](*args))))
                        st["max_rad"] = max(st["max_rad"], float(enc[nm].rad().upper()))
        for ename in ENGINES:
            st = stats[ename]
            print("  %-11s engine %-10s: %d values (S, gradient, Hessian, dS/dbeta); inside the enclosure: %d; "
                  "twin with one term dropped outside the enclosure: %d; largest radius %.2e" % (
                      mode, ename, st["tests"], st["inside"], st["twin_outside"], st["max_rad"]))
            print("  %-11s engine %-10s: mean value form of S: %d values, inside the enclosure: %d" % (
                mode, ename, st["mv_tests"], st["mv_inside"]))
            if st["inside"] != st["tests"] or st["mv_inside"] != st["mv_tests"]:
                print("RESULT: FAILED")
                return 1
    print("time %.1f s" % (time.time() - t0))
    print("RESULT: ALL ORACLE VALUES LIE INSIDE THE ENCLOSURES")
    return 0


# --------------------------------------------------------------------------------------------
# Part 9.  Exact identities with sympy.
# --------------------------------------------------------------------------------------------
def cmd_symbolic(a):
    import sympy as sp
    t0 = time.time()
    print("python %s, sympy %s" % (sys.version.split()[0], sp.__version__))

    class Sym:
        @staticmethod
        def sin_cos(x):
            return sp.sin(x), sp.cos(x)

        exp = staticmethod(sp.exp)

    A_, B_, C_, be, k1, k2, k3, p, q = sp.symbols("a b c beta k1 k2 k3 p q", real=True)
    ks = [k1, k2, k3]
    JA, JB, JC = (jet(x, be, ks, 2, True, Sym) for x in (A_, B_, C_))
    S3 = S_val(JA, JB, JC)                         # a, b, c are independent symbols here
    onplane = {C_: 2 * sp.pi - A_ - B_}
    results = []

    def zero(e):
        e = sp.expand(e)
        if e == 0:
            return True
        e = sp.simplify(sp.expand_trig(e))
        return e == 0

    def check(name, ok):
        results.append(bool(ok))
        print("  %s  %s" % ("PASS" if ok else "FAIL", name), flush=True)

    Da = lambda e: sp.diff(e, A_) - sp.diff(e, C_)   # d/da with c = 2 pi - a - b
    Db = lambda e: sp.diff(e, B_) - sp.diff(e, C_)
    check("formula for dS/da (verifier) = derivative of S", zero(S_d1(JA, JB, JC) - Da(S3)))
    check("formula for dS/db (verifier) = derivative of S", zero(S_d1(JB, JA, JC) - Db(S3)))
    check("formula for d2S/da2 (verifier) = derivative of S", zero(S_d2(JA, JB, JC) - Da(Da(S3))))
    check("formula for d2S/db2 (verifier) = derivative of S", zero(S_d2(JB, JA, JC) - Db(Db(S3))))
    check("formula for d2S/dadb (verifier) = derivative of S", zero(S_d11(JA, JB, JC) - Da(Db(S3))))
    check("formula for dS/dbeta (verifier) = derivative of S", zero(S_dbeta(JA, JB, JC) - sp.diff(S3, be)))
    check("S is symmetric in (a, b, c)", zero(S3 - S_val(JB, JA, JC)) and zero(S3 - S_val(JA, JC, JB)))
    # gap formula: definition of P_K at (0, a, a+b) = S(a, b, 2 pi - a - b)
    P = kernel_definition([sp.Integer(0), A_, A_ + B_], be, ks, Sym.sin_cos, Sym.exp)
    Sgap = S3.subs(onplane)
    check("gap formula: P_K(0, a, a+b) = S(a, b, 2pi - a - b)", zero(P - Sgap))
    # vertex V = (0, 0, 2 pi)
    atV = {A_: 0, B_: 0}
    check("S(V) = 0 for each k and beta", sp.simplify(Sgap.subs(atV)) == 0)
    check("grad S(V) = 0 for each k and beta",
          sp.simplify(sp.diff(Sgap, A_).subs(atV)) == 0 and sp.simplify(sp.diff(Sgap, B_).subs(atV)) == 0)
    HV = sp.hessian(Sgap, (A_, B_)).subs(atV)
    check("Hessian of S at V = exp(beta) (1 + k1 + 2 k2 + 3 k3) [[4, 2], [2, 4]]",
          sp.simplify(HV - sp.exp(be) * (1 + k1 + 2 * k2 + 3 * k3) * sp.Matrix([[4, 2], [2, 4]])) == sp.zeros(2, 2))
    # mirror at the edge a = 0
    check("dS/da (0, b) = (1/2) dS/db (0, b) for each k and beta",
          zero(sp.diff(Sgap, A_).subs(A_, 0) - sp.diff(Sgap, B_).subs(A_, 0) / 2))
    # the points T and E
    tp = 2 * sp.pi / 3
    atT, atE = {A_: tp, B_: tp}, {A_: 0, B_: tp}
    f1_tp = JA.f1.subs(A_, tp)
    check("f'(2pi/3) = -exp(-beta/2) (1/2 + 3 beta/4)",
          sp.simplify(f1_tp + sp.exp(-be / 2) * (sp.Rational(1, 2) + 3 * be / 4)) == 0)
    check("S(T) + 3 S(E) = 27 f'(2pi/3) for each k and beta",
          sp.simplify(Sgap.subs(atT) + 3 * Sgap.subs(atE) - 27 * f1_tp) == 0)
    check("S(T) = 6 g(2pi/3) - 6 K(2pi/3) f(2pi/3);  S(E) = 4 g(2pi/3) + 2 K(2pi/3) f(2pi/3)",
          sp.simplify(Sgap.subs(atT) - (6 * JA.g - 6 * JA.K * JA.f).subs(A_, tp)) == 0
          and sp.simplify(Sgap.subs(atE) - (4 * JA.g + 2 * JA.K * JA.f).subs(A_, tp)) == 0)
    check("grad S(T) = 0 for each k and beta",
          sp.simplify(sp.diff(Sgap, A_).subs(atT)) == 0 and sp.simplify(sp.diff(Sgap, B_).subs(atT)) == 0)
    K0 = {k1: sp.Rational(-13, 9), k2: sp.Rational(-13, 9), k3: sp.Rational(17, 18)}
    star = {be: sp.Rational(-2, 3)}
    check("K0(2pi/3) = 0 and K0'(2pi/3) = 5",
          sp.simplify(JA.K.subs(K0).subs(A_, tp)) == 0 and sp.simplify(JA.K1.subs(K0).subs(A_, tp)) == 5)
    S0 = Sgap.subs(K0).subs(star)
    for nm, pt in (("T", atT), ("E", atE)):
        check("K0, beta = -2/3: S(%s) = 0 exactly" % nm, sp.simplify(S0.subs(pt)) == 0)
        check("K0, beta = -2/3: grad S(%s) = 0 exactly" % nm,
              sp.simplify(sp.diff(S0, A_).subs(pt)) == 0 and sp.simplify(sp.diff(S0, B_).subs(pt)) == 0)
    Sb0 = sp.diff(Sgap.subs(K0), be).subs(star)
    check("K0, beta = -2/3: dS/dbeta (T) = -(27/4) exp(1/3)",
          sp.simplify(Sb0.subs(atT) + sp.Rational(27, 4) * sp.exp(sp.Rational(1, 3))) == 0)
    check("K0, beta = -2/3: dS/dbeta (E) = -(9/2) exp(1/3)",
          sp.simplify(Sb0.subs(atE) + sp.Rational(9, 2) * sp.exp(sp.Rational(1, 3))) == 0)
    check("(sin p - sin q)^2 + (cos p - cos q)^2 = 2 (1 - cos(p - q))",
          sp.simplify((sp.sin(p) - sp.sin(q)) ** 2 + (sp.cos(p) - sp.cos(q)) ** 2 - 2 * (1 - sp.cos(p - q))) == 0)
    H0 = sp.hessian(Sgap.subs(K0), (A_, B_)).subs(star)
    for nm, pt in (("V", atV), ("E", atE), ("T", atT)):
        M = H0.subs(pt)
        haa, hab, hbb = (float(sp.N(M[t], 30)) for t in (0, 1, 3))
        mean, dev = (haa + hbb) / 2, math.hypot((haa - hbb) / 2, hab)
        print("  info  K0, beta = -2/3: eigenvalues of the Hessian at %s: %.4f, %.4f (floating point)" % (nm, mean - dev, mean + dev))
    print("%d of %d exact identities pass, time %.1f s" % (sum(results), len(results), time.time() - t0))
    print("RESULT: %s" % ("ALL IDENTITIES PASS" if all(results) else "FAILED"))
    return 0 if all(results) else 1


# --------------------------------------------------------------------------------------------
# Part 10.  The three-point identity at stationary states (numerical check, mpmath 30 digits).
# --------------------------------------------------------------------------------------------
def cmd_identities(a):
    import numpy as np
    import mpmath as mp
    from scipy.optimize import root
    t0 = time.time()
    mp.mp.dps = 30
    rng = np.random.default_rng(a.seed)
    print("python %s, numpy %s, mpmath %s (30 digits), seed %d" % (sys.version.split()[0], np.__version__, mp.__version__, a.seed))

    class Mp:
        @staticmethod
        def sin_cos(x):
            return mp.sin(x), mp.cos(x)

        exp = staticmethod(mp.exp)

    def kernel_for(beta):
        for (typ, lo, hi, knum, scale) in ROWS:
            if lo < beta <= hi:
                return [mp.mpf(n) / scale for n in knum]
        return [mp.mpf(n) / ROWS[0][4] for n in ROWS[0][3]]        # at or below the threshold: K0 (not a certificate there)

    two_pi = 2 * mp.pi
    lq = [mp.mpf(1) / 3, mp.mpf(-2) / 5, mp.mpf(1) / 7]

    def L(t):                                      # a second function, not odd: the identity holds for each function
        return sum(l * mp.sin((m + 1) * t) for m, l in enumerate(lq)) + mp.cos(t) / 4 + mp.mpf(1) / 9

    def sorted_gaps(pts):
        y = sorted(t - two_pi * mp.floor(t / two_pi) for t in pts)
        return sorted([y[1] - y[0], y[2] - y[1], two_pi - (y[2] - y[0])])

    def report(x, wm, beta, kq):
        """Residuals of the identities at the state (x, wm).  All sums come from the definitions."""
        n = len(x)

        def f(t):
            return mp.sin(t) * mp.exp(beta * mp.cos(t))

        def f1(t):
            return mp.exp(beta * mp.cos(t)) * (mp.cos(t) - beta * mp.sin(t) ** 2)

        force = max(abs(sum(wm[j] * f(x[i] - x[j]) for j in range(n))) for i in range(n))
        M = sum(wm)
        T = sum(wm[i] * wm[j] * f1(x[i] - x[j]) * (1 - mp.cos(x[i] - x[j])) for i in range(n) for j in range(n))

        def Q(vv):
            return sum(wm[i] * wm[j] * f1(x[i] - x[j]) * (vv[i] - vv[j]) ** 2 for i in range(n) for j in range(n))

        Qs, Qc = Q([mp.sin(t) for t in x]), Q([mp.cos(t) for t in x])
        sumK = sumL = gapdiff = mp.mpf(0)
        for (i, j, k) in itertools.product(range(n), repeat=3):
            pts = [x[i], x[j], x[k]]
            PK = kernel_definition(pts, beta, kq, Mp.sin_cos, Mp.exp)
            sumK += wm[i] * wm[j] * wm[k] * PK
            PL = sum(f1(pts[s] - pts[t]) * (1 - mp.cos(pts[s] - pts[t])) + L(pts[s] - pts[r]) * f(pts[s] - pts[t])
                     for (s, t, r) in itertools.permutations(range(3)))
            sumL += wm[i] * wm[j] * wm[k] * PL
            JA, JB, JC = (jet(t, beta, kq, 0, False, Mp) for t in sorted_gaps(pts))     # bookkeeping modulo 2 pi
            gapdiff = max(gapdiff, abs(PK - S_val(JA, JB, JC)))
        res = [abs(6 * M * T - sumK), abs(6 * M * T - sumL), abs(Qs + Qc - 2 * T), gapdiff]
        return force, T, Qs, Qc, res

    def distinct_points(x):
        y = sorted(float(t - two_pi * mp.floor(t / two_pi)) for t in x)
        cnt = 1 + sum(1 for s, t in zip(y, y[1:]) if t - s > 1e-7)
        if cnt > 1 and y[-1] - y[0] > 2 * math.pi - 1e-7:
            cnt -= 1
        return cnt

    print(" beta   clusters  states  3 or more distinct points  T<0   Q(sin)<0 or Q(cos)<0   max|6MT - sum wP_K|  max|6MT - sum wP_L|  max|Q(sin)+Q(cos)-2T|  max|P_K - S(gaps)|")
    worst = [mp.mpf(0)] * 4
    total_states = 0
    for beta_q in (Fr(-66, 100), Fr(-60, 100), Fr(-50, 100), Fr(-30, 100), Fr(-16, 100), Fr(0), Fr(5, 100), Fr(-80, 100)):
        beta_f = float(beta_q)
        beta = mp.mpf(beta_q.numerator) / beta_q.denominator
        kq = kernel_for(beta_q)

        def fN(t):
            return np.sin(t) * np.exp(beta_f * np.cos(t))

        def f(t):
            return mp.sin(t) * mp.exp(beta * mp.cos(t))

        def f1(t):
            return mp.exp(beta * mp.cos(t)) * (mp.cos(t) - beta * mp.sin(t) ** 2)

        for ncl in range(3, 9):
            rows = dict(states=0, tneg=0, qneg=0, many=0, r=[mp.mpf(0)] * 4)
            for trial in range(a.trials):
                w = rng.dirichlet(np.ones(ncl) * rng.choice([0.5, 1.0, 3.0]))
                x0 = np.sort(rng.uniform(0, 2 * np.pi, ncl))

                def FN(y):
                    x = np.concatenate([[0.0], y])
                    return (fN(x[:, None] - x[None, :]) @ w)[1:]

                sol = root(FN, x0[1:] - x0[0], method="hybr", tol=1e-13)
                if not sol.success:
                    continue
                x = [mp.mpf(0)] + [mp.mpf(float(t)) for t in sol.x]
                wm = [mp.mpf(float(t)) for t in w]
                ok = False
                for it in range(12):                                         # Newton iteration with 30 digits
                    Fv = mp.matrix([sum(wm[j] * f(x[i] - x[j]) for j in range(ncl)) for i in range(1, ncl)])
                    if mp.norm(Fv, mp.inf) < mp.mpf(10) ** (-26):
                        ok = True
                        break
                    Jm = mp.matrix(ncl - 1, ncl - 1)
                    for i in range(1, ncl):
                        for j in range(1, ncl):
                            if i == j:
                                Jm[i - 1, j - 1] = sum(wm[t] * f1(x[i] - x[t]) for t in range(ncl) if t != i)
                            else:
                                Jm[i - 1, j - 1] = -wm[j] * f1(x[i] - x[j])
                    try:
                        dx = mp.lu_solve(Jm, -Fv)
                    except ZeroDivisionError:
                        break
                    for i in range(1, ncl):
                        x[i] += dx[i - 1]
                if not ok:
                    continue
                if max(1 - mp.cos(x[i] - x[j]) for i in range(ncl) for j in range(ncl)) < mp.mpf(10) ** (-8):
                    continue                                                 # synchronized
                force, T, Qs, Qc, res = report(x, wm, beta, kq)
                rows["states"] += 1
                rows["many"] += (distinct_points(x) >= 3)
                rows["r"] = [max(p_, q_) for p_, q_ in zip(rows["r"], res)]
                rows["tneg"] += (T < 0)
                rows["qneg"] += (Qs < 0 or Qc < 0)
            worst = [max(p_, q_) for p_, q_ in zip(worst, rows["r"])]
            total_states += rows["states"]
            print(" %+.2f     %d      %4d            %4d            %4d   %4d                   %.2e            %.2e            %.2e              %.2e" % (
                beta_f, ncl, rows["states"], rows["many"], rows["tneg"], rows["qneg"], *[float(t) for t in rows["r"]]))
    # three equal masses at the corners of the equal triangle (stationary for each beta)
    print("equal triangle, masses 1/3, kernel K0 (the row of beta if beta is in a row):")
    for beta_q in (Fr(-80, 100), Fr(-2, 3), Fr(-60, 100)):
        beta = mp.mpf(beta_q.numerator) / beta_q.denominator
        x = [mp.mpf(0), two_pi / 3, 2 * two_pi / 3]
        wm = [mp.mpf(1) / 3] * 3
        force, T, Qs, Qc, res = report(x, wm, beta, kernel_for(beta_q))
        worst = [max(p_, q_) for p_, q_ in zip(worst, res)]
        print("   beta = %s: largest force %.1e, T = %+.6e, Q(sin) = %+.6e, Q(cos) = %+.6e, residuals %.1e %.1e %.1e %.1e" % (
            beta_q, float(force), float(T), float(Qs), float(Qc), *[float(t) for t in res]))
    # random real triples: bookkeeping modulo 2 pi
    gd = mp.mpf(0)
    for trial in range(2000):
        typ, lo, hi, knum, scale = ROWS[int(rng.integers(len(ROWS)))]
        kq = [mp.mpf(n) / scale for n in knum]
        beta = mp.mpf(float(rng.uniform(float(lo), float(hi))))
        pts = [mp.mpf(float(t)) for t in rng.uniform(-40, 40, 3)]
        if trial % 4 == 0:
            pts[1] = pts[0] + two_pi * int(rng.integers(-3, 4))             # two points equal on the circle
        PK = kernel_definition(pts, beta, kq, Mp.sin_cos, Mp.exp)
        JA, JB, JC = (jet(t, beta, kq, 0, False, Mp) for t in sorted_gaps(pts))
        gd = max(gd, abs(PK - S_val(JA, JB, JC)))
    print("2000 random real triples in [-40, 40]: max |P_K(p, q, r) - S(sorted gaps)| = %.2e" % float(gd))
    print("stationary states from the Newton iteration: %d;  largest residuals: identity with K %.2e, identity with L %.2e, Q(sin)+Q(cos)-2T %.2e, gap formula %.2e" % (
        total_states, *[float(t) for t in worst]))
    ok = max(worst) < mp.mpf(10) ** (-10) and gd < mp.mpf(10) ** (-10) and total_states > 0
    print("time %.1f s" % (time.time() - t0))
    print("RESULT: %s" % ("ALL RESIDUALS ARE BELOW 1e-10" if ok else "FAILED"))
    return 0 if ok else 1


def cmd_compare(a):
    raw = open(a.path, "rb").read()
    data = json.loads(raw)
    print("file sha256 %s" % hashlib.sha256(raw).hexdigest())
    certs = data["certificates"]
    same = len(certs) == len(ROWS)
    for c, r in zip(certs, ROWS):
        row = (c["type"], Fr(c["lo"][0], c["lo"][1]), Fr(c["hi"][0], c["hi"][1]), tuple(c["k"]), c["scale"])
        same = same and (row[0] == r[0] and row[1] == r[1] and row[2] == r[2]
                         and [Fr(n, row[4]) for n in row[3]] == [Fr(n, r[4]) for n in r[3]])
    print("the %d rows of this program are equal to the %d rows of the file: %s" % (len(ROWS), len(certs), same))
    return 0 if same else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("verify")
    q.add_argument("--rows", default="1,2,3,4,5,6,7,8,9,10,11")
    q.add_argument("--engine", default="formula", choices=sorted(ENGINES))
    q.add_argument("--workers", type=int, default=3)
    q.add_argument("--prec", type=int, default=PREC_BITS)
    q.add_argument("--kmax", type=int, default=13)
    q.add_argument("--lmax", type=int, default=12)
    q.add_argument("--max-evals", type=int, default=400000)
    q.add_argument("--hess-budget", type=int, default=20000)
    q.add_argument("--json", default=None, help="write the row summaries to this file")
    q.add_argument("--dump-leaves", default=None, help="write the leaves of row N to the file PREFIX_rowN.json")
    q.set_defaults(fn=cmd_verify)
    q = sub.add_parser("controls")
    q.add_argument("--engine", default="formula", choices=sorted(ENGINES))
    q.add_argument("--prec", type=int, default=PREC_BITS)
    q.add_argument("--max-evals", type=int, default=60000)
    q.set_defaults(fn=cmd_controls)
    q = sub.add_parser("crosscheck")
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--seed", type=int, default=20261222)
    q.add_argument("--prec", type=int, default=PREC_BITS)
    q.set_defaults(fn=cmd_crosscheck)
    q = sub.add_parser("symbolic")
    q.set_defaults(fn=cmd_symbolic)
    q = sub.add_parser("identities")
    q.add_argument("--trials", type=int, default=10)
    q.add_argument("--seed", type=int, default=20261222)
    q.set_defaults(fn=cmd_identities)
    q = sub.add_parser("margins")
    q.add_argument("--grid", type=int, default=600)
    q.add_argument("--samples", type=int, default=1000000)
    q.add_argument("--seed", type=int, default=20261222)
    q.set_defaults(fn=cmd_margins)
    q = sub.add_parser("compare")
    q.add_argument("path")
    q.set_defaults(fn=cmd_compare)
    a = p.parse_args()
    sys.exit(a.fn(a))
