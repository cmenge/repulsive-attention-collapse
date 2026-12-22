# Scratch check for the sketch on the normalized model (not part of the program of the report).
import sympy as sp
beta = sp.Rational(-2, 3)
t0 = 2*sp.pi/3
f = lambda t: sp.sin(t)*sp.exp(beta*sp.cos(t))
w = lambda t: sp.exp(beta*sp.cos(t))
def field(x):
    n = len(x)
    return [-(sum(f(x[i]-x[j]) for j in range(n)))/(sum(w(x[i]-x[j]) for j in range(n))) for i in range(n)]
for n in (6, 9):
    m = n//3
    xs = sp.symbols('x0:%d' % n)
    tri = {xs[i]: (i//m)*t0 for i in range(n)}
    F = field(xs)
    print("n =", n, "stationary:", all(sp.simplify(Fi.subs(tri)) == 0 for Fi in F))
    J = sp.Matrix(n, n, lambda i, j: sp.simplify(sp.diff(F[i], xs[j]).subs(tri)))
    d0 = sp.exp(beta) + 2*sp.exp(-beta/2)
    lam = sp.exp(beta)/d0
    ok_null = all(sp.simplify(J*sp.Matrix([1 if i//m == k else 0 for i in range(n)])) == sp.zeros(n, 1) for k in range(3))
    ok_z = True
    for k in range(3):
        for a in range(1, m):
            v = sp.zeros(n, 1); v[k*m] = 1; v[k*m+a] = -1
            ok_z = ok_z and sp.simplify(J*v + lam*v) == sp.zeros(n, 1)
    print("  cluster vectors in the null space:", ok_null, "; J z = -(exp(beta)/d0) z on Z:", ok_z, "; exp(beta)/d0 =", sp.N(lam, 12))
    # (F5): derivative of the cluster mean velocities in a direction of Z at z = 0, general cluster positions
    y = sp.symbols('y0:3'); e = sp.Symbol('e')
    zdir = [0]*n; zdir[0] = 1; zdir[1] = -1; zdir[m] = 2; zdir[m+1] = -2
    xx = [y[i//m] + e*zdir[i] for i in range(n)]
    Fx = field(xx)
    ok5 = all(sp.simplify(sp.diff(sum(Fx[k*m:(k+1)*m]), e).subs(e, 0)) == 0 for k in range(3))
    print("  (F5) d(cluster mean velocity)/dz = 0 at z = 0 for general y:", ok5)
# reduced system: quadratic terms
a1, a2, r = sp.symbols('a1 a2 r')
ysub = [0, t0 + r*a1, 2*t0 + r*a1 + r*a2]
Fr = field(ysub)
al = [Fr[1]-Fr[0], Fr[2]-Fr[1]]
al3 = -(al[0]+al[1])
alpha = [a1, a2, -a1-a2]
f2 = sp.diff(f(sp.Symbol('t')), sp.Symbol('t'), 2).subs(sp.Symbol('t'), t0)
d0 = sp.exp(beta) + 2*sp.exp(-beta/2)
ok = True
for k, expr in enumerate(al + [al3]):
    ser = sp.series(expr, r, 0, 3).removeO()
    target = (3/d0)*(-f2/2)*(alpha[k]**2 - sum(q**2 for q in alpha)/3)*r**2
    ok = ok and sp.simplify(ser - target) == 0
print("reduced normalized system: alpha_k' = (3/d0)(|f2|/2)(alpha_k^2 - mean) + O(3), no linear term:", ok, "; 3/d0 =", sp.N(3/d0, 12))
