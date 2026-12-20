#!/usr/bin/env python3
"""
Noisy parametric polynomials derived from the noisy Grover circuit, and the
analogues of the properties of the ideal ones (Grover paper, Sects. 2-7).

Noisy circuit (one iteration): oracle with phase error, diffusion, noise kick.
  coherent   : oracle maps the target amplitude s -> -eps s, eps = e^{i d}
  dephasing  : after the diffusion, Z_T (target-basis Z) with probability p,
               q = 1 - 2p; equivalently eps_{k+1} = -1 on that trajectory
  depolariz. : with probability p the register is replaced by I/N, r = 1 - p

Checks (each prints OK/FAIL):
 C1  circuit recursion (Lemma 2.1 with eps) vs full state vector / density matrix
 C2  three-term recurrence  (QAA Prop. 2.5):  sigma, alpha = trace, determinant
 C3  quadratic invariant    (QAA Prop. 2.6):  Q_k = alpha^(k-1) Q_1  (constant iff alpha=1)
 C4  closed binomial form   (QAA Thm. 2.7):   t_k = sum_i c_{k,i}(alpha) Y^i,
                                           c_{k,i}(1) = C(k+i, 2i)
 C5  Chebyshev identification (Prop. 3.1) at the shifted argument
 C6  optimal iteration count (Thm. 4.1) with a -> a_eff (coherent)
 C7  certainty (QAA Thm. 6.2): impossible for every a if eps != 1
 C8  valuations (QAA Prop. 6.1) for the basic polynomials
 C9  floating-point stability (Sect. 7, Table 6): circuit recursion vs three-term,
     maximum error over k = 0..k_opt against an exact rational reference
Usage: python noisy_polynomials.py
"""
import math, cmath
from fractions import Fraction as F
from math import comb
import numpy as np

RES = []


def check(name, ok, detail=""):
    RES.append((name, ok))
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


# ----------------------------------------------- bivariate integer polynomials
class Poly:
    """Integer polynomial in variables (x, y) as {(i, j): coeff}."""

    def __init__(self, d=None):
        self.d = {k: v for k, v in (d or {}).items() if v != 0}

    @staticmethod
    def const(c):
        return Poly({(0, 0): c})

    def __add__(self, o):
        o = o if isinstance(o, Poly) else Poly.const(o)
        r = dict(self.d)
        for k, v in o.d.items():
            r[k] = r.get(k, 0) + v
        return Poly(r)
    __radd__ = __add__

    def __neg__(self):
        return Poly({k: -v for k, v in self.d.items()})

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Poly) else Poly.const(o)))

    def __rsub__(self, o):
        return Poly.const(o) - self

    def __mul__(self, o):
        o = o if isinstance(o, Poly) else Poly.const(o)
        r = {}
        for (i, j), v in self.d.items():
            for (k, l), w in o.d.items():
                r[(i + k, j + l)] = r.get((i + k, j + l), 0) + v * w
        return Poly(r)
    __rmul__ = __mul__

    def __pow__(self, n):
        r = Poly.const(1)
        for _ in range(n):
            r = r * self
        return r

    def __eq__(self, o):
        return (self - o).d == {}

    def ev(self, x, y):
        return sum(v * x ** i * y ** j for (i, j), v in self.d.items())


A = Poly({(1, 0): 1})        # variable a  (or b at Bloch level)
E = Poly({(0, 1): 1})        # variable eps (or q)


# ------------------------------------------------ coherent: circuit recursion
def coherent_polys(K):
    """Lemma 2.1 with oracle phase error: t' = t - 2a(t + eps s), s' = eps s + t + t'."""
    t, s = Poly.const(1), Poly.const(1)
    T, S = [t], [s]
    for _ in range(K):
        tn = t - 2 * A * (t + E * s)
        s = E * s + t + tn
        t = tn
        T.append(t); S.append(s)
    return T, S


def c_coef(k, i, al):
    """c_{k,i}(alpha) = sum_j C(i-1+j, j) C(k-j, i) alpha^j  (i >= 1); c_{k,0} = 1."""
    if i == 0:
        return Poly.const(1) if not isinstance(al, (int, F)) else 1
    return sum((comb(i - 1 + j, j) * comb(k - j, i)) * al ** j for j in range(k - i + 1))


def d_coef(k, i, al):
    """coefficients of s_k: [z^{k-i}] (1+z)(1-z)^{-(i+1)}(1-alpha z)^{-(i+1)}."""
    def g(m):  # [z^m](1-z)^{-(i+1)}(1-al z)^{-(i+1)}
        if m < 0:
            return 0
        return sum((comb(i + j, j) * comb(m - j + i, i)) * al ** j for j in range(m + 1))
    return g(k - i) + g(k - i - 1)


# ------------------------------------------------------------ Gaussian rationals
class GQ:
    __slots__ = ("x", "y")

    def __init__(s, x, y=0):
        s.x, s.y = F(x), F(y)

    @staticmethod
    def c(o):
        return o if isinstance(o, GQ) else GQ(o)

    def __add__(s, o):
        o = GQ.c(o); return GQ(s.x + o.x, s.y + o.y)
    __radd__ = __add__

    def __sub__(s, o):
        o = GQ.c(o); return GQ(s.x - o.x, s.y - o.y)

    def __rsub__(s, o):
        return GQ.c(o) - s

    def __neg__(s):
        return GQ(-s.x, -s.y)

    def __mul__(s, o):
        o = GQ.c(o); return GQ(s.x * o.x - s.y * o.y, s.x * o.y + s.y * o.x)
    __rmul__ = __mul__

    def __pow__(s, n):
        r = GQ(1)
        for _ in range(n):
            r = r * s
        return r

    def abs2(s):
        return s.x * s.x + s.y * s.y

    def __eq__(s, o):
        o = GQ.c(o); return s.x == o.x and s.y == o.y

    def conj(s):
        return GQ(s.x, -s.y)


# ================================================================= sections
def sec_coherent():
    print("== Coherent oracle phase error: polynomials in Z[a, eps] ==")
    K = 12
    T, S = coherent_polys(K)
    # C1: against the full state vector, N = 16, exact; eps a rational point
    N, eps = 16, GQ(F(3, 5), F(4, 5))
    amp = [GQ(1)] * N          # amplitudes times sqrt(N); target index 0
    ok = True
    for k in range(K + 1):
        if k:
            amp = [(-eps) * amp[0]] + amp[1:]                  # oracle
            mu = sum(amp[1:], GQ(0)) + amp[0]
            mu = GQ(mu.x / N, mu.y / N)
            amp = [2 * mu - x for x in amp]                      # diffusion
        tk = T[k].ev(F(1, N), eps) if False else None
        # evaluate the polynomials at a = 1/N, eps
        tv = sum((GQ(v) * GQ(F(1, N)) ** i * eps ** j for (i, j), v in T[k].d.items()), GQ(0))
        sv = sum((GQ(v) * GQ(F(1, N)) ** i * eps ** j for (i, j), v in S[k].d.items()), GQ(0))
        ok &= (amp[1] == tv) and (amp[0] == sv)
    check("C1 circuit recursion = full state vector (N=16, eps=(3+4i)/5, k<=12, exact)", ok)
    # C2: three-term recurrence, sigma = (1-2a)(1+eps), alpha = eps
    sig, al = (1 - 2 * A) * (1 + E), E
    ok = all(T[k + 1] == sig * T[k] - al * T[k - 1] and S[k + 1] == sig * S[k] - al * S[k - 1]
             for k in range(1, K))
    check("C2 t_{k+1} = (1-2a)(1+eps) t_k - eps t_{k-1}, same for s (identity in Z[a,eps])", ok)
    # C3: quadratic invariant Q_k = t_k^2 - sigma t_k t_{k-1} + eps t_{k-1}^2 = 2a(1+eps) eps^k
    ok = all(T[k] ** 2 - sig * T[k] * T[k - 1] + al * T[k - 1] ** 2 == 2 * A * (1 + E) * E ** k
             for k in range(1, K + 1))
    check("C3 Q_k = 2a(1+eps) eps^k  (ideal eps=1: Q_k = 4a)", ok)
    # norm (Hermitian) for eps on the unit circle
    ok = True
    for t_ in [2, 3, 7]:
        a = F(1, 1 + t_ * t_)
        for eps in [GQ(F(3, 5), F(4, 5)), GQ(F(99, 101), F(20, 101))]:
            for k in range(K + 1):
                tv = sum((GQ(v) * GQ(a) ** i * eps ** j for (i, j), v in T[k].d.items()), GQ(0))
                sv = sum((GQ(v) * GQ(a) ** i * eps ** j for (i, j), v in S[k].d.items()), GQ(0))
                ok &= (1 - a) * tv.abs2() + a * sv.abs2() == 1
    check("C3' normalization (1-a)|t_k|^2 + a|s_k|^2 = 1 (exact, |eps| = 1)", ok)
    # C4: binomial form with Y = -2a(1+eps)
    Y = -2 * A * (1 + E)
    okt = all(T[k] == sum((c_coef(k, i, E) * Y ** i for i in range(k + 1)), Poly()) for k in range(K + 1))
    oks = all(S[k] == sum((d_coef(k, i, E) * Y ** i for i in range(k + 1)), Poly()) for k in range(K + 1))
    red = all(c_coef(k, i, 1) == comb(k + i, 2 * i) and d_coef(k, i, 1) == (2 * k + 1) * comb(k + i, 2 * i) // (2 * i + 1)
              for k in range(K + 1) for i in range(k + 1))
    check("C4 t_k = sum_i c_{k,i}(eps) Y^i, s_k = sum_i d_{k,i}(eps) Y^i, Y = -2a(1+eps)", okt and oks)
    check("C4' c_{k,i}(1) = C(k+i,2i) and d_{k,i}(1) = (2k+1)/(2i+1) C(k+i,2i)  (Thm 2.4 recovered)", red)
    print("     first noisy polynomials (coefficients of Y^i, as polynomials in alpha = eps):")
    for k in range(5):
        terms = []
        for i in range(k + 1):
            cs = [comb(i - 1 + j, j) * comb(k - j, i) if i else (1 if j == 0 else 0) for j in range(k - i + 1)]
            terms.append("(" + " + ".join(f"{c}α^{j}" if j else f"{c}" for j, c in enumerate(cs) if c) + f")Y^{i}")
        print(f"       t_{k} = " + " + ".join(terms))
    # C5: Chebyshev at the shifted argument, float check
    err = 0.0
    for a in [0.003, 0.02, 0.1, 0.3]:
        for d in [0.05, 0.3, 1.0, 2.5]:
            ae = (1 - (1 - 2 * a) * math.cos(d / 2)) / 2
            th = math.acos(1 - 2 * ae)
            eps = cmath.exp(1j * d)
            for k in range(K + 1):
                tv = T[k].ev(a, eps)
                V = math.cos((k + 0.5) * th) / math.cos(th / 2)
                W = math.sin((k + 0.5) * th) / math.sin(th / 2)
                pred = cmath.exp(1j * k * d / 2) * (math.cos(d / 4) * cmath.exp(1j * d / 4) * V
                                                     - 1j * math.sin(d / 4) * cmath.exp(1j * d / 4) * W)
                err = max(err, abs(tv - pred))
    check("C5 t_k = e^{ikd/2} e^{id/4}[cos(d/4) V_k(1-2a_eff) - i sin(d/4) W_k(1-2a_eff)]",
          err < 1e-9, f"max err {err:.1e}")
    return T, S


def P_coh(a, d, K):
    v = np.array([math.sqrt(1 - a), math.sqrt(a)])
    G = (2 * np.outer(v, v) - np.eye(2)) @ np.diag([1, -cmath.exp(1j * d)])
    x, out = v.astype(complex), [a]
    for _ in range(K):
        x = G @ x
        out.append(abs(x[1]) ** 2)
    return np.array(out)


def sec_kopt():
    print("== C6 optimal iteration count under coherent error (Thm 4.1 with a -> a_eff) ==")
    rng = np.random.default_rng(3)
    nbad = ntot = 0
    errP = 0.0
    for _ in range(20000):
        a = 10 ** rng.uniform(-5, math.log10(0.24))
        d = rng.uniform(0.0, 1.0)
        ae = (1 - (1 - 2 * a) * math.cos(d / 2)) / 2
        phe = math.asin(math.sqrt(ae))
        kpred = math.floor(math.pi / (4 * phe))
        K = kpred + 3
        P = P_coh(a, d, K)
        kbest = int(np.argmax(P[:2 * kpred + 2]))
        ntot += 1
        nbad += kbest != kpred
        # continuous maximum value: P* = a cos^2(d/4) / a_eff
        Pstar = a * math.cos(d / 4) ** 2 / ae
        errP = max(errP, P[kbest] - Pstar)
    check(f"C6 k_opt = floor(pi/(4 phi_eff)), sin^2 phi_eff = a_eff  ({ntot} random (a, d))",
          nbad == 0, f"{nbad} mismatches")
    check("C6' P(k_opt) <= a cos^2(d/4)/a_eff  (value at the continuous maximum)", errP < 1e-12,
          f"max excess {errP:.1e}")
    print("     examples: a, d -> P_max_true, a cos^2(d/4)/a_eff")
    for a, d in [(1 / 1024, 0.05), (1 / 1024, 0.2), (1 / 64, 0.2), (1 / 16, 0.5)]:
        ae = (1 - (1 - 2 * a) * math.cos(d / 2)) / 2
        kp = math.floor(math.pi / (4 * math.asin(math.sqrt(ae))))
        P = P_coh(a, d, kp + 2)
        print(f"       a=1/{round(1/a)}, d={d}: k_opt={kp}, P={P[kp]:.4f}, bound={a*math.cos(d/4)**2/ae:.4f}")


def sec_certainty(T, S):
    print("== C7 certainty (QAA Thm 6.2(i)) under coherent error ==")
    # exact: 1 - P_k = (1-a)|t_k|^2 = (1-a)[cos^2(d/4) t_k(a_eff)^2 + sin^2(d/4) s_k(a_eff)^2] > 0
    mn = 1.0
    for a in np.linspace(0.001, 0.999, 400):
        for d in np.linspace(0.01, 2 * math.pi - 0.01, 200):
            P = P_coh(a, d, 40)
            mn = min(mn, 1 - P.max())
    check("C7 with eps != 1 no (a, k) gives success with certainty (grid 400 x 200, k <= 40)", mn > 0,
          f"min(1 - P) = {mn:.2e}")


def sec_valuation():
    print("== C8 valuations (QAA Prop. 6.1) for the basic polynomials T_k(Y, alpha) ==")
    # T_k = sum_i c_{k,i}(alpha) Y^i with c_{k,k} = 1: if v_p(Y) < 0 <= v_p(alpha),
    # then v_p(T_k) = k v_p(Y).  Checked with rational Y, alpha.
    def vp(x, p):
        x = F(x)
        if x == 0:
            return None
        n, d, v = x.numerator, x.denominator, 0
        while n % p == 0:
            n //= p; v += 1
        while d % p == 0:
            d //= p; v -= 1
        return v
    ok = True
    for p in [2, 3, 5]:
        for Y in [F(-1, p), F(-3, p ** 2), F(7, p ** 3)]:
            for al in [F(1), F(49, 50) if p != 5 else F(48, 49), F(9, 16) if p != 2 else F(9, 25)]:
                if vp(al, p) < 0:
                    continue
                for k in range(1, 25):
                    Tk = sum(c_coef(k, i, al) * Y ** i for i in range(k + 1))
                    ok &= vp(Tk, p) == k * vp(Y, p)
    check("C8 v_p(T_k) = k v_p(Y) whenever v_p(Y) < 0 <= v_p(alpha)  (p = 2, 3, 5; k < 25)", ok)


def moments_step(a, X, Z, W, q):
    """Noisy circuit at the level of second moments (from Lemma 2.1 with random eps):
    X = E[t^2], Z = E[s^2], W = E[t s]; dephasing multiplies W by q."""
    D = 1 - 2 * a
    Xn = D * D * X - 4 * a * D * W + 4 * a * a * Z
    Zn = 4 * (1 - a) ** 2 * X + 4 * (1 - a) * D * W + D * D * Z
    Wn = 2 * (1 - a) * D * X + (D * D - 4 * a * (1 - a)) * W - 2 * a * D * Z
    return Xn, Zn, q * Wn


def sec_dephasing():
    print("== Dephasing: moment recursion from the circuit, polynomials in Z[b, q] ==")
    # C1: moment recursion vs density matrix, exact (a = 1/(1+t^2))
    ok = True
    for t_ in [2, 3, 8]:
        a = F(1, 1 + t_ * t_)
        r = F(t_, 1 + t_ * t_)      # sqrt(a(1-a))
        for q in [F(9, 10), F(1, 2), F(0)]:
            X = Z = W = F(1)
            rho = [[1 - a, r], [r, a]]
            D = 1 - 2 * a
            G = [[D, -2 * r], [2 * r, D]]      # (5.1)
            for k in range(20):
                X, Z, W = moments_step(a, X, Z, W, q)
                m = [[sum(G[i][l] * rho[l][j] for l in range(2)) for j in range(2)] for i in range(2)]
                rho = [[sum(m[i][l] * G[j][l] for l in range(2)) for j in range(2)] for i in range(2)]
                rho = [[rho[0][0], q * rho[0][1]], [q * rho[1][0], rho[1][1]]]
                ok &= (rho[0][0] == (1 - a) * X) and (rho[1][1] == a * Z) and (rho[0][1] == r * W)
                ok &= (1 - a) * X + a * Z == 1
    check("C1 moment recursion (X,Z,W) = density matrix, normalization (1-a)X + aZ = 1 (exact)", ok)
    # Bloch-level polynomials: z_k = 2P_k - 1 = -(1-2a) R_k(b, q), b = 4a(1-a)
    K = 12
    sigB, al = (1 + E) * (1 - 2 * A), E      # here A plays b, E plays q
    Y = -2 * A * (1 + E)
    # basis polynomials
    Tb = [sum((c_coef(k, i, E) * Y ** i for i in range(k + 1)), Poly()) for k in range(K + 1)]

    def U(k):  # [z^k] 1/D(z), D = (1-z)(1-qz) - Yz
        if k < 0:
            return Poly()
        return sum((sum((comb(i + j, j) * comb(k - i - j + i, i)) * E ** j for j in range(k - i + 1)) * Y ** i
                    for i in range(k + 1)), Poly())
    R = [Tb[k] - 2 * A * (1 - E) * U(k - 1) for k in range(K + 1)]
    ok = all(R[k + 1] == sigB * R[k] - al * R[k - 1] for k in range(1, K))
    check("C2 R_{k+1} = (1+q)(1-2b) R_k - q R_{k-1}  (identity in Z[b,q])", ok)
    Q1 = 2 * A * ((3 * E - 1) + 4 * A * (1 - E))
    ok = all(R[k] ** 2 - sigB * R[k] * R[k - 1] + al * R[k - 1] ** 2 == Q1 * E ** (k - 1) for k in range(1, K + 1))
    check("C3 Q_k = R_k^2 - (1+q)(1-2b) R_k R_{k-1} + q R_{k-1}^2 = q^{k-1} Q_1, "
          "Q_1 = 2b[(3q-1) + 4b(1-q)]  (q = 1: 4b)", ok)
    # q = 1 reduces to the ideal t_k(b)
    ideal = [sum((comb(k + i, 2 * i) * (-4 * A) ** i for i in range(k + 1)), Poly()) for k in range(K + 1)]
    ok = all(Poly({kk: v for kk, v in R[k].d.items()}).ev(F(1, 7), 1) == ideal[k].ev(F(1, 7), 0) for k in range(K + 1))
    check("C4 R_k = T_k(Y,q) - 2b(1-q) U_{k-1}(Y,q), integer coefficients; R_k(b,1) = t_k(b)", ok)
    # against the simulated profile, exact
    ok = True
    for t_ in [2, 3, 8]:
        a = F(1, 1 + t_ * t_)
        b = 4 * a * (1 - a)
        for q in [F(9, 10), F(1, 3)]:
            X = Z = W = F(1)
            for k in range(K + 1):
                if k:
                    X, Z, W = moments_step(a, X, Z, W, q)
                zk = 2 * a * Z - 1
                ok &= zk == -(1 - 2 * a) * R[k].ev(b, q)
    check("C4' 2P_k - 1 = -(1-2a) R_k(4a(1-a), q) against the circuit (exact)", ok)
    print("     first dephasing polynomials R_k(b, q):")
    for k in range(4):
        items = sorted(R[k].d.items())
        print(f"       R_{k} = " + " + ".join(f"{v}·b^{i}q^{j}" for (i, j), v in items))
    return R


def sec_certainty_dephasing():
    print("== C7 certainty under dephasing (QAA Thm 6.2(ii)) ==")
    # exact (moment recursion is rational in a): a = 1/4 gives P_1 = 1 (the kick
    # after the last iteration does not touch |T>), but never again for |q| < 1
    a, ok = F(1, 4), True
    for q in [F(9, 10), F(99, 100), F(1, 2)]:
        X = Z = W = F(1)
        for k in range(1, 31):
            X, Z, W = moments_step(a, X, Z, W, q)
            ok &= (a * Z == 1) == (k == 1)
    check("C7d a = 1/4: P_k = 1 only for k = 1 when q < 1 (ideal: every k = 1 mod 3), exact", ok)
    mn = 1.0
    for a in np.linspace(0.001, 0.999, 300):
        if abs(a - 0.25) < 1e-9:
            continue
        for q in [0.5, 0.9, 0.99, 0.999]:
            X = Z = W = 1.0
            for k in range(60):
                X, Z, W = moments_step(a, X, Z, W, q)
                mn = min(mn, 1 - a * Z)
    check("C7d' a != 1/4: no certainty (grid 300 a x 4 q, k <= 60)", mn > 0, f"min(1 - P) = {mn:.2e}")


def sec_stability():
    """Table 6 (Sect. 7). Maximum absolute float64 error over k = 0..K, K = ideal k_opt,
    of the circuit recursion and of the three-term recurrence, for t_k (coherent error,
    d = 0.1) and for R_k (dephasing, q = 0.99).  Reference: EXACT rational arithmetic.
    The float64 inputs a = 2^-n, eps = fl(e^{i d}) and q = fl(0.99) are dyadic rationals;
    the reference runs the circuit recursion (2.2) / moment recursion (2.4) exactly on
    these same inputs, so the table measures rounding-error propagation only."""
    print("== C9 floating-point stability (Table 6): max error over k = 0..k_opt, exact reference ==")
    print(f"     {'a':>6} {'k':>5} {'coh. (2.2)':>11} {'coh. (2.6)':>11} {'deph. (2.4)':>12} {'deph. (2.7)':>12}")
    rows = []
    for n in [10, 16, 20]:
        a = 2.0 ** -n
        K = int(math.pi / (4 * math.asin(math.sqrt(a))))
        aF = F(a)
        # ---- coherent error, d = 0.1: t_k
        d = 0.1
        eps = cmath.exp(1j * d)
        epsF = GQ(F(eps.real), F(eps.imag))
        sig = (1 - 2 * a) * (1 + eps)                       # rounded once, as in practice
        t, s = 1 + 0j, 1 + 0j
        tm1, t3 = 1 + 0j, 1 - 2 * a * (1 + eps)
        tR, sR = GQ(1), GQ(1)
        e22 = e26 = 0.0
        for k in range(1, K + 1):
            tn = t - 2 * a * (t + eps * s); s = eps * s + t + tn; t = tn          # (2.2) float64
            tRn = tR - 2 * aF * (tR + epsF * sR); sR = epsF * sR + tR + tRn; tR = tRn  # exact
            if k >= 2:
                tm1, t3 = t3, sig * t3 - eps * tm1                                # (2.6) float64
            e22 = max(e22, abs(complex(float(F(t.real) - tR.x), float(F(t.imag) - tR.y))))
            e26 = max(e26, abs(complex(float(F(t3.real) - tR.x), float(F(t3.imag) - tR.y))))
        # ---- dephasing, q = 0.99: R_k = -(2 a Z_k - 1)/(1 - 2a)
        q = 0.99
        qF = F(q)
        b = 4 * a * (1 - a)
        sigB = (1 + q) * (1 - 2 * b)
        X = Z = W = 1.0
        XR = ZR = WR = F(1)
        Rm1, R3 = 1.0, 1 - 4 * b
        e24 = e27 = 0.0
        for k in range(1, K + 1):
            X, Z, W = moments_step(a, X, Z, W, q)
            XR, ZR, WR = moments_step(aF, XR, ZR, WR, qF)
            RR = -(2 * aF * ZR - 1) / (1 - 2 * aF)
            if k >= 2:
                Rm1, R3 = R3, sigB * R3 - q * Rm1
            e24 = max(e24, abs(float(F(-(2 * a * Z - 1) / (1 - 2 * a)) - RR)))
            e27 = max(e27, abs(float(F(R3) - RR)))
        print(f"     {'2^-' + str(n):>6} {K:5d} {e22:11.1e} {e26:11.1e} {e24:12.1e} {e27:12.1e}")
        rows.append((n, K, e22, e26, e24, e27))
    check("Table 6: circuit recursion (2.2) and moment recursion (2.4) stay below 1e-13 (max over k)",
          all(r[2] < 1e-13 and r[4] < 1e-13 for r in rows))
    return rows


def sec_ideal_path():
    """The ideal derivation path of the Grover paper (Lemma 2.1 -> (2.3) ->
    Prop. 2.2 via second differences -> Thm 2.4), repeated step by step."""
    import itertools
    print("== Same path as the ideal case (Lemma 2.1 -> (2.3) -> Prop 2.2 -> Thm 2.4) ==")
    K = 12
    T, S = coherent_polys(K)
    Y = -2 * A * (1 + E)
    qint = lambda n: sum((E ** j for j in range(n)), Poly())      # [n]_eps
    check("(2.3') t_k = 1 + Y sum_{i<k} [k-i]_eps t_i,  [n]_eps = 1+eps+...+eps^(n-1)  (ideal: 1 - 4a sum (k-i) t_i)",
          all(T[k] == 1 + Y * sum((qint(k - i) * T[i] for i in range(k)), Poly()) for k in range(K + 1)))
    check("(2.3') s_k = t_k + (1+eps) sum_{i<k} eps^(k-1-i) t_i  (ideal: s_k = t_k + 2 sum t_i)",
          all(S[k] == T[k] + (1 + E) * sum((E ** (k - 1 - i) * T[i] for i in range(k)), Poly()) for k in range(K + 1)))
    Sk = [sum((qint(k - i) * T[i] for i in range(k)), Poly()) for k in range(K + 1)]
    check("Prop 2.2' proof step: S_k - (1+eps) S_{k-1} + eps S_{k-2} = t_{k-1}  (ideal: second difference)",
          all(Sk[k] - (1 + E) * Sk[k - 1] + E * Sk[k - 2] == T[k - 1] for k in range(2, K + 1)))
    # dephasing: the same path on each trajectory (eps_j = +-1), then the average
    ok = True
    for k in range(1, 8):
        for eps in itertools.product([1, -1], repeat=k):
            t, s_, acc = Poly.const(1), Poly.const(1), Poly()
            for e in eps:
                acc = acc + (t + e * s_)
                tn = t - 2 * A * (t + e * s_); s_ = e * s_ + t + tn; t = tn
            ok &= t == 1 - 2 * A * acc
    check("dephasing, each trajectory: Lemma 2.1 with eps_j = +-1, cumulative form, integer polys in a", ok)
    ok = True
    for a in [F(1, 10), F(1, 17), F(3, 37)]:
        for q in [F(9, 10), F(1, 3)]:
            pk = (1 - q) / 2
            X = Z = W = F(1)
            for k in range(1, 8):
                X, Z, W = moments_step(a, X, Z, W, q)
                tot = F(0)
                for tail in itertools.product([1, -1], repeat=k - 1):
                    w = F(1)
                    t, s_ = F(1), F(1)
                    for e in (1,) + tail:
                        tn = t - 2 * a * (t + e * s_); s_ = e * s_ + t + tn; t = tn
                    for e in tail:
                        w *= (1 - pk) if e == 1 else pk
                    tot += w * a * s_ * s_
                ok &= tot == a * Z
    check("dephasing: P_k = a sum_traj w_traj s_traj(a)^2 = moment recursion (exact, k <= 7)", ok)


def main():
    sec_ideal_path()
    T, S = sec_coherent()
    sec_kopt()
    sec_certainty(T, S)
    sec_valuation()
    sec_dephasing()
    sec_certainty_dephasing()
    sec_stability()
    nf = sum(1 for _, ok in RES if not ok)
    print(f"\nSUMMARY: {len(RES) - nf}/{len(RES)} checks passed")


if __name__ == "__main__":
    main()
