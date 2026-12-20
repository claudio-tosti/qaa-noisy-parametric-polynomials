#!/usr/bin/env python3
"""
Noise diagnosis from the measured Grover / QAA success-probability profile.

Theory being tested (Bloch parameter b = 4a(1-a), c = 1 - 2b = cos 4theta):

  D1  For every channel considered, the differenced profile dP_k = P_{k+1}-P_k
      satisfies a linear recurrence whose characteristic polynomial is the
      characteristic polynomial of the per-iteration Bloch transfer matrix
      (restricted to the modes actually excited):
        ideal          x^2 - 2c x + 1
        coherent d     x^2 - 2c_e x + 1,          c_e = 1 - 2 b_e,  b_e = 4a_e(1-a_e)
        dephasing p    x^2 - (1+q) c x + q,       q = 1 - 2p
        depolar.  p    (x - r)(x^2 - 2 r c x + r^2),   r = 1 - p
        deph.+depol.   (x - r)(x^2 - r(1+q) c x + r^2 q)
        coh.+deph.     cubic char. poly of the 3x3 Bloch matrix
  D2  Pair invariants: alpha = |lambda|^2 (determinant of the oscillating block),
      sigma = lambda + conj(lambda); effective Bloch parameter
          b_eff = (1 - sigma / (2 sqrt(alpha))) / 2 ,
      and the oscillating part equals alpha^{k/2} [A t_k(b_eff) + B s_k(b_eff)].
  D3  Classification by (alpha, real mode, sign of b_eff - b; the signs below hold for b < 1/2):
        alpha = 1, b_eff > b            -> coherent phase error (shift only)
        alpha < 1, no real mode, b_eff < b -> dephasing (scale + shift)
        alpha < 1, real mode r = sqrt(alpha), b_eff = b -> depolarization (scale only)
  D4  Inversion: coherent  cos(d/2) = (1-2a_e)/(1-2a);  dephasing q = alpha;
      depolarization 1-p = sqrt(alpha) (= real root).

Estimator (two stages):
  stage 1 (linear, model-agnostic): matrix pencil on the profile; a real mode
          r^k (drift of the mean toward the register fixed point) gives the
          depolarization 1 - r; the pair normalized by r, (alpha/r^2, sigma/r),
          is matched to the coherent curve (alpha = 1) or the dephasing curve
          (alpha = q): alpha discriminates, sigma inverts the coherent angle;
  stage 2 (refinement): weighted least squares of the exact plane model in
          (d, p_deph, p_dep), started from stage 1; it separates coherent +
          dephasing errors acting together, which stage 1 cannot.

Sections:
  exact : D1-D2 verified in exact rational arithmetic (a = 1/(1+t^2),
          e^{i d} a rational point of the unit circle)
  full  : D1 on the full n-qubit register (depolarization, + oracle phase)
  mc    : Monte Carlo with shot noise: calibration on a = 1/16, prediction of
          the noisy k_opt for a = 1/1024
  hw    : out-of-model test: independent per-qubit dephasing, full n = 8
Usage: python diagnose_noise.py [exact|full|mc|hw|all]
"""
import sys, math, cmath
import numpy as np
from fractions import Fraction as F


# ------------------------------------------------------------ exact arithmetic
class GQ:
    """Gaussian rational x + i y with Fraction parts (exact)."""
    __slots__ = ("x", "y")

    def __init__(self, x, y=0):
        self.x, self.y = F(x), F(y)

    @staticmethod
    def c(o):
        return o if isinstance(o, GQ) else GQ(o)

    def __add__(self, o):
        o = GQ.c(o); return GQ(self.x + o.x, self.y + o.y)
    __radd__ = __add__

    def __sub__(self, o):
        o = GQ.c(o); return GQ(self.x - o.x, self.y - o.y)

    def __rsub__(self, o):
        return GQ.c(o) - self

    def __neg__(self):
        return GQ(-self.x, -self.y)

    def __mul__(self, o):
        o = GQ.c(o); return GQ(self.x * o.x - self.y * o.y, self.x * o.y + self.y * o.x)
    __rmul__ = __mul__

    def conj(self):
        return GQ(self.x, -self.y)


def mm(A, B):
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] for j in range(2)] for i in range(2)]


def dag(A):
    return [[A[j][i].conj() for j in range(2)] for i in range(2)]


def exact_setup(t, eps):
    """a = 1/(1+t^2) (so sqrt(a(1-a)) = t/(1+t^2) is rational); oracle phase
    error eps = e^{i d} given as a rational point (u + i v), u^2 + v^2 = 1."""
    a = F(1, 1 + t * t)
    r = F(t, 1 + t * t)                         # sqrt(a(1-a))
    S = [[GQ(1 - a), GQ(r)], [GQ(r), GQ(a)]]    # |s><s| in basis (|S'>,|T>)
    D = [[2 * S[i][j] - (1 if i == j else 0) for j in range(2)] for i in range(2)]
    O = [[GQ(1), GQ(0)], [GQ(0), -eps]]
    return a, mm(D, O), S


def profile_exact(t, eps=GQ(1), pdeph=F(0), pdep=F(0), K=40):
    a, G, rho = exact_setup(t, eps)
    Gd = dag(G)
    out, pop, r = [rho[1][1].x], F(1), 1 - pdep
    for _ in range(K):
        rho = mm(mm(G, rho), Gd)
        # target-basis dephasing: off-diagonal elements multiplied by (1-2p)
        q = 1 - 2 * pdeph
        rho = [[rho[0][0], rho[0][1] * q], [rho[1][0] * q, rho[1][1]]]
        pop *= r
        out.append(pop * rho[1][1].x + (1 - pop) * a)
    return a, out


def t_poly(k, x):
    """t_k(x) = sum_i C(k+i, 2i)(-4x)^i = V_k(1-2x)  (ideal Grover polynomial)."""
    t0, t1 = 1, 1 - 4 * x
    if k == 0:
        return t0
    for _ in range(k - 1):
        t0, t1 = t1, 2 * (1 - 2 * x) * t1 - t0
    return t1


def s_poly(k, x):
    """s_k(x) = W_k(1-2x)."""
    s0, s1 = 1, 3 - 4 * x
    if k == 0:
        return s0
    for _ in range(k - 1):
        s0, s1 = s1, 2 * (1 - 2 * x) * s1 - s0
    return s1


def b_of(a):
    return 4 * a * (1 - a)


def predicted_charpoly_exact(a, cosd=F(1), pdeph=F(0), pdep=F(0)):
    """Monic char. poly of the minimal recurrence of dP_k (exact rationals).
    Coherent: 1 - 2 b_e = (1-2a)^2 (1 + cos d) - 1."""
    if cosd != 1:
        ce = (1 - 2 * a) ** 2 * (1 + cosd) - 1
        pair = [F(1), -2 * ce, F(1)]
    else:
        q = 1 - 2 * pdeph
        pair = [F(1), -(1 + q) * (1 - 2 * b_of(a)), q]
    if pdep == 0:
        return pair
    r = 1 - pdep
    p1, p2 = pair[1] * r, pair[2] * r * r
    return [F(1), p1 - r, p2 - r * p1, -r * p2]


def residual(seq, poly):
    n = len(poly) - 1
    return max(abs(sum(poly[j] * seq[k + n - j] for j in range(n + 1)))
               for k in range(len(seq) - n))


# ------------------------------------------------------- float simulation (MC)
def profile(a, K, d=0.0, pdeph=0.0, pdep=0.0):
    """Float success profile (oracle phase d, target-basis dephasing, register
    depolarization with fixed point I/N  ->  P_inf = a; formula (2.5))."""
    v = np.array([math.sqrt(1 - a), math.sqrt(a)])
    G = (2 * np.outer(v, v) - np.eye(2)) @ np.diag([1, -cmath.exp(1j * d)])
    rho = np.outer(v, v).astype(complex)
    q = 1 - 2 * pdeph
    out, pop, r = [a], 1.0, 1 - pdep
    for _ in range(K):
        rho = G @ rho @ G.conj().T
        rho[0, 1] *= q; rho[1, 0] *= q
        pop *= r
        out.append(pop * rho[1, 1].real + (1 - pop) * a)
    return out


def bloch_matrix(a, d, pdeph):
    """3x3 real Bloch transfer matrix of one noisy iteration."""
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    Pm = [sx, sy, sz]
    v = np.array([math.sqrt(1 - a), math.sqrt(a)])
    G = (2 * np.outer(v, v) - np.eye(2)) @ np.diag([1, -cmath.exp(1j * d)])
    R = np.zeros((3, 3))
    for j in range(3):
        rho = G @ (Pm[j] / 2) @ G.conj().T
        rho[0, 1] *= 1 - 2 * pdeph; rho[1, 0] *= 1 - 2 * pdeph
        for i in range(3):
            R[i, j] = np.real(np.trace(Pm[i] @ rho))
    return R


def a_eff_coh(a, d):
    return (1 - (1 - 2 * a) * math.cos(d / 2)) / 2


def predicted_charpoly(a, d=0.0, pdeph=0.0, pdep=0.0):
    """Float version (any parameters; coh.+deph. via the 3x3 Bloch matrix)."""
    if d and pdeph:
        poly = np.poly(bloch_matrix(a, d, pdeph))
        # dP removes the eigenvalue-1 mode only if present; for coh.+deph. the
        # fixed point is r=0 -> P_inf = 1/2 and all 3 modes decay
        return list(poly)
    ex = predicted_charpoly_exact(F(a), F(math.cos(d)) if d else F(1), F(pdeph), F(pdep))
    return [float(x) for x in ex]


# ---------------------------------------------------------------- estimation
def pencil_roots(x, order):
    """Matrix pencil (Hua-Sarkar 1990) on a sequence x, SVD-truncated to `order`."""
    x = np.asarray(x, float)
    L = len(x) // 2
    H = np.array([x[i:i + L + 1] for i in range(len(x) - L)])
    _, _, Vt = np.linalg.svd(H, full_matrices=False)
    V = Vt[:order].T
    return np.linalg.eigvals(np.linalg.pinv(V[:-1]) @ V[1:])


def mode_fit_rss(x, z):
    """Least-squares amplitudes for modes z (Vandermonde) -> residual sum of squares."""
    k = np.arange(len(x))
    Vm = np.column_stack([zz ** k for zz in z])
    c, *_ = np.linalg.lstsq(Vm, np.asarray(x, complex), rcond=None)
    return float(np.sum(np.abs(x - Vm @ c) ** 2))


def split_roots(z):
    """Return (alpha, sigma) of the oscillating pair and the remaining real root(s)."""
    z = list(z)
    cz = [w for w in z if abs(w.imag) > 1e-10]
    if len(cz) >= 2:
        w = max(cz, key=lambda u: u.imag)
        rest = [u.real for u in z if abs(u.imag) <= 1e-10]
        return abs(w) ** 2, 2 * w.real, rest
    zs = sorted(z, key=lambda u: u.real)          # overdamped: pair = two smallest? use
    pr = zs[:2] if len(zs) == 2 else zs[:2]       # the two roots farthest from 1
    rest = [u.real for u in zs[2:]]
    return float(np.real(pr[0] * pr[1])), float(np.real(pr[0] + pr[1])), rest


def coherent_pair(a, d):
    ce = (1 - 2 * a) ** 2 * (1 + math.cos(d)) - 1
    return 1.0, 2 * ce


def dephasing_pair(a, p):
    q = 1 - 2 * p
    return q, (1 + q) * (1 - 2 * b_of(a))


def fit_given_r(P, r):
    """Model P_k = c0 + c1 r^k + (pair): the pair is estimated by the matrix
    pencil on the differences of y_k = P_{k+1} - r P_k (which removes the
    r-mode and keeps the pair); then all amplitudes are refitted linearly on
    P itself (white shot noise).  Returns (rss, pair roots)."""
    P = np.asarray(P, float)
    y = P[1:] - r * P[:-1]
    z = pencil_roots(np.diff(y), 2)
    k = np.arange(len(P))
    cols = [np.ones(len(P))] + ([r ** k] if r < 1 else []) + [z[0] ** k, z[1] ** k]
    Vm = np.column_stack(cols).astype(complex)
    c, *_ = np.linalg.lstsq(Vm, P.astype(complex), rcond=None)
    return float(np.sum(np.abs(P - Vm @ c) ** 2)), z


def diagnose(P, a, rgrid=np.linspace(0.85, 0.9995, 300)):
    """Model-agnostic diagnosis from the measured profile.
    1) depolarization stage: real mode r^k (population decay toward the
       register fixed point) found by a 1-D scan on r, accepted by BIC against
       r = 1 (no such mode);
    2) the oscillating pair (alpha, sigma), normalized by r, is compared with
       the coherent curve (alpha = 1) and the dephasing curve
       (alpha = q, sigma = (1+q)(1-2b)); alpha discriminates, sigma gives the
       coherent angle (inversion D4) and a consistency check."""
    P = np.asarray(P, float)
    n = len(P)
    rss1, z1 = fit_given_r(P, 1.0)
    best_r, best_rss, best_z = 1.0, rss1, z1
    for r in rgrid:
        rss, z = fit_given_r(P, r)
        if rss < best_rss:
            best_r, best_rss, best_z = r, rss, z
    # BIC: the r-mode costs 2 parameters (r and its amplitude)
    if n * math.log(best_rss / n) + 2 * math.log(n) >= n * math.log(rss1 / n):
        best_r, best_z = 1.0, z1
    r = best_r
    alpha, sigma, _ = split_roots(best_z)
    an, sn = alpha / r ** 2, sigma / r
    ce = sn / 2
    cosd = (ce + 1) / (1 - 2 * a) ** 2 - 1
    d = math.acos(max(-1.0, min(1.0, cosd)))
    q = min(an, 1.0)
    dist_coh = abs(an - 1.0)
    dist_dep = abs(sn - (1 + q) * (1 - 2 * b_of(a))) / 2
    if an >= 1.0 or dist_dep > dist_coh:
        label, par = "coherent", d
    else:
        label, par = "dephasing", (1 - q) / 2
    return dict(order=3 if r < 1 else 2, alpha=alpha, sigma=sigma, r=r, alpha_n=an,
                sigma_n=sn, label=label, par=par, p_dep=1 - r,
                b_eff=(1 - sn / (2 * math.sqrt(an))) / 2 if an > 0 else float("nan"))


def refine(P, a, est, S=None):
    """Stage 2: weighted nonlinear least squares of the full model
    P_k(d, p_deph, p_dep) (exact plane model, Sects. 9.2-9.5) started from the
    linear-stage estimate.  Weights: binomial variance P(1-P)/S."""
    from scipy.optimize import least_squares
    P = np.asarray(P, float)
    K = len(P) - 1
    w = 1 / np.sqrt(np.clip(P * (1 - P), 1e-4, None))
    d0 = est["par"] if est["label"] == "coherent" else 0.02
    pd0 = est["par"] if est["label"] == "dephasing" else 0.002
    x0 = [d0, pd0, max(est["p_dep"], 1e-4)]
    best = None
    lo, hi = [0, 0, 0], [math.pi, 0.5, 0.5]       # Sec. 9.5: widened bounds
    for start in (x0, [0.02, pd0, x0[2]], [d0, 0.0005, x0[2]]):
        start = np.clip(start, lo, hi)              # start inside the bounds
        f = lambda x: w * (np.array(profile(a, K, d=x[0], pdeph=x[1], pdep=x[2])) - P)
        r = least_squares(f, start, bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    d, pd, pp = best.x
    out = dict(est)
    out.update(d=d, p_deph=pd, p_dep2=pp)
    return out


def predict_profile_refined(a, est, K):
    return profile(a, K, d=est["d"], pdeph=est["p_deph"], pdep=est["p_dep2"])


# ------------------------------------------------------------------ k_opt
def first_max(P, tol=1e-12):
    for k in range(1, len(P) - 1):
        if P[k] - P[k - 1] >= -tol and P[k] - P[k + 1] > tol:
            return k
    return None


def predict_profile(a, est, K):
    kw = dict(pdep=max(est["p_dep"], 0.0))
    if est["label"] == "coherent":
        kw["d"] = est["par"]
    else:
        kw["pdeph"] = max(est["par"], 0.0)
    return profile(a, K, **kw)


# ================================================================== sections
def bloch_exact(t, eps, pdeph):
    """Exact 3x3 Bloch transfer matrix R_ij = tr(s_i E(s_j / 2))."""
    a, G, _ = exact_setup(t, eps)
    Gd = dag(G)
    I = GQ(0, 1)
    sx = [[GQ(0), GQ(1)], [GQ(1), GQ(0)]]
    sy = [[GQ(0), -I], [I, GQ(0)]]
    sz = [[GQ(1), GQ(0)], [GQ(0), GQ(-1)]]
    Pm = [sx, sy, sz]
    q = 1 - 2 * pdeph
    R = [[F(0)] * 3 for _ in range(3)]
    for j in range(3):
        rho = mm(mm(G, [[x * F(1, 2) for x in row] for row in Pm[j]]), Gd)
        rho = [[rho[0][0], rho[0][1] * q], [rho[1][0] * q, rho[1][1]]]
        for i in range(3):
            M = mm(Pm[i], rho)
            R[i][j] = (M[0][0] + M[1][1]).x
    return R


def charpoly3(R):
    tr = R[0][0] + R[1][1] + R[2][2]
    m2 = sum(R[i][i] * R[j][j] - R[i][j] * R[j][i] for i, j in [(0, 1), (0, 2), (1, 2)])
    det = (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1])
           - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
           + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]))
    return [F(1), -tr, m2, -det]


def sec_exact():
    print("== D1: exact recurrence of the differenced profile (rational arithmetic) ==")
    # rational points on the unit circle: eps = e^{i d}
    E1 = GQ(F(99, 101), F(20, 101))      # d = 0.1993...
    E2 = GQ(F(4, 5), F(3, 5))            # d = 0.6435...
    cases = [
        ("ideal", GQ(1), F(0), F(0)),
        ("coherent cos d=99/101", E1, F(0), F(0)),
        ("coherent cos d=4/5", E2, F(0), F(0)),
        ("dephasing p=1/100", GQ(1), F(1, 100), F(0)),
        ("dephasing p=1/5 (overdamped a=1/65)", GQ(1), F(1, 5), F(0)),
        ("depolarization p=1/100", GQ(1), F(0), F(1, 100)),
        ("deph.1/100 + depol.1/50", GQ(1), F(1, 100), F(1, 50)),
        ("coherent 99/101 + deph.1/100", E1, F(1, 100), F(0)),
        ("coh. + deph. + depol.", E1, F(1, 100), F(1, 50)),
    ]
    ok_all = True
    for t in [3, 4, 8]:                  # a = 1/10, 1/17, 1/65
        for name, eps, pd, pp in cases:
            a, P = profile_exact(t, eps, pd, pp, K=40)
            dP = [P[k + 1] - P[k] for k in range(len(P) - 1)]
            if eps.y != 0 and pd != 0:
                poly = charpoly3(bloch_exact(t, eps, pd))
                if pp:
                    r = 1 - pp
                    sc = [poly[0], poly[1] * r, poly[2] * r * r, poly[3] * r ** 3]
                    poly = [F(1), sc[1] - r, sc[2] - r * sc[1], sc[3] - r * sc[2], -r * sc[3]]
            else:
                poly = predicted_charpoly_exact(a, eps.x, pd, pp)
            res = residual(dP, poly)
            ok = res == 0
            ok_all &= ok
            print(f"  a=1/{1+t*t:<3d} {name:36s} order {len(poly)-1}  residual {'0 (exact)' if ok else float(res)}")
    # D2: z_k = 2P_k - 1 = alpha^{k/2} [A t_k(b_eff) + B s_k(b_eff)], dephasing,
    #     sqrt(q) rational so that everything is exact
    print("== D2: oscillating part = alpha^{k/2}[A t_k(b_eff) + B s_k(b_eff)] (dephasing) ==")
    for t in [3, 4, 8]:
        for rq in [F(9, 10), F(49, 50), F(99, 100)]:
            q = rq * rq
            pd = (1 - q) / 2
            a, P = profile_exact(t, GQ(1), pd, F(0), K=40)
            be = (1 - (1 + q) * (1 - 2 * b_of(a)) / (2 * rq)) / 2
            z = [2 * x - 1 for x in P]
            t1, s1 = t_poly(1, be), s_poly(1, be)
            Bc = (z[1] / rq - z[0] * t1) / (s1 - t1)
            Ac = z[0] - Bc
            res = max(abs(z[k] - rq ** k * (Ac * t_poly(k, be) + Bc * s_poly(k, be))) for k in range(len(z)))
            ok = res == 0
            ok_all &= ok
            print(f"  a=1/{1+t*t:<3d} p={str(pd):>10s}  b_eff - b = {float(be - b_of(a)):+.4e}  "
                  f"{'(b_eff<0 region)' if be < 0 else '':16s} residual {'0 (exact)' if ok else float(res)}")
    print("== D3: direction of the shift (b = 4a(1-a)) ==")
    for t in [3, 4, 8]:
        a = 1 / (1 + t * t)
        b = 4 * a * (1 - a)
        for d in [0.05, 0.2]:
            ae = a_eff_coh(a, d)
            print(f"  a=1/{1+t*t:<3d} coherent  d={d:<5}: b_eff - b = {4*ae*(1-ae) - b:+.3e}")
        for p in [0.01, 0.05]:
            q = 1 - 2 * p
            be = (1 - (1 + q) * (1 - 2 * b) / (2 * math.sqrt(q))) / 2
            print(f"  a=1/{1+t*t:<3d} dephasing p={p:<5}: b_eff - b = {be - b:+.3e}")
        print(f"  a=1/{1+t*t:<3d} depolarization   : b_eff - b = 0 (pair r e^(+-i 4 theta))")
    print("  RESULT:", "all exact checks passed" if ok_all else "SOME CHECK FAILED")
    return ok_all


def sec_full():
    print("== D1 on the full register (depolarization and depol.+oracle phase) ==")
    ok_all = True
    for n in [3, 4]:
        N = 2 ** n
        for d, p in [(0.0, 0.02), (0.1, 0.02)]:
            psi = np.ones(N) / math.sqrt(N)
            rho = np.outer(psi, psi).astype(complex)
            Dm = 2 * np.outer(psi, psi) - np.eye(N)
            O = np.eye(N, dtype=complex)
            O[0, 0] = -cmath.exp(1j * d)
            G = Dm @ O
            P = [rho[0, 0].real]
            for _ in range(50):
                rho = (1 - p) * G @ rho @ G.conj().T + p * np.eye(N) / N
                P.append(rho[0, 0].real)
            dP = np.diff(P)
            poly = [float(x) for x in predicted_charpoly(1 / N, d=d, pdep=p)]
            res = max(abs(sum(poly[j] * dP[k + len(poly) - 1 - j] for j in range(len(poly))))
                      for k in range(len(dP) - len(poly) + 1))
            ok = res < 1e-13
            ok_all &= ok
            print(f"  n={n} d={d} p={p}: order {len(poly)-1}, max residual {res:.2e}  {'OK' if ok else 'FAIL'}")
    return ok_all


def sec_mc(seed=7, reps=100):
    """Calibration scenario: profile of a calibration instance a_cal (known
    exactly, a = M/N) measured with S shots per k for k = 0..K; diagnosis
    (stage 1, linear) and refinement (stage 2); the estimated per-iteration
    noise predicts the noisy k_opt of a target instance on the same register
    (assumption: same per-iteration noise for the two instances, i.e.
    oracles of equal gate cost, Sect. 9.5)."""
    rng = np.random.default_rng(seed)
    print("== Monte Carlo: calibration -> diagnosis -> noisy k_opt of target ==")
    cases = [
        ("coherent", dict(d=0.05)),
        ("coherent", dict(d=0.15)),
        ("dephasing", dict(pdeph=0.005)),
        ("dephasing", dict(pdeph=0.02)),
        ("depolarization", dict(pdep=0.005)),
        ("depolarization", dict(pdep=0.02)),
        ("deph.+depol.", dict(pdeph=0.01, pdep=0.01)),
        ("coh.+depol.", dict(d=0.1, pdep=0.01)),
        ("coh.+deph.", dict(d=0.1, pdeph=0.01)),
        ("coh.+deph.+depol.", dict(d=0.1, pdeph=0.005, pdep=0.005)),
    ]
    a_cal, K, at = 1 / 16, 40, 1 / 1024
    print(f"   a_cal = 1/16, K = {K} (41 settings), target a = 1/1024, {reps} repetitions")
    print(f"{'channel (true)':>34} {'shots':>6} {'stage1 class%':>13} "
          f"{'d  mean±sd':>15} {'p_deph mean±sd':>16} {'p_dep mean±sd':>16} "
          f"{'kopt true/ideal':>15} {'ok% st.1':>8} {'ok% st.2':>8} {'P loss st.2':>11}")
    rows = []
    for lab, kw in cases:
        Pt = np.array(profile(a_cal, K, **kw))
        Ptg = profile(at, 400, **kw)
        kt, ki = first_max(Ptg), first_max(profile(at, 400))
        true_s = ", ".join(f"{k}={v}" for k, v in kw.items())
        for S in (10 ** 3, 10 ** 4, 10 ** 5):
            c1 = k1 = k2 = 0
            D_, Q_, R_, loss = [], [], [], []
            for _ in range(reps):
                Pm = rng.binomial(S, np.clip(Pt, 0, 1)) / S
                e = diagnose(Pm, a_cal)
                exp = {"coherent": ("coherent", False), "dephasing": ("dephasing", False),
                       "depolarization": (None, True), "deph.+depol.": ("dephasing", True),
                       "coh.+depol.": ("coherent", True)}.get(lab)
                if exp:
                    c1 += ((exp[0] is None or e["label"] == exp[0]) and ((e["r"] < 1) == exp[1]))
                k1 += first_max(predict_profile(at, e, 400)) == kt
                f = refine(Pm, a_cal, e)
                D_.append(f["d"]); Q_.append(f["p_deph"]); R_.append(f["p_dep2"])
                kp = first_max(predict_profile_refined(at, f, 400))
                k2 += kp == kt
                loss.append(Ptg[kt] - Ptg[kp] if kp is not None else Ptg[kt])
            cls = f"{100*c1/reps:.0f}" if lab in ("coherent", "dephasing", "depolarization",
                                                   "deph.+depol.", "coh.+depol.") else "—"
            print(f"{lab + ' (' + true_s + ')':>34} {S:6d} {cls:>13} "
                  f"{np.mean(D_):7.4f}±{np.std(D_):.4f} {np.mean(Q_):8.5f}±{np.std(Q_):.5f} "
                  f"{np.mean(R_):8.5f}±{np.std(R_):.5f} {str(kt)+'/'+str(ki):>15} "
                  f"{100*k1/reps:8.0f} {100*k2/reps:8.0f} {np.mean(loss):11.4f}")
            rows.append((lab, kw, S, c1 / reps, np.mean(D_), np.std(D_), np.mean(Q_), np.std(Q_),
                         np.mean(R_), np.std(R_), kt, ki, k1 / reps, k2 / reps, np.mean(loss)))
    return rows


def full_register_profile(n, M, K, p_qubit=0.0, d=0.0, p_dep=0.0):
    """Full 2^n density-matrix Grover with M marked states (0..M-1), oracle
    phase error d, independent dephasing of every qubit (prob. p_qubit per
    qubit per iteration, diagonal in the computational basis: it does NOT
    preserve the 2-D plane) and register depolarization p_dep."""
    N = 2 ** n
    psi = np.ones(N) / math.sqrt(N)
    rho = np.outer(psi, psi).astype(complex)
    ph = np.ones(N, complex)
    ph[:M] = -cmath.exp(1j * d)
    x = np.arange(N)
    ham = np.zeros((N, N), int)
    for j in range(n):
        bj = (x >> j) & 1
        ham += (bj[:, None] != bj[None, :])
    mask = (1 - 2 * p_qubit) ** ham
    out = [float(np.real(np.trace(rho[:M, :M])))]
    for _ in range(K):
        rho = ph[:, None] * rho * ph.conj()[None, :]            # oracle
        v = rho.sum(axis=0) / N                                  # diffusion 2|s><s| - I
        w = rho.sum(axis=1) / N
        tot = rho.sum() / N ** 2
        rho = 4 * tot * np.ones((N, N)) - 2 * w[:, None] - 2 * v[None, :] + rho
        rho = rho * mask
        rho = (1 - p_dep) * rho + p_dep * np.eye(N) / N
        out.append(float(np.real(np.trace(rho[:M, :M]))))
    return out


def sec_hardware(seed=11, reps=50):
    """Out-of-model test: independent dephasing of every qubit on the full
    n = 8 register (does not preserve the plane), optionally with an oracle
    phase error.  Calibration M = 16 (a = 1/16), target M = 1 (a = 1/256)."""
    rng = np.random.default_rng(seed)
    n, Mc, Mt, K = 8, 16, 1, 40
    ac, at = Mc / 2 ** n, Mt / 2 ** n
    print("== Out-of-model test: per-qubit dephasing, full register n = 8 ==")
    print(f"   calibration a = {Mc}/256, target a = {Mt}/256, K = {K}, {reps} repetitions")
    print(f"{'noise':>24} {'shots':>6} {'effective d':>12} {'eff. p_deph':>12} {'eff. p_dep':>11} "
          f"{'kopt true/ideal/pred(ok%)':>26} {'P_max':>7} {'P(pred)':>8} {'P(ideal k)':>10}")
    for pq, d in [(0.002, 0.0), (0.005, 0.0), (0.003, 0.1)]:
        Pc = np.array(full_register_profile(n, Mc, K, p_qubit=pq, d=d))
        Pt = full_register_profile(n, Mt, 60, p_qubit=pq, d=d)
        kt, ki = first_max(Pt), first_max(profile(at, 60))
        for S in (10 ** 3, 10 ** 4):
            D_, Q_, R_, kps = [], [], [], []
            for _ in range(reps):
                Pm = rng.binomial(S, np.clip(Pc, 0, 1)) / S
                f = refine(Pm, ac, diagnose(Pm, ac))
                D_.append(f["d"]); Q_.append(f["p_deph"]); R_.append(f["p_dep2"])
                kps.append(first_max(predict_profile_refined(at, f, 60)))
            kp = max(set(kps), key=kps.count)
            name = f"p_qubit={pq}" + (f", d={d}" if d else "")
            print(f"{name:>24} {S:6d} {np.mean(D_):12.4f} {np.mean(Q_):12.5f} {np.mean(R_):11.5f} "
                  f"{str(kt)+'/'+str(ki)+'/'+str(kp)+' ('+str(round(100*kps.count(kt)/reps))+'%)':>26} "
                  f"{Pt[kt]:7.4f} {np.mean([Pt[k] for k in kps]):8.4f} {Pt[ki]:10.4f}")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("exact", "all"):
        sec_exact()
    if what in ("full", "all"):
        sec_full()
    if what in ("mc", "all"):
        sec_mc()
    if what in ("hw", "all"):
        sec_hardware()
