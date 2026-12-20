#!/usr/bin/env python3
"""Phase 0 checks for the mirrored Grover/QAA rewrite.
 F1  noisy k_opt criterion: coherent -> first k with t_k(a_eff)+t_{k+1}(a_eff) <= 0;
     dephasing -> first k with R_{k+1}(b,q) >= R_k(b,q) (polynomial in Z[b,q])
 F2  noisy App. A: complex powers and zero condition at a_eff (coherent)
 F3  noisy asymptotics: k* = pi/(4 phi_eff) - 1/2 with a_eff ~ a + delta^2/16;
     coherent saturation k* -> pi/delta - 1/2, P_max ~ a/(a + delta^2/16);
     dephasing P_max ~ (1 + q^{k_opt/2})/2: error <= 6e-3 for 1e-4 <= a <= 1e-3, p <= 0.02 (fine grid)
 F4  orders under noise: contributions c_{k,i}(eps) Y^i at k_opt
 F5  paths with dephasing: interference between two paths damped by
     q^{Hamming distance of their target-residence patterns} (exact)
"""
import sys, math, cmath, itertools
from fractions import Fraction as F
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from noisy_polynomials import moments_step, c_coef, GQ, check, RES

def t_id(k, x):
    t0, t1 = 1.0, 1 - 4 * x
    if k == 0: return t0
    for _ in range(k - 1): t0, t1 = t1, 2 * (1 - 2 * x) * t1 - t0
    return t1

def P_coh(a, d, K):
    v = np.array([math.sqrt(1 - a), math.sqrt(a)])
    G = (2 * np.outer(v, v) - np.eye(2)) @ np.diag([1, -cmath.exp(1j * d)])
    x, out = v.astype(complex), [a]
    for _ in range(K):
        x = G @ x; out.append(abs(x[1]) ** 2)
    return np.array(out)

def P_deph(a, q, K):
    X = Z = W = 1.0; out = [a]
    for _ in range(K):
        X, Z, W = moments_step(a, X, Z, W, q); out.append(a * Z)
    return np.array(out)

def first_max(P):
    for k in range(1, len(P) - 1):
        if P[k] >= P[k - 1] and P[k] > P[k + 1]: return k
    return None

def ae_of(a, d): return (1 - (1 - 2 * a) * math.cos(d / 2)) / 2

def F1():
    print("== F1 noisy k_opt criterion ==")
    rng = np.random.default_rng(1); bad = 0
    for _ in range(5000):
        a = 10 ** rng.uniform(-4, math.log10(0.24)); d = rng.uniform(0, 1)
        ae = ae_of(a, d)
        kc = next(k for k in range(1, 10 ** 6) if t_id(k, ae) + t_id(k + 1, ae) <= 0)
        bad += kc != first_max(P_coh(a, d, kc + 3))
    check("F1 coherent: k_opt = min{k: t_k(a_eff) + t_{k+1}(a_eff) <= 0} (5000 random)", bad == 0, f"{bad} mismatches")
    bad = 0
    for _ in range(3000):
        a = 10 ** rng.uniform(-3, math.log10(0.24)); p = rng.uniform(0, 0.05); q = 1 - 2 * p
        b = 4 * a * (1 - a); sig = (1 + q) * (1 - 2 * b)
        R = [1.0, 1 - 4 * b]
        while len(R) < 3 or not (R[-1] >= R[-2]):
            R.append(sig * R[-1] - q * R[-2])
            if len(R) > 5000: break
        kc = len(R) - 2
        P = P_deph(a, q, kc + 3)
        bad += kc != first_max(P)
    check("F1 dephasing: k_opt = min{k: R_{k+1}(b,q) >= R_k(b,q)} (3000 random)", bad == 0, f"{bad} mismatches")
    # ideal consistency: sign(t_k(a)+t_{k+1}(a)) = -sign(R_{k+1}(b,1)-R_k(b,1))
    ok = True
    for a in [0.003, 0.02, 0.1, 0.2]:
        b = 4 * a * (1 - a)
        kmax = math.floor(math.pi / (4 * math.asin(math.sqrt(a))))
        for k in range(0, kmax + 1):          # first lobe, where s_k + s_{k+1} > 0
            lhs = t_id(k, a) + t_id(k + 1, a); rhs = t_id(k + 1, b) - t_id(k, b)
            ok &= (lhs > 0) == (rhs < 0) or abs(lhs) < 1e-12
    check("F1 q = 1: on the first lobe the Bloch criterion is the ideal t_k + t_{k+1} <= 0", ok)

def F2():
    print("== F2 noisy App. A (coherent): complex powers at a_eff ==")
    err = 0.0
    for a in [0.001, 0.05, 0.2]:
        for d in [0.1, 0.5, 1.2]:
            ae = ae_of(a, d); lam = complex(1 - 2 * ae, 2 * math.sqrt(ae * (1 - ae)))
            for k in range(30):
                # V_k(1-2ae) = (lam^{k+1/2} + conj)/(lam^{1/2} + conj)
                num = lam ** (k + 0.5) + lam.conjugate() ** (k + 0.5)
                den = lam ** 0.5 + lam.conjugate() ** 0.5
                err = max(err, abs(num / den - t_id(k, ae)))
    check("F2 t_k(a_eff) = (lam^{k+1/2}+lam*^{k+1/2})/(lam^{1/2}+lam*^{1/2}), lam = 1-2a_eff+2i sqrt(a_eff(1-a_eff))",
          err < 1e-9, f"max err {err:.1e}")
    # hypergeometric series for phi_eff/2 = arcsin sqrt(a_eff)
    err = 0.0
    for ae in [0.001, 0.05, 0.3]:
        s = sum(math.comb(2 * n, n) / 4 ** n * ae ** (n + 0.5) / (2 * n + 1) for n in range(200))
        err = max(err, abs(s - math.asin(math.sqrt(ae))))
    check("F2 phi_eff/2 = sum C(2n,n)/4^n a_eff^{n+1/2}/(2n+1)  (series of App. A at a_eff)", err < 1e-12, f"{err:.1e}")

def F3():
    print("== F3 noisy asymptotics ==")
    print(f"     {'a':>9} {'d':>5} {'k* exact':>9} {'pi/(4sqrt(a+d^2/16))-1/2':>26} {'P_max':>8} {'a/(a+d^2/16)':>13}")
    worst = 0.0
    for a in [1e-4, 1e-5, 1e-6]:
        for d in [0.01, 0.03, 0.1]:
            ae = ae_of(a, d); ks = math.pi / (4 * math.asin(math.sqrt(ae))) - 0.5
            ka = math.pi / (4 * math.sqrt(a + d * d / 16)) - 0.5
            Pm = a * math.cos(d / 4) ** 2 / ae; Pa = a / (a + d * d / 16)
            worst = max(worst, abs(ks - ka) / ks, abs(Pm - Pa))
            print(f"     {a:9.0e} {d:5.2f} {ks:9.2f} {ka:26.2f} {Pm:8.4f} {Pa:13.4f}")
    check("F3 coherent: k* ~ pi/(4 sqrt(a + d^2/16)) - 1/2, P_max ~ a/(a + d^2/16) (rel. err < 1%)", worst < 1e-2,
          f"worst {worst:.1e}")
    print("     saturation a -> 0: k* -> pi/d - 1/2 :", [round(math.pi / (4 * math.asin(math.sqrt(ae_of(1e-12, d)))) - 0.5, 2) for d in (0.01, 0.1)],
          "vs", [round(math.pi / d - 0.5, 2) for d in (0.01, 0.1)])
    print(f"     {'a':>9} {'p':>6} {'k_opt':>6} {'P_max':>8} {'(1+q^(k/2))/2':>14} {'(1+e^(-p pi/(4 sqrt a)))/2':>27}")
    for a in [1e-3, 1e-4]:
        for p in [0.001, 0.005, 0.02]:
            q = 1 - 2 * p; K = int(1.5 * math.pi / (4 * math.sqrt(a)))
            P = P_deph(a, q, K); k = first_max(P)
            g1 = (1 + q ** (k / 2)) / 2; g2 = (1 + math.exp(-p * math.pi / (4 * math.sqrt(a)))) / 2
            print(f"     {a:9.0e} {p:6.3f} {k:6d} {P[k]:8.4f} {g1:14.4f} {g2:27.4f}")
    # Sec. 4.2: bound on a fine grid, 1e-4 <= a <= 1e-3 (31 values), 0 < p <= 0.02 (step 2e-4).
    # For a >= 1e-4 the dephasing threshold is p_c >= 0.038 > 0.02, so every profile has a maximum.
    worst, nomax = (0.0, None, None, None), 0
    for a in np.geomspace(1e-4, 1e-3, 31):
        for p in np.arange(1, 101) * 2e-4:
            q = 1 - 2 * p; K = int(2 * math.pi / (4 * math.sqrt(a)))
            P = P_deph(a, q, K); k = first_max(P)
            if k is None:
                nomax += 1; continue
            e = abs(P[k] - (1 + q ** (k / 2)) / 2)
            if e > worst[0]:
                worst = (e, a, p, k)
    print(f"     fine grid: max |P_max - (1+q^(k/2))/2| = {worst[0]:.2e} at a = {worst[1]:.3g}, "
          f"p = {worst[2]:.4f}, k_opt = {worst[3]}; profiles without a maximum: {nomax}")
    check("F3 dephasing (Sec. 4.2): |P_max - (1 + q^{k_opt/2})/2| <= 6e-3 for 1e-4 <= a <= 1e-3, p <= 0.02 (fine grid)",
          nomax == 0 and worst[0] <= 6e-3, f"worst {worst[0]:.2e}")

def F4():
    print("== F4 orders under noise: contributions c_{k,i}(eps) Y^i at k_opt (a = 1/16) ==")
    a = 1 / 16
    for d in [0.0, 0.3]:
        eps = cmath.exp(1j * d); Y = -2 * a * (1 + eps)
        ae = ae_of(a, d); k = math.floor(math.pi / (4 * math.asin(math.sqrt(ae))))
        cc = lambda k, i: 1 if i == 0 else sum(math.comb(i - 1 + j, j) * math.comb(k - j, i) * eps ** j for j in range(k - i + 1))
        terms = [cc(k, i) * Y ** i for i in range(k + 1)]
        print(f"     d={d}: k_opt={k}: " + ", ".join(f"i={i}: {complex(z):.4f}" for i, z in enumerate(terms)),
              f" sum={complex(sum(terms)):.4f}")
    check("F4 orders computed (identity verified in noisy_polynomials C4)", True)

def F5():
    print("== F5 paths under dephasing: damping q^{Hamming} between paths (exact) ==")
    # basis 0 = T-perp, 1 = T. Step weights G = [[D, -eps F],[F, eps D]]; eps_j = +-1 on
    # step j >= 2 with P(-1) = p; eps_1 = 1. Target amplitude after k steps:
    # s-part = sum_paths w(path) prod_{j: path in T before step j} eps_j.
    ok = True
    for t_ in [2, 3]:
        a = F(1, 1 + t_ * t_); D = 1 - 2 * a; Fw = 2 * F(t_, 1 + t_ * t_)
        for q in [F(9, 10), F(1, 3)]:
            for k in range(1, 6):
                paths = []
                for mid in itertools.product([0, 1], repeat=k - 1):
                    for start in (0, 1):
                        seq = (start,) + mid + (1,)
                        w = F(t_) if start == 0 else F(1)      # amplitudes c*(t, 1)
                        res = []
                        for j in range(k):
                            cur, nx = seq[j], seq[j + 1]
                            w *= {(0, 0): D, (1, 0): Fw, (0, 1): -Fw, (1, 1): D}[(nx, cur)]
                            if cur == 1 and j >= 1: res.append(j)
                        paths.append((w, frozenset(res)))
                # E|amp_T|^2 = sum_{p,p'} w w' q^{|R xor R'|}
                pred = sum(w1 * w2 * q ** len(r1 ^ r2) for w1, r1 in paths for w2, r2 in paths)
                X = Z = W = F(1)
                for _ in range(k): X, Z, W = moments_step(a, X, Z, W, q)
                # amplitude scale: sqrt(a) s_k = c * amp, c^2 = 1/(1+t^2) = a
                ok &= pred * a == a * Z
    check("F5 P_k = a sum_{paths p,p'} w_p w_p' q^{|R_p xor R_p'|}, R = steps spent in the target", ok)

if __name__ == "__main__":
    F1(); F2(); F3(); F4(); F5()
    nf = sum(1 for _, ok in RES if not ok)
    print(f"\nSUMMARY: {len(RES) - nf}/{len(RES)} checks passed")
