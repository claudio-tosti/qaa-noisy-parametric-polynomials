#!/usr/bin/env python3
"""Numbers of Tables 5, 7 and B.1-B.6 of the QAA paper."""
import sys, math, cmath
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from diagnose_noise import profile, full_register_profile

TOL = 1e-12

def first_max(P):
    for k in range(1, len(P) - 1):
        if P[k] - P[k - 1] >= -TOL and P[k] - P[k + 1] > TOL:
            return k
    return None

def cell(P):
    k = first_max(P)
    if k is None:
        flat = max(P) - min(P) < 1e-9
        return ("—" if flat else "none", 100 * (P[0] if flat else max(P)))
    return (k, 100 * P[k])

def ae(a, d): return (1 - (1 - 2 * a) * math.cos(d / 2)) / 2
def ktrig(a): return math.floor(math.pi / (4 * math.asin(math.sqrt(a))))

A = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5]
K = 600
print("== Table B.1 (ideal) ==")
for a in A:
    print(a, cell(profile(a, K)))
print("== Table B.2 coherent ==")
for d in [0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    print(d, [cell(profile(a, K, d=d)) for a in A])
print("== Table B.3 dephasing ==")
for p in [0, 0.05, 0.10, 0.15, 0.20, 0.30]:
    print(p, [cell(profile(a, K, pdeph=p)) for a in A])
print("== Table B.4 depolarization (P_inf = a) ==")
for p in [0, 0.01, 0.02, 0.03, 0.04, 0.05]:
    print(p, [cell(profile(a, K, pdep=p)) for a in A])
print("== Table B.5 (a = 0.001) ==")
for lab, kw in [("ideal", {}), ("phase 0.05", dict(d=0.05)), ("deph 0.05", dict(pdeph=0.05)), ("depol 0.05", dict(pdep=0.05))]:
    print(lab, cell(profile(0.001, K, **kw)))

print("== Table 7: diffusion (= oracle) phase error, N = 8: first and second maximum ==")
for d in [0, 0.05, 0.1, 0.2, 0.3, 0.5]:
    P = profile(1 / 8, 12, d=d)
    k1 = first_max(P)
    k2 = next(k for k in range(k1 + 1, len(P) - 1) if P[k] >= P[k - 1] and P[k] > P[k + 1])
    print(d, k1, round(P[k1], 3), k2, round(P[k2], 3))

print("== dephasing threshold p_c(a) (Prop. 3.3): b_eff < 0 for p > p_c ==")
for a in [0.001, 0.01, 0.05]:
    c = 1 - 8 * a * (1 - a)
    r = (1 - math.sqrt(1 - c * c)) / c
    pc = (1 - r * r) / 2
    print(a, round(pc, 4), "4sqrt(a)-16a =", round(4 * math.sqrt(a) - 16 * a, 4))
print("   B.3 cell a=0.01, p=0.30 (above threshold 0.281):", cell(profile(0.01, 3000, pdeph=0.30)))
P = profile(0.01, 400, pdeph=0.30)
print("   profile monotone?", all(P[k + 1] >= P[k] - 1e-15 for k in range(len(P) - 1)), "P_400 =", P[-1])

print("== Table 5: ideal formula / formula at a_eff / recurrence ==")
cases = [(0.25, 0.38), (0.125, 0.57), (0.0625, 0.76), (0.01, 0.30), (0.01, 0.50), (0.001, 0.05)]
for a, d in cases:
    P = profile(a, 400, d=d)
    ki, ke, kr = ktrig(a), ktrig(ae(a, d)), first_max(P)
    print(a, d, "k:", ki, ke, kr, " P:", round(100 * P[ki], 1), round(100 * P[ke], 1), round(100 * P[kr], 1))
print("   depolarization p=0.144, a=1/8:", cell(profile(0.125, 50, pdep=0.144)))
for a, kw in [(0.01, dict(pdeph=0.02)), (0.01, dict(d=0.2, pdeph=0.02)), (0.001, dict(d=0.05, pdeph=0.01, pdep=0.005))]:
    P = profile(a, 600, **kw)
    kr = first_max(P); ki = ktrig(a)
    print(a, kw, "ideal k", ki, round(100 * P[ki], 1), "recurrence", kr, round(100 * P[kr], 1))

print("== Table B.6 per-qubit dephasing, full register (M = 1) vs reduced model ==")
for n in [2, 3, 4]:
    for qq in [0.01, 0.02, 0.05]:
        Pf = full_register_profile(n, 1, 30, p_qubit=qq)
        a = 1 / 2 ** n
        P1 = profile(a, 30, pdeph=qq)
        P2 = profile(a, 30, pdeph=1 - (1 - qq) ** n)
        print(n, qq, cell(Pf), cell(P1), cell(P2))

print("== Table 4: saturation and P_max ~ a/(a + d^2/16) ==")
for a in [1e-4, 1e-6]:
    for d in [0.01, 0.1]:
        a2 = ae(a, d)
        print(a, d, round(math.pi / (4 * math.asin(math.sqrt(a2))) - 0.5, 2), round(a * math.cos(d / 4) ** 2 / a2, 4),
              round(a / (a + d * d / 16), 4))
