"""
Exact check of Theorem 2.9 of the QAA paper (interference between paths under dephasing)
and of the combined law for coherent error and dephasing (Sect. 2.4).

Self-contained (it does not import noisy_polynomials). Convention of the paper: the sojourn set
R(h) does NOT contain iteration 1, because the first oracle is ideal (eta_1 = 1).

Checks, in exact rational arithmetic (Fraction):
  (1) on every trajectory: t_k = sum_h (-2a)^{i(h)} prod_{l in R(h)} eta_l;
  (2) on average: P_k = 1 - (1-a) sum_{h,h'} (-2a)^{i(h)+i(h')} q^{d_H(h,h')}, with
      d_H(h,h') = |R(h) xor R(h')|, compared with the exact average over all 2^(k-1) trajectories;
  (3) counter-check: if iteration 1 is included in R(h), (2.9) fails;
  (4) combined law (exact arithmetic over the Gaussian rationals, eps = (3+4i)/5):
      weight eps^{|Rbar(h)|} prod_{l in R(h)} eta_l, Rbar(h) = R(h) plus iteration 1 if the path
      is in the target at the first oracle.
Usage: python3 verify_theorem_2_9.py [kmax]   (default kmax = 5)
"""
import sys
from fractions import Fraction as F
from itertools import product

def paths_of_length(k):
    """Paths of length k: non-overlapping sojourns (u, v), 0 <= u <= v <= k-1
    (u_{m+1} > v_m), each with channel A (sojourn interval {u+1..v+1}) or B ({u+2..v+1}).
    Returns (i(h), R(h) without iteration 1, Rbar(h) with iteration 1 if present)."""
    out = []
    def rec(start, i, R, Rbar):
        out.append((i, R, Rbar))
        for u in range(start, k):
            for v in range(u, k):
                for first in (u + 1, u + 2):          # channel A, channel B
                    d = frozenset(range(first, v + 2))
                    rec(v + 1, i + 1, R | (d - {1}), Rbar | d)
    rec(0, 0, frozenset(), frozenset())
    return out

def trajectory(a, k, kicks, one=1):
    """Lemma 2.1 with the oracle of iteration l carrying kicks[l-1]."""
    t = s = one
    for e in kicks:
        tn = t - 2 * a * (t + e * s)
        s = e * s + t + tn
        t = tn
    return t

def check(a, q, kmax):
    p = (1 - q) / 2
    ok = True
    for k in range(1, kmax + 1):
        H = paths_of_length(k)
        Et2 = F(0); per_traj = True
        for tail in product((1, -1), repeat=k - 1):
            eta = (1,) + tail
            w = F(1)
            for e in tail: w *= (1 - p) if e == 1 else p
            t = trajectory(a, k, eta)
            th = F(0)
            for i, R, _ in H:
                m = 1
                for l in R: m *= eta[l - 1]
                th += (-2 * a) ** i * m
            per_traj &= (t == th)
            Et2 += w * t * t
        P_exact = 1 - (1 - a) * Et2
        P_29 = 1 - (1 - a) * sum((-2 * a) ** (i + j) * q ** len(R ^ R2) for i, R, _ in H for j, R2, _ in H)
        P_wrong = 1 - (1 - a) * sum((-2 * a) ** (i + j) * q ** len(Rb ^ Rb2) for i, _, Rb in H for j, _, Rb2 in H)
        res = (per_traj, P_29 == P_exact, P_wrong == P_exact)
        ok &= res[0] and res[1] and not res[2]
        print(f"  a={a}, q={q}, k={k}: trajectories {res[0]}, (2.9) {res[1]}, counter-check with iter. 1 {res[2]}")
    return ok

class Gauss:
    """Gaussian rational re + i*im with Fraction parts: exact complex arithmetic."""
    def __init__(self, re, im=0): self.re = F(re); self.im = F(im)
    @staticmethod
    def of(x): return x if isinstance(x, Gauss) else Gauss(x)
    def __add__(self, o): o = Gauss.of(o); return Gauss(self.re + o.re, self.im + o.im)
    __radd__ = __add__
    def __sub__(self, o): o = Gauss.of(o); return Gauss(self.re - o.re, self.im - o.im)
    def __mul__(self, o):
        o = Gauss.of(o); return Gauss(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    __rmul__ = __mul__
    def conj(self): return Gauss(self.re, -self.im)
    def norm2(self): return self.re ** 2 + self.im ** 2
    def power(self, n):
        r = Gauss(1)
        for _ in range(n): r = r * self
        return r

def check_combined(a, q, eps, kmax):
    """Combined law in exact arithmetic; eps = Gauss(re, im) with re^2 + im^2 = 1."""
    assert eps.norm2() == 1
    p = (1 - q) / 2
    ok = True
    for k in range(1, kmax + 1):
        H = paths_of_length(k); Et2 = F(0)
        for tail in product((1, -1), repeat=k - 1):
            w = F(1)
            for e in tail: w *= (1 - p) if e == 1 else p
            t = trajectory(a, k, [eps * e for e in (1,) + tail], one=Gauss(1))
            Et2 += w * t.norm2()
        S = Gauss(0)
        for i, R, Rb in H:
            for j, R2, Rb2 in H:
                S = S + (-2 * a) ** (i + j) * q ** len(R ^ R2) * (eps.power(len(Rb)) * eps.conj().power(len(Rb2)))
        good = (S.im == 0 and S.re == Et2)
        ok &= good
        print(f"  a={a}, q={q}, eps=({eps.re})+({eps.im})i, k={k}: combined law {good}")
    return ok

if __name__ == "__main__":
    kmax = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    ok = True
    print("Theorem 2.9 (exact arithmetic)")
    for a in (F(1, 10), F(3, 37)):
        for q in (F(9, 10), F(1, 3)):
            ok &= check(a, q, kmax)
    print("Combined law, coherent error + dephasing")
    ok &= check_combined(F(1, 7), F(3, 5), Gauss(F(3, 5), F(4, 5)), kmax)
    print("RESULT:", "all checks passed" if ok else "CHECK FAILED")