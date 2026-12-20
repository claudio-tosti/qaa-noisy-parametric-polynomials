"""
Exact check of Theorem 2.8 of the QAA paper (path expansion under a coherent phase error),
over all paths of length k <= kmax.

A path of length k is a sequence of non-overlapping sojourns (u, v),
0 <= u_1 <= v_1 < u_2 <= v_2 < ... <= k-1; i(h) is the number of sojourns and
d(h) = sum (v_m - u_m) their total duration.

Checks, in exact arithmetic (integers, Fraction, Gaussian rationals):
  (1) count: the paths with i sojourns and total duration d are C(i-1+d, d) C(k-d, i);
  (2) expansion: t_k = sum_h Y^{i(h)} eps^{d(h)} coincides with the circuit recursion (2.2),
      with Y = -2a(1 + eps), for rational a and eps a rational point of the unit circle;
  (3) eps = 1: the number of paths with i sojourns is C(k+i, 2i) (ideal case, [1, Theorem 2.5]).
Usage: python3 verify_theorem_2_8.py [kmax]   (default kmax = 9)
"""
import sys
from collections import Counter
from fractions import Fraction as F
from math import comb


class Gauss:
    """Gaussian rational re + i*im with Fraction parts: exact complex arithmetic."""
    def __init__(self, re, im=0): self.re = F(re); self.im = F(im)
    @staticmethod
    def of(x): return x if isinstance(x, Gauss) else Gauss(x)
    def __add__(self, o): o = Gauss.of(o); return Gauss(self.re + o.re, self.im + o.im)
    __radd__ = __add__
    def __sub__(self, o): o = Gauss.of(o); return Gauss(self.re - o.re, self.im - o.im)
    def __rsub__(self, o): return Gauss.of(o) - self
    def __mul__(self, o):
        o = Gauss.of(o); return Gauss(self.re * o.re - self.im * o.im, self.re * o.im + self.im * o.re)
    __rmul__ = __mul__
    def __eq__(self, o): o = Gauss.of(o); return self.re == o.re and self.im == o.im
    def power(self, n):
        r = Gauss(1)
        for _ in range(n): r = r * self
        return r


def path_classes(k):
    """Counter {(i, d): number of paths of length k with i sojourns and total duration d}."""
    cnt = Counter()
    def rec(start, i, d):
        cnt[(i, d)] += 1
        for u in range(start, k):
            for v in range(u, k):
                rec(v + 1, i + 1, d + v - u)
    rec(0, 0, 0)
    return cnt


def circuit_t(a, eps, k):
    """t_k from the noisy circuit recursion (Lemma 2.1)."""
    t = s = Gauss(1)
    for _ in range(k):
        tn = t - 2 * a * (t + eps * s)
        s = eps * s + t + tn
        t = tn
    return t


def main(kmax):
    ok = True
    params = [(F(1, 16), Gauss(F(3, 5), F(4, 5))), (F(3, 37), Gauss(F(99, 101), F(20, 101)))]
    for k in range(kmax + 1):
        cnt = path_classes(k)
        count_ok = all(n == (1 if i == 0 else comb(i - 1 + d, d) * comb(k - d, i)) for (i, d), n in cnt.items())
        # no missing class: every (i, d) with a nonzero predicted count must appear
        count_ok &= all(((i, d) in cnt) == (comb(i - 1 + d, d) * comb(k - d, i) > 0)
                        for i in range(1, k + 1) for d in range(0, k))
        ideal_ok = all(sum(n for (i, d), n in cnt.items() if i == j) == comb(k + j, 2 * j) for j in range(k + 1))
        exp_ok = True
        for a, eps in params:
            Y = -2 * a * (1 + eps)
            th = Gauss(0)
            for (i, d), n in cnt.items():
                th = th + n * (Y.power(i) * eps.power(d))
            exp_ok &= (th == circuit_t(a, eps, k))
        ok &= count_ok and ideal_ok and exp_ok
        print(f"  k={k}: paths {sum(cnt.values())}, count by (i, d) {count_ok}, "
              f"expansion = circuit {exp_ok}, eps = 1 {ideal_ok}")
    print("RESULT:", "all checks passed" if ok else "CHECK FAILED")
    return ok


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 9)
