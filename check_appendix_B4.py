"""
Numerical check of Appendix B.4 of the QAA paper (closed-form stationary point).

Dephasing (below the threshold of Proposition 3.3, a < 1/2):
    R_k = q^{k/2} (cos k*theta + beta sin k*theta),  cos theta = 1 - 2 b_eff,
    beta = [(1 - 4b)/sqrt(q) - cos theta] / sin theta,
    k* = [pi + arctan(beta) - arctan(|ln q| / (2 theta))] / theta   (first minimum of R_k, real k).
Depolarization, x = (2k + 1) phi_a, L = ln(1 - p):
    -(L/2) cos 2x + 2 phi_a sin 2x = -L (1/2 - a),  that is,  2x = psi + arccos(c / M),
    M = sqrt(L^2/4 + 4 phi_a^2),  psi = arg(-L/2 + 2i phi_a),  c = -L (1/2 - a).

Checks:
  (1) the closed form of R_k coincides with the recurrence (2.7);
  (2) k_opt (first integer maximum of the profile) is one of the two integers adjacent to k*;
  (3) |c| < M on a grid of (a, p);
  (4) the two examples quoted in the text (a = 0.001).
Usage: python3 check_appendix_B4.py      (standard library only)
"""
import math


def R_recurrence(a, q, K):
    b = 4 * a * (1 - a)
    R = [1.0, 1 - 4 * b]
    for _ in range(K - 1):
        R.append((1 + q) * (1 - 2 * b) * R[-1] - q * R[-2])
    return R


def deph_closed(a, q):
    """(theta, beta, k*) for dephasing; None beyond the threshold (real roots)."""
    b = 4 * a * (1 - a)
    cth = (1 + q) * (1 - 2 * b) / (2 * math.sqrt(q))        # = 1 - 2 b_eff
    if abs(cth) >= 1:
        return None
    th = math.acos(cth)
    beta = ((1 - 4 * b) / math.sqrt(q) - cth) / math.sin(th)
    ks = (math.pi + math.atan(beta) - math.atan(abs(math.log(q)) / (2 * th))) / th
    return th, beta, ks


def dep_profile(a, p, K):
    phi = math.asin(math.sqrt(a))
    return [(1 - p) ** k * (math.sin((2 * k + 1) * phi) ** 2 - a) + a for k in range(K + 1)]


def dep_closed(a, p):
    """(c, M, k*) for depolarization."""
    phi = math.asin(math.sqrt(a)); L = math.log(1 - p)
    M = math.hypot(L / 2, 2 * phi); psi = math.atan2(2 * phi, -L / 2); c = -L * (0.5 - a)
    x2 = psi + math.acos(c / M)
    return c, M, (x2 / (2 * phi) - 1) / 2


def first_max(P):
    for k in range(1, len(P) - 1):
        if P[k] >= P[k - 1] and P[k] > P[k + 1]:
            return k
    return None


def main():
    ok = True
    # (1) closed form = recurrence (2.7)
    err = 0.0
    for a in (0.001, 0.01, 0.05, 0.1, 0.2):
        for p in (0.001, 0.01, 0.05):
            q = 1 - 2 * p
            cl = deph_closed(a, q)
            if cl is None:
                continue
            th, beta, _ = cl
            R = R_recurrence(a, q, 60)
            err = max(err, max(abs(R[k] - q ** (k / 2) * (math.cos(k * th) + beta * math.sin(k * th))) for k in range(61)))
    ok &= err < 1e-10
    print(f"  (1) dephasing: closed form of R_k = recurrence (2.7), maximum deviation {err:.1e}")
    # (2) k_opt adiacente a k*
    bad = tot = 0
    for a in (0.0005, 0.001, 0.003, 0.01, 0.03, 0.05, 0.1):
        for p in (0.001, 0.005, 0.01, 0.02, 0.05, 0.1):
            q = 1 - 2 * p
            cl = deph_closed(a, q)
            if cl is not None:
                ks = cl[2]
                R = R_recurrence(a, q, int(ks) + 5)
                P = [(1 - (1 - 2 * a) * r) / 2 for r in R]
                tot += 1; bad += first_max(P) not in (math.floor(ks), math.ceil(ks))
            ks = dep_closed(a, p)[2]
            tot += 1; bad += first_max(dep_profile(a, p, int(ks) + 5)) not in (math.floor(ks), math.ceil(ks))
    ok &= bad == 0
    print(f"  (2) k_opt is one of the two integers adjacent to k*: {tot - bad}/{tot} cases")
    # (3) |c| < M
    worst = 0.0
    for i in range(1, 500):
        a = 0.5 * i / 500
        for j in range(1, 200):
            p = 0.999 * j / 200
            c, M, _ = dep_closed(a, p)
            worst = max(worst, abs(c) / M)
    ok &= worst < 1
    print(f"  (3) depolarization: max |c|/M on the grid = {worst:.6f} (< 1)")
    # (4) examples in the text
    a = 0.001
    ks = deph_closed(a, 1 - 2 * 0.05)[2]
    R = R_recurrence(a, 0.9, 60); kd = first_max([(1 - (1 - 2 * a) * r) / 2 for r in R])
    kp = dep_closed(a, 0.05)[2]; kq = first_max(dep_profile(a, 0.05, 60))
    print(f"  (4) a = 0.001: p_deph = 0.05 -> k* = {ks:.2f}, k_opt = {kd};  p_dep = 0.05 -> k* = {kp:.2f}, k_opt = {kq}")
    ok &= (round(ks, 2), kd, round(kp, 2), kq) == (26.74, 27, 18.25, 18)
    print("RESULT:", "all checks passed" if ok else "CHECK FAILED")
    return ok


if __name__ == "__main__":
    main()
