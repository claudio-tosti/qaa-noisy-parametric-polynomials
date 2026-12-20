"""
Comparison of the two-stage estimator (Section 9.2) with two simpler alternatives:
  - 'dep'    : depolarization-only fit, P_k = r^k P_k^ideal + (1 - r^k) a  (one parameter);
  - 'st2'    : stage 2 alone (three-parameter fit) with fixed starting points, without stage 1;
  - 'two'    : two-stage estimator (diagnose + refine);
  - 'ideal'  : ideal formula, no noise estimate.
Same data (same binomial draws) for all estimators.
Usage: python baseline_comparison.py mc | gate
"""
import sys, json, math
import numpy as np
from multiprocessing import Pool
from scipy.optimize import least_squares
import diagnose_noise as O

LO, HI = [0, 0, 0], [math.pi, 0.5, 0.5]

def weights(P):
    return 1 / np.sqrt(np.clip(P * (1 - P), 1e-4, None))

def fit_dep(P, a):
    P = np.asarray(P, float); K = len(P) - 1; w = weights(P); best = None
    for s in (0.01, 0.2):
        r = least_squares(lambda x: w * (np.array(O.profile(a, K, pdep=x[0])) - P), [s], bounds=([0], [0.5]))
        if best is None or r.cost < best.cost: best = r
    return dict(d=0.0, p_deph=0.0, p_dep2=float(best.x[0]))

def fit_st2(P, a):
    P = np.asarray(P, float); K = len(P) - 1; w = weights(P); best = None
    for s in ([0.02, 0.002, 0.01], [0.1, 0.01, 0.05], [0.0, 0.05, 0.2]):
        r = least_squares(lambda x: w * (np.array(O.profile(a, K, d=x[0], pdeph=x[1], pdep=x[2])) - P), s, bounds=(LO, HI))
        if best is None or r.cost < best.cost: best = r
    return dict(d=float(best.x[0]), p_deph=float(best.x[1]), p_dep2=float(best.x[2]))

def kpred(at, f, K):
    return O.first_max(O.profile(at, K, d=f['d'], pdeph=f['p_deph'], pdep=f['p_dep2']))

def evaluate(Pcal, a_cal, Ptgt, at, S, R, seed, Kpred):
    rng = np.random.default_rng(seed)
    kt = O.first_max(Ptgt); kid = int(math.floor(math.pi / (4 * math.asin(math.sqrt(at)))))
    res = {m: dict(ok=0, loss=0.0) for m in ('dep', 'st2', 'two')}
    for _ in range(R):
        Pm = rng.binomial(S, np.clip(Pcal, 0, 1)) / S
        fits = dict(dep=fit_dep(Pm, a_cal), st2=fit_st2(Pm, a_cal), two=O.refine(Pm, a_cal, O.diagnose(Pm, a_cal)))
        for m, f in fits.items():
            k = kpred(at, f, Kpred)
            res[m]['ok'] += (k == kt)
            res[m]['loss'] += (Ptgt[kt] - Ptgt[k]) if k is not None else Ptgt[kt]
    out = dict(ktrue=kt, kid=kid, loss_ideal=100 * float(Ptgt[kt] - Ptgt[kid]))
    for m in res:
        out[m] = dict(ok=100 * res[m]['ok'] / R, loss=100 * float(res[m]['loss']) / R)
    return out

# ---------------------------------------------------------------- reduced model (scenario of Table 8)
MC_CASES = [dict(d=0.05), dict(d=0.15), dict(pdeph=0.005), dict(pdeph=0.02), dict(pdep=0.005), dict(pdep=0.02),
            dict(pdeph=0.01, pdep=0.01), dict(d=0.1, pdep=0.01), dict(d=0.1, pdeph=0.01), dict(d=0.1, pdeph=0.005, pdep=0.005)]

def mc_one(i):
    kw = MC_CASES[i]; a, K, S, at = 1 / 16, 40, 10 ** 4, 1 / 1024
    Pc = np.array(O.profile(a, K, **kw)); Pt = np.array(O.profile(at, 400, **kw))
    return i, evaluate(Pc, a, Pt, at, S, 100, 1000 + i, 400)

# ---------------------------------------------------------------- gate level (scenario of Section 9.5)
def gate_one(dn):
    from sim import run, Device
    devs = {'A_inc': Device(p1=2e-4, p2=2e-3, dcz=0.0, T1=150e-6, T2=100e-6, t1q=30e-9, t2q=70e-9),
            'A': Device(p1=2e-4, p2=2e-3, dcz=0.02, T1=150e-6, T2=100e-6, t1q=30e-9, t2q=70e-9),
            'B': Device(p1=5e-4, p2=5e-3, dcz=0.03, T1=100e-6, T2=60e-6, t1q=35e-9, t2q=200e-9),
            'C': Device(p1=1e-4, p2=5e-4, dcz=0.03, T1=300e-6, T2=200e-6, t1q=25e-9, t2q=60e-9)}
    inst = {'M1': ([13], False), 'M1b': ([22], False), 'M2g': ([5, 22], False), 'M2s': ([12, 13], True), 'M4s': ([8, 9, 10, 11], True)}
    n, K, S = 5, 20, 10 ** 4
    Pt, cxt = run(n, inst['M1'][0], 60, devs[dn], inst['M1'][1]); at = 1 / 2 ** n
    out = {}
    for j, cal in enumerate(['M4s', 'M2s', 'M1b', 'M2g']):
        T, st = inst[cal]
        Pc, cx = run(n, T, K, devs[dn], st)
        r = evaluate(Pc, len(T) / 2 ** n, Pt, at, S, 100, 2026 + 10 * j + hash(dn) % 1 , 80)
        r['cx_cal'] = cx[0]; out[cal] = r
    return dn, out

if __name__ == "__main__":
    what = sys.argv[1]
    if what == 'mc':
        with Pool(4) as p: res = dict(p.map(mc_one, range(len(MC_CASES))))
        print(f"{'true noise':42s} k true/ideal   ideal loss     |  dep: ok%    loss |  st2: ok%    loss |  two: ok%    loss")
        for i in range(len(MC_CASES)):
            r = res[i]
            print(f"{str(MC_CASES[i]):42s} {r['ktrue']:3d}/{r['kid']:<3d}        {r['loss_ideal']:6.2f}      | "
                  + " | ".join(f"{r[m]['ok']:5.0f} {r[m]['loss']:6.2f}   " for m in ('dep', 'st2', 'two')))
        json.dump({str(MC_CASES[i]): res[i] for i in res}, open('baseline_mc.json', 'w'), indent=1)
    else:
        with Pool(4) as p: res = dict(p.map(gate_one, ['A_inc', 'A', 'B', 'C']))
        print("dev.  calib. CNOT  k true/ideal   ideal loss     |  dep: ok%    loss |  st2: ok%    loss |  two: ok%    loss")
        for dn in ['A_inc', 'A', 'B', 'C']:
            for cal in ['M4s', 'M2s', 'M1b', 'M2g']:
                r = res[dn][cal]
                print(f"{dn:5s} {cal:4s} {r['cx_cal']:4d}   {r['ktrue']:3d}/{r['kid']:<3d}        {r['loss_ideal']:6.2f}      | "
                      + " | ".join(f"{r[m]['ok']:5.0f} {r[m]['loss']:6.2f}   " for m in ('dep', 'st2', 'two')))
        json.dump(res, open('baseline_gate.json', 'w'), indent=1)
