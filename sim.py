"""Gate-level density-matrix simulation of Grover / amplitude amplification circuits.

Native gates: single-qubit H, X (noisy, duration T1Q), virtual phase P(phi) (noiseless, zero
duration), CNOT realised as (I x H) CZ(pi + d_cz) (I x H) (noisy, duration T2Q).
Noise: depolarizing after every physical gate (p1, p2), coherent conditional-phase error d_cz
on every CZ, amplitude damping + pure dephasing (T1, T2) on every qubit during every layer
(ASAP scheduling, all-to-all connectivity), symmetric readout error e_ro.
"""
import numpy as np
from functools import lru_cache

H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], complex)


# ---------------------------------------------------------------- circuit synthesis
def mcz(qubits):
    """Multi-controlled Z on `qubits` (phase -1 on |1...1>) via phase polynomial + Gray code.
    x1...xk = 2^(1-k) sum_{S nonempty} (-1)^(|S|+1) parity_S(x)."""
    k = len(qubits)
    gates = []

    def coef(S_size):
        return np.pi * (-1) ** (S_size + 1) / 2 ** (k - 1)

    def rec(Q):
        if not Q:
            return
        t, C = Q[-1], Q[:-1]
        m = len(C)
        prev = 0
        gates.append(('p', t, coef(1)))
        for i in range(1, 2 ** m):
            g = i ^ (i >> 1)
            flip = (g ^ prev).bit_length() - 1
            gates.append(('cx', C[flip], t))
            gates.append(('p', t, coef(bin(g).count('1') + 1)))
            prev = g
        for j in range(m):
            if prev >> j & 1:
                gates.append(('cx', C[j], t))
        rec(C)

    rec(list(qubits))
    return gates


def oracle(n, targets, structured=False):
    """Phase oracle I - 2 Pi_T. structured=True: targets form a subcube, marked by one MCZ on
    the fixed bits; otherwise one MCZ per target."""
    g = []
    if structured:
        fixed = [q for q in range(n) if len({(w >> (n - 1 - q)) & 1 for w in targets}) == 1]
        w = targets[0]
        flips = [q for q in fixed if not (w >> (n - 1 - q)) & 1]
        assert len(targets) == 2 ** (n - len(fixed))
        g += [('x', q) for q in flips] + mcz(fixed) + [('x', q) for q in flips]
    else:
        for w in targets:
            flips = [q for q in range(n) if not (w >> (n - 1 - q)) & 1]
            g += [('x', q) for q in flips] + mcz(list(range(n))) + [('x', q) for q in flips]
    return simplify(g)


def diffusion(n):
    return ([('h', q) for q in range(n)] + [('x', q) for q in range(n)] + mcz(list(range(n)))
            + [('x', q) for q in range(n)] + [('h', q) for q in range(n)])


def simplify(g):
    """cancel X X pairs on the same qubit with nothing in between on that qubit"""
    out = []
    for gate in g:
        if gate[0] == 'x':
            q = gate[1]
            for j in range(len(out) - 1, -1, -1):
                o = out[j]
                if q in o[1:3] if o[0] == 'cx' else o[1] == q:
                    if o == ('x', q):
                        out.pop(j)
                        gate = None
                    break
            if gate is None:
                continue
        out.append(gate)
    return out


def layers(gates, n):
    """ASAP scheduling; virtual phase gates do not occupy a layer"""
    L, depth = [], [0] * n
    for g in gates:
        qs = [g[1], g[2]] if g[0] == 'cx' else [g[1]]
        if g[0] == 'p':
            lvl = depth[g[1]]  # attach to current frontier, zero duration
            while len(L) <= lvl:
                L.append([])
            L[lvl].append(g)
            continue
        lvl = max(depth[q] for q in qs)
        while len(L) <= lvl:
            L.append([])
        L[lvl].append(g)
        for q in qs:
            depth[q] = lvl + 1
    return L


def count(gates):
    return sum(g[0] == 'cx' for g in gates), sum(g[0] in 'hx' for g in gates)


# ---------------------------------------------------------------- density matrix engine
class DM:
    def __init__(self, n):
        self.n = n
        r = np.zeros((2 ** n, 2 ** n), complex)
        r[0, 0] = 1
        self.rho = r.reshape([2] * (2 * n))

    def u1(self, U, q):
        n = self.n
        r = np.tensordot(U, self.rho, axes=([1], [q]))
        r = np.moveaxis(r, 0, q)
        r = np.tensordot(r, U.conj(), axes=([n + q], [1]))
        self.rho = np.moveaxis(r, -1, n + q)

    def u2(self, U, a, b):
        n = self.n
        U4 = U.reshape(2, 2, 2, 2)
        r = np.tensordot(U4, self.rho, axes=([2, 3], [a, b]))
        r = np.moveaxis(r, [0, 1], [a, b])
        r = np.tensordot(r, U4.conj(), axes=([n + a, n + b], [2, 3]))
        self.rho = np.moveaxis(r, [-2, -1], [n + a, n + b])

    def phase(self, q, phi):
        n = self.n
        s = [slice(None)] * (2 * n)
        s[q] = 1
        self.rho[tuple(s)] *= np.exp(1j * phi)
        s = [slice(None)] * (2 * n)
        s[n + q] = 1
        self.rho[tuple(s)] *= np.exp(-1j * phi)

    def depol(self, qs, p):
        """Pauli error probability p on qubits qs:
        rho -> (1 - lam) rho + lam tr_qs(rho) (x) I/d,  lam = p d^2/(d^2-1)"""
        if p == 0:
            return
        n = self.n
        d = 2 ** len(qs)
        tr = self.rho
        for q in sorted(qs, reverse=True):
            tr = np.trace(tr, axis1=q, axis2=q + tr.ndim // 2)
        kept = [i for i in range(n) if i not in qs]
        eye = np.eye(2)
        args = [tr, kept + [n + i for i in kept]]
        for q in qs:
            args += [eye, [q, n + q]]
        full = np.einsum(*args, list(range(2 * n)))
        lam = p * d * d / (d * d - 1)
        self.rho = (1 - lam) * self.rho + (lam / d) * full

    def relax(self, gamma, lam_phi):
        """amplitude damping gamma and off-diagonal dephasing factor lam_phi on every qubit"""
        n = self.n
        for q in range(n):
            r = self.rho
            def sl(a, b):
                s = [slice(None)] * (2 * n)
                s[q] = a
                s[n + q] = b
                return tuple(s)
            r00 = r[sl(0, 0)].copy()
            r11 = r[sl(1, 1)].copy()
            r[sl(0, 0)] = r00 + gamma * r11
            r[sl(1, 1)] = (1 - gamma) * r11
            f = np.sqrt(1 - gamma) * lam_phi
            r[sl(0, 1)] *= f
            r[sl(1, 0)] *= f

    def probs(self):
        N = 2 ** self.n
        return np.real(np.diag(self.rho.reshape(N, N)))


@lru_cache(None)
def cx_unitary(dcz, ctrl_first=True):
    CZ = np.diag([1, 1, 1, np.exp(1j * (np.pi + dcz))])
    IH = np.kron(np.eye(2), H)
    return IH @ CZ @ IH


class Device:
    def __init__(self, p1=0., p2=0., dcz=0., T1=np.inf, T2=np.inf, t1q=0., t2q=0., ero=0.):
        self.__dict__.update(locals())
        del self.__dict__['self']


def run(n, targets, K, dev, structured=False):
    """success-probability profile P_0..P_K at gate level"""
    prep = [('h', q) for q in range(n)]
    it = oracle(n, targets, structured) + diffusion(n)
    Lp, Li = layers(prep, n), layers(it, n)
    s = DM(n)

    def apply(L):
        for layer in L:
            dur = 0.
            for g in layer:
                if g[0] == 'p':
                    s.phase(g[1], g[2])
                elif g[0] in 'hx':
                    s.u1(H if g[0] == 'h' else X, g[1])
                    s.depol([g[1]], dev.p1)
                    dur = max(dur, dev.t1q)
                else:
                    s.u2(cx_unitary(dev.dcz), g[1], g[2])
                    s.depol([g[1], g[2]], dev.p2)
                    dur = max(dur, dev.t2q)
            if dur > 0 and np.isfinite(dev.T1):
                gamma = 1 - np.exp(-dur / dev.T1)
                Tphi_inv = 1 / dev.T2 - 1 / (2 * dev.T1)
                s.relax(gamma, np.exp(-dur * Tphi_inv))

    def success():
        pr = s.probs()
        if dev.ero > 0:
            pr = pr.reshape([2] * n)
            C = np.array([[1 - dev.ero, dev.ero], [dev.ero, 1 - dev.ero]])
            for q in range(n):
                pr = np.moveaxis(np.tensordot(C, pr, axes=([1], [q])), 0, q)
            pr = pr.reshape(-1)
        return sum(pr[w] for w in targets)

    apply(Lp)
    P = [success()]
    for k in range(K):
        apply(Li)
        P.append(success())
    return np.array(P), count(it)
