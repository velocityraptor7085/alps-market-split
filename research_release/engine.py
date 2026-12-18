"""Frozen primitives for the geometry reference, consolidated from ALPS v1–v6.

All input columns are in QOBLIB order. The native search is only loaded for solving.
"""

import ctypes as ct
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from fpylll import BKZ, FPLLL, LLL, IntegerMatrix
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
KEEP = 12
NODES = 50000
Q = 14
PATCH = tuple((i, (i + 1) % 12) for i in range(12)) + ((0, 12), (6, 13))
LAYERS = (PATCH[:12:2], PATCH[1:12:2], PATCH[12:])
ALL_BITS = ((np.arange(1 << Q)[:, None] >> np.arange(Q)) & 1).astype(np.int64)


@lru_cache(maxsize=1)
def decoder():
    lib = ROOT / "search.so"
    if not lib.is_file():
        raise FileNotFoundError("Build search.cpp locally first. See README.md.")
    D = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    I = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    fn = ct.CDLL(str(lib)).search_v2
    fn.restype = ct.c_int
    fn.argtypes = [
        ct.c_int,
        ct.c_int,
        ct.c_int,
        D,
        D,
        D,
        D,
        ct.c_double,
        ct.c_int64,
        ct.c_int,
        I,
        I,
        I,
    ]
    return fn


# Source: alps.py
def load():
    raw = (ROOT / "instances.json").read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "c883bfbcfd7717ad55eb6b02099ad518e7b83d8d24ff3e5386d25ae38a0b6190"
    ):
        raise ValueError("Unexpected input digest")
    answer = {}
    for name, rec in json.loads(raw)["instances"].items():
        rows = np.array(rec["rows"], dtype=np.int64)
        answer[name] = rows[:, :-1].copy(), rows[:, -1].copy()
    return answer


def seed_for(name, run, round_id, tag):
    s = f"ALPS1/{name}/{run}/{round_id}/{tag}".encode()
    return int.from_bytes(hashlib.sha256(s).digest()[:4], "big")


def score(A, b, x):
    if len(x) != A.shape[1] or any(t not in (0, 1) for t in x):
        raise ValueError("Non-binary or wrong size")
    # Independent Python integer check in original column order.
    return sum(
        (sum(int(a) * int(v) for a, v in zip(row, x)) - int(rhs)) ** 2
        for row, rhs in zip(A, b)
    )


def reduce_rows(rows, block):
    mat = IntegerMatrix.from_matrix(rows)
    LLL.reduction(mat, delta=0.99)
    if block and len(rows) >= block:
        BKZ.reduction(
            mat, BKZ.Param(block_size=block, max_loops=2, flags=BKZ.MAX_LOOPS)
        )
    return [[int(mat[i, j]) for j in range(mat.ncols)] for i in range(mat.nrows)]


def kernel(A, b, seed, block=20):
    """Row embedding [2x-y1, y, M(Ax-yb)]. Only zero-residual rows are used."""
    m, n = A.shape
    FPLLL.set_random_seed(int(seed) % (2**31 - 1))
    order = np.random.default_rng(seed).permutation(n)
    for M in (2**18, 2**26):
        rows = [
            [2 * int(i == j) for j in range(n)] + [0] + [M * int(v) for v in A[:, i]]
            for i in order
        ]
        rows.append([-1] * n + [1] + [-M * int(v) for v in b])
        sub = [
            row[: n + 1] for row in reduce_rows(rows, block) if not any(row[n + 1 :])
        ]
        if len(sub) != n - m + 1:
            continue
        # Unimodular Euclidean steps isolate a particular solution and homogeneous rows.
        while sum(r[-1] != 0 for r in sub) > 1:
            p = min((r for r in sub if r[-1]), key=lambda r: abs(r[-1]))
            sub = [
                [x - (r[-1] // p[-1]) * v for x, v in zip(r, p)] if r is not p else r
                for r in sub
            ]
        piv = [r for r in sub if r[-1]]
        if len(piv) != 1 or abs(piv[0][-1]) != 1:
            continue
        r = piv[0]
        x0 = np.array([(v * r[-1] + 1) // 2 for v in r[:-1]], dtype=np.int64)
        K = np.array(
            reduce_rows([[v // 2 for v in z[:-1]] for z in sub if not z[-1]], block),
            dtype=np.int64,
        )
        if (
            max(abs(int(t)) for t in x0) > 10**7
            or np.max(np.abs(K)) > 10**6
            or not np.array_equal(A @ x0, b)
            or np.any(A @ K.T)
        ):
            raise ArithmeticError("Invalid kernel")
        return x0, K
    raise ArithmeticError(
        "Embedding did not isolate a full affine basis; not proof of infeasibility"
    )


def nearest(R, y):
    """Nearest-plane completion, one row per partial target."""
    z = np.zeros_like(y, dtype=np.int64)
    for j in reversed(range(R.shape[0])):
        z[:, j] = np.rint((y[:, j] - z[:, j + 1 :] @ R[j, j + 1 :]) / R[j, j]).astype(
            np.int64
        )
    return z


def box(x):
    return int(np.sum(x * (x - 1)))


def polish(A, b, x, steps=10):
    x = np.clip(x, 0, 1).copy()
    diff = A @ x - b
    for _ in range(steps):
        trial = diff[:, None] + A * (1 - 2 * x)
        costs = (trial**2).sum(axis=0)
        j = int(costs.argmin())
        if costs[j] >= diff @ diff:
            break
        x[j] ^= 1
        diff = trial[:, j]
    return x


# Source: alps_v2/solver.py
class Basis:
    def __init__(self, anchor, K):
        self.anchor, self.K = anchor, K
        self.d, self.n = K.shape
        Q, R = np.linalg.qr(K.T.astype(float))
        self.R = np.ascontiguousarray(R)
        self.qt = np.ascontiguousarray(Q.T)
        y = 0.5 - anchor
        self.target = self.qt @ y
        self.offset = Q @ self.target - y
        self.radius = float(self.n / 4 - self.offset @ self.offset)
        if not (
            0 < self.d <= self.n <= 140
            and np.isfinite(R).all()
            and np.min(abs(R.diagonal())) > 1e-8
            and np.isfinite(self.radius)
        ):
            raise ArithmeticError("Unstable QR or invalid lattice dimension")

    def decode(self, bits):
        """Map bit i to nearest or second-nearest coefficient *conditional* on later rows."""
        count, k = bits.shape
        if not 0 < k < self.d or not np.isin(bits, [0, 1]).all():
            raise ValueError("Invalid rank strings")
        z = np.zeros((count, k), dtype=np.int64)
        cost = np.zeros(count)
        for i in range(k - 1, -1, -1):
            j = self.d - k + i
            h = self.R[j, j]
            center = (self.target[j] - z[:, i + 1 :] @ self.R[j, j + 1 :]) / h
            first = np.rint(center)
            z[:, i] = first + np.where(center >= first, 1, -1) * bits[:, i]
            cost += (h * (z[:, i] - center)) ** 2
        return z, cost

    def complete(self, tails, cap):
        """Use only selected tails; no hidden full-space search. Negative result is not a proof."""
        count, k = tails.shape
        if (
            not 1 <= count <= 4096
            or not 0 <= k < self.d
            or tails.dtype != np.int64
            or not 0 < cap <= 10**10
        ):
            raise ValueError("Invalid completion budget or suffix shape")
        z = np.zeros(self.d, dtype=np.int64)
        nodes = np.zeros(1, dtype=np.int64)
        chosen = decoder()(
            self.n,
            self.d,
            self.d - k,
            self.R,
            self.target,
            self.qt,
            self.offset,
            self.radius,
            cap,
            count,
            np.ascontiguousarray(tails),
            z,
            nodes,
        )
        if chosen < 0:
            return None, int(nodes[0])
        x = self.anchor + z @ self.K
        if box(x) or not np.array_equal(z[self.d - k :], tails[chosen]):
            raise ArithmeticError("Invalid leaf or suffix in native search")
        return x, int(nodes[0])

    def nearest_candidate(self, tails):
        p = self.d - tails.shape[1]
        y = self.target[:p] - tails @ self.R[:p, p:].T
        z = np.hstack((nearest(self.R[:p, :p], y), tails))
        return min(self.anchor + z @ self.K, key=box)


# Source: alps_v3/common.py
def split(names):
    # Each of 39 size/range strata has four IDs. Lock membership before fitting.
    groups = {}
    for name in sorted(names):
        groups.setdefault(name[:9], []).append(name)
    if len(groups) != 39 or any(len(g) != 4 for g in groups.values()):
        raise ValueError("Expected the official 39 x 4 grid")
    return {
        part: [n for g in groups.values() for n in g[sl]]
        for part, sl in [("train", slice(2)), ("test", slice(2, None))]
    }


def features(h, fractional, prev, depth):
    """Inputs fixed before seeing any answers; prev is -1 at the block boundary."""
    gap = h * h * (1 - 2 * abs(fractional))
    return np.array(
        [
            1.0,
            min(gap, 8.0),
            min(h * h, 8.0),
            abs(fractional),
            depth / 20,
            float(prev == 1),
            float(prev == 1) * min(gap, 8.0),
            float(prev < 0),
        ]
    )


def move(basis, j, z):
    h = basis.R[j, j]
    c = (basis.target[j] - basis.R[j, j + 1 :] @ z[j + 1 :]) / h
    first = int(np.rint(c))
    return first, 1 if c >= first else -1, c - first


def schedules(basis, k, theta):
    """One row per adjacent pair in reverse QR order. Earlier pairs take modal rank zero."""
    if k % 2 or k >= basis.d:
        raise ValueError("Need even k < d")
    z = np.zeros(basis.d, dtype=np.int64)
    angles = []
    for depth in range(0, k, 2):
        j = basis.d - depth - 1
        first, step, f = move(basis, j, z)
        probs = [expit(features(basis.R[j, j], f, -1, depth) @ theta)]
        for bit in (0, 1):
            z[j] = first + step * bit
            child, _, ff = move(basis, j - 1, z)
            probs.append(
                expit(features(basis.R[j - 1, j - 1], ff, bit, depth + 1) @ theta)
            )
        z[j] = first
        z[j - 1] = move(basis, j - 1, z)[0]
        # Small fixed exploration mixture to keep rare paths accessible.
        angles.append(0.98 * np.array(probs) + 0.01)
    return np.array(angles)


# Source: alps_v3/transfer.py
def gaussian(basis, k, rng, shots):
    """Classical two-neighbor discrete Gaussian, conditioned on the entire prefix of choices."""
    bits = np.empty((shots, k), dtype=np.int64)
    z = np.zeros_like(bits)
    for i in reversed(range(k)):
        j = basis.d - k + i
        h = basis.R[j, j]
        c = (basis.target[j] - z[:, i + 1 :] @ basis.R[j, j + 1 :]) / h
        first = np.rint(c)
        p = expit(-2 * h * h * (1 - 2 * abs(c - first)))
        bits[:, i] = rng.random(shots) < p
        z[:, i] = first + np.where(c >= first, 1, -1) * bits[:, i]
    return bits


# Source: alps_v5/moves.py
@dataclass
class Moves:
    base: np.ndarray
    steps: np.ndarray
    W: np.ndarray
    v: np.ndarray
    h: np.ndarray
    J: np.ndarray
    offset: float
    scale: float
    prob: np.ndarray

    def tails(self, bits):
        return self.base + bits @ self.steps

    def energy(self, bits):
        return np.sum((bits @ self.W - self.v) ** 2, axis=1)


def layout(J):
    """Keep all moves but permute them to retain strong couplings on the patch."""
    weights = np.abs(J)
    i, j = np.array(PATCH).T
    candidates = np.array(list(combinations(range(Q), 2)))
    order = np.arange(Q)
    for _ in range(14):
        swaps = np.tile(order, (len(candidates), 1))
        a, b = candidates.T
        idx = np.arange(len(swaps))
        swaps[idx, a], swaps[idx, b] = order[b], order[a]
        merits = weights[swaps[:, i], swaps[:, j]].sum(axis=1)
        best = int(merits.argmax())
        if merits[best] <= weights[order[i], order[j]].sum() + 1e-12:
            break
        order = swaps[best]
    return order


def build_moves(w, k):
    """Choose k single moves and Q-k short pair differences on the projected lattice.

    Any combination remains an integer kernel suffix. Prefix completion remains free.
    """
    if not 2 <= k <= Q or k >= w.d:
        raise ValueError("Invalid suffix dimension")
    R = w.R[-k:, -k:]
    y = w.target[-k:]
    base = nearest(R, y[None, :])[0]
    v = y - R @ base
    eye = np.eye(k, dtype=np.int64)
    a, b = np.triu_indices(k, 1)
    pool = np.vstack((eye[a] + eye[b], eye[a] - eye[b]))
    norms = np.sum((pool @ R.T) ** 2, axis=1)
    steps = np.vstack((eye, pool[np.argsort(norms, kind="stable")[: Q - k]]))
    if len(steps) != Q:
        raise ValueError("Not enough independent move candidates")
    # Orient the moves towards the target. The short combinations can undo earlier choices.
    steps *= np.where((steps @ R.T) @ v >= 0, 1, -1)[:, None]
    W = steps @ R.T
    # q=(1-Z)/2. The full Gram model is exact; only the circuit masks couplings.
    center = W.sum(axis=0) / 2 - v
    h = -W @ center
    gram = W @ W.T
    offset = float(center @ center + np.trace(gram) / 4)
    J = gram / 2
    np.fill_diagonal(J, 0)
    order = layout(J)
    scale = max(1e-12, float(np.sqrt(np.mean(h * h + np.sum(J * J, axis=1)))))
    # One-move energy increments provide a geometry-dependent product warm start.
    delta = np.diag(gram) - 2 * W @ v
    prob = 0.06 + 0.88 * expit(-delta / max(1e-10, float(np.median(np.diag(gram)))))
    return Moves(
        base,
        steps[order],
        W[order],
        v,
        h[order] / scale,
        J[np.ix_(order, order)] / scale,
        offset,
        scale,
        prob[order],
    )


def circuit(moves):
    """Fixed four-step warm-start phase/mixer schedule; no device-dependent optimization."""
    qc = QuantumCircuit(Q)
    angle = 2 * np.arcsin(np.sqrt(moves.prob))
    for j, a in enumerate(angle):
        qc.ry(float(a), j)
    # Fold the mean contribution from omitted ZZ edges into the Z fields.
    residual = moves.J.copy()
    for i, j in PATCH:
        residual[i, j] = residual[j, i] = 0
    field = moves.h + residual @ (1 - 2 * moves.prob)
    for r in range(4):
        s = (r + 0.5) / 4
        for i, x in enumerate(field):
            qc.rz(float(2 * 0.55 * s * x), i)
        for layer in LAYERS:
            for i, j in layer:
                qc.rzz(float(2 * 0.55 * s * moves.J[i, j]), i, j)
        for j, a in enumerate(angle):
            qc.ry(float(-a), j)
            qc.rz(float(-2 * 0.55 * (1 - s)), j)
            qc.ry(float(a), j)
    return qc


def probabilities(moves):
    p = Statevector.from_instruction(circuit(moves)).probabilities()
    if not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
        raise ArithmeticError("Bad statevector")
    return p / p.sum()


def draw(moves, arm, shots, rng):
    if arm == "exact":
        return ALL_BITS
    if arm == "uniform":
        return rng.integers(2, size=(shots, Q))
    if arm == "anneal":
        bits = rng.integers(2, size=(shots, Q))
        delta = bits @ moves.W - moves.v
        for temp in (1.0, 0.25, 0.05):
            for j in rng.permutation(Q):
                step = (1 - 2 * bits[:, j, None]) * moves.W[j]
                change = (step * (2 * delta + step)).sum(axis=1)
                use = change < -temp * moves.scale * np.log(
                    np.maximum(1e-15, rng.random(shots))
                )
                delta[use] += step[use]
                bits[use, j] ^= 1
        return bits
    if arm == "warm":
        return (rng.random((shots, Q)) < moves.prob).astype(np.int64)
    p = probabilities(moves)
    if arm == "marginal":
        return (rng.random((shots, Q)) < p @ ALL_BITS).astype(np.int64)
    if arm != "patch":
        raise ValueError(arm)
    return ALL_BITS[rng.choice(len(p), size=shots, p=p)]


# Source: alps_v5/portfolio.py
def portfolio_tails(w, k, theta, rng):
    """Mix learned, sequential discrete-Gaussian, and uniform rank proposals."""
    parent, p0, p1 = schedules(w, k, theta).T
    prob = np.empty(k)
    prob[::-2] = parent
    prob[-2::-2] = (1 - parent) * p0 + parent * p1
    warm = (rng.random((256, k)) < prob).astype(np.int64)
    normal = gaussian(w, k, rng, 384)
    uniform = rng.integers(2, size=(384, k))
    return w.decode(np.vstack([warm, normal, uniform]))[0]


def rank_tails(w, tails, lookahead):
    """Rank unique integer tails by squared projection plus a short nearest-plane lookahead."""
    tails = np.unique(tails, axis=0)
    k = tails.shape[1]
    p = w.d - k
    residual = tails @ w.R[p:, p:].T - w.target[p:]
    distance = np.sum(residual**2, axis=1)
    viable = distance <= w.radius + 1e-7
    tails = tails[viable]
    distance = distance[viable]
    if not len(tails):
        return tails
    # Do not freeze the lookahead coordinates when calling the decoder.
    left = max(0, p - lookahead)
    codes = np.zeros((len(tails), w.d - left), dtype=np.int64)
    codes[:, -k:] = tails
    for j in range(p - 1, left - 1, -1):
        rhs = w.target[j] - codes[:, j - left + 1 :] @ w.R[j, j + 1 :]
        codes[:, j - left] = np.rint(rhs / w.R[j, j])
        distance += (rhs - w.R[j, j] * codes[:, j - left]) ** 2
    return tails[np.argsort(distance, kind="stable")[:48]]


# Source: alps_v6/candidates.py
def setup(A, b, name, i, r):
    w = Basis(*kernel(A, b, seed_for(name, i, r, "basis"), (20, 26, 30, 32)[r]))
    candidates = [
        polish(A, b, x)
        for x in (w.anchor, w.nearest_candidate(np.empty((1, 0), dtype=np.int64)))
    ]
    x = min(candidates, key=lambda a: score(A, b, a))
    return w, x


def finish(w, A, b, tail):
    """One label = exact binary hit within a single fixed-prefix budget, before external fallback."""
    only = tail[None, :]
    x = polish(A, b, w.nearest_candidate(only))
    if score(A, b, x) == 0:
        return x, 0, "nearest_or_repair"
    ans, used = w.complete(only, NODES)
    if ans is None:
        return x, used, "miss"
    if score(A, b, ans) != 0:
        raise ArithmeticError("Incorrect lattice completion")
    return ans, used, "sphere"


# Source: alps_v5/profile_patch.py
def find_patch(couplings):
    """Find a twelve-cycle with independent external neighbors at opposite vertices."""
    adj = {}
    for a, b in couplings:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)

    def visit(cycle):
        if len(cycle) == 12:
            if cycle[0] not in adj[cycle[-1]]:
                return
            for a in sorted(adj[cycle[0]] - set(cycle)):
                for b in sorted(adj[cycle[6]] - set(cycle) - {a}):
                    yield cycle + [a, b]
            return
        for j in sorted(adj[cycle[-1]] - set(cycle)):
            yield from visit(cycle + [j])

    for i in sorted(adj):
        if len(adj[i]) < 3:
            continue
        patch = next(visit([i]), None)
        if patch is not None:
            return patch
    raise ValueError("No native patch found")
