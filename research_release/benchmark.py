"""Offline geometric sampler with bounded completion. Never contacts a provider."""

import os

for key in (
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[key] = "1"
import argparse
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import engine as e
import numpy as np

ARMS = ("patch", "marginal", "anneal", "uniform")
RUNS = tuple(range(2000, 2010))
WIDTHS = (12, 10, 8, 12)
CAPS = (600000, 1400000, 3000000, 7000000)
SHOTS = 1024


def inputs():
    data = e.load()
    prior = json.loads((e.ROOT / "prior.json").read_text())
    split = e.split(data)
    if split != prior["split"] or set(prior["fit_ids"]) & set(split["test"]):
        raise ValueError("Unexpected development/evaluation overlap")
    return data, split, np.array(prior["coefficients"])


def hashes():
    return {
        f: hashlib.sha256((e.ROOT / f).read_bytes()).hexdigest()
        for f in (
            "benchmark.py",
            "engine.py",
            "search.cpp",
            "instances.json",
            "prior.json",
        )
    }


def counts_to_bits(counts):
    """Convert a single measured register in Qiskit display order to q[0],...,q[13]."""
    if (
        not counts
        or sum(counts.values()) != SHOTS
        or any(
            len(k) != e.Q or set(k) - {"0", "1"} or type(v) is not int or v <= 0
            for k, v in counts.items()
        )
    ):
        raise ValueError(
            "Expected exactly 1024 valid single-register 14-bit measurements"
        )
    return np.repeat(
        np.array([list(s[::-1]) for s in counts], dtype=np.int64),
        list(counts.values()),
        axis=0,
    )


def select(w, moves, bits):
    if bits.shape != (SHOTS, e.Q) or not np.isin(bits, [0, 1]).all():
        raise ValueError("Invalid proposals")
    # Same four-step projected-distance ranking as V6 geometry. Never use fitted V6 scores.
    return e.rank_tails(w, moves.tails(bits.astype(np.int64)), 4)[: e.KEEP]


class Trial:
    """One trial; prepare returns a move set, accept consumes readout in logical order."""

    def __init__(self, name, ab, run, arm, theta):
        if arm not in ARMS:
            raise ValueError(arm)
        self.name, self.run, self.arm = name, run, arm
        self.A, self.b = ab
        self.theta = theta
        self.history = []
        self.best = None
        self.ready = False
        self.start = time.perf_counter()

    @property
    def done(self):
        return not self.ready and (self.best == 0 or len(self.history) == len(CAPS))

    def offer(self, x, stage):
        value = e.score(self.A, self.b, x)
        if self.best is None or value < self.best:
            self.best = value
            self.answer = "".join(map(str, x))
            self.origin = stage
            self.tts = time.perf_counter() - self.start

    def prepare(self):
        if self.ready or self.done:
            raise RuntimeError("Invalid prepare order")
        r = len(self.history)
        self.w, x = e.setup(self.A, self.b, self.name, self.run, r)
        self.offer(x, "presolve")
        row = dict(
            round=r,
            basis_seed=e.seed_for(self.name, self.run, r, "basis"),
            attempts=[],
            nodes=0,
            fallback=[],
        )
        self.history.append(row)
        if self.best == 0:
            return None
        self.moves = e.build_moves(self.w, WIDTHS[r])
        self.ready = True
        row["seed"] = e.seed_for(self.name, self.run, r, "moves")
        return self.moves

    def accept(self, bits):
        if not self.ready:
            raise RuntimeError("No pending proposal")
        row = self.history[-1]
        r = row["round"]
        w = self.w
        selected = select(w, self.moves, bits)
        row.update(
            unique=len(np.unique(bits, axis=0)),
            retained=len(selected),
            mean_projected=float(self.moves.energy(bits).mean()),
        )
        self.ready = False
        for tail in selected:
            x, nodes, how = e.finish(w, self.A, self.b, tail)
            row["nodes"] += nodes
            self.offer(x, how)
            row["attempts"].append(
                dict(
                    tail=tail.tolist(),
                    nodes=nodes,
                    objective=e.score(self.A, self.b, x),
                )
            )
            if self.best == 0:
                return
        reserve = CAPS[r] - e.KEEP * e.NODES
        if not reserve:
            return
        rng = np.random.default_rng(e.seed_for(self.name, self.run, r, "portfolio"))
        candidates = e.portfolio_tails(
            w, min(18, 2 * ((w.d - 1) // 2)), self.theta, rng
        )
        mixed = e.rank_tails(w, candidates, 4)
        for label, tails in [
            ("portfolio", mixed),
            ("full", np.empty((1, 0), dtype=np.int64)),
        ]:
            if not len(tails):
                continue
            if label == "portfolio":
                self.offer(
                    e.polish(self.A, self.b, w.nearest_candidate(tails)),
                    "portfolio-nearest",
                )
                if self.best == 0:
                    return
            x, nodes = w.complete(tails, reserve // 2)
            row["fallback"].append(dict(stage=label, nodes=nodes))
            row["nodes"] += nodes
            if x is not None:
                self.offer(x, label)
                if self.best:
                    raise ArithmeticError("Decoder failed original equations")
                return

    def result(self):
        if not self.done:
            raise RuntimeError("Trial incomplete")
        return dict(
            instance=self.name,
            run=self.run,
            method=self.arm,
            origin=self.origin,
            assignment=self.answer,
            best=self.best,
            history=self.history,
            calls=sum("seed" in h for h in self.history),
        )


def simulate(name, ab, i, arm, theta):
    wall = time.perf_counter()
    cpu = time.process_time()
    t = Trial(name, ab, i, arm, theta)
    while not t.done:
        moves = t.prepare()
        if moves is None:
            break
        row = t.history[-1]
        start = time.perf_counter()
        bits = e.draw(moves, arm, SHOTS, np.random.default_rng(row["seed"]))
        row["draw_seconds"] = time.perf_counter() - start
        t.accept(bits)
    return dict(
        t.result(),
        tts=t.tts,
        cpu_s=time.process_time() - cpu,
        wall_s=time.perf_counter() - wall,
    )


def worker(args):
    return simulate(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    data, split, theta = inputs()
    names = split["test"]
    env = dict(
        start=datetime.now(timezone.utc).isoformat(),
        hashes=hashes(),
        names=names,
        arms=ARMS,
        seeds=RUNS,
        caps=CAPS,
        shots=SHOTS,
        workers=args.workers,
        python=platform.python_version(),
        os=platform.platform(),
        packages={
            k: version(k) for k in ("scipy", "numpy", "fpylll", "qiskit", "cysignals")
        },
    )
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "env.json").write_text(json.dumps(env, indent=2))
    tasks = [(n, data[n], i, m, theta) for n in names for i in RUNS for m in ARMS]
    with (
        (args.out / "trials.jsonl").open("x") as f,
        ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for j, t in enumerate(pool.map(worker, tasks), 1):
            f.write(json.dumps(t, allow_nan=False, separators=(",", ":")) + "\n")
            f.flush()
            if j % 500 == 0:
                print(j, len(tasks), flush=True)
    print(len(tasks), "local runs")


if __name__ == "__main__":
    main()
