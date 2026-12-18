"""Serial CPU benchmark. Each input gets ten fresh seeds in each arm; no provider API."""

import hashlib
import json
import os
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = HERE.parent / "research_release"
sys.path.insert(0, str(RELEASE))
import benchmark as b

from results import stage, validate

SEEDS = tuple(range(8000, 8010))
ARMS = ("anneal", "unrestricted")
SHUFFLE = 18096


def design():
    data, split, theta = b.inputs()
    names = sorted(n for n, (a, _) in data.items() if 20 <= a.shape[1] <= 90)
    if (
        len(names) != 96
        or b.hashes()
        != json.loads((RELEASE / "pilot-plan.json").read_text())["source_hashes"]
    ):
        raise ValueError("Changed release")
    return names, data, split, theta


def schedule(names):
    rng = random.Random(SHUFFLE)
    pairs = [(n, i) for n in names for i in SEEDS]
    rng.shuffle(pairs)
    for n, i in pairs:
        for arm in ARMS if rng.getrandbits(1) else ARMS[::-1]:
            yield n, i, arm


def unrestricted(n, ab, i):
    """Same presolve and bases. Give all search nodes to unrestricted enumeration."""
    wall = time.perf_counter()
    cpu = time.process_time()
    a, y = ab
    empty = b.np.empty((1, 0), dtype=b.np.int64)
    best = None
    hist = []
    origin = "miss"
    tts = None
    for r, cap in enumerate(b.CAPS):
        w, x = b.e.setup(a, y, n, i, r)
        val = b.e.score(a, y, x)
        if best is None or val < best:
            best = val
            answer = x
        nodes = 0
        if not best:
            origin = "presolve"
        else:
            sol, nodes = w.complete(empty, cap)
            if sol is not None:
                if b.e.score(a, y, sol) != 0:
                    raise ValueError("Bad native leaf")
                answer = sol
                best = 0
                origin = "full"
        hist.append({"round": r, "nodes": nodes})
        if best == 0:
            tts = time.perf_counter() - wall
            break
    bits = "".join(map(str, answer))
    return {
        "instance": n,
        "run": i,
        "method": "unrestricted",
        "assignment": bits,
        "best": best,
        "origin": origin,
        "history": hist,
        "tts": tts,
        "cpu_s": time.process_time() - cpu,
        "wall_s": time.perf_counter() - wall,
    }


def main(out):
    names, data, split, theta = design()
    out.mkdir(exist_ok=False)
    env = {
        "algorithm": "ALPS Geometry CPU",
        "primary": "anneal",
        "control": "unrestricted",
        "names": names,
        "seeds": SEEDS,
        "order_seed": SHUFFLE,
        "arms": ARMS,
        "caps": b.CAPS,
        "widths": b.WIDTHS,
        "proposals": b.SHOTS,
        "workers": 1,
        "release": b.hashes(),
        "study_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            k: version(k) for k in ("fpylll", "cysignals", "numpy", "scipy", "qiskit")
        },
        "threads": {
            k: os.environ.get(k)
            for k in (
                "VECLIB_MAXIMUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "RAYON_NUM_THREADS",
            )
        },
    }
    with (out / "design.json").open("x") as f:
        json.dump(env, f, indent=2)
    b.e.decoder()
    with (out / "trials.jsonl").open("x") as f:
        for j, (n, i, arm) in enumerate(schedule(names), 1):
            if arm == "anneal":
                t = b.simulate(n, data[n], i, arm, theta)
                validate(t, data)
                terminal = stage(t)
            else:
                t = unrestricted(n, data[n], i)
                terminal = {"full": "search", "miss": "miss", "presolve": "presolve"}[
                    t["origin"]
                ]
            if b.e.score(*data[n], list(map(int, t["assignment"]))) != t["best"]:
                raise ValueError("Score error")
            t["stage"] = terminal
            t["cohort"] = "held-out" if n in split["test"] else "development"
            if t["best"]:
                t["tts"] = None
            t["nodes"] = sum(h["nodes"] for h in t["history"])
            f.write(json.dumps(t, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()
            if j % 320 == 0:
                print(j, "trials", flush=True)
    print("Complete", len(names) * len(SEEDS) * len(ARMS), "serial CPU trials")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
