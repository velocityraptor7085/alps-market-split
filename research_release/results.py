"""Re-score every original assignment, enforce pairing, and summarize at the instance level."""

import csv, json, math, sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark import ARMS, RUNS, SHOTS, CAPS, WIDTHS, hashes, inputs, e, np


def stage(t):
    if t["best"]:
        return "miss"
    if t["origin"] == "presolve":
        return "presolve"
    if t["origin"] in ("sphere", "nearest_or_repair"):
        return "candidate"
    if t["origin"] in ("portfolio", "portfolio-nearest", "full"):
        return "recovery"
    raise ValueError(t["origin"])


def validate(t, data):
    name, i = t["instance"], t["run"]
    if (
        set(t["assignment"]) - set("01")
        or e.score(*data[name], list(map(int, t["assignment"]))) != t["best"]
    ):
        raise ValueError("Inconsistent witness")
    hist = t["history"]
    if not 1 <= len(hist) <= 4 or (t["best"] and len(hist) != 4):
        raise ValueError("Incomplete trial")
    if sum("seed" in h for h in hist) != t["calls"]:
        raise ValueError("Bad call count")
    for r, h in enumerate(hist):
        if h["round"] != r or h["basis_seed"] != e.seed_for(name, i, r, "basis"):
            raise ValueError("Bad basis seed")
        if "seed" not in h:
            if r != len(hist) - 1 or stage(t) != "presolve" or h["nodes"]:
                raise ValueError("Premature stop")
            continue
        if (
            h["seed"] != e.seed_for(name, i, r, "moves")
            or not 0 <= len(h["attempts"]) <= h["retained"] <= e.KEEP
        ):
            raise ValueError("Invalid proposals")
        unique = set()
        used = 0
        for a in h["attempts"]:
            tail = tuple(a["tail"])
            if (
                len(tail) != WIDTHS[r]
                or tail in unique
                or not 0 <= a["nodes"] <= e.NODES
            ):
                raise ValueError("Invalid decoder input")
            used += a["nodes"]
            unique.add(tail)
        if len(h["fallback"]) > 2:
            raise ValueError("Too many fallback attempts")
        for a in h["fallback"]:
            if not 0 <= a["nodes"] <= (CAPS[r] - e.KEEP * e.NODES) // 2:
                raise ValueError("Excess recovery effort")
            used += a["nodes"]
        if h["nodes"] != used or used > CAPS[r]:
            raise ValueError("Excess search budget")
    if sum(a["objective"] == 0 for h in hist for a in h["attempts"]) != int(
        stage(t) == "candidate"
    ):
        raise ValueError("Incorrect attribution")


def audit(folder):
    data, split, _ = inputs()
    env = json.loads((folder / "env.json").read_text())
    names = split["test"]
    expected = dict(
        hashes=hashes(),
        names=names,
        seeds=list(RUNS),
        arms=list(ARMS),
        caps=list(CAPS),
        shots=SHOTS,
    )
    if any(env[k] != v for k, v in expected.items()):
        raise ValueError("Evidence parameters, inputs or solver files changed")
    rows = {}
    with (folder / "trials.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            key = t["instance"], t["run"], t["method"]
            if (
                key in rows
                or not 0 < t["tts"] <= t["wall_s"] < math.inf
                or not 0 <= t["cpu_s"] < math.inf
            ):
                raise ValueError(key)
            validate(t, data)
            rows[key] = t
    if set(rows) != {(n, i, m) for n in names for i in RUNS for m in ARMS}:
        raise ValueError("Missing paired observations")
    return data, names, env, rows


def summarize(names, rows):
    table = []
    stats = {}
    for n in names:
        for m in ARMS:
            g = [rows[n, i, m] for i in RUNS]
            table.append(
                dict(
                    instance=n,
                    variables=(int(n[3:5]) - 1) * 10,
                    D=int(n[6:9]),
                    arm=m,
                    runs=len(g),
                    hits=sum(t["best"] == 0 for t in g),
                    best=min(t["best"] for t in g),
                    mean_wall_s=mean(t["wall_s"] for t in g),
                    mean_cpu_s=mean(t["cpu_s"] for t in g),
                    mean_tts_s=mean(t["tts"] for t in g),
                    proposal_trials=sum(t["calls"] > 0 for t in g),
                    mean_nodes=mean(sum(h["nodes"] for h in t["history"]) for t in g),
                    **{
                        s: sum(stage(t) == s for t in g)
                        for s in ("presolve", "candidate", "recovery", "miss")
                    },
                )
            )

    def group(arm):
        return [r for r in table if r["arm"] == arm]

    boot = np.random.default_rng(71).integers(len(names), size=(10000, len(names)))
    for m in ARMS:
        g = group(m)
        paired = [
            (rows[n, i, "patch"]["best"], rows[n, i, m]["best"])
            for n in names
            for i in RUNS
        ]
        d = np.array(
            [a["hits"] - b["hits"] for a, b in zip(group("patch"), g, strict=True)]
        ) / len(RUNS)
        stats[m] = dict(
            trials=len(paired),
            coverage=sum(r["hits"] > 0 for r in g),
            cases=len(g),
            max_n=max([r["variables"] for r in g if r["hits"]] + [0]),
            mean_wall_s=mean(r["mean_wall_s"] for r in g),
            mean_nodes=mean(r["mean_nodes"] for r in g),
            patch_only=sum(a == 0 < b for a, b in paired),
            other_only=sum(b == 0 < a for a, b in paired),
            patch_delta_pp=float(100 * d.mean()),
            interval95_pp=np.percentile(
                100 * d[boot].mean(axis=1), [2.5, 97.5]
            ).tolist(),
            **{
                s: sum(r[s] for r in g)
                for s in (
                    "hits",
                    "presolve",
                    "candidate",
                    "recovery",
                    "miss",
                    "proposal_trials",
                )
            },
        )
    return table, stats


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    data, names, env, rows = audit(directory)
    table, stats = summarize(names, rows)
    with (directory / "per-instance.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (directory / "summary.json").open("x") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))
