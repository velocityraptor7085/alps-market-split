"""Recreate the report tables from the three included CSVs. Python stdlib, offline."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

BASE = Path(__file__).resolve().parent


def read(filename):
    with (BASE / filename).open() as f:
        return list(csv.DictReader(f))


def number(x):
    return None if x in ("", "N/A") else float(x)


def avg(g, k):
    if not g or any(t[k] is None for t in g):
        return None
    return mean(t[k] for t in g)


def compare():
    control = {(r["instance"], r["seed"]): r for r in read("anneal.csv")}
    assert len(control) == 480
    ids = defaultdict(list)
    for t in read("boston.csv"):
        n = t["instance"]
        c = control.pop((n, t["seed"]))
        assert t["exact"] == c["exact"] and bool(int(t["calls"])) == bool(
            int(c["rounds_sampled"])
        )
        ids[n].append(
            {
                "a": number(t["allocated_s"]),
                "full": number(t["full_span_s"]),
                "cpu": float(c["wall_s"]),
                "local": number(t["client_s"]),
                "q": float(t["charge_mean_per_attempt_s"]),
                "hit": int(t["exact"]),
                "calls": int(t["calls"]),
            }
        )
    assert not control and len(ids) == 96 and all(len(g) == 5 for g in ids.values())
    rows = {}
    for n, g in sorted(ids.items()):
        h = [t for t in g if t["hit"]]
        rows[n] = {
            "instance": n,
            "n": 10 * (int(n[3:5]) - 1),
            "D": int(n[6:9]),
            "hits": len(h),
            "sampled": sum(bool(t["calls"]) for t in g),
            "qpu": avg(g, "q"),
            "attempt": avg(g, "a"),
            "success": avg(h, "a"),
            "success_full": avg(h, "full"),
            "anneal": avg(g, "cpu"),
            "penalized": 5 * avg(g, "a") / len(h) if h and avg(g, "a") else None,
        }
    refs = read("reference.csv")
    match = []
    stats = {}
    for method in sorted({r["method"] for r in refs}):
        m = []
        for ref in refs:
            if ref["method"] != method:
                continue
            row = rows[ref["instance"]]
            count = int(ref["exact_runs"])
            runs = int(ref["reported_runs"])
            s = number(ref["total_s"])
            shared = bool(count and row["hits"])
            timed = bool(shared and s is not None and s > 0 and row["success"])
            m.append(
                dict(
                    method=method,
                    **row,
                    ref_hits=count,
                    ref_runs=runs,
                    ref_s=s,
                    both_solved=shared,
                    timed=timed,
                    reliable=timed and count == runs and row["hits"] == 5,
                    ratio=s / row["success"] if timed else None,
                )
            )
        match.extend(m)
        stats[method] = {
            "cases": len(m),
            "ref_cases": sum(bool(r["ref_hits"]) for r in m),
            "alps_cases": sum(bool(r["hits"]) for r in m),
            "both": sum(r["both_solved"] for r in m),
            "both_sampled": sum(bool(r["both_solved"] and r["sampled"]) for r in m),
            "zeros": sum(r["both_solved"] and r["ref_s"] == 0 for r in m),
        }
        for label in ["timed", "reliable", "sampled_only"]:
            sub = (
                [r for r in m if (r["timed"] and r["sampled"])]
                if label == "sampled_only"
                else [r for r in m if r[label]]
            )
            if sub:
                stats[method][label] = {
                    "ids": len(sub),
                    "wins": sum(r["ratio"] > 1 for r in sub),
                    "fullwins": sum(r["success_full"] < r["ref_s"] for r in sub),
                    "penwins": sum(r["penalized"] < r["ref_s"] for r in sub),
                    "median_ratio": median(r["ratio"] for r in sub),
                    "median_full_ratio": median(
                        r["ref_s"] / r["success_full"] for r in sub
                    ),
                    "median_alps": median(r["success"] for r in sub),
                    "median_ref": median(r["ref_s"] for r in sub),
                    "q_mean": avg(sub, "qpu"),
                }

    def aggregate(names):
        g = [t for n in names for t in ids[n] if t["a"] is not None]
        h = [t for t in g if t["calls"]]
        same = [n for n in names if rows[n]["attempt"]]
        return {
            "cases": len(names),
            "solved": sum(rows[n]["hits"] > 0 for n in names),
            "exact": sum(rows[n]["hits"] for n in names),
            "timed": len(g),
            "timed_hits": sum(t["hit"] for t in g),
            "qpu": sum(rows[n]["qpu"] * 5 for n in names),
            "a": avg(g, "a"),
            "full": avg(g, "full"),
            "local": avg(g, "local"),
            "cpu": avg(g, "cpu"),
            "sampled": len(h),
            "a_sample": avg(h, "a"),
            "cpu_sample": avg(h, "cpu"),
            "cpu_faster": sum(
                rows[n]["anneal"] < rows[n]["attempt"]
                for n in same
                if rows[n]["sampled"]
            ),
            "sampled_ids": sum(rows[n]["sampled"] > 0 for n in same),
            "amortized": sum(t["a"] for t in g) / sum(t["hit"] for t in g)
            if sum(t["hit"] for t in g)
            else None,
        }

    by_size = {
        str(k): aggregate([n for n, r in rows.items() if r["n"] == k])
        for k in range(20, 91, 10)
    }
    classes = {
        f"{k}_{d}": aggregate(
            [n for n, r in rows.items() if (r["n"], r["D"]) == (k, d)]
        )
        for k in range(60, 91, 10)
        for d in (50, 100, 200)
    }
    return match, {
        "methods": stats,
        "all": aggregate(list(ids)),
        "by_size": by_size,
        "classes": classes,
    }


if __name__ == "__main__":
    pairs, summary = compare()
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True)
    with (out / "pairs.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    with (out / "runtime.json").open("x") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    print(len(pairs), "comparisons")
