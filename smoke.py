"""Check the CPU release against the recorded experiment. Offline use only."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "alps_cpu"))
import study


def main():
    names, data, _, theta = study.design()
    seen = set()
    hits = {arm: 0 for arm in study.ARMS}
    covered = {arm: set() for arm in study.ARMS}
    replayed = 0
    with (ROOT / "evidence/cpu/trials.jsonl").open() as f:
        for key, row in zip(study.schedule(names), map(json.loads, f), strict=True):
            n, i, arm = key
            if key in seen or key != (row["instance"], row["run"], row["method"]):
                raise ValueError("Unexpected record")
            seen.add(key)
            obj = study.b.e.score(*data[n], list(map(int, row["assignment"])))
            if obj != row["best"]:
                raise ValueError(f"Score mismatch: {key}")
            if not obj:
                hits[arm] += 1
                covered[arm].add(n)
            if i == 8000 and n in (names[0], names[48], names[-1]):
                if arm == "anneal":
                    trial = study.b.simulate(n, data[n], i, arm, theta)
                    study.validate(trial, data)
                else:
                    trial = study.unrestricted(n, data[n], i)
                if any(trial[k] != row[k] for k in ("best", "assignment", "origin")):
                    raise ValueError(f"Replay mismatch: {key}")
                if sum(r["nodes"] for r in trial["history"]) != row["nodes"]:
                    raise ValueError(f"Search effort changed: {key}")
                replayed += 1
    for arm in study.ARMS:
        print(arm, hits[arm], "hits across", len(covered[arm]), "IDs")
    print("Rescored", len(seen), "records and replayed", replayed, "trials")


if __name__ == "__main__":
    main()
