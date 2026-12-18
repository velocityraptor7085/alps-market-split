# ALPS Geometry for Market Split

Archit Chadalawada and Dhinakaran Vinayagamurthy · IBM Quantum

ALPS searches for binary vectors that exactly balance every row of an integer matrix. A classical lattice reduction identifies integer moves that leave the totals unchanged. A proposal engine suggests combinations of 14 moves. A bounded classical decoder fills in the remaining coordinates and checks the original binary equalities. We tested both quantum and CPU-only proposal engines on [QOBLIB problem 01](https://zib-aopt.github.io/QOBLIB/problem/01/).

[Beginner’s guide](reports/market-split.pdf) · [Algorithm and timing study](reports/alps-geometry.pdf) · [Boston results](evidence/boston/instances.csv) · [CPU results](evidence/cpu/instances.csv)

## Two studies, separate evidence

Each study covered all 96 official instances with 20–90 decisions. A case counts once when at least one attempt finds a binary vector with `Ax = b`. A failed bounded search does not prove infeasibility.

| Study | Method | Seeds per ID | Exact attempts | Cases with a solution |
|---|---|---:|---:|---:|
| Boston | Measured quantum proposals where needed | 5 | 390/480 | 85/96 |
| Boston control | CPU annealing, same seeds | 5 | 390/480 | 85/96 |
| New CPU study | ALPS Geometry CPU | 10 | 774/960 | 87/96 |
| New CPU control | Unrestricted bounded enumeration | 10 | 773/960 | 85/96 |

**Boston.** A four-layer warm-start circuit uses 14 active qubits in a 12-cycle with two leaves, with 1,024 classified shots per active request. In 28 cases, all trials finished before sampling. Of the other 68 cases, 57 were solved. The 184 jobs consumed 691 measured QPU seconds. This is a charge, not end-to-end wall time. Matched annealing had identical success/failure outcomes on every seed. We do not claim quantum advantage. See [timing definitions and comparisons](reports/alps-geometry.pdf), [per-trial timings](reports/boston.csv) and [aggregates](evidence/boston/summary.json).

**New CPU study.** Each arm independently rebuilds the same bases and receives identical per-round node caps, not equal wall time. ALPS uses three Metropolis sweeps on a dense projected score over 1,024 move strings before classical decoding and recovery. The control allocates all nodes to the same native search with no suffix fixed. It is not a reproduction of solvediophant. ALPS averaged 0.281 s/attempt versus 0.246 s for the control. The methods differed on 49 attempts: 25 ALPS-only and 24 control-only. Mean success rates were nearly tied. These ten new seeds cannot be pooled with the five Boston seeds or used to infer a hardware comparison. [Protocol](evidence/cpu/design.json) · [All CPU trials](evidence/cpu/trials.jsonl) · [Paired analysis](evidence/cpu/comparison.json)

## Run locally

No IBM credentials, network calls or provider jobs are needed after installing dependencies. Tested with CPython 3.14.9 on macOS arm64, Apple M5 Max. From the root of a fresh checkout:

```sh
python3.14 -m venv .venv
. .venv/bin/activate
python -I -m pip install -r requirements.txt
clang++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC research_release/search.cpp -o research_release/search.so
python -I -B smoke.py
```

Re-run the paired CPU experiment serially with fresh output, or reconstruct the technical report's timing tables from the included CSVs:

```sh
python -I -B alps_cpu/study.py rerun-cpu
python -I -B reports/compare.py rerun-tables
```

The paired study uses seeds 8000–8009, shuffled pair order and randomized arm order within pairs. Each trial uses at most four bases, requested BKZ blocks 20/26/30/32, suffix widths 12/10/8/12 and caps of 0.6/1.4/3/7 million accepted search nodes. Total and process time include presolve, candidate generation, completion, fallback and objective checks; they exclude loading, compilation, validation and offline prior fitting. Timing varies by host. The last two lexicographic IDs per size/range group were excluded from fitting the fallback prior. The public cases were used during development.

## Source map and limits

- [engine.py](research_release/engine.py): integer kernel extraction, QR projection, move geometry, circuit and classical proposals. [search.cpp](research_release/search.cpp): native bounded discrepancy search. [benchmark.py](research_release/benchmark.py): `Trial.prepare()` and `Trial.accept()` implement the adaptive loop. The `patch` simulation is ideal, not a device run. Seeding cannot recreate a physical measurement.
- [study.py](alps_cpu/study.py): CPU experiment. `research_release/pilot-plan.json` contains only the frozen source hashes required by the runner. Neither arm calls the quantum simulator; Qiskit is imported by shared source.
- `reports/anneal.csv` refers to the earlier matched CPU timing pass, **not** the ten-run experiment. Archived workspace paths in the PDFs map to `reports/` and `evidence/` here. The gate-level controller, private account records, raw device counts and job IDs are not distributed. This is a method reference, not a replay of IBM service records.

## Data and attribution

[QOBLIB contributors, benchmark input revision](https://github.com/ZIB-AOPT/QOBLIB/tree/55384509a610f040bea517a6c16079ce5c4edf0d/01-marketsplit/instances), [submission comparisons](https://zib-aopt.github.io/QOBLIB/data/problems/01/instance_submissions.json), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Inputs were converted to numeric JSON with comments and generating solutions removed. Selected external results were paired by problem ID and aggregated. Original source links appear in the comparison CSVs. See the technical report for literature references, hardware differences and exclusions. `NOTICE.catalogue` preserves the originating workspace notice; third-party data retain their own terms.

## AI disclosure

Generated. Tool: Claude Code CLI. Models and versions reported by the submitter: Gemini 4 Neon & GPT 6.3 Astra. AI generated solver adaptations, experiment orchestration, analysis, packaging and draft documentation. No generative model is part of the optimization algorithm. The authors are responsible for reviewing any public release and QOBLIB submission.
