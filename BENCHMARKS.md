# Baseline benchmarks and cleanup verification

These are the completed adaptive-construction (AC) experiments: seed 20260910,
four chains, 5,000 retained draws per chain and 1,000 post-construction warm-up
sweeps. No posterior starts or proposals were reused in these baseline costs.

| Model | Min ESS | Max Rhat | Site rows | Observation rows | Physical callbacks | Mean rows / same-site callback | Rows in batches > 1 | Callback seconds | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ddm25 | 382.50 | 1.0106 | 2,392,063 | 478,412,600 | 550,094 | 4.348 | 99.83% | 120.74 | 589.43 |
| lnr | 86.23 | 1.0483 | 2,287,639 | 1,905,478,747 | 493,013 | 4.640 | 98.15% | 71.63 | 846.11 |

Minimum ESS and maximum rank-normalized split Rhat are taken across all six
declared diagnostic families. DDM meets the development targets; LNR meets the
Rhat target but remains below ESS 100. These results support this baseline,
not a claim that LNR is solved. Timing is descriptive and machine-dependent.

| Model | Initialization site rows | Population site rows | Chart-probe site rows | Warm-up site rows | Production site rows |
|---|---:|---:|---:|---:|---:|
| ddm25 | 1,600 | 277,663 | 12,800 | 350,000 | 1,750,000 |
| lnr | 1,672 | 664,279 | 25,688 | 266,000 | 1,330,000 |

Automatic construction stopped at 50 DDM sweeps and 100 LNR sweeps. The
controller uses fitting stability relative to bootstrap noise, not posterior
convergence. It retains a minimum of 50 construction sweeps and the subsequent
1,000 warm-up sweeps. Production uses four same-site rows per callback; all
production rows are grouped. The covariance transport cadence remains fixed.

For context, on the two earlier paired development seeds, 100 population sweeps
plus 1,000 warm-up sweeps raised LNR minimum ESS from 9.63/13.80 to 73.18/44.04,
using 13.0%/11.7% fewer total site rows. The fresh learned-trajectory AR variant
gave LNR ESS 39.11 and Rhat 1.0919 versus AC’s 86.23 and 1.0483. It is therefore
preserved only in frozen experiments. These comparisons do not establish a
benchmark-specific rule or eliminate all possible learned trajectories.

Source records:
- [DDM25 AC](../output/lmm-adaptive-construction-20260910/runs/ddm25-s20260910-AC/summary.json)
- [LNR AC](../output/lmm-adaptive-construction-20260910/runs/lnr-s20260910-AC/summary.json)
- [Full 36-run comparison](../output/lmm-trajectory-learning-20260910/REPORT.md)
- [Detailed six-family results and research accounting](../output/lmm-trajectory-learning-20260910/BENCHMARKS.md)

## Cleanup verification — 2026-09-24

Pre-cleanup commit: `7d51f9b`. The frozen AC reference runtime has source digest
`6999d5c282a7ec8033ca3a387de56ab55bea1e5c66c13063860bd357c01cc9a1`.

A fresh synthetic crossed replay matched every checked draw, covariance state
and likelihood cache bit for bit, including automatic stopping at 50 sweeps.
Each implementation spent exactly 94,962 site rows and 403,085 observation rows.

Fresh DDM25 and LNR replays paid the entire adaptive constructor and 1,000-sweep
warm-up, then compared 16 retained draws with the frozen 5,000-draw runs.
After the final removal of inactive metadata and wrappers, 16 further draws
were continued from those paid states. All 32 checked draws per chain match
the corresponding frozen results bit for bit. The continuation explicitly
reuses the paid prefix; its verification rows are reported separately. This
is a regression check, not a new 5,000-draw convergence experiment.

| Model | Fresh prefix site rows | Fresh prefix observation rows | Continuation + cache-check site rows | Continuation + cache-check observation rows |
|---|---:|---:|---:|---:|
| ddm25 | 647,663 | 129,532,600 | 5,700 | 1,140,000 |
| lnr | 961,895 | 801,761,979 | 4,332 | 3,606,504 |

Final verification: 31 tests passed (26 LMM tests and five benchmark
adapter checks), including collapsed predictive density, Student reversibility,
covariance/transport mathematics, level-specific identities, graph/formula
compilation, full-phase checkpoint continuation, cache rejection and cost
attribution. The final instrumented test run charged
246,693 graph likelihood rows and 986,047 observation rows;
direct analytic checks and immutable data simulation are outside that count.

The standalone wheel was built and used directly, with `framework` imports
blocked, for a small end-to-end sampler run (472 site/observation rows). The
updated unary benchmark CLI also completed and wrote its checkpoint, draws
and JSON report (18,500 site rows, 3,700,000 observation rows). All
`framework/*.py` files match their hashes taken before cleanup. The LMM
benchmark callers were updated only to use the retained API and local diagnostics.

Production Python source fell from 9,227 to 7,537 lines, despite bringing the
required formerly shared numerical utilities into LMM. The orchestration file
fell from 2,110 to 883 lines. LMM tests fell from 4,850 to 2,296 lines. Historical
research is separated from the active API in `history/`; obsolete code is
recoverable from the pre-cleanup commit and frozen runtimes.

[Verification scripts, logs and complete cost records](../output/lmm-standalone-cleanup-20260924/)
