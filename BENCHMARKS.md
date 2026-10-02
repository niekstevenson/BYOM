# Evidence

## Parallel scaling and compensating refreshes, 2026-10-02

The retained `local_update="conditional"` path now adds one collapsed sweep every
32 iterations and four likelihood-free population/effect/covariance Gibbs sweeps
per iteration. It reuses the existing kernels. The default remains `"collapsed"`;
no experimental controls or model-specific rules remain. The two cadences are
empirical choices from this study, not mathematically optimal or adaptive choices.

All fits below ran sequentially, from scratch, using four chains, 1,000 warm-up
and 4,000 retained iterations, single-threaded BLAS, and at most eight cores.
LBA seed was 927; fixture seed was 20260924. The 114-participant case repeats
19 trial sets under six distinct sets of labels, as in the preceding study.
No EMC2 dev fit was rerun. Timings are individual observations.

The initial conditional implementation does scale better beyond four cores:

| Cores | Collapsed seconds | Plain conditional seconds |
|---|---:|---:|
| 1 | 45.762 | 46.566 |
| 4 | 17.063 | 17.074 |
| 8 | 14.683 | 12.514 |

Within each algorithm, all retained draws were bitwise identical across core
counts. Conditional gains 1.36× from four to eight cores, compared with 1.16× for
collapsed. Five-second native stack profiles reduced waiting from 34.2% to 22.2%
of all thread samples; likelihood arithmetic increased from 35.8% to 43.7%.
The main-thread local-update share fell from 50.9% to 31.2%. Global transports,
fixed updates, adaptation and allocation consequently matter more. These are
sampled profile shares, not additive estimates of speed savings. More cores
cannot remove these costs, and cores beyond eight were not tested.

The LBA loss involves individual threshold/drift/nondecision-time ridges. For
participant rt2t, threshold lag-16 autocorrelations rose from approximately
0.41–0.51 to 0.50–0.83. Holding covariance exposes the effects to its current
Gaussian geometry; collapsing integrates it out. But this is not a complete
causal explanation: guide fitting and mechanism selection also change. For this
participant, plain conditional chose full-dimensional slice for 2.6% of production
updates versus 14.1% with collapsed, and iSIR for 56.7% versus 45.0%. Those are
associations, not proof that changing that allocation would fix the problem.

The targeted LBA experiments added mechanisms to the parallel sweep, rather than
replacing it as in the preceding study:

| Addition/change | Seconds | Minimum bulk ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| None | 12.514 | 24.595 | 1.108970 | 3,368,633 |
| Four likelihood-free hierarchy sweeps | 12.370 | 45.363 | 1.063763 | 3,355,888 |
| Collapsed refresh every 8 | 12.855 | 76.690 | 1.051301 | 3,625,381 |
| Every 16 | 12.687 | 31.135 | 1.089467 | 3,360,831 |
| Every 32 | 12.250 | 76.497 | 1.054968 | 3,339,128 |
| Every 64 | 12.290 | 28.959 | 1.118023 | 3,235,607 |
| Original collapsed warm-up, then conditional | 12.533 | 43.796 | 1.073052 | 3,326,010 |
| Proposal prior precision multiplied by 0.25 | 12.818 | 21.567 | 1.123777 | 3,678,673 |
| One collapsed level per sweep, cycling | 12.557 | 79.891 | 1.059116 | 3,388,699 |
| Cycling + one hierarchy sweep | 12.664 | 34.359 | 1.096101 | 3,392,973 |
| Cycling + four hierarchy sweeps | 12.916 | 37.899 | 1.091394 | 3,265,829 |
| Refresh every 8 + four hierarchy sweeps | 13.354 | 77.022 | 1.068504 | 3,500,376 |
| **Every 32 + four hierarchy sweeps, retained** | **12.720** | **98.874** | **1.041121** | **3,400,679** |

The broadened-reference experiment changed only proposal geometry, not the true
prior correction. Cycling uses the exact one-level collapsed conditional and
restores covariance afterward. Its large LBA result was also useful: 104.742
seconds, ESS 57.494, Rhat 1.053781, 23,748,673 rows. On DDM/LNR/crossed, cycling
achieved ESS 457.195/183.597/508.205 in 8.835/15.277/6.595 seconds. It was removed
because the full-refresh combination gave the stronger overall result, not because
one run crossed a hard threshold. Other cycling schedules remain untested.

The retained combination transferred across all the tested examples:

| Model | Seconds collapsed → retained | Minimum ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| LBA, 19 | 14.683 → 12.720 | 80.755 → 98.874 | 1.043716 → 1.041121 | 3,363,894 → 3,400,679 |
| DDM25 | 9.803 → 9.098 | 439.579 → 541.551 | 1.004370 → 1.009945 | 2,183,561 → 2,208,571 |
| LNR | 16.141 → 15.931 | 192.470 → 217.662 | 1.029325 → 1.017894 | 2,232,932 → 2,254,355 |
| Crossed DDM | 6.749 → 7.157 | 690.164 → 777.164 | 1.016741 → 1.008764 | 6,201,655 → 6,258,883 |
| LBA, 114 | 109.452 → 103.122 | 44.203 → 81.175 | 1.065715 → 1.043552 | 23,342,776 → 23,870,212 |

Minimum ESS/second and ESS/row improved in all five comparisons. That does not
mean every coordinate improved: small-LBA correlation-family minimum ESS fell
from 190.31 to 150.14, while scale-family minimum rose from 175.71 to 526.14.
LBA's individual-family minima still fall short of the >100 ESS goal. These
single-seed development results do not establish posterior accuracy or universal
optimality. The larger combination was faster than cycling in this observation;
that small timing difference should not be treated as a reliable ordering.

The installed implementation reproduced the complete LBA draw hash and row
counts in 12.711 seconds on eight cores and 17.888 seconds on four. This confirms
that the cleaned implementation matches the tested prototype, and preserves the
observed parallel scaling with compensation enabled.

| Retained model | Physical callbacks | Mean rows/same-site callback | Rows in batches >1 | Summed callback seconds |
|---|---:|---:|---:|---:|
| LBA, 19 | 1,920,497 | 1.7707 | 47.74% | 32.374 |
| DDM25 | 1,853,116 | 1.1918 | 17.51% | 28.114 |
| LNR | 1,538,644 | 1.4652 | 34.74% | 29.078 |
| Crossed DDM | 5,073,556 | 1.2336 | 20.69% | 7.405 |
| LBA, 114 | 10,790,193 | 2.2122 | 59.71% | 197.887 |

Callback seconds sum time spent inside concurrent callbacks; they are not a
wall-time decomposition. The artifact includes construction, warm-up and
production counts and times, including every rejected/refresh evaluation.

A controlled follow-up used the same original collapsed warm-up and froze all
production tuning. Guide diagnostics, selected methods and warm-up rows were
identical. Collapsed then had ESS 12.480/Rhat 1.240564; conditional had
35.393/1.099288; conditional with the retained additions had 29.783/1.119054.
Times were 13.215/11.704/12.012 seconds and rows were
3,380,585/3,370,956/3,409,462. This reverses the online comparison. It rules out
claiming that covariance conditioning alone explains the loss, or that the added
fixed kernel uniformly improves mixing. Initialization and adaptation interact
with these ridges. All three frozen runs mixed poorly within the given horizon.

The refresh draws auxiliaries, integrates covariance out for sequential local
moves, then restores covariance before the next step. This respects the ordering
requirements of [partially collapsed Gibbs](https://arxiv.org/abs/1309.3217).
The likelihood-free updates preserve predictors. Each fixed composition preserves
the declared target; continued online adaptation has the same unproved general
convergence limitation as before. No stale simultaneous collapsed proposals or
new structural checks were introduced. The checkpoint fingerprint changed because
the transition changed. Focused native checks passed for the combined transition,
covariance law, cache/cost accounting and continuation across 1/2/8 cores.

Compact results, profiles, source snapshots, settings and literature notes are in
[build/conditional-followup/evidence.rds](build/conditional-followup/evidence.rds).
`LOCAL_UPDATE=conditional CORES=8 Rscript build/conditional-followup/run.R repeat`
reproduces the retained LBA path; `COPIES=6` uses 114 labels. Omitting LOCAL_UPDATE
uses collapsed. Fixture commands use `build/conditional-followup/fixture.R ddm25
repeat` (also `lnr` and `crossed`). Experimental flags were removed. Temporary
libraries, build products and duplicate result files were deleted after installation.

## Initial conditional participant updates, 2026-10-02

`local_update="conditional"` holds each term's covariance during its local sweep,
updates its levels concurrently, and redraws covariance afterward. Crossed terms
remain sequential. MH, subspace slice and multiple-candidate updates share the
existing implementation; each uses the Gaussian conditional prior in both guide
geometry and its true-density correction. Native workers are prepared once and
share the existing eight-thread cap. Ordinary callbacks remain on the calling
thread. Independent per-level random streams and ordered proposal replay make
execution order irrelevant to draws and adaptation.

The default remains `local_update="collapsed"`. Conditional updates are faster
in these observations, but do not consistently improve ESS/second. There is no
automatic model-size switch or new mechanism-selection heuristic. Both modes
retain the existing online-adaptation limitation: fixed kernels preserve the
target, but general convergence under continued adaptation is unproved.

Runs were sequential, from scratch, with four chains, 1,000 warm-up and 4,000
retained sweeps per chain, eight cores and single-threaded BLAS. Population
construction was unchanged and charged. LBA used seed 927; fixtures used 20260924.
No EMC2 dev fit was rerun. Times are single observations, not replicated estimates.

| Model | Seconds collapsed → conditional | Minimum bulk ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| LBA, 19 participants | 14.049 → 12.943 | 80.755 → 24.595 | 1.043716 → 1.108970 | 3,363,894 → 3,368,633 |
| DDM25 | 9.803 → 8.726 | 439.579 → 425.756 | 1.004370 → 1.009356 | 2,183,561 → 2,216,035 |
| LNR | 16.141 → 14.781 | 192.470 → 126.705 | 1.029325 → 1.031918 | 2,232,932 → 2,261,813 |
| Crossed DDM | 6.749 → 6.399 | 690.164 → 628.558 | 1.016741 → 1.008648 | 6,201,655 → 6,234,656 |
| LBA, 114 labelled participants | 109.452 → 102.250 | 44.203 → 26.953 | 1.065715 → 1.106995 | 23,342,776 → 23,573,967 |

The 114-participant test repeats the original 19 trial sets six times under
separate participant labels. It tests scaling on a declared synthetic dataset;
it is not independent empirical replication. Both large fits fall short of the
diagnostic goals. Diagnostic families remain population means/scales/correlations
and individual coefficients for LBA, and fixed coefficients/random deviations/
packed covariances for the fixtures. The small LBA conditional loss is concentrated
in individual threshold/drift/nondecision-time coordinates. This is an observed
loss, not proof that covariance conditioning alone explains every difference:
changing kernels also changes subsequent adaptive guides and trajectories.

Minimum ESS/second changed from 5.748 to 1.900 for small LBA, 44.840 to 48.789
for DDM25, 11.925 to 8.572 for LNR, 102.263 to 98.227 for crossed DDM, and
0.404 to 0.264 for large LBA. Keeping covariance conditional therefore has a
useful implementation and a measured DDM speed/ESS trade-off, not a general
replacement claim.

The conditional LBA run with sequential levels took 14.741 seconds; parallel
levels took 12.943. Complete retained draws and likelihood caches were bitwise
identical (SHA256 `dc8f7b4ea107b56676fcc85ad9d2a1a0bd3f55d5ec45ad282bb2b9e37483596d`).
This isolates an observed 12.2% scheduling reduction. Both runs kept chain
parallelism and used eight cores. Two additional fixed schedules used collapsed
sweeps every second or fourth iteration; they took 12.958/12.567 seconds,
3,268,528/3,209,964 rows, and achieved minimum ESS 38.397/40.399 with maximum
Rhat 1.081481/1.082026. Neither recovered the original LBA mixing here; those
experimental switches were removed. Other schedules remain untested. The installed public API replay took 12.140
seconds conditional and 13.838 seconds collapsed, reproducing the respective
complete draw hashes and row counts.

| Model | Physical callbacks collapsed → conditional | Mean rows/callback | Fraction of rows in batches >1 |
|---|---:|---:|---:|
| LBA, 19 | 2,553,359 → 1,914,481 | 1.3174 → 1.7596 | 25.53% → 47.33% |
| DDM25 | 1,895,005 → 1,833,805 | 1.1523 → 1.2084 | 14.20% → 18.80% |
| LNR | 1,571,590 → 1,546,102 | 1.4208 → 1.4629 | 32.28% → 34.62% |
| Crossed DDM | 5,204,446 → 5,008,918 | 1.1916 → 1.2447 | 17.40% → 21.49% |
| LBA, 114 | 14,439,429 → 10,497,469 | 1.6166 → 2.2457 | 40.64% → 60.44% |

Participants occupy workers directly; each worker evaluates a local candidate
batch serially. This avoids another nested dispatch and keeps more same-site
candidates together. Global panels retain their existing parallelism. Per-phase
rows, callbacks, callback seconds, diagnostics, hashes, configuration, source
snapshots and the removed experiment are in
[build/conditional/evidence.rds](build/conditional/evidence.rds).

Focused checks cover all three conditional mechanisms against independent exact
Huang–Wand/Gaussian posterior starts, crossed caches, callback failure accounting,
and bitwise checkpoint continuation with 1/2/8 cores in both modes. They do not
establish target accuracy of the adaptive benchmark runs. No new structural
validation was added inside sampling.

The mathematical basis is ordinary conditional Gibbs composition. The primary
review included [van Dyk and Jiao](https://arxiv.org/abs/1309.3217), whose value-based
MH/conditional calculations explain why removing conditioning requires care;
[Ascolani, Roberts and Zanella, revised January 2026](https://arxiv.org/abs/2403.09416),
whose conditional-conductance comparison and hierarchical asymptotics require
assumptions and do not imply an LBA efficiency guarantee; and
[Gunawan et al.](https://arxiv.org/abs/1806.10089), whose hierarchical LBA particle
Metropolis-within-Gibbs approach uses likelihood/proposal-density values and an
extended target. No particle bank was added here. None of these papers supplies
a universal likelihood-row or wall-time improvement for this change.

Reproduce with `LOCAL_UPDATE=conditional Rscript build/conditional/run.R repeat`;
omit `LOCAL_UPDATE` for the default and set `COPIES=6` for the scaling test.
Use `LOCAL_UPDATE=conditional Rscript build/conditional/fixture.R ddm25 repeat`
for a fixture (`lnr` and `crossed` are also available). Temporary builds, libraries
and sample arrays were removed after installation.

## Shared worker pool and prepared bounds, 2026-10-02

Fresh native profiles guided this follow-up. Fits ran sequentially with eight
cores and single-threaded BLAS, from scratch, using the preceding data, priors,
seeds and 1,000 warm-up + 4,000 retained sweeps per chain. EMC2 dev was not rerun.

| Model, four chains | Fresh before (s) | After (s) | Minimum bulk ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|---:|
| LBA | 16.064 | 14.041 | 80.755 | 1.043716 | 3,363,894 |
| DDM25 | 10.701 | 9.721 | 439.579 | 1.004370 | 2,183,561 |
| LNR | 17.049 | 15.902 | 192.470 | 1.029325 | 2,232,932 |

Every retained value and likelihood cache matched bitwise. Diagnostic families
are unchanged from the preceding study: 225 LBA population/individual coordinates,
and fixed coefficients, random deviations and packed covariances for the fixtures.
This is a speed improvement, not improved mixing or new target-accuracy evidence;
LBA still has minimum ESS below 100. These are individual timing observations,
not replicated timing estimates. The installed LBA replay took 14.264 seconds
with the same hash after sharing immutable bounds metadata between workers; a
0.27-second mapping test overlapped that replay's startup, so it is not the clean
comparison. No proposal frequencies or compiler floating-point settings changed.

Eight-second production stack profiles include all threads, including idle ones.
Bounds processing fell from 2.5% to 0.1% of samples, trial-bound propagation from
586 to 2 inclusive samples, and scheduler waiting from 42.8% to 35.0%. Likelihood
arithmetic occupied 35.1% of final samples (54% of active samples), allocation 5.8%
and mapping 3.7%. The windows cover different numbers of sweeps; these shares are
bottleneck evidence, not additive measurements of elapsed-time savings.

The cumulative LBA experiments were:

| Implementation | Seconds |
|---|---:|
| Fresh unchanged baseline | 16.064 |
| Templated controller objectives and parallel reward simulation | 15.684 |
| Also split singleton PDF/survival evaluation over two workers | 16.188 |
| Controller + prepared bounds groups and constant mapping fills | 15.011 |
| Also let each chain use the full shared pool | 14.120 |
| Also remove redundant generated-draw scans; prepare scratch once | 14.041 |

Controller random numbers retain their original order; independent reward
transforms run across levels. Bounds use BYOM's compiled output equivalence
classes, retain strict bounds and exceptions, and propagate a failed accumulator
bound to its whole trial only when a failure exists. Custom mapping operations
remain uncompressed. AccumulatR bounds still apply only to consumed cells.
Structural validation stays in preparation. Redundant Gaussian, Student and
covariance draw scans were removed; numerical failures used to reject invalid
proposals and actual support calculations remain.

Each chain now dispatches candidate batches and global factor panels to the
full shared pool, with one global eight-thread cap. Private scratch capacity is
reserved per chain rather than dividing the threads into fixed two-worker groups.
This uses more scratch memory; immutable mapping/bounds plans are shared. Local
collapsed levels still update sequentially because they are coupled through the
integrated covariance. Chains still join once per sweep to preserve the existing
adaptation schedule and proposal-observation order. Four threads took 17.177
seconds with identical draws. Splitting singleton likelihood work produced more
scheduling overhead and no elapsed improvement here, so that prototype was removed.
Larger per-participant likelihoods were not tested with that split.

Changing chain count on the original layout, holding **8,000 total retained draws**
and 1,000 warm-up sweeps per chain:

| Chains × retained sweeps | Seconds | Minimum ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| 2 × 4,000 | 13.248 | 9.774 | 1.160005 | 1,891,373 |
| 4 × 2,000 | 11.968 | 17.819 | 1.165726 | 2,349,215 |
| 8 × 1,000 | 11.159 | 16.959 | 1.431276 | 2,830,275 |

None of those short fits mixed adequately. At 8 × 4,000, the old layout took
18.794 seconds; the new layout took 18.427 with identical draws: minimum ESS
95.546, maximum Rhat 1.071816 and 5,913,809 rows. Eight chains improve raw draw
throughput, but minimum ESS/second was 5.185 versus 5.751 for four chains on the
new layout. This does not establish an optimal chain count for other problems;
the default remains four.

Final callbacks / mean rows per callback / grouped-row fractions were:
LBA 2,553,359 / 1.3174 / 25.53%; DDM25 1,895,005 / 1.1523 / 14.20%;
LNR 1,571,590 / 1.4208 / 32.28%. These were recorded, not optimized in this study.
The complete phase costs, hashes, diagnostics, source differences, profile
summaries, primary TBB references and runners are in
[build/speed-profile/evidence.rds](build/speed-profile/evidence.rds).
One initial eight-chain launch was interrupted during construction without a
recoverable row counter; its completed rerun is recorded separately. No complete
aggregate research-cost claim includes that lost partial run.

The focused native checks passed for caches, worker ownership/costs, invalid
trajectory rejection and checkpoint continuation. Mapping checks cover repeated
rows, custom stages, strict bounds, exceptions and trial propagation. Reproduce
the installed LBA benchmark with `Rscript build/speed-profile/run.R repeat`.
Temporary libraries, full sample traces and compiler objects were removed.

## Chain execution and fixed-proposal caching, 2026-10-01

This follow-up profiles the native sampler and preserves the existing transition
and adaptation schedules. EMC2 dev was not rerun. All fits run sequentially with
an eight-core limit and single-threaded BLAS. The earlier background SBC process
had stopped, so the fresh unchanged baseline is faster than the previous section.
All fits start from scratch: four chains, 1,000 warm-up + 4,000 retained sweeps;
LBA seed 927 and unchanged DDM25/LNR fixture seed 20260924.

| Model | Before seconds | After seconds | Minimum bulk ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|---:|
| LBA | 23.000 | 15.770 | 80.755 | 1.043716 | 3,363,894 |
| DDM25 | 17.054 | 10.634 | 439.579 | 1.004370 | 2,183,561 |
| LNR | 23.723 | 17.041 | 192.470 | 1.029325 | 2,232,932 |

Complete retained arrays are bitwise identical before and after for all three
models, including all likelihood caches. Hashes match the preceding implementation
study below. LBA diagnostics cover the same 225 mean/scale/correlation/individual
coordinates; DDM25/LNR cover fixed coefficients, random deviations and packed
covariances. This establishes trajectory preservation for these runs, not target
accuracy or improved mixing. LBA still has minimum ESS below 100. Its minimum
ESS/second rises from 3.511 to 5.121, versus the existing dev reference of 3.782;
the dev timing comes from a separate earlier run, not a fresh paired comparison.

The scheduling change trades same-site grouping for independent chain progress:

| Model | Callbacks before → after | Mean rows/callback before → after | Grouped rows before → after |
|---|---:|---:|---:|
| LBA | 668,842 → 2,027,399 | 5.029 → 1.659 | 96.18% → 46.38% |
| DDM25 | 498,335 → 1,829,461 | 4.382 → 1.194 | 98.50% → 18.20% |
| LNR | 490,711 → 1,521,670 | 4.550 → 1.467 | 96.44% → 35.26% |

Each native worker chunk counts as a physical callback, including failed calls.
Likelihood rows and ESS per row are unchanged. Callback seconds sum overlapping
worker calls and cannot be subtracted from elapsed time.

Fresh seven-second production stack samples put local updates at 67.9% of the
baseline main-thread samples, fixed-mean proposals at 7.8%, scalar transport at
8.5%, and HMC at 5.1%. Across all eight sampled threads, scheduler waits occupied
63.3%; chain execution reduced this to 42.5%. These shares include idle workers,
not just work on the critical path. Allocation was 5.2% of chain-layout thread
samples; the local kernel, Gaussian references and scalar slice accounted for
substantial allocation samples. No R likelihood callbacks appeared.

Retained changes:

- Cache each fixed proposal chart's constant precision Cholesky and design
  projections, rebuilding at guide refresh. A 2,000-proposal arithmetic probe
  reproduced the old candidates exactly: 22.5 → 6.7 ms for 19 factors and
  203.9 → 48.3 ms for 200 factors (nine dimensions, four charts). The isolated
  whole-fit comparison was 23.000 → 22.943 seconds, too small to distinguish
  from timing noise. Its algebra was not the dominant elapsed cost.
- Execute chains independently through complete sweeps. Share adaptation once
  per sweep; retain the existing guide/controller windows. With four chains,
  eight cores provide two private workers per chain, used for global factor
  panels and same-site candidate batches. One worker per chain took 18.118
  seconds; nested workers took 16.337. Global-panel threading alone, after the
  allocation changes, took 16.392 versus 15.770 with candidate threading too.
- Replay paid proposal pairs in kernel/level/bracket/factor/chain order. The
  first prototype replayed whole chains in sequence: it took 17.672 seconds,
  but changed reservoir sampling, giving ESS 32.202 and Rhat 1.095346. Restoring
  observation order restored the entire original trajectory. This was an
  adaptation-order change, not a changed likelihood correction.
- Reuse proposal replay buffers and scalar-slice vector storage; avoid native
  chunk allocation for singleton calls and aggregate chunk counters once.
  The final cumulative time is 15.770 seconds. Individual allocation changes
  were not timed separately. No density formulas, proposal frequencies or
  compiler floating-point settings changed.

Longer independent runs held acceptance tuning until their next synchronization.
These were fully run, including variants that preserved per-sweep warm-up tuning:

| Synchronization | Seconds | Minimum ESS | Maximum Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| Every 8 sweeps | 16.099 | 39.185 | 1.094545 | 3,442,202 |
| Every 32 sweeps | 15.869 | 52.100 | 1.073462 | 3,396,880 |
| Controller window | 15.850 | 61.681 | 1.064542 | 3,401,759 |
| Every 8 production sweeps only | 16.056 | 49.546 | 1.076821 | 3,408,667 |
| Controller window, production only | 15.982 | 75.167 | 1.062847 | 3,427,858 |

These results concern this seed and these held-tuning schedules, not asynchronous
sampling generally. They saved little beyond independent within-sweep execution
and changed adaptation. The prototype window controls and buffered trajectories
were removed; there is one automatic native execution path and the serial-callback
path. No completion-time selection of draws is used. The fixed kernels retain
their likelihood corrections; the existing continued-adaptation caveat remains.

The focused crossed-Gaussian check covers serial/parallel checkpoint continuation,
worker/callback failures, caches and paid-row accounting; the fixed-cache probe
checks exact candidates. Compact configuration, source differences, stage costs,
diagnostics, profiles and experiment records are retained in
[build/chain-profile/evidence.rds](build/chain-profile/evidence.rds). Temporary
libraries, compiler objects and full profile text are removed after installation.

## Implementation profiling, 2026-10-01

EMC2 dev was **not rerun**. Its 105.071-second, minimum-ESS-397.335 result below
sets the target at 3.78158 minimum bulk ESS/second. This experiment changes
implementation and scheduling only: no kernels, proposal counts, adaptation
schedules, guides, stopping decisions or RNG streams were changed.

LBA uses the same four chains, 1,000 warm-up and 4,000 retained iterations per
chain, seed 927, eight workers, compressed Forstmann data and matched priors as
below. Runs are sequential. The unrelated Python SBC job remained active at
roughly 280–300% CPU, so small timing differences are uncertain.

| Cumulative implementation | Fit seconds | Minimum bulk ESS/second |
|---|---:|---:|
| Fresh unchanged BYOM | 34.594 | 2.334 |
| Reuse thread arenas sized to candidate batches | 29.084 | 2.777 |
| Also dispatch global proposals across independent factors | 27.095 | 2.980 |
| Also remove repeated controller arithmetic, unused archive distances and redundant bound-mask writes | 26.450 | 3.053 |
| Also let native workers take the next available factor | 26.083 | 3.096 |

The retained implementation reduces time by 24.60% and increases ESS/second by
32.63%. It **does not reach dev's target**: with unchanged ESS it would need a
21.355-second fit. All five runs have identical SHA-256 hashes of all retained
draws (`4a236377664415a82cad2710bc5ebd401e9c235a2bcb5fa464289c14cfe8a99c`),
3,363,894 likelihood rows, 668,842 physical callbacks, 5.02943 mean rows per
same-site callback and 96.1759% of rows in batches larger than one. Minimum bulk
ESS remains 80.7552 and maximum rank Rhat 1.04372 across the same 225 coordinates.
The minimum ESS still fails the development threshold of 100.

The original stack profile sampled the main thread 7,379 times. Inclusive
phase shares were local updates 56.7%, scalar transport 13.7%, fixed-mean
proposals 13.1%, Hamiltonian transport 8.4%, local controller updates 3.9%,
and guide-controller updates 2.1%. These are sampled main-thread phases,
including waits, not CPU totals or estimates of each mechanism's ESS contribution.
`Scorer::score` contained 71.3% of main-thread samples, including native likelihood
work and synchronization; scheduler yielding alone occupied 26.3%. Mapping and
bounds occupied 3.2% and 3.9%. The native LBA density and its exponentials were
also major costs. There was no R callback in these likelihood evaluations.

EMC2 dev averages 155.209 candidate rows per same-participant callback versus
BYOM's 5.029. This amortizes dispatch much better. The first retained change
reduced process system time from 72.934 to 22.020 CPU seconds. The global path
then evaluates participants concurrently using private worker buffers, while
replaying observers and aggregating counters on the calling thread in factor
order. A small shared work queue balances uneven factor costs without changing
that order. Its additional 0.367-second gain is small enough to be uncertain
under the background load. The pre-queue installed package was separately
confirmed at 26.415 seconds with the same draws. Same-site batch sizes are
unchanged. Callback seconds now sum overlapping
factor callbacks; they must not be subtracted from wall time to infer overhead.
The experiment does not separately measure identical native likelihood rows in
dev and BYOM, so it does not establish equal intrinsic density-evaluation speed.

The smaller changes preserve the same greedy archive selection while computing
only distances it actually needs; hoist repeated log/gamma constants from the
controller objective; and write bound masks only when a bound fails. All density
bounds and exceptions remain. These changes together saved 0.645 seconds in this
measurement; their individual contributions were not isolated.

For a later algorithm experiment, the fixed-mean proposal is the clearest
low-movement suspect: it used 13.1% of the original profile and accepted 5,715 of
16,000 production proposals, but summed prior-whitened squared jump was only
0.39078 (2.44e-5 per attempt). This is not an ESS ablation. Hamiltonian transport
accepted 5,293/8,000; its surrogate acceptance was 99.984%, versus mean exact
acceptance probability 67.16%, suggesting likelihood/guide mismatch rather than
integration error. Scalar transport accepted 8,564/16,000. Their movement units
differ from those of the fixed-mean move. No mechanism was removed or retuned.
Guide/controller updates were a much smaller part of the measured runtime.

Two additional dispatch experiments were removed: the simple TBB partitioner
ran in 26.462 seconds (no measured gain), and requiring two candidate rows per
worker ran in 27.672 seconds (less CPU use, worse wall time). Both produced the
same draws. A static-partitioner attempt crashed inside the installed TBB
scheduler during construction; it was not retained and its complete likelihood
count was not recovered. The two profiler-instrumented runs are separate from
the timing table.

The shared implementation was also run from scratch on the unchanged native
DDM25 and LNR fixtures, four chains × (1,000 warm-up + 4,000 retained), seed
20260924, eight cores. Their native providers opted into the worker entry point;
likelihood formulas and sampler settings were unchanged.

| Fixture | Before seconds | After seconds | Likelihood rows | Physical callbacks | Minimum bulk ESS* | Maximum Rhat* |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 24.795 | 17.742 | 2,183,561 | 498,335 | 439.579 | 1.00437 |
| LNR | 30.801 | 25.119 | 2,232,932 | 490,711 | 192.470 | 1.02933 |

*Here diagnostics cover fixed coefficients, random deviations and packed
covariance coordinates. Their complete retained-array byte hashes agree before
and after (`4bd3f67cfa6de71a` for DDM25; `2d62bb3ff87e9193` for LNR), as do row and
callback counts. Mean same-site batch sizes are 4.38171 and 4.55040; grouped-row
fractions are 98.5045% and 96.4381%, respectively. These checks establish trajectory preservation for these runs,
not improved mixing or target accuracy. The focused native checks cover
transition caches, changed-row selection, repeated data indices, worker scratch
ownership, observer order, callback failures/costs and checkpoint continuation.

Compact run records and source differences are retained in
[build/byom-profile/evidence.rds](build/byom-profile/evidence.rds); temporary libraries, compiler objects,
stack dumps and full fits are removed. There were ten completed LBA fits (33,638,940 likelihood rows) and six completed
fixture fits (13,249,479 rows), including profiling and scheduling variants;
the crashed static-partitioner attempt is additional uncounted work.
From `LMM/`, reproduce a current fit with
`VECLIB_MAXIMUM_THREADS=1 Rscript build/byom-profile/run.R replay`, or a native
fixture with `VECLIB_MAXIMUM_THREADS=1 Rscript build/byom-profile/fixture.R ddm25 replay-ddm`.
Native likelihood providers must rebuild against interface version 3. BYOM and the EMC2 BYOM branch were installed together.

## LBA dev at 1,000 retained draws per chain, 2026-10-01

The user shortened dev to four chains × 1,000 retained draws (4,000 total).
Warm-up remains 50 preburn + 450 burn + 500 adapt per chain. All other settings,
priors, data, source revision and eight-worker arrangement match the comparison
below. This is a fresh dev fit, not a subset of the earlier draws; the BYOM
column reuses the previous measurement. The background Python SBC job remained
active. No sampler implementation was changed.

| Metric | Current BYOM, previous run | EMC2 dev, shorter run |
|---|---:|---:|
| Retained draws per chain | 4,000 | 1,000 |
| Total retained draws | 16,000 | 4,000 |
| Whole-fit seconds | 35.502 | 105.071 |
| Whole-fit likelihood rows | 3,363,894 | 23,603,630 |
| Minimum rank bulk ESS, pooled over chains | 80.755 | 397.335 |
| Maximum rank Rhat | 1.043716 | 1.021657 |
| Minimum bulk ESS / second | 2.275 | 3.782 |
| Minimum bulk ESS / million likelihood rows | 24.006 | 16.834 |
| Physical same-participant callbacks | 668,842 | 152,076 |
| Mean rows / same-participant callback | 5.029 | 155.209 |
| Rows in batches larger than one | 96.176% | 100% |

At these horizons, BYOM has 1.43 times dev's minimum ESS/row; dev has 1.66 times
BYOM's minimum ESS/second. Dev's family minima are 1,024.204 for population means,
840.600 for scales, 634.317 for correlations and 397.335 for participant
coefficients. Its minimum tail ESS is 1,243.278. These remain single-run
diagnostics, subject to the target caveats below.

Dev stage rows: initialization 76,000; preburn 1,143,800; burn 5,165,253;
adapt 5,739,465; production 11,479,112. Pre-production totals 12,124,518 rows.
Summed callback elapsed time is 227.931 seconds across the calling processes.

The diagnostic audit independently extracted chronological iteration × chain
matrices directly from each original scalar coordinate. All 225 bulk ESS and
Rhat values match the earlier array-conversion method exactly when using the
same arithmetic for correlations. An initial check compared `sqrt(a*b)` with
`sqrt(a)*sqrt(b)`: roundoff changed folded rank ties and Rhat by at most 5.104e-6,
while bulk ESS was identical. The difference did not affect the maximum Rhat.
This was an overly strict audit check, not an extraction or mixing defect.

The weakest dev coordinate is again `individual:t0:kd6t`. Its four individual
chain bulk ESS values are 100.37, 69.67, 120.17 and 106.94; the joint estimate is
397.33. Lag-one correlations are 0.56–0.60, with 997–999 unique states per chain.
The four traces are not identical. The earlier 1,746 ESS referred to 16,000 total
retained draws, not 4,000; its original traces were deleted and were not rechecked.
The direct calculation uses the documented [posterior bulk ESS definition](https://mc-stan.org/posterior/reference/ess_bulk.html).

The compact [audit artifact](build/emc2-ess-audit/audit.rds) retains the complete
coordinate summaries, cost counters and two four-chain traces (about 66 KB).
To recompute the weakest-coordinate ESS in R:
`posterior::ess_bulk(readRDS("build/emc2-ess-audit/audit.rds")$traces[["individual:t0:kd6t"]])`.
Temporary package copies and full draw arrays were removed. Additional audit work
is excluded from the fit table: one attempt was interrupted after the user changed
the horizon (300 retained iterations per chain had been logged); another completed
the shorter horizon but stopped at the strict Rhat assertion before saving its
results. Their complete counters were lost, so their additional row cost cannot
be reported exactly. The final run saved its draws and counters before analysis;
rechecking its correlation arithmetic required no additional likelihood calls.

## LBA versus EMC2 dev, 2026-10-01

Sequential fresh runs on the M4 Pro, each limited to eight workers: current BYOM
first, then remote EMC2 `dev` commit `a311c03e1d398eb578fa8639d15d0911080a0ad0`.
BYOM uses `cores = 8`; dev uses four chain processes, each with two native
likelihood threads (`cores_for_chains = 4`, `cores_per_chain = 1`,
`emc.ll_backend = "multithreaded"`, `emc.n_threads = 2`). Extra BLAS threading is
disabled. An unrelated Python SBC job remained active at roughly 250–295% CPU;
these are not idle-machine timings. The two sampler runs never overlapped.

Both use the nine-coefficient design in `examples/emc2/lba.R`, all 15,818 trials
from 19 participants, rounded to 1/60 second and compressed to 4,433 trial rows.
Matched priors: population mean N(0, I), full Huang–Wand df 2 and scale 0.3.
Four chains each have 1,000 warm-up and 4,000 retained iterations. Dev's warm-up
is 50 preburn + 450 burn + 500 adapt, with fixed horizons, no thinning or trimming,
and adaptation uniqueness criterion 150 (passed). BYOM additionally pays for
its automatic initial construction. Both request seed 927; dev's standard fork
RNG handling does not guarantee exact replay from `set.seed()` alone.

Timers include initialization, construction, adaptation and production, excluding
model setup and diagnostics. No checkpoints or full fits were written. One
likelihood row means one participant likelihood at one candidate coefficient
vector, including rejected proposals and any incumbent re-evaluations.

| Metric, whole fit | Current BYOM | EMC2 dev |
|---|---:|---:|
| Wall seconds | 35.502 | 285.559 |
| Total likelihood rows | 3,363,894 | 58,042,309 |
| Minimum bulk ESS | 80.755 | 1,746.204 |
| Maximum rank Rhat | 1.043716 | 1.007007 |
| Median bulk ESS | 337.071 | 7,807.758 |
| Minimum tail ESS | 29.461 | 4,849.262 |
| Minimum bulk ESS / second | 2.275 | 6.115 |
| Minimum bulk ESS / million likelihood rows | 24.006 | 30.085 |
| Physical same-participant callbacks | 668,842 | 380,076 |
| Mean rows / same-participant callback | 5.029 | 152.712 |
| Rows in batches larger than one | 96.176% | 100% |
| Compact trial evaluations | 762,481,326 | 13,542,158,326 |
| Callback elapsed seconds, summed over calling processes | 23.895 | 573.806 |

Callback seconds include mapping and bounds. Dev sums elapsed time across its
four calling processes; BYOM calls from one thread with parallel work inside.
These values cannot be subtracted from wall time to compare sampler overhead.
Dev's temporary shared counters instrumented the leaf likelihood manager in every
worker, adding a small unquantified instrumentation overhead to its timing.

Diagnostics use the same `posterior` rank bulk ESS and rank/folded split Rhat
for 225 coordinates. Each efficiency entry below divides the family minimum
ESS by the whole fit's likelihood cost, including warm-up.

| Family | BYOM min ESS | Dev min ESS | BYOM max Rhat | Dev max Rhat | BYOM ESS / million rows | Dev ESS / million rows |
|---|---:|---:|---:|---:|---:|---:|
| Population means (9) | 208.678 | 4,101.604 | 1.018869 | 1.002646 | 62.035 | 70.666 |
| Population scales (9) | 175.707 | 3,375.673 | 1.021885 | 1.002783 | 52.233 | 58.159 |
| Correlations (36) | 190.310 | 2,727.037 | 1.020085 | 1.002381 | 56.574 | 46.984 |
| Participant coefficients (171) | 80.755 | 1,746.204 | 1.043716 | 1.007007 | 24.006 | 30.085 |

BYOM is 8.04 times faster and uses 17.25 times fewer likelihood rows, but dev's
minimum bulk ESS is 21.62 times higher. Thus dev has 1.25 times the minimum
ESS/row and 2.69 times the minimum ESS/second. BYOM has better correlation-family
minimum ESS/row, so the efficiency comparison is not uniform across families.
BYOM's weakest coordinate is `individual:B:zk1t`; three participant coordinates
miss ESS 100. Dev's weakest is `individual:t0:kd6t`. Dev meets the declared
diagnostic thresholds; BYOM does not. This is a single-run mixing comparison,
not proof of target accuracy: the original EMC2 transition issue in
`examples/emc2/STATUS.md` remains relevant to this dev implementation, and BYOM's
continued-adaptation convergence remains unproved.

BYOM stage rows: initialization 1,216; guide construction 12,312; population
construction 698,757; warm-up 551,958; production 2,099,651. Dev stage rows:
initialization 76,000; preburn 1,143,800; burn 5,166,003; adapt 5,739,371;
production 45,917,135. Total pre-production rows are 1,264,243 versus 12,125,174.

Two separate 25-preburn pilots selected dev's eight-worker arrangement:
four chains × two native threads took 1.866 seconds; four chains × two participant
processes took 1.968 seconds. Each paid 647,900 rows in 1,976 callbacks (327.885
rows/callback), all grouped. A separate identical-candidate panel paid 304 rows
per implementation in 19 callbacks (16 rows/callback, all grouped) and agreed
within 8.74e-11 in log likelihood. These 1,296,408 exploratory/parity rows are
additional to the full-fit totals above. The isolated dev installation and
temporary sources/results were removed after recording these measurements;
the default installed packages and sampler source were unchanged.

## Native likelihood parallelism, 2026-09-30

EMC2 mapping, bounds and all 14 retained likelihood endpoints now evaluate using
C++ storage and arithmetic. AccumulatR exposes one prepared immutable plan with
private native workspaces; its R entry point uses the same evaluator. BYOM calls
the optional provider preparation hook once, then shares a TBB worker pool across
likelihood batches and sampler algebra, with one concurrency limit per fit.
No R API is called inside workers. Proposal-density bounds still run per proposal;
metadata validation remains in preparation. Sampler transitions and adaptation
rules are unchanged.

Concurrent paired tests on the same M4 Pro, while unrelated user work ran in the
background: four chains and four workers per fit (eight total), with likelihood
workers fixed to one versus four. Both fits start together; diagnostics wait for
both sampling runs to finish. All fits start from scratch. Full retained-draw
SHA256 hashes, likelihood-row counts and callback counts match within every pair.
No checkpoints or full posterior files were written in these final runs.

| Model | Warm-up + retained | Serial likelihood seconds | Parallel likelihood seconds | Speedup | Factor rows | Minimum ESS | Maximum Rhat |
|---|---:|---:|---:|---:|---:|---:|---:|
| LBA | 1,000 + 4,000 | 55.555 | 30.325 | 1.83× | 3,363,894 | 80.76 | 1.0437 |
| DDM25 | 1,000 + 4,000 | 39.198 | 21.122 | 1.86× | 2,183,561 | 421.30 | 1.0065 |
| LNR | 1,000 + 4,000 | 50.492 | 29.195 | 1.73× | 2,232,932 | 116.18 | 1.0380 |
| Crossed DDM | 500 + 1,500 | 8.115 | 7.206 | 1.13× | 3,257,951 | 324.66 | 1.0158 |

LBA uses the Forstmann design in `examples/emc2/lba.R`, seed 927 and 1/60-second
RT compression; native fixtures use seed 20260924. Timers include construction,
warm-up and retained sampling, excluding setup and diagnostics. These are runtime
gains: ESS and Rhat are unchanged, and LBA still misses the ESS > 100 objective.

| Model | Warm-up rows | Production rows | Observation rows | Callbacks | Rows / callback | Grouped rows | Parallel callback seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| LBA | 551,958 | 2,099,651 | 762,481,326 | 668,842 | 5.029 | 96.18% | 18.805 |
| DDM25 | 423,236 | 1,463,291 | 436,712,200 | 498,335 | 4.382 | 98.50% | 12.396 |
| LNR | 354,736 | 1,151,051 | 1,859,698,667 | 490,711 | 4.550 | 96.44% | 14.584 |
| Crossed DDM | 599,804 | 1,606,580 | 52,127,216 | 624,451 | 5.217 | 98.37% | 2.780 |

A separate arena per likelihood callback was initially slower (LBA 64.61 seconds
versus 54.67 serially). Keeping it alive reduced that exploratory fit to 46.79;
a global worker cap reduced it to 40.97. These earlier timings were not concurrent
pairs. The retained implementation removes explicit arenas entirely; no alternate
schedulers or model-specific cutoffs remain. `cores = 8` limits the whole fit to
eight workers; the table uses four per fit to accommodate simultaneous comparisons.

Native endpoint probes covered compressed and uncompressed inputs: 1,104 candidate
rows / 46 callbacks per configuration, all in batches of 24. New serial and eight-
worker values match bitwise; the largest difference from the previous native
implementation was 3.56e-15. Three configurations paid 3,312 rows. Independent
AccumulatR probes also matched its R adapter and concurrent workspaces, including
mixtures, gamma/lognormal races, censoring, truncation and ranked observations.
Numerical R dependencies were replaced with standard C++ or Boost functions.
Gamma PDF/CDF comparisons had maximum relative/absolute errors 5.49e-15/1.48e-13;
normal-CDF absolute error was 1.39e-16. The CDM log-Bessel conversion fixes the old
large-argument fallback above 1e5; it is an intentional numerical correction.

All three packages were installed and loaded from the default R library. Old
`build/` and repository `output/` artifacts were deleted at the user's request;
this document retains the measurements. The 9 KB immutable crossed-data input
was moved into `examples/benchmarks/data/` so the exporter remains independent
of deleted outputs. Experimental package copies and full fits are not retained.

## Runtime optimization, 2026-09-30

Fresh before/after fits on an Apple M4 Pro, Apple Clang 17, R 4.5 arm64. Timed
runs had no concurrent builds or other benchmark jobs. Both use portable O2;
the final sampler allows eight workers. Each fit starts from scratch, including
construction, adaptation and rejected likelihood rows. The likelihood formulas,
priors, local mechanisms and adaptation rules were not changed in this audit.

| Model | Warm-up + retained | Seconds before → after | Speedup | Factor rows before → after | Min bulk ESS before → after | Max rank Rhat before → after |
|---|---:|---:|---:|---:|---:|---:|
| Forstmann LBA | 1,000 + 4,000 | 87.690 → 55.262 | 1.59× | 3,425,506 → 3,363,894 | 89.75 → 80.76 | 1.0421 → 1.0437 |
| DDM25 | 1,000 + 4,000 | 42.414 → 37.544 | 1.13× | 2,183,167 → 2,183,561 | 599.79 → 421.30 | 1.0082 → 1.0065 |
| LNR | 1,000 + 4,000 | 58.477 → 47.163 | 1.24× | 2,230,258 → 2,232,932 | 225.34 → 116.18 | 1.0189 → 1.0380 |
| Crossed DDM 8 × 5 | 500 + 1,500 | 12.000 → 8.301 | 1.45× | 3,263,893 → 3,257,951 | 257.06 → 324.66 | 1.0264 → 1.0158 |

Four chains throughout; LBA seed 927, native fixture seed 20260924. LBA uses
19 participants, nine coefficients and all 15,818 Forstmann trials, rounded to
1/60 second and compressed to 4,433 trial rows, exactly as the baseline. Its timer
includes construction and checkpoints every 100 sweeps, but excludes model setup
and diagnostic extraction. Native timings use the existing fixture runner.

**These are runtime improvements, not evidence of improved ESS per evaluation.**
The square-root scan changes floating-point ordering and therefore seeded
adaptive trajectories. The other optimizations preserve complete draws and costs
in their paired checks. LBA still misses ESS 100; LNR's observed minimum nearly
halved. A single trajectory cannot distinguish numerical-path variability from
a systematic finite-run effect. There is no new convergence guarantee for online
adaptation, and these results do not establish posterior accuracy.

Final fit costs (initialization, initial charts and population construction are
the remaining rows beyond warm-up and production):

| Model | Warm-up rows | Production rows | Observation rows | Callbacks | Rows / callback | Grouped rows | Callback seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| LBA | 551,958 | 2,099,651 | 762,481,326 | 668,842 | 5.029 | 96.18% | 41.919 |
| DDM25 | 423,236 | 1,463,291 | 436,712,200 | 498,335 | 4.382 | 98.50% | 28.394 |
| LNR | 354,736 | 1,151,051 | 1,859,698,667 | 490,711 | 4.550 | 96.44% | 33.222 |
| Crossed DDM | 599,804 | 1,606,580 | 52,127,216 | 624,451 | 5.217 | 98.37% | 3.463 |

The profiler attributed roughly 31–33% of sampled LBA main-thread time to
parameter mapping. Callback time includes that mapping and bounds, not just
likelihood arithmetic. Original EMC2's inspected AccumulatR-branch pipeline
already compressed trials, pooled design columns, cached column bindings and
skipped zero design weights. Its native mapping/link stages still traversed the
expanded rows. BYOM now compiles exact row equivalence for built-in operations,
keeps their intermediate values compact, then expands into the unchanged provider
layout. Custom premap/pretransform/posttransform stages retain full ordered rows.

Independent or explicitly paired experiments isolate the contributions below.
Their gains overlap and must not be added. Short LBA uses 1,000 warm-up + 1,000
retained draws; Gaussian probes use eight chains, dimension nine, ten construction
sweeps, 64 warm-up + 128 retained draws and seed 20261001.

| Change | Workload | Seconds before → after |
|---|---|---:|
| A: guide + transport parallelism | Gaussian, 500 levels | 35.081 → 28.740 |
| A: also parallelize free Gibbs work | Gaussian, 500 levels | 28.740 → 26.704 |
| A: eight workers after mapping/algebra/cache changes | Short LBA | 32.076 → 30.394 |
| B: compact design/link evaluation alone | Short LBA | 47.349 → 32.328 |
| B: square-root scans in construction and sampling | Gaussian, 500 levels | 35.247 → 19.841 |
| C: reuse paid-pair buffers and proposal normalizers | Gaussian, 500 levels | 35.247 → 33.377 |
| C: cache guide/design transport geometry | Gaussian, 500 levels | 35.247 → 34.086 |
| C: reuse centered-update design projections, on combined code | Gaussian, 500 levels | 10.584 → 9.975 |
| D: O3 + native CPU + ThinLTO, on original code | Gaussian, 500 levels | 35.247 → 32.977 |

The square-root scan replaces repeated full leave-one-out decompositions with
positive Givens prefix/suffix updates and small QR combinations. It avoids
subtractive covariance downdates and reduces level-count scaling from quadratic
to linear at fixed coefficient dimension. It did not improve short LBA timing
alone (47.349 → 47.781 seconds). Final combined default-O2 timings are:

| Gaussian levels | Baseline seconds | Final seconds | Speedup | Final likelihood rows | Rows / callback | Grouped rows |
|---|---:|---:|---:|---:|---:|---:|
| 200 | 9.497 | 4.171 | 2.28× | 2,746,438 | 12.038 | 99.30% |
| 500 | 35.247 | 10.355 | 3.40× | 7,080,192 | 12.442 | 99.36% |

These cheap Gaussian likelihoods isolate overhead; the short horizons are not
convergence studies or evidence of these speedups for 500-participant DDM/LNR.

Threading every small Gibbs operation initially made crossed DDM slower:
18.311 seconds versus 10.403 serially on the combined code. Running each chain's
complete eight-scan block in one task reduced this to 8.301 seconds, with exactly
identical full draws and counters. This final arrangement was slightly slower on
the large Gaussian probe than the preceding arrangement; it removes the major
crossed overhead without a size-dependent tuning rule. Likelihood callbacks
remain on the calling thread because generic providers can use R and mutable
scratch. Threads share adaptation at the existing synchronization windows.

Finer local-candidate parallelism was slower on both sizes and short LBA, so it
was removed. Its static-partitioner variant also crashed in bundled TBB during
the 500-level run; the cause remains unresolved. Neither variant is retained.
Strict vector-math calls were 1–4% slower than native/ThinLTO. Compiler gains also
failed to transfer to the combined code (500 levels: O2 9.975 seconds versus
native/ThinLTO 10.300). The package therefore retains portable compiler defaults,
Eigen's existing SIMD, and normal NaN/Inf semantics; no fast-math flags were added.

Focused mapping and sampler/cache/continuation checks pass, including switching
from one to eight cores after a checkpoint. The native example links without R.
Header build dependencies repair a stale-object ABI failure found before timing.
The final BYOM package is installed; EMC2 source was not modified in this audit.
Windows build declarations were reviewed but not executed.

The generated reproduction trees and raw fits from this earlier audit were
removed in the storage cleanup above. No fitted starts were reused. The earlier
parity panels separately paid 600 DDM, 456 LNR and 960 crossed rows per panel,
outside fit-cost tables.
The implementation follows [R's thread-safety boundary](https://stat.ethz.ch/CRAN/doc/manuals/r-devel/R-exts.html),
[TBB task arenas](https://uxlfoundation.github.io/oneTBB/main/specification/source/task_scheduler/task_arena/task_arena_cls.html)
and [Clang's documented floating-point options](https://clang.llvm.org/docs/UsersManual.html).

## Native BYOM port, 2026-09-28

The C++ implementation preserves the current algorithm, with native RNG streams
and numerical linear algebra. These are fresh single-seed runs, not paired
Python/C++ trajectories or evidence of an algorithmic improvement. Seed 20260924,
four chains, online adaptation, automatic population construction; no posterior
starts or fitted proposals were reused. The sampler and likelihoods ran in C++.

| Model | Warm-up / retained | Population sweeps | Min bulk ESS | Max rank Rhat | Factor rows | Observation rows |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 1000 / 4000 | 50 | 393.73 | 1.0191 | 2,205,232 | 441,046,400 |
| LNR | 1000 / 4000 | 100 | 102.00 | 1.0348 | 2,387,162 | 1,990,333,817 |
| Crossed DDM 8 × 5 | 500 / 1500 | 50 | 132.02 | 1.0393 | 3,174,985 | 50,799,760 |

The unary summaries include the original native, reporting, conditional,
raw-cloud, individual and density families. Crossed summaries include fixed
coefficients, participant/item effects and covariance coordinates, predictors
and density. All declared families met ESS > 100 and Rhat < 1.05, but LNR's
density ESS was only 101.995. Minimum ESS per row was lower than in the historical
Python runs below. Different RNG streams and one run per implementation do not
identify the cause or establish equal finite-run efficiency.

| Model | Initialization + charts | Population rows | Warm-up rows | Retained rows | Rows / same-factor callback | Grouped rows |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 14,400 | 282,634 | 394,340 | 1,513,858 | 3.735 | 95.26% |
| LNR | 27,341 | 699,804 | 335,878 | 1,324,139 | 3.682 | 92.75% |
| Crossed DDM 8 × 5 | 23,040 | 1,028,527 | 538,826 | 1,584,592 | 4.320 | 95.87% |

The runs used 590,369 / 648,355 / 734,928 physical callbacks, respectively.
Callback seconds were 28.45 / 35.36 / 3.22; checkpoint-recorded wall seconds were
41.21 / 58.55 / 8.72. The native scorer invokes each factor separately, so physical
callback counts are not directly equivalent to Python's cross-factor evaluator
grouping. Same-factor batching and factor-row costs retain their meaning.

The three sampling runs charged **7,767,379 factor rows**, including construction,
rejected proposals and adaptation. The separate parity ledgers record another
6,144 rows across native and reference evaluators, giving 7,773,523 for sampling
plus parity. Focused unit tests and the standalone examples are outside that
benchmark sum. Native likelihood agreement on the
DDM25/LNR/crossed fixtures was within 6.4e-12 / 2.9e-11 / 5.7e-14 log units,
respectively; support-rejection outcomes also matched. The DDM adapter implements
the benchmark's zero start-point/nondecision-time variability path, not a full
replacement for a cognitive-model likelihood library.

The first LNR run correctly used multiplicities in its likelihood but counted
compressed trial rows as observation work. Its total observation count above
was reconstructed exactly from per-factor row counts and immutable multiplicities,
without new likelihood calls. The raw checkpoint still contains compressed work
counts; the JSON labels its per-stage work as `compressed_trial_rows`, since
stage-by-factor counts were not saved. Future runner calls use the corrected
observation weights. Factor-row costs and the sampling trajectory were unaffected.

The standalone [native runner](examples/benchmarks/run.cpp) and immutable data
live under `examples/benchmarks/`. Local results and continuation records are in
[build/native-benchmarks](build/native-benchmarks). Its README gives commands and
source/data provenance. Native checks cover HW densities and transport gradients
against Python fixtures, analytic Gaussian moments, rejection/cache/cost integrity,
continued adaptation and exact checkpoint continuation, formula coding and all
mapping stages. R installation, public API continuation and a separately compiled
custom likelihood provider were also exercised. These checks do not establish
general online-adaptation convergence or scalability to hundreds of participants.

### Port audit

The follow-up audit compared transitions, construction and adaptation with the
Python reference and checked the public R interface. It found and repaired:

- Lost structural metadata in the R round trip: formula-created crossed shifts
  were omitted before sampling. Associations and shifts now survive compilation
  and reconstruction. The native benchmark runner bypassed this R path.
- Logical covariates treated as numeric and signed numeric zero treated as two
  grouping levels. These could change the model declared through R.
- Structural identity tolerances that could hide a nonzero residual in a small
  predictor channel or factor. Certification now checks each design entry at its
  own scale, preserving exact zeros.
- Untyped external likelihood pointers and silent recycling of incompatible
  Gaussian scale vectors at the R boundary.

Unused proposal-scale options, predictor accumulators, controller fields and
checkpoint serializers were removed. That audit introduced checkpoint version 2;
the later cleanup below advances it to version 3. Earlier benchmark artifacts
remain historical evidence, not current continuation files. There is no compatibility path.

[Independent transition probes](tests/native/audit_transitions.cpp) check
one-step stationarity from exact Huang–Wand/Gaussian posterior starts for the
covariance Gibbs, collapsed MH/slice and scalar/Hamiltonian kernels. With the
fixed seeds in that test, the largest paired change was 2.74 estimated standard
errors; a separate non-diagonal inverse-Wishart check was 1.36 standard errors.
The transition probe uses 34,660 cheap Gaussian likelihood rows. Deterministic
Student proposal checks cover dimensions 1, 3 and 13.

Replaying saved LNR controller histories required no likelihood calls: native
and Python reward locations/uncertainties differed by at most 3e-6. Quadratic
regression probes, including rescaled 13-dimensional coordinates, agreed within
7.4e-9 in predicted likelihood differences. Probe details are in
[build/audit/adaptation-audit.md](build/audit/adaptation-audit.md).
All five native test groups passed. The rebuilt R package passed crossed-model
cache and exact checkpoint-continuation checks, and a separately compiled,
tagged custom provider completed its 48-row smoke test.
No consequential transition or adaptation translation error was found. These
checks do not explain LNR's lower single-run ESS or prove online convergence;
no new DDM/LNR efficiency run was performed for this audit.

## Population parameter mapping

The C++ prior/mapping extension adds no MCMC transition changes. Its direct
Gaussian/Huang–Wand prior checks use seed 61823 and 12,000 independent draws;
the maximum tested moment/quantile discrepancy is 2.10 standard errors, with
zero likelihood evaluations. Analytic moment tests use independent Gaussian
quadrature for every identity/exp/probit pair, including both covariance signs.
An additional 1,176-case probit comparison with deterministic `mvtnorm::TVPACK`
agreed within 4e-13 in absolute covariance; TVPACK is not a runtime dependency.

The unified `draws()` interface returns covariance across a new unit of each
random grouping after analytically integrating all other groups. It computes
covariance of conditional means, not covariance of finite fitted-level averages.
Natural-scale calculations retain total marginal variances but only the focal
group's cross-covariance. Default population outputs use distinct numerical
design rows, so replicated participants/items do not enlarge the output.

Focused native and R checks cover crossed lognormal moments, three independent
groups with mixed identity/exp/probit links, opposing random slopes under
condition averaging, prior/posterior ordering and extreme-scale correlations.
The 200-participant fixture and altered item identities leave the population
moments unchanged. This checks reporting semantics, not sampler mixing at that
size. The [runnable toy example](examples/population_moments.R) prints linear and
natural condition covariances and variances from one specified population draw.
These calculations have zero likelihood cost and change no MCMC transitions.
No new DDM/LNR performance result is claimed. Trend integration remains outside
the reporting interface.

## Native cleanup, 2026-09-29

Reporting now prepares links and compact row indices once per query, validates
draw arrays at entry, and checks projection overflow once per needed marginal.
The unused dense Gaussian-moment API is removed; scalar moments use one
signed-log representation. Affine means skip covariance decoding, and coefficient
variances avoid forming full covariance matrices. Sampler cleanup removes
redundant proposal copies, repeated endpoint checks after scoring, and dead
controller/checkpoint state. Checkpoint format is now 3, without migration.

The [before/after replay](build/cleanup/parity.R) uses a Gaussian model with
participant intercepts/slopes and crossed item intercepts: seed 201, four chains,
four population sweeps, 32 warm-up and 48 retained iterations. Sampler draws and
all untimed costs matched exactly; every reporting selection/scale, with and
without condition averaging, agreed within 1e-12. Each run used 40,992 factor
and observation rows in 7,496 callbacks: 5.4685 rows per same-factor callback,
99.1364% grouped rows. Both runs together paid 81,984 Gaussian rows, excluding
unit checks. Timing was not compared and no DDM/LNR efficiency run was repeated.

Seven affected native test groups and both R scripts passed after consolidating
duplicate reporting checks and removing a redundant R sampler run. Analytic
moments, stationarity, likelihood costs/caches and exact checkpoint continuation
remain covered. The [replay output](build/cleanup/parity.log) and
[native results](build/cleanup/native-tests.log) record behavior checks, not
evidence of improved ESS or general continued-adaptation convergence.

## Historical Python implementation

The retained adaptive algorithm is the tested `dynamic-v1` implementation.
The results below predate this cleanup: seed 20260924, four chains, one worker,
fresh starts and all construction/adaptation/production rows charged.

| Model | Warm-up / retained | Population sweeps | Min bulk ESS | Max Rhat | Factor rows | Observation rows |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 1000 / 4000 | 50 | 473.90 | 1.0060 | 2,189,939 | 437,987,800 |
| LNR | 1000 / 4000 | 100 | 167.29 | 1.0369 | 2,354,161 | 1,962,587,924 |
| Crossed DDM 8 × 5 | 500 / 1500 | 50 | 189.12 | 1.0324 | 3,178,900 | 50,862,400 |
| Crossed DDM 25 × 12 | 500 / 4500 | 50 | 532.26 | 1.0126 | 43,717,856 | 699,485,696 |

| Model | Physical callbacks | Rows / same-factor callback | Grouped rows | Callback seconds | Wall seconds |
|---|---:|---:|---:|---:|---:|
| DDM25 | 574,179 | 3.814 | 95.81% | 104.99 | 252.42 |
| LNR | 628,261 | 3.747 | 93.10% | 70.82 | 253.78 |
| Crossed DDM 8 × 5 | 70,711 | 4.576 | 96.91% | 14.72 | 108.08 |
| Crossed DDM 25 × 12 | 378,237 | 3.851 | 96.50% | 148.29 | 684.99 |

| Model | Initialization + guide rows | Population rows | Warm-up rows | Production rows |
|---|---:|---:|---:|---:|
| DDM25 | 14,400 | 294,622 | 384,268 | 1,496,649 |
| LNR | 27,341 | 704,790 | 335,949 | 1,286,081 |
| Crossed DDM 8 × 5 | 23,040 | 1,099,735 | 532,642 | 1,523,483 |
| Crossed DDM 25 × 12 | 172,800 | 5,328,080 | 4,017,131 | 34,199,845 |

These runs met ESS > 100 and Rhat < 1.05 in all declared diagnostic families.
They do not establish target accuracy under continued adaptation or performance
at hundreds of participants. Aggregate improvements can conceal deterioration
in individual effect families. Against the earlier chain-replicated controller,
LNR still lost 22.4% minimum ESS per row; the reward repair was not a universal win.

The complete eight-run investigation spent **61,520,919 fresh factor rows**.
Its [final report](../output/lmm-lnr-repair-20260928/FINAL_REPORT.md) records
family-level comparisons, configuration, source snapshots and remaining limits.
Its [dynamic-reward literature review](../output/lmm-lnr-repair-20260928/DYNAMIC_REWARD_LITERATURE.md)
and the [online-adaptation review](../output/lmm-online-20260925/LITERATURE.md)
separate the supporting mathematics from heuristic controller choices.

## Cleanup verification

Pre-cleanup commit: `eb74eb6`. No DDM or LNR efficiency runs were repeated.
Fresh crossed-model trajectory checks compare that implementation with the
cleaned code in online and warm-up-only modes: four chains, 80 warm-up sweeps,
100 retained draws and no population phase. Draws, likelihood caches, guides,
controller decisions, RNG state, callback sequence and untimed costs matched
exactly. Online used 17,880 factor rows per implementation; warm-up-only used
17,728. All four runs paid **71,216 factor rows**.

The [parity script and full cost record](../output/lmm-cleanup-20260928/TRAJECTORY_PARITY.md)
make this a reproducible behavior check, not a new convergence or efficiency
claim. Replaying all 53 already-paid LNR reward windows also preserved selection
probabilities and RNG states exactly, with zero new likelihood calls.

Ten focused checks passed, covering continuation, standalone imports, selection
uncertainty, reflected movement, structural identities and the unary target.
The new standalone crossed example also completed: 1,269,722 factor rows,
4.71 rows per same-factor callback and 98.4% grouped rows. Its output is in
[example.log](../output/lmm-cleanup-20260928/example.log).

Retired options and historical notes remain available in the pre-cleanup commit
and frozen artifacts. The current package has no checkpoint migration layer.
