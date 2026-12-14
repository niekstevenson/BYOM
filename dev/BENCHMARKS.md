# Benchmark evidence

## Conditional transport geometry, 2026-10-03

**The original identity-metric transport is restored.** Conditional curvature was
implemented and tested, but no tested version earned replacement. The earlier
marginal metric is also removed. This decision weighs substantial, repeated LBA
losses and LNR losses against the DDM gains; it is not a per-model hard cutoff.
Active sampler code and tests match `ecceabe`. Experimental code remains in the
[compact evidence artifact](../build/conditional-metric-20261003/evidence.rds).

The transported variables are packed covariance coordinates and random effects.
The held quantities are the other model blocks and each effect's standardized
residual under the Gaussian guide conditional. Consequently, the relevant
surrogate is the analytically collapsed Gaussian guide plus the full
Huang–Wand prior and coordinate Jacobian, not the covariance conditional with raw
participant effects fixed. Its analytic gradient supplies a Hessian by central
finite differences, without new black-box likelihood queries.

The first implementation evaluates this Hessian at a rolling covariance reference
held between adaptation windows. Its negative eigenvalues are regularized with
inverse [SoftAbs](https://arxiv.org/abs/1212.4693), then normalized to unit average
variance. Other blocks are held throughout a trajectory, so this metric is the
same for the reverse transition. Three-step HMC and the existing true-likelihood
endpoint correction remain. This borrows SoftAbs regularization, not its full
Riemannian HMC algorithm or derivative requirements.

| Model | Original → conditional minimum ESS | Conditional maximum Rhat | Likelihood rows | Change in minimum ESS/row |
|---|---:|---:|---:|---:|
| LBA | 98.87 → 64.91 | 1.0687 | 3,458,892 | −35.5% |
| DDM25 | 541.55 → 802.12 | 1.0085 | 2,216,819 | +47.6% |
| LNR | 217.66 → 156.02 | 1.0255 | 2,268,787 | −28.8% |
| Crossed DDM | 777.16 → 602.01 | 1.0079 | 6,281,801 | −22.8% |

Further tuning tested a regularization floor proportional to RMS Hessian
curvature, a bounded curvature-scaled shift of the reference, and stronger
regularization. The shifted reference uses the held complement only, preserving
forward/reverse agreement. An unconstrained search for a surrogate mode is not
justified: semidefinite guide curvature with a nonzero linear term in its null
space can make the collapsed guide unbounded as covariance grows.

Finally, a state-dependent Langevin proposal computes the metric at the current
and proposed positions. Both Gaussian proposal densities, including determinants,
enter MH; the same exact likelihood correction remains. This permits local
curvature without a shared reference. It does not assume that omitting metric
derivatives gives an invariant diffusion: correctness comes from the explicit
proposal ratio, consistent with the distinctions in
[Xifara et al.](https://arxiv.org/abs/1309.2983). Every variant uses the same number
of expensive endpoint evaluations per valid transition as before; its changed
trajectory can change subsequent adaptation and total likelihood cost.

| LBA variant | Total rows | Minimum ESS | Maximum Rhat | Rows/same-site callback |
|---|---:|---:|---:|---:|
| Original identity metric, historical | 3,400,679 | 98.87 | 1.0411 | 1.771 |
| Conditional HMC, unit SoftAbs | 3,458,892 | 64.91 | 1.0687 | 1.805 |
| Conditional HMC, 0.1 × RMS floor | 3,253,196 | 47.14 | 1.0694 | 1.657 |
| Same, bounded reference shift | 3,328,659 | 52.18 | 1.0663 | 1.739 |
| Conditional HMC, RMS floor | 3,436,804 | 55.18 | 1.0577 | 1.749 |
| State-dependent Langevin, RMS floor | 3,361,316 | 49.47 | 1.0852 | 1.763 |
| Same, acceptance target 0.574 | 3,271,179 | 27.90 | 1.1009 | 1.682 |
| State-dependent Langevin, 0.1 × RMS floor | 3,449,819 | 45.12 | 1.0730 | 1.755 |

The 0.1 × RMS HMC variant also gave LNR ESS 184.00, Rhat 1.0163 and
2,295,618 rows, still below the original ESS/row. Later variants were tested on
LBA only; no claim about their DDM or crossed performance follows.

A saved-state probe found substantial reference/current curvature differences.
Unit SoftAbs gave reference metric condition numbers 278–499; relative
regularization reduced them to 36–40. The bounded reference shift barely reduced
the discrepancy. This probe examines one terminal state per chain and spends no
likelihood rows; it is not a causal explanation for whole-run ESS. Conditional
HMC surrogate acceptance was 99.96–99.99%, but corrected acceptance was
65.31–68.71%, with no production numerical-invalid proposals. Thus surrogate
integration error was small while likelihood-guide mismatch remained. Local
curvature describes the guide's conditional geometry, not necessarily the true
posterior's. That distinction is not repaired by exact endpoint correction.

All 11 fits (seven LBA, four fixture fits) started from scratch and ran sequentially:
four chains, 1,000 warm-up plus 4,000 retained iterations, eight cores,
single-threaded BLAS, online adaptation; seeds 927 and 20260924 respectively.
The unchanged compressed Forstmann target and fixture data were used. Historical
original/marginal runs supplied summaries only, never starts or proposals.
Fresh cost: **36,622,890 likelihood rows**, comprising 13,874,274 before retention
and 22,748,616 in production; 23,648,136 callbacks, 1.549 rows/callback,
38.80% of rows in batches larger than one. Family diagnostics, per-run/stage
counts, batching, callback seconds, wall times and exact source patches are in
the artifact. These single-seed experiments do not establish average performance
or rule out other conditional covariance estimators.

Focused native probes passed for gradients, forward/reverse proposal densities,
fixed-kernel stationarity, cache consistency, cost accounting and continuation.
The state-dependent proposal includes its reverse metric rather than freezing a
current-state metric and silently using the wrong reverse density. No new
convergence guarantee is claimed for continued history-dependent adaptation.
Restoring the original sampler does not solve its remaining LBA mixing weakness.

## Geometry and mechanism selection follow-up, 2026-10-03

**Historical candidate: a learned dense metric for global covariance HMC.**
It was initially retained, then removed after the conditional-geometry study
above. The original local controller remains. The results below describe that
candidate, not the current default.

At existing adaptation windows, estimate covariance S of each term's packed
covariance coordinates using the last 512 iterations across all chains. Shrink
S toward its diagonal with weight `q / (N + q)`, where q is its dimension and N
the number of stored states. Normalize trace to q, regularize at machine
precision, and store its Cholesky factor L. HMC uses white momentum v, position
increments `step * L * v`, forces `L' * gradient`, and kinetic energy `v'v/2`.
The existing exact endpoint correction remains. One shared covariance history
also supplies scalar-coordinate allocation; storage does not grow with the
number of participant/item levels for fixed covariance dimensions.

| Model | Baseline → metric minimum bulk ESS | Metric maximum Rhat | Total likelihood rows | Change in minimum ESS/row |
|---|---:|---:|---:|---:|
| LBA | 98.87 → 83.10 | 1.0422 | 3,583,991 | −20.3% |
| DDM25 | 541.55 → 781.13 | 1.0050 | 2,202,035 | +44.7% |
| LNR | 217.66 → 211.11 | 1.0140 | 2,251,419 | −2.9% |
| Crossed DDM | 777.16 → 966.08 | 1.0049 | 6,267,771 | +24.1% |

The initial retention decision weighed DDM and crossed gains against LBA's
regression too favorably. The family results matter too:
LBA scale ESS/row falls 27.5%, LNR fixed-effect ESS/row falls 26.5%, and DDM
fixed-effect ESS/row falls 8.2%. All crossed families improve. LBA still fails
the development ESS >100 criterion. These single-seed comparisons do not prove
an average improvement across future models.

| Metric run | Before retention / production rows | Rows per same-site callback | Rows in batches >1 | Wall seconds |
|---|---:|---:|---:|---:|
| LBA | 1,276,896 / 2,307,095 | 1.840 | 50.13% | 12.243 |
| DDM25 | 721,418 / 1,480,617 | 1.196 | 17.84% | 8.508 |
| LNR | 1,089,095 / 1,162,324 | 1.470 | 34.96% | 14.694 |
| Crossed DDM | 2,193,509 / 4,074,262 | 1.233 | 20.66% | 6.463 |

The metric changes trajectories and therefore later adaptation and evaluation
counts, despite adding no query to any individual transition. LBA's corrected
HMC acceptance is 67.00%, versus 99.98% under the surrogate. That gap remains.
The learning uses ordinary pooled covariance, not independent effective samples;
conditional transport geometry can differ from this marginal estimate.

### Controller experiments

The most developed alternative learns a slow linear combination of quadratic
predictor features from a lagged generalized eigenproblem. It holds that
direction within a window, interleaves methods, and attributes movement directly
to local updates. Chain log rewards are averaged once per visited method/window.
It also averages over the already-paid MH acceptance or independence-selection
coin, reducing reward noise without additional queries. Independence guides are
refreshed for every level with nonzero allocation, with those rows charged.

The first slow-direction version gave LBA ESS 49.76. Stronger covariance shrinkage
gave 27.42. Same-window interleaving gave 22.74; 32.3% of independence chain/window
scores had zero movement. Refreshing every eligible independence guide reduced
that to 7.3% and raised ESS to 62.38, but cost 4.298 million rows. Averaging over
the final proposal-selection coin raised ESS to 116.00 at 4.503 million rows.
Finally, learning the slow direction at lag `min(64, history_length/4)` within
512 iterations gave the strongest LBA result:

| Model | Alternative minimum ESS | Maximum Rhat | Total rows | Change in minimum ESS/row |
|---|---:|---:|---:|---:|
| LBA | 160.37 | 1.0279 | 4,140,188 | +33.2% |
| DDM25 | 480.43 | 1.0097 | 2,864,770 | −31.6% |
| LNR | 95.50 | 1.0468 | 3,551,420 | −72.2% |
| Crossed DDM | 503.02 | 1.0105 | 7,348,034 | −44.9% |

The earlier lag-1 expected-gain controller was also tested on all three fixtures;
none improved minimum ESS/row. The broad transfer losses outweigh the LBA gain,
so the replacement is removed. This does not rule out a materially different
long-run reward: the feature space still omits some crossed variance-allocation
directions, and expected one-step movement remains a proxy even along a slow
mode. No combined metric-plus-controller efficiency run was performed.

### Guide experiments and limits

Paid proposal pairs trained Gaussian radial-basis residuals, with GCV ridge
selection and analytic surrogate gradients. Local residual HMC, a quadratic-only
control, and a finer 20-step integrator gave LBA minimum ESS 82.84, 42.64 and
33.15 respectively. State-dependent chart selection, including its selection
ratio in MH, gave 44.18. All are removed.

For global transport, a linear missing-force regression gave ESS 66.92 and did
not materially reduce residual squared error. A nonlinear residual differentiated
through the Gaussian effect transport gave ESS 45.16; its mean absolute
likelihood-correction error increased from 0.353 to 0.465. Prospective calibration
of that residual on the following window reduced its fitted strength but still
gave ESS 24.74 (uncorrected/corrected residual errors 0.417/0.426). Clipping large
quadratic-regression responses to ±20 gave ESS 32.89. Clipping was tested here;
a censored-regression likelihood was not. Every candidate retained its true
likelihood correction, and every construction/adaptation query was charged.
These results reject these implementations and settings, not nonlinear guides
as a class.

The metric follows standard [regularized HMC geometry learning](https://mc-stan.org/docs/reference-manual/mcmc.html).
Stan uses exact target gradients and warm-up adaptation; BYOM uses analytic
surrogate gradients with a true likelihood endpoint correction and optional
continued adaptation. [Linear-preconditioning analysis](https://www.jmlr.org/papers/volume26/23-1633/23-1633.pdf)
requires geometric assumptions and does not guarantee ESS/row gains here.
[Kernel HMC](https://arxiv.org/abs/1506.02564) supplies the fixed-surrogate
correction principle for learned value-based forces. The
[variational slow-mode principle](https://arxiv.org/abs/1211.7103) motivates the
controller feature direction; it does not prove our reward maximizes posterior ESS.

All 24 fits (15 LBA, nine fixture fits) ran sequentially from scratch: four
chains, 1,000 warm-up plus 4,000 retained iterations, eight cores, one seed per
model, and single-threaded BLAS. LBA uses seed 927 and the same compressed
Forstmann target below; fixtures use 20260924. Historical baselines supplied
comparison summaries only. Total fresh cost is **93,939,475 likelihood rows**:
33,390,732 before retention and 60,548,743 in production, across 53,375,590
callbacks (1.760 rows/callback, 46.72% in batches larger than one).

The [compact evidence](../build/geometry-selection-20261003/evidence.rds) contains all
runs, family diagnostics, stage costs, source patches, runners, literature notes
and probe logs. Fixed-metric gradient/energy, stationary-target, cache, row-cost
and checkpoint-continuation probes passed. The final shared-history consolidation
uses the same covariance estimator and scalar projections as the paid metric
runs; it has separate numerical and continuation probes rather than another
expensive benchmark. Fixed-guide/fixed-metric correction preserves the target;
convergence under continued history-dependent adaptation remains unproved.
Experimental source paths, temporary libraries and binaries were removed.

## Sampler mechanics audit, 2026-10-03

Baseline commit `ecceabe` was made before this initial investigation. No algorithmic
replacement was retained at its conclusion: the best LBA candidate did not improve
the combined evidence from DDM25, LNR and crossed DDM. Its experimental code and
extra tests were removed. The later metric experiments above ultimately return
to that baseline.

All 18 fits were sequential and from scratch, with four chains, 1,000 warm-up
and 4,000 retained iterations per chain, eight cores and single-threaded BLAS.
LBA uses seed 927 and the same compressed Forstmann target described below;
the native fixtures use seed 20260924. No additional seeds were run.
The table reports whole-fit likelihood rows, minimum rank bulk ESS and maximum
rank Rhat over the declared diagnostic families. These are exploratory
whole-sampler comparisons: changed proposals also change guide learning,
controller allocation and random paths.

| LBA experiment | Rows, millions | Minimum ESS | Maximum Rhat | ESS / million rows |
|---|---:|---:|---:|---:|
| Baseline | 3.401 | 98.87 | 1.0411 | 29.07 |
| Independent multiple-try MH, 8 candidates (MTM8) | 3.465 | 119.55 | 1.0447 | 34.50 |
| Same batch, 8 sequential independent MH steps | 3.600 | 44.63 | 1.0808 | 12.40 |
| Sequential MH, covariance HMC effectively disabled | 3.121 | 29.26 | 1.1019 | 9.38 |
| Multiple-try MH, 4 candidates | 3.164 | 46.18 | 1.0884 | 14.60 |
| Baseline without independence updates | 2.775 | 18.06 | 1.1666 | 6.51 |
| MTM8 without direct mean MH | 3.133 | 42.66 | 1.0962 | 13.62 |
| MTM8 with joint mean/effect transport | 3.560 | 64.23 | 1.0513 | 18.04 |
| MTM8 with auxiliary covariance transport, 1 substep | 3.424 | 35.18 | 1.0904 | 10.28 |
| Same, 4 substeps | 3.605 | 91.20 | 1.0455 | 25.30 |
| MTM8 with one partial inverse-Wishart step | 3.562 | 41.92 | 1.0863 | 11.77 |
| MTM8 with mixture-aware elliptical slice | 3.326 | 59.40 | 1.0463 | 17.86 |
| Same slice, 4 multiple-try candidates | 3.073 | 35.49 | 1.1010 | 11.55 |
| MTM8 with harmonic feature reward and longer lag | 3.436 | 84.62 | 1.0494 | 24.63 |
| MTM8 with preconditioned straight-line slice | 3.909 | 63.56 | 1.0573 | 16.26 |

MTM8 improves LBA's minimum ESS/row by 18.6% and minimum tail ESS from 62.70
to 110.21. However, scale-family minimum ESS falls from 526.14 to 276.94 and
median bulk ESS from 411.87 to 375.44. Mean rows per same-site callback rise
from 1.771 to 1.847; the fraction of rows in batches larger than one rises
from 47.74% to 50.36%. Its transfer results are:

| Fixture | Baseline → MTM8 minimum ESS | MTM8 maximum Rhat | Change in minimum ESS/row |
|---|---:|---:|---:|
| DDM25 | 541.55 → 502.40 | 1.0111 | −7.0% |
| LNR | 217.66 → 144.41 | 1.0361 | −33.3% |
| Crossed DDM | 777.16 → 614.12 | 1.0128 | −21.2% |

The decision to keep the baseline uses this combined evidence, not an automatic
cutoff. These observations do not rule out other candidate counts, guides or
transport constructions.

The audit identified three substantive issues:

- **Cost alone does not identify disposable mechanisms.** Independence updates
  consume 50.7% of production local-update rows, plus guide refreshes. Removing
  them saves 18.4% of total rows but damages mixing badly. Direct mean MH costs
  14.1% of production rows and makes tiny prior-standardized jumps, yet removing
  it from MTM8 also harms mixing. The joint transport makes 68.7 times larger
  mean jumps at similar acceptance, without improving ESS.
- **Global transport is limited by guide mismatch.** Baseline covariance HMC
  has 99.97% proxy acceptance, 65.08% corrected acceptance and mean absolute
  integration-energy defect 0.000494. More accurate integration cannot remove
  that discrepancy. Full auxiliary covariance moves accept 4/8,000 or 0/8,000
  production proposals for one or four substeps. A reversible single-coordinate
  reverse-Bartlett refresh raises acceptance to 61.96%, but still loses ESS.
- **The controller reward remains an imperfect objective.** It uses the 20th
  percentile of predictor-feature movement at lags 1, 4 and 16, rather than
  long-run ESS or population-covariance exploration. Mixture-aware slice becomes
  slightly cheaper per update and attracts more allocation, while ESS falls.
  Replacing the quantile with an all-feature harmonic mean and adding a
  half-window lag does not fix this on the tested LBA run. This is evidence
  against that specific reward change, not proof that allocation caused the loss.

The alternatives retain exact fixed-kernel corrections. Independent MTM selects
among new proposals and accepts using the forward/reverse weight-sum ratio,
reusing the other candidates without extra evaluations. A finite-state balance
probe, including duplicate and zero-density candidates, and native stationarity,
cache and row-count probes cover that boundary. The
[MTM analysis](https://link.springer.com/article/10.1007/s11222-023-10241-3)
uses density values and studies fixed-kernel convergence rates; its advantage
for repeated independent MH at equal query cost is not a guarantee for our
adaptive composition. Recent
[adaptive iSIR work](https://arxiv.org/html/2512.00220v3)
optimizes cost times asymptotic variance under its proposal/cost assumptions;
parallel speedups do not establish likelihood-row efficiency here.

Auxiliary covariance proposals use Gaussian pseudo-observations, a reversible
conditional covariance update and residual-preserving transport, following the
[surrogate-data construction](https://proceedings.neurips.cc/paper_files/paper/2010/file/4d5b995358e7798bc7e9d9db83c612a5-Paper.pdf).
Only the final true likelihood is evaluated; extra auxiliary substeps use free
Gaussian algebra. Mixture slice samples a chart conditional on the incumbent
and corrects against the complete mixture density. Straight-line slice uses
a state-independent, guide-preconditioned direction and
[randomized bounded stepping out](https://arxiv.org/abs/physics/0009028),
charging every endpoint and shrinkage evaluation. None of these fixed-kernel
arguments proves convergence under continued adaptation.

The [compact artifact](../build/mechanics-20261003/evidence.rds) retains all 18 runs,
family diagnostics, stage and callback costs, exact source patches, scripts,
literature notes and native probe outputs. Total expensive-fit cost is
**61,278,822 likelihood rows**: 22,728,654 before retention and 38,550,168 in
production. Analytic native probes are recorded separately. One workflow lapse
is recorded explicitly: a paid mean-transport run started after its initial
moment probe failed. The failure was subsequently traced to roundoff in an
exactly preserved feature; adding an absolute floating-point tolerance made
the same binary pass. It was not a passing pre-run check. Temporary binaries,
installations and duplicate experiment files were removed.

## Native scheduling and allocation optimization, 2026-10-03

Same LBA target, seed 927, four chains, 1,000 warm-up and 4,000 retained
iterations per chain as below. All runs were sequential, from scratch, with
single-threaded BLAS and eight cores unless specified. EMC2 dev was not rerun.

| Clean whole-fit timing | Before (`a1ad7ae`) | Retained changes |
|---|---:|---:|
| Two observations, seconds | 12.958, 12.942 | 12.395, 12.662 |
| Mean seconds | 12.950 | 12.529 |
| Mean CPU cores used (user + system time / wall time) | 5.137 | 5.232 |
| Minimum bulk ESS / second, using mean time | 7.635 | 7.892 |

The observed reduction is **3.3%**, not the 5–6% suggested by the fastest
intermediate run. Draws and all 3,400,679 likelihood evaluations are identical:
minimum bulk ESS 98.874, maximum rank Rhat 1.041121, 1,920,497 physical callbacks,
1.771 rows per same-participant callback and 47.74% of rows in batches larger
than one. Pre-production / production rows remain 1,239,405 / 2,161,274.
LBA's weakest coordinate still falls below ESS 100.

Retained edits remove selected-design copies, move guide return values, reuse
scoring and density scratch, factor Cholesky matrices in place, and hoist repeated
arithmetic. Scheduling uses dynamic queues, starts larger participant jobs first,
and initializes local RNG engines inside those jobs. Seed consumption, proposal
replay, reductions and adaptive updates retain their original order. No density
or sampling algorithm changed; no inference validation was added.

Incremental single-run times were 12.783 seconds after copy removal, 12.744 after
queue changes, 12.381 after allocation/arithmetic changes, and 12.226 after local
density scratch reuse. These do not isolate reliable percentage contributions.
Restricting each chain to two workers took 13.574 seconds. Parallelizing small
transport matrix calculations took 12.719 versus 12.381 beforehand; that extra
parallel path was removed.

Four cores took 16.880 seconds with the same draws. The shared eight-thread pool
helps, but **is not saturated**: the retained implementation averages 65.4% of
eight cores. Serial work within each chain, queue tails and iteration joins
remain. Eight chains with 2,000 retained iterations each used 5.46 cores and took
12.701 seconds, but cost 3,929,931 likelihood rows and produced minimum ESS 31.410
and Rhat 1.177691. That shorter-chain configuration is not adopted.

Five-second production profiles put allocation at 7.1% of all-thread samples
before and 6.0% in the retained build. Waiting varied: 22.8% before, 20.1% at an
intermediate stage, and 23.3% in the retained profile. Thus there is no confirmed
waiting reduction. The final profile contains 50.1% likelihood, 4.4% mapping and
0.2% support/bounds samples. These are sampled stacks, not wall-time fractions.

DDM25, LNR and crossed DDM reproduced the adopted complete draw hashes and rows
exactly; observed times were 8.640, 15.070 and 6.584 seconds. Their original
diagnostics therefore remain unchanged. These transfer runs have no fresh paired
timing controls. Focused native transition, covariance, cache, cost-accounting and
continuation tests passed. The tested shared library is installed in R.

The [compact artifact](../build/optimization-20261003/evidence.rds) contains every
run, stage/callback costs, source patch, scripts, raw profiles and test outputs.
All 19 expensive fits, including profiles and reverted experiments, cost
65,661,925 likelihood rows; analytic native probes are separate.
Temporary installations, compiler products and duplicate logs were removed.
This establishes implementation equivalence on these fixtures and a modest
measured speed gain, not new evidence of posterior correctness.

## Fresh LBA comparison with EMC2 dev, 2026-10-02

Sequential, from-scratch runs on the M4 Pro, eight cores each, four chains and
single-threaded BLAS. BYOM `a1ad7ae` uses the adopted defaults below, 1,000 warm-up
and 4,000 retained iterations per chain. Original EMC2 dev `a311c03` uses 50
preburn, 450 burn, 500 adapt and **1,000 retained iterations per chain**, as
requested. EMC2 runs four processes with two native likelihood threads each;
its adaptation uniqueness criterion of 150 passed. Seed 927 was requested for
both; EMC2's fork RNG does not guarantee replay from `set.seed()` alone.

Both use all 15,818 Forstmann trials from 19 participants, compressed to 4,433
rows after rounding RT to 1/60 second, the nine-coefficient LBA design, population
mean N(0, I), and full Huang–Wand df 2 / scale 0.3. Timings include initialization,
construction, warm-up and production; model setup and diagnostics are excluded.
Diagnostics use `posterior` on the same 225 population and participant coordinates.

| Whole-fit metric | BYOM | EMC2 dev |
|---|---:|---:|
| Wall seconds | 12.649 | 80.791 |
| Participant likelihood evaluations | 3,400,679 | 23,602,772 |
| Minimum bulk ESS | 98.874 | 288.809 |
| Median bulk ESS | 411.871 | 1,984.834 |
| Maximum rank Rhat | 1.041121 | 1.021595 |
| Minimum tail ESS | 62.698 | 851.676 |
| Minimum bulk ESS / second | 7.817 | 3.575 |
| Minimum bulk ESS / million likelihood evaluations | 29.075 | 12.236 |
| Physical same-participant callbacks | 1,920,497 | 152,076 |
| Mean rows / same-participant callback | 1.771 | 155.204 |
| Rows in batches larger than one | 47.74% | 100% |
| Summed callback seconds | 32.002 | 202.108 |

BYOM is 6.39 times faster and uses 6.94 times fewer likelihood evaluations here.
Its worst-coordinate ESS/second is 2.19 times higher and ESS/evaluation is 2.38
times higher. EMC2 retains higher absolute ESS and lower maximum Rhat. BYOM's
weakest coordinate, `individual:B:na1t`, still falls just below ESS 100; EMC2's
weakest is `individual:t0:kd6t`. BYOM's tail ESS remains substantially lower too.

| Family | BYOM min ESS | EMC2 min ESS | BYOM ESS/second | EMC2 ESS/second |
|---|---:|---:|---:|---:|
| Population means | 313.877 | 858.209 | 24.814 | 10.623 |
| Population scales | 526.138 | 910.775 | 41.595 | 11.273 |
| Correlations | 150.136 | 530.989 | 11.869 | 6.572 |
| Participant coefficients | 98.874 | 288.809 | 7.817 | 3.575 |

Pre-production / production likelihood evaluations were 1,239,405 / 2,161,274
for BYOM and 12,123,616 / 11,479,156 for EMC2. Total paid cost was 27,003,451;
there were no likelihood pilots or reused starts. EMC2's temporary shared counters
add small unquantified overhead. Callback times sum concurrent work and cannot be
subtracted from wall time. These are single-run observations, not evidence of
target correctness: the previously demonstrated original EMC2 transition defect
and BYOM's continued-adaptation convergence limitation remain.

The compact [comparison artifact](../build/comparison-20261002/evidence.rds) contains
scripts, instrumentation, source identities, all coordinate diagnostics and stage
costs. BYOM reproduced the adopted draw hash and likelihood counts exactly. The
temporary EMC2 installation and build products were removed; installed packages
and sampler code were unchanged.

## Adopted sampler, 2026-10-02

BYOM now has one sampling strategy: parallel conditional level sweeps, a complete
collapsed refresh every 32 iterations, four likelihood-free hierarchy sweeps per
iteration, scalar transport every iteration and Hamiltonian transport every two
iterations. The latter adapts its step size toward 0.65 acceptance. These settings
are exposed as `collapsed_every`, `hierarchy_sweeps`, `transport_every` and
`transport_acceptance`. There is no all-collapsed sampling option.

Fresh runs after consolidation reproduced the complete retained draws and
likelihood counts of the adopted implementation **bitwise**, including LBA through
EMC2. Four chains used 1,000 warm-up and 4,000 retained iterations, eight cores,
single-threaded BLAS and online adaptation. Runs were sequential and from scratch;
seeds were 927 for LBA and 20260924 for the other fixtures. No EMC2 dev fit was rerun.

| Model | Seconds | Minimum bulk ESS | Maximum rank Rhat | Likelihood rows |
|---|---:|---:|---:|---:|
| LBA, 19 participants | 12.568 | 98.874 | 1.041121 | 3,400,679 |
| DDM25 | 8.998 | 541.551 | 1.009945 | 2,208,571 |
| LNR | 15.598 | 217.662 | 1.017894 | 2,254,355 |
| Crossed DDM | 6.855 | 777.164 | 1.008764 | 6,258,883 |

These timings are individual observations, not evidence that removing checks
improved speed. LBA's minimum ESS still falls just below 100. Diagnostics cover
population means/scales/correlations and individual coefficients for LBA, and fixed
coefficients, random deviations and packed covariances for the fixtures.

| Model | Physical callbacks | Mean rows/same-site callback | Rows in batches >1 |
|---|---:|---:|---:|
| LBA | 1,920,497 | 1.7707 | 47.74% |
| DDM25 | 1,853,116 | 1.1918 | 17.51% |
| LNR | 1,538,644 | 1.4652 | 34.74% |
| Crossed DDM | 5,073,556 | 1.2336 | 20.69% |

[build/adoption/evidence.rds](../build/adoption/evidence.rds) contains configurations,
complete summary diagnostics, hashes, source identity, callback seconds and stage
costs for construction, warm-up and production. No full draw files were retained.
Focused checks cover fixed-kernel stationarity, overflow rejection, caches, cost
accounting, mapping, guide fitting and continuation. Nondefault tuning was exercised
through both R and C++, including exact continuation across 1/2/8 cores.

Validation of names, dimensions, providers, priors and tuning occurs at setup or
resume. Runtime matrix and mapping helpers trust the compiled contract. Bounds,
acceptance tests, numerical transport rejection and bracket termination remain
part of evaluating proposals. No posterior-target approximation was added. General
convergence under continued adaptation remains unproved.

## Evidence behind the defaults

The preceding study tested twelve conditional-sampler variants on LBA, including
collapsed refreshes every 8/16/32/64 iterations, cycling through one level at a time,
extra hierarchy sweeps, broader reference geometry and alternative warm-up.
The adopted combination had the strongest overall result across all tested models:

| Model | Minimum ESS: all-collapsed → adopted | Seconds: all-collapsed → adopted |
|---|---:|---:|
| LBA, 19 | 80.755 → 98.874 | 14.683 → 12.720 |
| DDM25 | 439.579 → 541.551 | 9.803 → 9.098 |
| LNR | 192.470 → 217.662 | 16.141 → 15.931 |
| Crossed DDM | 690.164 → 777.164 | 6.749 → 7.157 |
| LBA, 114 labels | 44.203 → 81.175 | 109.452 → 103.122 |

The 114-label case repeats the 19 trial sets under six distinct label sets; it is
a scaling test, not independent empirical replication. Its adopted maximum Rhat
was 1.043552, with 23,870,212 likelihood rows. Minimum ESS/second and ESS/row
improved in all five comparisons, although some individual families deteriorated.
For example, small-LBA correlation-family minimum ESS fell from 190.31 to 150.14.
Neither LBA size established the >100 minimum-ESS goal.

Plain conditional sampling took 46.566/17.074/12.514 seconds on 1/4/8 cores, with
identical draws across core counts. All-collapsed took 45.762/17.063/14.683 seconds.
Native profiles reduced worker waiting from 34.2% to 22.2% of all thread samples.
The adopted combination subsequently took 17.888/12.711 seconds on 4/8 cores.
Global updates and adaptation limit further scaling; more than eight cores were
not tested. Profile shares are not additive wall-time savings.

A controlled comparison with identical collapsed warm-up and frozen production
tuning reversed the ordering: collapsed ESS 12.480, conditional 35.393, and the
combined transition 29.783. All mixed poorly. Covariance conditioning alone does
not explain the original loss; initialization and guide adaptation interact.
Single-seed development results do not imply a uniformly better fixed kernel or
universally optimal tuning.

Full experiment records, profiles and exact experimental sources are retained in
[build/conditional-followup/evidence.rds](../build/conditional-followup/evidence.rds).
The original conditional study is in
[build/conditional/evidence.rds](../build/conditional/evidence.rds). Detailed earlier
reports, removed implementations and the original EMC2 comparison are preserved
in commit `9021a48`. Current executable fixture instructions are in
[examples/benchmarks/README.md](../examples/benchmarks/README.md).

The refresh ordering follows the requirements for
[Metropolis–Hastings within partially collapsed Gibbs](https://arxiv.org/abs/1309.3217):
draw auxiliaries, integrate covariance out for sequential effect updates, then
restore covariance. This uses likelihood/density values and preserves the target
for fixed tuning; it does not license simultaneous collapsed updates using stale
scatter. Recent [conditional-conductance results](https://arxiv.org/abs/2403.09416)
explain scaling under model assumptions, not a universal LBA guarantee. Their
query cost depends on the constituent kernels; our likelihood counts are measured.

## Initial Warp-III bridge audit (2026-10-06)

This initial audit preceded the automatic representation selection recorded below.
Its implementation fits Gaussian likelihood quadratics from the first
half of each chain's cached factor likelihoods, constructs sparse conditional
Gaussian coordinates, fits coordinatewise Yeo–Johnson powers, and finally
applies affine Warp-III. The second half supplies posterior bridge evaluations.
The transformations include exact Jacobians; likelihoods and normalized
Gaussian/Huang–Wand priors are evaluated without surrogate substitution.
Fitting adds no likelihood rows. Reflected posterior evaluations are reused
across repetitions. Structural validation occurs at setup. The only R warning
is standard bridge-equation numerical nonconvergence; there is no custom
accuracy cutoff or overlap warning.

### Correctness

Native tests cover independent analytic Gaussian evidence, a +1200 log-density
constant, odd chain lengths, mixed native/caller-only scheduling, exact likelihood
accounting, normalized univariate/bivariate Huang–Wand identities, sparse crossed
conditional Jacobians against dense Gaussian algebra, power-map Jacobians, and
exclusion of held-out draws from fitting. Two audit findings were corrected:
log addition could mask a NaN when the other endpoint had zero density, and
constant infinite predictor offsets contaminated guide fitting. The latter are
handled only in guide construction; actual likelihood mapping retains those
fixed limits. Both cases have focused regression coverage. The R API also covers
restoring providers after serialization.

An independent hierarchical Gaussian reference integrates fixed/random effects
analytically and the remaining half-t population scale by one-dimensional
quadrature. Reference log evidence is -17.8541367248; the final transformed bridge
gives -17.8533604317 with conditional MCSE 0.00080055 (difference 0.97 MCSE).
The initial affine-only implementation gave -17.8549580919, MCSE 0.00237347.
Four chains used 1000 warmup and 3000 retained iterations, seed 62831; minimum
parameter ESS 10608 and maximum Rhat 1.00016. Each fresh fit paid 1,581,714
sampling rows; each bridge call paid 432,000 rows. Serial and eight-core estimates
were identical.

A separate normalized-density implementation in R checked 64 posterior and 64
prior states for each real DDM25/LNR model (8- and 13-dimensional covariance
blocks). Maximum absolute log-density discrepancies were 1.43e-11 and 6.42e-12.
Independent R root solving and `bridgesampling` 1.2.1 reproduced the native bridge
equation within 1.14e-13 on identical log-ratio arrays. This checks density and
solver calculations, not the accuracy of an evidence estimate with poor overlap.

### Geometry and parallel execution

Fresh DDM25/LNR fits use seed 20260924; LBA uses the EMC2 Forstmann example and
seed 927. All use four chains, 1000 warmup plus 4000 retained iterations, and eight
sampler cores. Each bridge below uses seed 20261006, one repetition, 8000 fitting
draws and 8000 posterior/proposal evaluation draws. One- and eight-core calls
run sequentially on the same posterior arrays and give identical estimates.

| Model | Joint dimension | Initial affine proposal ESS | Final proposal ESS | Final overlap | 1 core (s) | 8 cores (s) | Added factor rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDM25 | 244 | 1.30 | 1797.89 | 0.297985 | 9.503 | 1.313 | 600,000 |
| LNR | 351 | 1.42 | 43.21 | 0.006280 | 13.070 | 1.894 | 456,000 |
| LBA | 225 | 2.60 | 1.30 | 5.87e-9 | 7.364 | 1.028 | 456,000 |

Speedups including fitting are 7.24x, 6.90x and 7.16x. All rows are grouped;
mean same-factor batch size is 250, with 2400/1824/1824 physical callbacks.
Eight-core fitting/evaluation times are 0.197/1.109, 0.608/1.275 and 0.183/0.834
seconds. Sampling costs are 2,208,571/2,254,355/3,400,679 rows, with minimum
parameter ESS and maximum Rhat 541.55/1.00995, 217.66/1.01789 and 111.45/1.03755.
Stage costs and full diagnostics are retained in the evidence archive.

Two independent proposal repetitions on shared posterior draws gave final
DDM log evidence 669.5167/669.5106 (MCSE 0.0297/0.0296), LNR 8371.528/8371.748
(MCSE 0.202/0.192), and LBA 8161.961/8162.093 (MCSE 0.877/0.930). These are
single-seed geometry comparisons, not independent evidence references. LBA
remains unusable: numerical convergence and a small repetition spread do not
repair proposal weight collapse. LNR improves substantially but has much less
bridge overlap than DDM.

### Targeted alternatives and the remaining LBA failure

Removing affine OAS shrinkage gave DDM/LNR proposal ESS 2.35/1.23. Prior
noncentering with exact Jacobians gave 1.02/1.00. Neither resolved the problem.
A conditional map using final sampler guides improved overlap, but used
held-out sampling history; it was replaced by first-half-only regression.
That honest conditional map gave proposal ESS about 1277/37 before the retained
power transformations raised it to 1798/43. These experiments used cached values
for fitting and paid for every additional true target evaluation.

On LBA, the conditional-plus-power Gaussian proposal's median likelihood-minus-
quadratic residual is 332 log units below the held-out posterior median. Its
standard deviation rises from 4.75 to 7293, and several participants reach their
provider's complete likelihood floor. Population and Gaussian coefficient
components shift by only about 7 and 12 median log units. This identifies local
nonlinear/support mismatch as the dominant measured problem. Training-versus-
held-out Gaussian density also shows fitting optimism. Increasing correlation
shrinkage to 0.25, 0.5 and 1.0 worsened overlap (roughly 1e-13 through 1e-42),
so none of these changes is retained. Each two-repetition variant paid 760,000
factor rows on the same LBA fit.

The recent [stochastic Warp-U work](https://doi.org/10.1080/01621459.2026.2691322)
motivated a two-component full Gaussian-mixture proposal, fitted by EM and OAS
on training draws in the retained transformed coordinates. An ordinary mixture
bridge isolated proposal quality before adding component-wise stochastic bridge
estimation. Using 24,000 proposal draws matched Warp-III's 456,000 factor-row
budget. Proposal ESS was 1.05 and overlap 7.64e-8; the residual median remained
262 log units below posterior draws. Total time was 2.76 seconds including 1.34
seconds of mixture fitting. This narrow test does not rule out richer or local
transports, or stochastic Warp-U with a well-matched mixture. It gives no reason
to retain this global two-component implementation.

The [2026 bridge diagnostics analysis](https://arxiv.org/html/2508.14487v3)
informs the actual bridge-contribution mean ESS and conditional MCSE. Its
score-matching proposal requires gradients that BYOM's value-only interface
does not supply. The retained exact conditional/power transformations and their
primary references are described in [DESIGN.md](../DESIGN.md).

EMC2's old bridge was inspected rather than imported. Its second-split indexing
repeats the first split, covariance projection/flooring changes the target, and
exponentiating densities before taking logs loses numerical range. BYOM adds
no target projection or density floor. A provider's own likelihood floor remains
part of its supplied target.

Configurations, exact experimental sources, source/library hashes, per-stage
sampling and bridge costs, diagnostics and logs are stored in
`build/warp-20261006/evidence.rds`. Costs distinguish fresh sampling runs from
postprocessing reused posterior draws. Temporary libraries, experimental code,
compiled objects and caches are removed after archiving; none is a production
alternative.

## LBA bridge geometry and automatic representation (2026-10-06)

The preceding conditional Gaussian bridge failed primarily on LBA's curved
drift/threshold relationships. Of 38,912 diagnostic factor proposals, 239 hit
the complete likelihood floor; all had exp(t0) below the provider's 0.05 bound.
Only 9.9% of joint proposals hit a complete floor. Resetting t0 alone removed
those floors but worsened the median joint likelihood by 341 log units.
Training-only conditional quadratics explain 78–90% of held-out residual
variance in the worst local directions. Deterministically repairing one
coordinate per participant recovered a median 286.6 joint log-likelihood units,
versus 217 for linear repairs. These repairs identify curvature; they are not
posterior proposals, and their diagnostic target selection used held-out data.

### Targeted experiments

One LBA fit (seed 927, four chains, 1000 warmup plus 4000 retained iterations)
was reused throughout. Each row below used two proposal repetitions and paid
760,000 factor likelihood rows. Fitting the maps used no new likelihood values.

| Representation | Proposal ESS, two repetitions | Conditional MCSE |
|---|---:|---:|
| Independent predictor coordinates; prior whitening only in the nullspace | 1.00 / 1.02 | Collapsed weights |
| Independent component sign symmetrization | 2.67 / 1.80 | Collapsed weights |
| One invertible quadratic shear per factor | 14.03 / 11.27 | 0.362 / 0.379 |
| Two triangular shear stages | 25.56 / 22.75 | 0.279 / 0.292 |
| Complete triangular shear sequence | 36.05 / 41.69 | 0.225 / 0.215 |
| Complete shears plus exact covariance integration | 160.39 / 154.90 | 0.131 / 0.133 |

Shears preserve residual variation and have unit Jacobian. Their order and
identity/linear/quadratic degree are selected using blocked folds inside the
fitting half. Analytic integration replaces each d(d+1)/2-dimensional covariance
by d exact conditional Huang–Wand auxiliary draws; all prior constants and
Jacobians are retained. This estimates the same evidence.

The consolidated collapsed map, with a user-seeded auxiliary stream and bounded
predictor selection, gave LBA ESS 129.54 and LNR ESS 125.90, but DDM25 fell from
1797.89 to 43.54. A conditional nullspace correction improved these to 227.18,
264.49 and 63.05 respectively. Thus this correction helps the race models but
does not replace DDM's full likelihood/hierarchy conditioning. Only the two
representations supported by these comparisons remain active.

### Automatic selection and final timings

The default fits the original conditional map and the collapsed/nullspace/shear
map on each chain's first quarter. The second quarter scores mean log joint density minus normalized Gaussian
log-proposal density: log Z plus forward KL. Because
both representations have the same Z, the scores are comparable. The winner
is refitted on the whole first half; the final half is reserved for the bridge.
No model labels, accuracy cutoffs or extra likelihood evaluations select it.
The score measures density fit, not guaranteed optimal bridge variance.

| Model | Conditional score | Collapsed score | Selected |
|---|---:|---:|---|
| DDM25 | 674.178 | 712.801 | Conditional |
| LNR | 8393.411 | 8391.591 | Collapsed |
| LBA | 8205.786 | 8184.608 | Collapsed |

DDM and LBA agree across all four chain validation windows. Three LNR windows
favor the collapsed map and one favors the conditional map; the pooled choice
is supported by the measured bridge improvement, not a unanimity rule.

Each final production kernel was timed once, sequentially, with eight cores,
one repetition and seed 20261006. It uses 8000 fitting and 8000 held-out/proposal
draws. Time includes selection, refitting and all bridge evaluations; compilation
and posterior sampling are excluded.

| Model | Bridge dimension | Seconds | Fit/select (s) | Evaluate (s) | Proposal ESS, old → new | Log-evidence MCSE | Added factor rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDM25 | 244 | 1.609 | 0.483 | 1.111 | 1797.89 → 1797.89 | 0.02970 | 600,000 |
| LNR | 273 | 4.567 | 3.264 | 1.285 | 43.21 → 264.49 | 0.09514 | 456,000 |
| LBA | 189 | 1.922 | 0.764 | 1.138 | 1.30 → 227.18 | 0.11676 | 456,000 |

Final log evidence is 669.5166847, 8371.7681700 and 8165.2554049 respectively.
Overlaps are 0.297985, 0.047957 and 0.059760. Every model averages 250 rows per
same-factor callback, with 100% of rows grouped. Physical callbacks are
2400/1824/1824; observation-row counts are 120,000,000/379,632,000/106,392,000.
These bridge ESS values are not parameter ESS. No MCMC mechanism changed.
Sampler hashes and parameter diagnostics match the preceding audit.

Posterior fits used DDM/LNR seed 20260924 and LBA seed 927. Initial timed fits
took 9.523/16.088/14.080 seconds. DDM and LNR were later repeated once to retain
their native state for further comparisons (8.799/16.062 seconds); all these
sampling costs are included below. Final bridge calls reused those states.

### Correctness, setup scaling and accounting

Independent normalized Gaussian/IW/IG identities validate both prior densities,
including the packed covariance and log-auxiliary Jacobians. Full-coordinate
finite differences validate the predictor, conditional nullspace and shear maps;
changing held-out rows does not change fitted maps. The final known-evidence
test gives 1.19970/1.20003 versus exact 1.2, MCSE 0.00161/0.00162. Analytic
Gaussian evidence, odd splits, additive constants, serial/parallel reproducibility
and actual callback counting also pass. These tests validate the implementation;
the real-model evidence values have no independent exact reference.

Naive wide sparse QR on a synthetic 100-by-100 crossed design with nine channels
took 86.09 seconds and 3.90 GB peak process memory. Bounded streaming selection
followed by QR of selected rows took 1.775 seconds and 290 MB, with the same
1791-dimensional predictor span and roundtrip error 3.5e-14. This measures setup
only; the final affine covariance still requires quadratic storage.

The renewed real-likelihood investigation paid 21,889,475 factor rows:
12,326,531 for five posterior fits, 466,944 for diagnostic interventions,
4,560,000 for the six two-repetition LBA variants, and 4,536,000 for the three
sets of one-repetition DDM/LNR/LBA comparisons. Cached validation scoring and
setup probes cost zero likelihood rows. Separate constant-likelihood oracle
probes and native checks are recorded separately in the archive.

Exact sources, configuration, seeds, source/library hashes, stage costs,
diagnostics and logs are stored in `build/warp-lba-20261006/evidence.rds`.
The previous audit remains in `build/warp-20261006/evidence.rds`. Temporary
libraries, objects, posterior contexts and experimental paths are removed;
the public API remains `bridge_sampling(fit, cores = 8)`.

## Bridge implementation profile (2026-10-06)

This follow-up changes computation, not the bridge target, polynomial candidates,
folds, representation score, proposal count or likelihood budget. The same
posterior draws were regenerated once per model using the preceding settings;
DDM/LNR hashes match `8c7c3aebd18c5142` / `970347d2548117df`, and LBA again pays
3,400,679 sampling rows. Subsequent bridge comparisons reuse those fits.

Stage timers and native stack sampling identified repeated tall polynomial QR
fits as the main overhead: LNR spent 2.87 seconds in shear fitting alone.
Each factor's complete polynomial feature matrix is now QR-compressed once per
training fold. Candidate predictor/response subsets and validation residuals
use the compact factors; no Gram matrices or normal equations are introduced.
Numerically dependent polynomial columns use Eigen's standard rank-revealing QR
rather than the previous solver's effectively zero-pivot cutoff. Independent
full-rank, rank-deficient, underdetermined and one-row probes agree with tall
rank-revealing regressions within 6e-14 relative validation error. This deliberately
fixes unstable fits to numerical null directions in the previous implementation.

Additional measured changes average coefficients before the linear anchor map,
share the model-only predictor basis between selection and refitting, reconstruct
coefficients from the existing nullspace basis instead of repeating sparse QR,
traverse power transformations in column order, and pre-permute the conditional
precision pattern once. Fixed row blocks preserve the matrix-product arithmetic
across core counts. No runtime profiling hooks or additional density checks remain.

Three paired before/after comparisons alternate execution order, run sequentially
on eight cores, and use bridge seed 20261006. Median seconds include selection,
refitting and evaluation but exclude posterior generation and compilation:

| Model | Total before → after | Selection before → after | Refit before → after | Evaluation before → after | Time reduction |
|---|---:|---:|---:|---:|---:|
| DDM25 | 1.616 → 1.429 | 0.295 → 0.156 | 0.204 → 0.184 | 1.106 → 1.082 | 11.6% |
| LNR | 4.823 → 1.802 | 1.330 → 0.405 | 2.180 → 0.211 | 1.287 → 1.177 | 62.6% |
| LBA | 1.813 → 1.139 | 0.351 → 0.158 | 0.531 → 0.107 | 0.908 → 0.862 | 37.2% |

Component medians need not sum exactly to the median total. Solver time is about
0.006 seconds. Selection is now 10.9%, 22.5% and 13.9% of the respective totals.
All transformation fitting, including selection, is 0.340/0.616/0.265 seconds.
Shear fitting falls from 0.109/2.871/0.573 to 0.009/0.131/0.035 seconds.
The DDM conditional encoding stage falls from 0.066 to 0.051 seconds; LNR/LBA
predictor encoding approximately halves.

The final separate detailed profile spends 0.933/0.930/0.662 seconds in likelihood
mapping and evaluation, and 0.080/0.148/0.090 seconds decoding conditional
coordinates. Power and shear decoding together take at most 0.023 seconds.
The main remaining fitting cost is the conditional guide's weighted regression,
particularly LNR's 0.177-second audition. The native evaluator already uses
reusable scratch and dynamically scheduled same-factor batches; its scheduling
was not changed without evidence of a bottleneck.

One-core calls take 9.723/11.498/6.926 seconds, versus the eight-core medians
1.429/1.802/1.139 (6.80x/6.38x/6.08x). Eight-core process CPU time averages
7.32/6.89/6.93 cores over these calls, including scheduling overhead. Serial and
parallel log evidence, ESS and MCSE are bit-identical. Relative to the initial
implementation, log-evidence differences are 0/3.7e-8/1.2e-8; proposal ESS remains
1797.892/264.492/227.179 and MCSE 0.02970/0.09514/0.11676. Choices remain
conditional/collapsed/collapsed. Each call still pays 600,000/456,000/456,000
factor rows, 2400/1824/1824 physical callbacks, mean batch 250, all rows grouped.

The two focused native bridge tests pass, covering exact-evidence/density,
inverse/Jacobian, held-out separation, parallel reproducibility and accounting
boundaries. The fixed-block change resolves a test failure caused by
core-dependent floating-point product grouping, not held-out training leakage.
This investigation pays 28,095,605 real-model factor rows: 7,863,605 for posterior
fits; 3,600,000 for a native DDM profile; 7,560,000 for five three-model comparison
sets; and 9,072,000 for the three paired timing rounds. Cached fitting profiles
pay zero rows; separate mathematical probes/tests are recorded separately.
Sources, profiles, configurations, results and installation details are retained
in `build/bridge-profile-20261006/evidence.rds`; temporary builds are removed.


## Likelihood blocks: focused correctness check (2026-10-06)

`tests/native/likelihood_blocks.cpp` uses two task factors per participant with
one correlated Huang--Wand covariance. Independent Gaussian posterior starts
(seed 81233) and hierarchical posterior starts by prior rejection (seed 71445)
exercise conditional/collapsed qPCN, slice, independence and population discovery.
Across 4,096 starts, the largest tested moment change is 2.22074 estimated
standard errors; the transitions use 365,328 likelihood rows (excluding the
analytic/rejection construction of independent test starts). Own-factor call
counts, sequential task commits and predictor/likelihood caches agree.
Serial/eight-core callbacks and bridge evaluation preserve selected column order.
Guide construction uses 28 rows for task widths 2, 1 and 3, matching
`2 * (2^2 + 1^2 + 3^2)` and the analytic gradients/precisions.

`tests/api.R` additionally checks prior and reporting parity, the shared
covariance, and exact uninterrupted/resumed draws. Its two-chain, 40-draw task
fit (seed 203, 24 warm-up iterations, no population construction) uses 2,992
factor rows and 2,956 physical callbacks. The bridge smoke call adds 720 rows.
These are correctness probes, not an ESS or speed comparison. Existing native
sampler and coefficient-model tests also pass. Temporary build products were
removed after installation; the tests retain their full configuration.


## Likelihood-block stationarity audit (2026-10-06)

The preceding 2.22074-SE maximum was the change in log population variance for
coefficient 2 during population discovery. Its paired mean change was 0.0493352
and its estimated SE was 0.0222156. That SE treated all members of a single
interacting ensemble as independent before/after pairs; this is not justified
across both alternating halves. The local-kernel pairs are independent and their
largest discrepancy remains 2.08202 SE across 69 comparisons.

The permanent test now runs 64 independent discovery ensembles of 64 members
and estimates uncertainty between ensemble-average changes. It uses the same
4,096 independent posterior starts, without resampling until a test passes.
The largest discovery discrepancy is 2.65136 SE across 13 moment comparisons
(approximate two-sided t/Bonferroni p=0.132); total transition rows are 366,316.
This corrects test uncertainty, not the sampling transition. No production
sampler code was changed by this audit.

An additional native probe covers five coefficients in noncontiguous blocks of
sizes 2 and 3; correlated task likelihoods; two guide charts; fixed contributions
and offsets; and one participant without an informative second-task factor.
It tests qPCN, slice dimensions 1–3 and independence from 8,192 exact conditional
Gaussian posterior starts, plus 4,096 independent Huang--Wand posterior starts
by prior rejection. Maximum paired changes are 3.15099 SE over 300 Gaussian
moment comparisons and 3.29270 over 375 collapsed comparisons. A conservative
675-comparison t/Bonferroni p is approximately 0.675; no assumption of independent
comparisons is made. The worst collapsed change is 0.0204443 (SE 0.00620899,
posterior feature SD 0.420738). Serial/parallel Gaussian results match bitwise;
cache reconstruction, own-factor row accounting, and missing-factor isolation
pass. This probe pays 1,376,519 transition rows, 288,156 rejection/setup rows and
49,152 Gaussian initialization rows: 1,713,827 total.

Independent R algebra verifies full-versus-conditional Student density ratios
in 42 cases (maximum difference 1.42e-14) and qPCN forward/reverse corrections
in 120 cases (1.73e-14). These algebra checks do not execute the C++ functions;
the native posterior-start probes exercise the production implementation.
Uneven/reordered block reporting matches the unpartitioned model exactly for
all selections/scales. Existing transition/covariance, coefficient-model and
R API checks also pass. Finite moment tests support the tested transitions;
they do not establish correctness for every model or adaptive schedule.

The uncertainty correction follows the need to calibrate Monte Carlo tests
against their actual sampling scheme (Gandy and Scott, 2020,
https://arxiv.org/abs/2001.06465). Current calibration literature also emphasizes
that tested quantities determine sensitivity (Modrak et al., 2025,
https://doi.org/10.1214/23-BA1404). Neither source's exact test is claimed here:
these are approximate studentized mean tests with conservative multiplicity
control, supplemented by exact algebra and cache checks. Compact sources,
configuration and results: `build/likelihood-block-audit-20261006/evidence.tar.gz`.

## Population-mean hypotheses (2026-10-06)

`Rscript tests/hypothesis.R` tests the Savage--Dickey postprocessor independently
of sampler convergence. With 20,000 known Gaussian posterior draws, BF01 is
1.38881 (analytic 1.38881); a regular nonlinear contrast gives 1.45370;
a correlated contrast gives 1.45964 (analytic 1.45420); a natural-scale mean gives
1.41301; and a formula-marginalized contrast gives 0.77858 (analytic 0.79425).
Gaussian posterior fixtures use deterministic quantiles or seeds 44/46; simulated
prior ordinates use seed 20261006. These checks exercise density estimation,
mapping and prior dependence, not posterior exploration on DDM/LNR/LBA.

Native conditional Gaussian log ordinates agree with independent dense R algebra
to 4.4e-16 for common and varying participant maps. With 10,000 independent
Huang--Wand prior draws (seed 45), the no-data BF01 is 1.02104 with MCSE 0.01856
(1.13 standard errors from one). Control-flow, scaling, singular-null and large
offset regressions pass. Existing R API sampling/continuation checks also pass.
Hypothesis calculations consume zero likelihood rows/callbacks; same-site batch
size is inapplicable. The largest density-estimation error in these fixtures is
4.67%; they do not establish accuracy for arbitrary functions or sparse tails.

## BYOM versus EMC2 joint_move, 2026-10-12

Six sequential fresh runs used eight cores, four chains and single-threaded BLAS.
BYOM used the current working tree based on `ecceabe`, 1,000 warm-up and 4,000
retained iterations per chain with its default online adaptation. EMC2 used
`joint_move` at `d0b6cf0b`, four concurrent chains with two cores each and 1,000
retained iterations per chain. Its requested stages were 50 preburn, 450 burn,
500 adapt and 1,000 sample, with 100-iteration windows and min_unique 150.
The resulting EMC2 objects contain 600 adapt-tagged draws. All work was charged.
Seeds were 20260924 for DDM25/LNR and 927 for LBA. No starts or proposals were reused.

DDM25 and LNR use the existing compiled fixture likelihood on both samplers,
preserving DDM's floor and LNR's 1% contamination. A temporary EMC2 likelihood
adapter connects these callbacks to its unchanged native sampler. Both LBA runs
use joint_move's compiled LikelihoodContext, including its mapping, on the same
19 participants, 15,818 Forstmann trials, 1/60-second RT rounding and 4,433
compressed trials. This compares samplers using a shared evaluator; it does not
time the older EMC2-BYOM mapping implementation. Gaussian/Huang--Wand priors
match in every case. Crossed DDM is excluded because EMC2 lacks that hierarchy.

Timing includes initialization, construction, warm-up and production, excluding
compilation, model setup, parity and diagnostics. Counts include finite
differences, rejected proposals, incumbent reevaluations and joint moves.
ESS is posterior 1.7.0 rank bulk ESS; Rhat is rank-normalized split/folded Rhat.
The common coordinate families are population means, SDs, correlations and
complete participant coefficients, with 244/351/225 coordinates for DDM25/LNR/LBA.

| Model | Sampler | Seconds | Likelihood rows | Min ESS | Median ESS | Max Rhat | Min ESS/second | Min ESS/million rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| DDM25 | BYOM | 8.510 | 2,208,571 | 541.548 | 4,444.999 | 1.009945 | 63.637 | 245.203 |
| DDM25 | EMC2 joint_move | 41.074 | 20,997,980 | 123.824 | 959.975 | 1.039852 | 3.015 | 5.897 |
| LNR | BYOM | 14.788 | 2,254,355 | 217.662 | 2,441.437 | 1.022623 | 14.719 | 96.552 |
| LNR | EMC2 joint_move | 54.191 | 22,908,369 | 20.491 | 747.462 | 1.159346 | 0.378 | 0.894 |
| LBA | BYOM | 22.423 | 3,257,617 | 38.359 | 266.389 | 1.076291 | 1.711 | 11.775 |
| LBA | EMC2 joint_move | 47.301 | 21,275,080 | 31.632 | 370.347 | 1.088889 | 0.669 | 1.487 |

BYOM's minimum ESS/second is 21.1, 38.9 and 2.56 times EMC2's; minimum ESS/row
is 41.6, 107.9 and 7.92 times higher. DDM25 passes the declared thresholds for
both methods; LNR passes for BYOM only; LBA passes for neither. LNR's weakest
coordinate for both is the population SD of t0_Eaccuracy. LBA's weakest
coordinates are participant B for na1t (BYOM) and zk1t (EMC2). LBA correlation
ESS is higher for EMC2 (204.8 versus 134.4), although BYOM's ESS/second remains
higher in that family (5.99 versus 4.33).

| Model/sampler | Pre-production rows | Production rows | Callbacks | Rows/callback | Grouped rows | Summed callback seconds |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 BYOM | 724,640 | 1,483,931 | 1,853,116 | 1.192 | 17.51% | 28.326 |
| DDM25 EMC2 | 16,428,980 | 4,569,000 | 2,771,026 | 7.578 | 87.81% | 268.122 |
| LNR BYOM | 1,088,246 | 1,166,109 | 1,538,644 | 1.465 | 34.74% | 27.780 |
| LNR EMC2 | 16,331,369 | 6,577,000 | 3,321,732 | 6.897 | 86.20% | 356.033 |
| LBA BYOM | 1,223,225 | 2,034,392 | 1,905,976 | 1.709 | 45.42% | 47.951 |
| LBA EMC2 | 13,666,080 | 7,609,000 | 2,348,996 | 9.057 | 89.71% | 317.082 |

Sampling paid 72,901,972 participant likelihood rows. Fixture checks paid another
2,712 rows, including the setup probe; these are outside the sampling table.
EMC2 counters run only in a temporary build. No production sampler code changed.
The [evidence artifact](../build/joint-move-20261012/evidence.rds) retains scripts,
instrumentation, source snapshots/hashes, logs, stage costs and every coordinate's
diagnostics. Flat results are in [summary.csv](../build/joint-move-20261012/summary.csv),
[families.csv](../build/joint-move-20261012/families.csv) and
[coordinates.csv](../build/joint-move-20261012/coordinates.csv).

## Windowed adaptation and chain execution (2026-10-13)

The baseline was committed as `e9f64c8` before experimentation. The retained
change holds all tuning fixed during each production learning window. Native
chains execute independently until its boundary; the shared pool still permits
parallel work within chains. Acceptance-scale tuning then uses one window mean
with gain `3 * (completed_windows + 1)^(-0.6)`. Warm-up retains per-sweep tuning.
Guide fitting, mechanism selection and coordinate allocation keep their existing
estimators, now alongside the window-level scale updates. No new public options
or experimental alternatives remain.

All empirical runs used four chains, eight cores, 1,000 warm-up and 4,000 retained
sweeps unless explicitly varied below. Timing excludes setup, compilation and
postprocessing. Every fit starts afresh and charges construction, warm-up,
refitting and rejected proposals. Seeds are 20260924, except LBA uses 927.
Likelihoods and priors match the preceding comparison. DDM100 extends the same
DDM data and site order to 100 participants. The larger crossed fixture uses the
existing simulator and priors with 32 participants, 20 items, eight trials per
condition and data seed 20260905. Its 640 factors contain 10,240 observations.

| Model | Seconds, baseline → windowed | Likelihood rows, baseline → windowed | Min bulk ESS, baseline → windowed | Max Rhat, baseline → windowed |
|---|---:|---:|---:|---:|
| DDM25 | 8.570 → 8.303 | 2,208,571 → 2,209,868 | 541.5 → 457.9 | 1.0099 → 1.0065 |
| LNR | 15.062 → 14.535 | 2,254,355 → 2,257,168 | 217.7 → 178.4 | 1.0226 → 1.0158 |
| LBA | 22.147 → 22.271 | 3,257,617 → 3,308,985 | 38.4 → 66.8 | 1.0763 → 1.0495 |
| Crossed 8 × 5 | 6.460 → 6.302 | 6,258,883 → 6,263,824 | 736.1 → 706.9 | 1.0088 → 1.0066 |
| DDM100 | 31.263 → 30.486 | 8,688,446 → 8,661,782 | 232.4 → 253.9 | 1.0185 → 1.0152 |
| Crossed 32 × 20 | 56.698 → 53.987 | 96,716,276 → 96,657,412 | 332.5 → 386.3 | 1.0214 → 1.0133 |

Minimum ESS per likelihood row changes by −15.5%, −18.1%, +71.3%, −4.0%, +9.6%
and +16.2%, respectively. Median ESS per row changes by −2.8%, −1.2%, +22.0%,
−0.7%, +0.2% and −5.4%. Timing improves by 2–5% except LBA, which takes 0.6%
longer. Average CPU engagement rises from 5.95 to 6.20 cores on the larger crossed
case and from 5.72 to 5.82 on DDM100. Removing synchronization does not make
likelihood and small-matrix work disappear.

The retained configuration's costs are below. Pre-production includes
initialization, construction and warm-up. Callback seconds sum overlapping
worker calls and therefore exceed wall time. Same-factor batching remains
essentially unchanged from baseline; complete stage counters for both are saved.

| Model | Pre-production / production rows | Physical callbacks | Rows per same-factor call | Rows in batches >1 | Callback seconds |
|---|---:|---:|---:|---:|---:|
| DDM25 | 724,640 / 1,485,228 | 1,854,413 | 1.192 | 17.5% | 27.82 |
| LNR | 1,088,246 / 1,168,922 | 1,541,457 | 1.464 | 34.7% | 27.74 |
| LBA | 1,223,225 / 2,085,760 | 1,936,970 | 1.708 | 45.4% | 48.81 |
| Crossed 8 × 5 | 2,196,776 / 4,067,048 | 5,078,497 | 1.233 | 20.7% | 7.69 |
| DDM100 | 2,766,476 / 5,895,306 | 7,317,215 | 1.184 | 17.0% | 108.49 |
| Crossed 32 × 20 | 31,369,120 / 65,288,292 | 81,034,470 | 1.193 | 17.7% | 123.77 |

The primary LNR result has material family losses: minimum mean, scale and
correlation ESS per row falls 32%, 18% and 45%. The twelve correlations involving
`t0_Eaccuracy` have median ratio 0.57; this is not a single isolated minimum.
A paired repeat at seed 20260925 gives minimum ESS 161.1 → 172.6, essentially
unchanged overall median ESS, and ratio 0.96 for those twelve correlations.
The paired LBA repeat at seed 928 gives minimum ESS 23.7 → 25.4, median ESS per
row +16%, and Rhat 1.1177 → 1.1098. Thus the strong first LBA gain is not a
repeatable convergence claim. LBA still fails the ESS >100 criterion.
DDM100's correlation-family minimum falls 23%; larger-crossed participant-scale
minimum falls 20%, while its participant-effect minimum falls 6%.

Retention is based on preserved median efficiency across the suite, the LBA and
scaling gains, and removing per-sweep shared feedback. It is not based on every
coordinate improving. The LNR covariance loss remains a development concern;
the paired repeat weakens evidence for a systematic large loss without erasing
the first result. Full coordinate and family diagnostics are retained below.

| Alternative | Trials and observed result |
|---|---|
| Frozen production | Warm-up-only freezing, 500–2,000 extra posterior adaptation sweeps, independent method choices, and holding a shared method for 64 sweeps. Total warm-up/adaptation/retention stayed at 5,000. LBA minimum ESS was about 9–22; LNR commonly lost half its minimum ESS. Extra adaptation did not rescue these implementations. |
| Held-group guide updates | Alternating active/held chain groups with 16, 64 and 128-sweep blocks, plus an extra adaptation trial. This preserves the product target for fixed warm-up settings, but LBA minimum ESS was about 8–11 and LNR median ESS per row fell 80–90%. Held states were retained in their actual chronological positions. |
| Guide gates and allocation smoothing | Diminishing-probability guide installation, decreasing-gain mechanism/coordinate smoothing, longer smoothing memory, and freezing each guide separately. These generally worsened LBA or LNR. Both passive and refreshed independence guides contributed. |
| Window scale learning | Gains 1, 3 and 5, and summed original per-sweep gains with a rare-method exposure cap. Gain 3 gave the strongest combined result. The exposure cap improved LBA but substantially reduced LNR's nondecision-time correlations. |
| Chain-local scale learning | Persistent scales and pooling in log/logit coordinates at window boundaries. Persistent scales preserved LNR minimum ESS but produced poor LBA threshold/nondecision-time exploration. Pooling traded that failure for other family losses. |
| Acceptance-probability learning | Used complete corrected MH/HMC probabilities instead of accept/reject indicators, with several gains and chain-local variants. Some LBA/LNR configurations improved, but the gain-3 version reduced DDM25 minimum ESS to 373 and crossed participant-effect minimum ESS to 516, versus baseline 542 and 901. It was removed. |
| Eight shorter chains | Same retained draw count with eight chains and 2,000 retained sweeps. Extra warm-up cost and poorer per-chain exploration outweighed concurrency gains. |

The architectural comparison follows adaptive increasingly rare MCMC, including
[Hofstadler et al.](https://arxiv.org/abs/2402.12122) and the
[2026 contraction-based bounds](https://arxiv.org/html/2606.30018v1).
These results require mixing or contraction assumptions not established for
BYOM's arbitrary value-only likelihoods. Fixed tuning within windows does not
supply those missing conditions. The exact held-group experiment follows the
conditional ensemble construction of [Nishihara et al.](https://www.jmlr.org/papers/volume15/nishihara14a/nishihara14a.pdf);
BYOM's quadratic refits additionally spend finite-difference likelihood rows,
which were charged. [PATT](https://proceedings.mlr.press/v235/schar24a.html) motivates
the finite-adaptation comparison. The acceptance-probability trial borrows the
tuning statistic used in [Hoffman and Gelman](https://www.jmlr.org/papers/v15/hoffman14a.html),
not its gradient oracle, NUTS trajectories or convergence claims.

A full-driver accuracy probe used the existing two-effect Gaussian/Huang–Wand
target with an independently integrated scale marginal. It compared three scale
CDFs and five standardized-effect moments, using 900 warm-up and 4,096 retained
sweeps, four chains and seed 20261013. Ensemble-average batch means account for
shared adaptation when estimating Monte Carlo error. Across eight quantities,
the largest discrepancy was 2.51 estimated standard errors for windowed sampling
and 1.89 for baseline; the respective costs were 124,847 and 124,822 likelihood
rows. This small probe did not expose a target discrepancy and does not prove
accuracy for the empirical models or all adaptive configurations.

The cleaned code reproduces the selected LNR draw hash and likelihood count
exactly. Existing native sampler/continuation, independent-likelihood-block and
R API checks pass. The interruption test now targets a completed production
window rather than a sweep that the new scheduler need not visit.
The remaining production changes add no density approximation or hot-path
validation. Checkpoint version 6 saves partial window tuning; old formats are
rejected at loading.

Compact experiment configurations, per-coordinate diagnostics, costs, timing,
source patches and fixture provenance are in
[the evidence archive](../build/adaptation-20261012/evidence.tar.gz).
[Summary](../build/adaptation-20261012/summary.csv) and
[family results](../build/adaptation-20261012/families.csv) include unsuccessful trials.
Recorded fits and the analytic probes spent 434,834,598 likelihood rows;
scaling-fixture reference generation spent a further 17,760 rows.


## Exact guide refresh and a separate adaptation phase (2026-10-13)

No sampler changes were retained. The candidates below remove feedback from
retained states or include it in an explicit auxiliary target, but none preserved
performance across the suite. The comparison uses `8080280`, four reported
chains, eight cores, and the same seeds and models as the preceding experiment.
Warm-up, discarded adaptation and retained sampling total at most 5,000 sweeps
per reported chain. Additional pilot chains are charged in full. Fits ran
sequentially; likelihood construction, probes, refits and rejected proposals are
included in every row count.

Three constructions were implemented and tuned.

- A finite adaptation phase stores guides together with their calibrated scales,
  method probabilities and coordinate weights. Sampling selects configurations
  independently of retained states. Trials varied adaptation from 500 to 2,000
  sweeps, bank size, refresh frequency, method resampling and HMC scale. A
  responsibility-weighted reversible mixture proposal was also tried. The final
  bank implementation prepares every independence chart that can be selected and
  pairs each guide with the scales learned while using it.
- Autonomous pilot chains use fixed kernels after warm-up. Main-chain guides are
  reconstructed from a bounded recent pilot history and immutable warm-up data.
  Main chains never teach the pilots. This defines an augmented target consisting
  of the main posterior and the stationary law of the pilot path. Fixed-pilot
  trials used two pilots and two update frequencies. Separate adaptive-pilot
  trials used two or four pilots, but independence from the main chains alone
  does not supply an ergodicity result for those pilots.
- Gaussian auxiliary anchors permit guides to depend on the current chain through
  a Gibbs update. For factor predictors `eta_f`, the joint target is
  `pi(X) * product_f Normal(Z_f; eta_f(X), V_f)`. Draw anchors conditional on the
  current predictors, then update the chain conditional on those anchors. Every
  predictor-changing likelihood calculation includes the Gaussian factor.
  Guides depend only on the anchors and frozen warm-up information. The metric
  uses the final 256 warm-up sweeps. Trials used covariance multipliers 4 and 16,
  anchor intervals 16 and 64, and guide fitting at either the noisy anchor or its
  Gaussian conditional mean. A final variant preserves the separate independence
  chart bank. Refitting spends `2*q*q + 2` likelihood rows per factor and chain,
  where `q` is its active predictor dimension.

The stability-based adaptation trial compared the last four completed windows
with the preceding four. It monitored guide prediction loss, square roots of
method probabilities, and square roots of coordinate probabilities. Each squared
mean change was divided by its estimated between-window uncertainty; all three
scores had to be at most 4 at two consecutive checks. LNR stopped after 1,376
adaptation sweeps; LBA reached the 1,500-sweep cap, with scores 12.44, 4.72 and
1.25. This measures stability of tuning, not posterior convergence. The resulting
LNR minimum ESS was 139 and maximum Rhat 1.031; LBA gave 7.8 and 1.468.

Selected LBA results are below. The frozen-bank row uses 2,000 adaptation and
2,000 retained sweeps. The calibrated anchor row uses 500 adaptation and 3,500
retained sweeps; other rows use 1,000 warm-up and 4,000 retained sweeps. Its
calibration learns scales, methods and coordinates under the actual augmented
kernel, then freezes them. No production history enters these updates.

| Construction | Seconds | Likelihood rows | Min bulk ESS | Max Rhat | Rows per same-factor call | Rows in batches >1 |
|---|---:|---:|---:|---:|---:|---:|
| Current sampler | 22.056 | 3,308,985 | 66.8 | 1.0495 | 1.708 | 45.4% |
| Frozen bank, late adaptation | 21.702 | 3,368,214 | 23.0 | 1.1395 | 1.750 | 47.2% |
| Two fixed pilots, frequent refresh | 26.424 | 4,428,901 | 17.5 | 1.1554 | 1.608 | 41.8% |
| Auxiliary anchors, multiplier 4, interval 16 | 27.396 | 6,636,033 | 15.0 | 1.2144 | 2.765 | 68.2% |
| Calibrated anchors, separate independence charts | 21.415 | 3,929,420 | 10.6 | 1.2828 | 1.987 | 53.7% |

Comparable HMC squared movement did not imply comparable exploration. For
example, the denoised multiplier-16 anchor trial had total-log-likelihood ESS 388
but individual minimum ESS 10.6. Conditional movement within a held anchor can
remain useful while movement between conditional means is slow. Preserving the
separate independence charts did not resolve this in the final trials.

The corrected frozen bank was also tested across all six benchmarks, with 500
adaptation and 3,500 retained sweeps. Minimum ESS per total likelihood row fell
throughout this comparison.

| Model | Likelihood rows | Min bulk ESS | Max Rhat | Change in minimum ESS per row |
|---|---:|---:|---:|---:|
| DDM25 | 2,273,832 | 416.9 | 1.0193 | -11.5% |
| LNR | 2,318,252 | 124.5 | 1.0268 | -32.1% |
| LBA | 3,378,270 | 14.5 | 1.2105 | -78.8% |
| Crossed 8 x 5 | 6,486,636 | 525.9 | 1.0184 | -28.2% |
| DDM100 | 8,959,092 | 139.0 | 1.0180 | -47.1% |
| Crossed 32 x 20 | 96,424,108 | 159.1 | 1.0321 | -58.7% |

Analytic Gaussian/Huang-Wand probes compared three scale CDFs and five
standardized-effect moments with independent integration. Maximum discrepancies
were 2.85 estimated ensemble-batch standard errors for the stable bank, 2.24 for
fixed pilots, 1.66 for anchors, and 2.10 for calibrated anchors with separate
independence charts. These probes did not expose a target error. The empirical
mixing losses remain the reason for removing the candidates.

The auxiliary construction follows the joint-density principle in
[GIST](https://arxiv.org/abs/2404.15253) and
[Titsias and Papaspiliopoulos](https://arxiv.org/abs/1610.09641), without assuming
their gradient oracle. The reversible mixture and one-way pilot comparisons use
[Tran, Pitt and Kohn](https://arxiv.org/abs/1305.2634). Finite adaptation is also
consistent with the fixed-tuning comparison in
[PATT](https://proceedings.mlr.press/v235/schar24a.html). These constructions
establish invariant targets for the stated transitions; the unchanged default
still lacks a general convergence argument for its continued adaptation.

Scripts, source patches, exact configurations, fixture provenance, draw hashes,
per-coordinate diagnostics and all stage/callback counters are retained in
[the evidence archive](../build/exogenous-20261013/evidence.tar.gz).
[Summary](../build/exogenous-20261013/summary.csv) and
[family results](../build/exogenous-20261013/families.csv) include every empirical
trial. No posterior draw arrays or experimental binaries are retained. The 38 empirical
fits and four analytic probes spent 239,105,481 likelihood rows. Only the
calibrated bank was evaluated across all six benchmarks; the anchor trials cover
LBA and the analytic target.

## Local slopes, nonlinear geometry and frozen sampling (2026-10-13)

Only the finite-difference slope correction is retained. The quadratic guide
previously removed gradient components whenever the estimated negative Hessian
had nonpositive curvature. Projecting curvature to a positive semidefinite
matrix need not change the local slope. The guide now keeps that slope; adding
the Gaussian prior still gives a proper conditional reference. The existing
native guide test checks negative and flat curvature, the resulting conditional
mean, and the collapsed value and scale gradient. It passes. Likelihood
corrections, the sampler API and the windowed adaptation schedule are unchanged.

The isolated correction used 1,000 warm-up and 4,000 retained sweeps, four chains
and eight cores. LBA used seed 927; DDM25 and LNR used 20260924. These are separate
runs, with construction and all sampling evaluations charged.

| Model and mode | Likelihood rows | Seconds | Min bulk ESS | Max Rhat |
|---|---:|---:|---:|---:|
| LBA, original online | 3,308,985 | 22.056 | 66.8 | 1.0495 |
| LBA, corrected online | 3,450,882 | 23.084 | 81.3 | 1.0614 |
| LBA, corrected frozen | 3,329,328 | 20.206 | 46.7 | 1.0741 |
| DDM25, corrected frozen | 2,278,765 | 7.837 | 354.6 | 1.0147 |
| LNR, corrected frozen | 2,330,622 | 13.930 | 79.6 | 1.0439 |

Holding the population mean and covariance fixed exposed an LBA participant
ridge. The conditional probe spent 1,275,264 additional rows and gave minimum
ESS 24.3 for `bd6t` drift/scaling parameters. In contrast, `kd6t` threshold and
nondecision-time ESS rose above 1,200. Local curvature and coupling to the
hierarchy therefore require different improvements. Its paid initialization is
counted separately; this was a conditional diagnostic, not a from-scratch fit.

Trials added triangular nonlinear maps and conditional Student references to
slice updates. A fixed-coefficient map, refreshed during 1,000 discarded sweeps,
gave LBA minimum ESS 217.1 and Rhat 1.0228. Adding hierarchy-conditioned regression
gave ESS 103.7 and Rhat 1.0398. Dynamic whitening, affine-only maps, mixed maps,
slice dimensions, guide refreshes, phase length and controller allocation were
also tested. The selected conditional-map candidate used only Metropolis,
full-dimensional mapped slice and batched independence during adaptation.
Production froze all tuning. Maps refreshed every 250 discarded sweeps; stopping
required stable allocation estimates in consecutive complete windows after a
map refit. The following six-model comparison uses the same baseline as above.

| Model | Adapt / retained sweeps | Likelihood rows | Min ESS | Max Rhat | Min / median ESS per row relative to baseline |
|---|---:|---:|---:|---:|---:|
| DDM25 | 732 / 3,500 | 2,406,396 | 435.9 | 1.0094 | 0.874 / 0.749 |
| LNR | 498 / 3,500 | 2,349,292 | 89.0 | 1.0583 | 0.479 / 0.765 |
| LBA | 1,000 / 3,000 | 3,078,044 | 103.7 | 1.0398 | 1.670 / 1.769 |
| Crossed 8 x 5 | 744 / 3,000 | 6,419,109 | 245.4 | 1.0227 | 0.339 / 0.697 |
| DDM100 | 488 / 3,000 | 8,504,761 | 210.2 | 1.0301 | 0.843 / 0.753 |
| Crossed 32 x 20 | 1,000 / 3,000 | 99,659,040 | 376.3 | 1.0140 | 0.945 / 0.770 |

All rows include 1,000 warm-up sweeps. Medians include every declared diagnostic.
Discarded training explains much of the broad median loss, but LNR additionally
lost exploration of `t0_Eaccuracy` covariances, and the small crossed model lost
participant `log_sv` exploration. LNR slice usage fell from 19.9% to 4.3% while
independence consumed 24.5% of local likelihood rows, up from 6.1%. Preserving the
warm-up controller and intermediate slice dimensions did not resolve the suite:
DDM25, LNR, LBA and crossed minimum ESS were 249.5, 123.7, 31.4 and 385.4.
Their maximum Rhats were 1.0131, 1.0205, 1.0904 and 1.0110. None of the nonlinear
map, discarded-phase, stopping or API changes is retained.

The curved conditional probe and Gaussian/Huang-Wand probe had maximum errors
2.20 and 1.47 ensemble-batch standard errors. They used 21,009 and 138,890 rows.
The geometry follows the sample-trained transport principle of
[Parno and Marzouk](https://arxiv.org/abs/1412.5492); its training needs samples,
not likelihood derivatives. The fixed-map transitions use density evaluations
and the change-of-variables correction. [PATT](https://proceedings.mlr.press/v235/schar24a.html)
supplies the parallel shared-transformation comparison; these trials used
nonlinear maps and ended learning before retaining draws.

Configurations, per-coordinate diagnostics, stage and mechanism costs, source
patches and immutable fixtures are in
[the evidence archive](../build/lba-geometry-20261013/evidence.tar.gz).
[Summary](../build/lba-geometry-20261013/summary.csv) and
[family results](../build/lba-geometry-20261013/families.csv) include all empirical
trials. The 79 empirical fits, one initialization prefix and two analytic probes
spent 338,202,646 likelihood rows. The final LBA rerun reproduced the earlier
conditional-map draw hash after cleanup; both actual runs are charged.


## Full-block conditional transport across the suite (2026-10-13)

This tests the exact `refresh6-fullslice-lba` configuration rather than the
automatic mixture above. Each model uses four chains, eight cores, 1,000 warm-up,
1,000 discarded adaptation and 3,000 retained sweeps. The stable-coordinate
nonlinear map has a population-conditioned Student reference and is rebuilt at
adaptation sweeps 250, 500 and 750. Full-block slice is forced after warm-up;
quadratic guides freeze after warm-up, and all tuning freezes before retention.
There is no automatic stopping or mechanism selection after warm-up.

The restored LBA run reproduces the earlier draw hash and likelihood count
exactly. Crossed models use each term's own dimension, seven for participants
and two for items. Production counters confirm full-block slice exclusively
for every term. Fits ran sequentially from scratch. Baselines are the recorded
`8080280` online runs with 1,000 warm-up and 4,000 retained sweeps.

| Model | Seconds | Likelihood rows | Min / median bulk ESS | Max Rhat | Min / median ESS per row ratio | Min ESS per second ratio | Rows per callback / grouped fraction |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDM25 | 11.144 | 3,601,119 | 278.8 / 908.9 | 1.0163 | 0.374 / 0.129 | 0.454 | 1.105 / 10.2% |
| DDM100 | 42.249 | 14,390,950 | 125.7 / 743.1 | 1.0362 | 0.298 / 0.089 | 0.357 | 1.095 / 9.5% |
| LNR | 17.533 | 3,162,016 | 105.0 / 637.0 | 1.0356 | 0.420 / 0.188 | 0.522 | 1.292 / 24.6% |
| LBA | 20.626 | 2,996,053 | 195.9 / 1044.3 | 1.0253 | 3.240 / 3.153 | 3.137 | 1.375 / 29.4% |
| Crossed 8 x 5 | 6.344 | 10,105,871 | 271.3 / 704.4 | 1.0299 | 0.238 / 0.157 | 0.381 | 1.128 / 12.4% |
| Crossed 32 x 20 | 47.618 | 120,177,840 | 206.8 / 2731.9 | 1.0298 | 0.431 / 0.348 | 0.607 | 1.133 / 12.8% |

Ratios use the same baseline diagnostic families and charge every likelihood
row, including construction, adaptation and rejected slice proposals. Timing
ratios use recorded baseline times; the baseline was not rerun. Every model has
minimum ESS above 100 and maximum Rhat below 1.05 in these runs.

LBA improves strongly, but minimum ESS per row falls 57–76% elsewhere. This is
not explained by retaining 25% fewer sweeps. Median ESS per retained sweep falls
42–80% on those five models, while their production local likelihood rows per
update increase 1.28–4.87 times across terms. On LBA, median ESS per retained
sweep increases 3.81 times and local rows per update fall to 0.80 of baseline.
The observed loss elsewhere combines poorer mixing per sweep with greater
likelihood cost. The full-block configuration is not a general replacement for
the existing local update mixture. The active sampler was unchanged.

The six runs spent 154,433,849 likelihood rows.
[Overall comparisons](../build/fullslice-20261013/comparison.csv) and
[family comparisons](../build/fullslice-20261013/family-comparison.csv) retain the
full results. [The evidence archive](../build/fullslice-20261013/evidence.tar.gz)
contains the exact source patch, configuration, fixture provenance, scripts,
per-coordinate diagnostics, stage and mechanism costs, hashes and baseline
records. No fitted posterior draws or experimental binaries are retained.


## Conditional reference diagnosis and mixture (2026-10-13)

The full-block transport above loses useful analytic conditioning. Its linear
regression changes the reference mean with the population state, but the
reference covariance is fixed. The original quadratic guide instead computes
both from the current prior precision and the frozen likelihood curvature.
Most DDM maps have no nonlinear components, so excessive shear alone cannot
explain their regression.

A reference ablation retained the same full-block slice update, 1,000 warm-up,
1,000 discarded adaptation and 3,000 retained sweeps. Using the original guide
instead of the mapped reference raised median ESS per retained sweep to 1.06,
1.34 and 1.21 times the online baseline for DDM25, LNR and crossed 8 x 5.
Population means, scales and correlations improved along with individual
parameters. DDM25 local proposals per update fell from 4.52 to 1.52, and LNR
from 4.16 to 2.05. LBA deteriorated to minimum ESS 6.95 and Rhat 1.584.
The same ablation recovered median ESS 4,316 on DDM100 and 6,895 on crossed
32 x 20. All likelihood-cost changes were in local updates.

Several changes separated the causes. Increasing the original mapped Student
reference's degrees of freedom from 5 to 30 or 100 did not repair its geometry.
Removing its population regression was also unhelpful. Restoring conditional
covariance alone improved median ESS but left DDM and LNR substantially behind.
Restoring the analytic conditional mean as well recovered those models, but
reduced LBA minimum ESS to 38.4. Equal-weight mixtures of the analytic and
mapped ellipses, and fixed coin-flip mixtures of their separate kernels, did
not preserve LBA's original improvement.

The selected prototype uses one stable nonlinear map with two Student
references in its transformed coordinates. One retains the population-mean
regression and fitted covariance. The other maps the quadratic guide's
conditional mean and covariance through the frozen map, then calibrates its
residual mean and scatter using discarded draws. For each reference,
conditional covariance is propagated with the map Jacobian at a center that
depends only on held quantities. Both reference densities remain corrected
against the actual likelihood and hierarchical prior.

Two chronological folds within each chain fit and score the conditional
references. A Beta(2,2)-regularized mixture log-score objective fits a soft
weight for each local block. The shared map, standardization, chart and selected
regression ridge use the full stored history; this is conditional-reference
selection rather than independent validation of the entire map. It adapts the
predictive-density stacking criterion of
[Yao et al.](https://doi.org/10.1214/17-BA1091), not an ESS objective.

During production, a Gibbs draw selects the reference from its normalized
mixture responsibility at the current state. Its Student scale augmentation
and ellipse use the residual of the full mixture density. This is the
component-augmentation argument in
[Nishihara et al., equations 3–5](https://jmlr.org/papers/volume15/nishihara14a/nishihara14a.pdf),
with a common frozen nonlinear coordinate map. The common constant Jacobian
cancels. Conditional on completed training, these updates preserve the declared
posterior. Maps, fits, weights and all other tuning remain frozen during retained
sampling.

The learned component retains five degrees of freedom; the analytically
conditioned component uses 30. For an exactly matched multivariate Student
reference with dimension d and degrees nu > 4, the squared-radius IACT of
full-angle GESS is 3 + 4d/(nu - 2). This follows by conditioning on the Gamma
scale and angle. At d = 13 it is 20.33 for nu = 5 and 4.86 for nu = 30.
This motivates lighter tails after repairing the geometry, rather than
explaining every observed correlation by that formula. Trials with guided
nu = 100 gave lower minimum ESS than nu = 30 on all four smaller benchmarks.
The learned heavy-tailed component was unchanged in these trials.

Every empirical fit used four chains, eight cores and 5,000 total sweeps per
chain, with the same seeds and data as the preceding comparison. The selected
configuration is `local_transport=11, local_reference_df=5, local_guided_df=30`,
with all phase and refit settings otherwise unchanged. The table compares it
with the original full-block mapped configuration above.

| Model | Seconds | Likelihood rows | Min / median ESS | Max Rhat | Min / median ESS per row ratio | Rows per callback / grouped fraction |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 8.936 | 2,329,350 | 416.3 / 3667.6 | 1.0123 | 2.308 / 6.238 | 1.172 / 15.8% |
| DDM100 | 32.959 | 9,065,958 | 167.7 / 4028.4 | 1.0358 | 2.119 / 8.605 | 1.160 / 15.0% |
| LNR | 16.457 | 2,452,834 | 133.4 / 2688.6 | 1.0403 | 1.638 / 5.441 | 1.411 / 31.8% |
| LBA | 21.351 | 2,919,114 | 188.4 / 948.7 | 1.0148 | 0.987 / 0.932 | 1.389 / 30.2% |
| Crossed 8 x 5 | 5.879 | 7,002,296 | 526.7 / 2227.7 | 1.0106 | 2.802 / 4.564 | 1.196 / 17.8% |
| Crossed 32 x 20 | 42.584 | 98,669,076 | 345.2 / 7513.2 | 1.0165 | 2.033 / 3.350 | 1.166 / 15.6% |

The analytically conditioned reference receives median weights above 0.994 on
all five non-LBA models. LBA's median is 0.226, with participant weights ranging
from 0.00085 to 0.897. No benchmark name or hard selection cutoff determines
these weights. The batching figures include construction and warm-up;
production still evaluates one row per same-factor callback.

LBA's minimum and median ESS per row decrease 1.3% and 6.8%. Its weakest
population-mean ESS per row decreases 39.8%, to ESS 438.1, and median individual
ESS per row decreases 13.7%. These losses are retained in the family comparison.
Against the older online baseline, minimum ESS per row ratios are 0.862, 0.631,
0.688, 3.199, 0.667 and 0.875 in table order. Their median ratios are 0.804,
0.764, 1.025, 2.940, 0.715 and 1.164. The extra discarded training and remaining
slow population directions still matter. This is a substantial improvement to
the frozen full-block configuration, not a uniform efficiency improvement over
the online sampler. The production default is unchanged.

The analytic mixture checks reached maximum moment discrepancies of 1.62 and
2.17 ensemble-batch standard errors on Gaussian and curved conditional targets.
Numerical log-Jacobian and normalized-density errors were below 9e-12 and 9e-16;
changing the local state while holding its complement fixed left reference
parameters unchanged. Joint Gaussian/Huang-Wand probes reached 1.78 batch-error
units with equal reference degrees and 1.71 with unequal degrees. The two conditional probes
spent 52,736 rows together, including oracle training; the joint probes spent
140,177 and 115,048 rows. They test target calculations,
not from-scratch empirical efficiency.

The 53 empirical fits and four analytic probes spent 621,250,522 likelihood rows.
The final six-model configuration accounts for 122,438,628 of those rows.
[Summary](../build/transport-refinement-20261013/summary.csv),
[overall comparisons](../build/transport-refinement-20261013/comparison.csv),
[family comparisons](../build/transport-refinement-20261013/family-comparison.csv) and
[local costs and weights](../build/transport-refinement-20261013/local-cost-comparison.csv)
retain the results. [The evidence archive](../build/transport-refinement-20261013/evidence.tar.gz)
keeps both the original and revised configurations, the complete reproducible
source patch, runner, fixtures, compact diagnostics and analytic probes.
Experimental binaries and full posterior draws are not retained.

## Frozen independence-first radial sampler (2026-10-13)

This commit adopts the `independent-fixed` configuration. Local updates use
three frozen Student references, a learned component with five degrees of
freedom and two guide-conditioned components with 30, before and after the
power warp. Their conditional fits use the held collapsed prior reconstructed
from discarded states. The original FixedGuide population-mean proposal and
one-step scalar covariance transport remain in use.

Each local update first proposes independently from the full reference mixture.
If that proposal fails the slice threshold, an elliptical update starts from
the incumbent at the same threshold. The selected component's Student radius
is mapped to a Gaussian radius by matching their CDFs, avoiding the extra
Gamma-scale dependence. The full mixture density and map Jacobians remain in
the likelihood correction. At a fixed slice height, the independent proposal's
success probability is constant across incumbent states, and both the accepted
draw and fallback preserve the restricted reference density. This uses the
hybrid-slice argument of [Neal](https://arxiv.org/abs/physics/0009028) and the
ellipse of [Murray et al.](https://proceedings.mlr.press/v9/murray10a/murray10a.pdf).
Maps, guides, mixture weights and tuning are frozen throughout retained sampling.

All six runs used four chains, eight cores, 500 warm-up, 1,000 discarded
adaptation and 3,500 retained sweeps per chain, with map refits every 125
adaptation sweeps. The seed was 927 for LBA and 20260924 elsewhere. Ratios compare
minimum bulk ESS per total paid likelihood row with the saved `8080280` online
baseline, which used 1,000 warm-up and 4,000 retained sweeps. All construction,
adaptation and rejected-proposal rows are charged.

| Model | Seconds | Likelihood rows | Min bulk ESS | Max Rhat | ESS per row ratio | Rows per callback / grouped fraction |
|---|---:|---:|---:|---:|---:|---:|
| [DDM25](../build/frozen-efficiency-20261013/independent-fixed-ddm25.rds) | 11.880 | 2,357,630 | 636.32 | 1.00483 | 1.303 | 1.152 / 14.10% |
| [DDM100](../build/frozen-efficiency-20261013/independent-fixed-ddm100.rds) | 43.487 | 9,163,227 | 341.38 | 1.01805 | 1.271 | 1.140 / 13.21% |
| [LNR](../build/frozen-efficiency-20261013/independent-fixed-lnr.rds) | 21.610 | 2,541,698 | 305.10 | 1.01222 | 1.518 | 1.391 / 30.43% |
| [LBA](../build/frozen-efficiency-20261013/independent-fixed-lba.rds) | 24.959 | 2,817,420 | 420.39 | 1.00889 | 7.395 | 1.342 / 27.22% |
| [Crossed 8 x 5](../build/frozen-efficiency-20261013/independent-fixed-crossed.rds) | 7.419 | 7,585,544 | 696.12 | 1.00740 | 0.813 | 1.157 / 14.67% |
| [Crossed 32 x 20](../build/frozen-efficiency-20261013/independent-fixed-crossed32x20.rds) | 49.531 | 98,377,112 | 581.59 | 1.00554 | 1.479 | 1.136 / 12.89% |

Family results retain substantial losses hidden by the overall minimum.
Population-mean minimum ESS per row falls 33.2% on DDM25 and 50.3% on DDM100,
both involving `log_sv`. On crossed 8 x 5, mean, participant-scale, item-scale,
individual and item-effect minima fall 34.8%, 18.7%, 32.2%, 27.6% and 27.5%.
These remain losses during production alone. Every LNR and LBA family improves;
crossed 32 x 20's lowest family ratio is 0.958 for item scales, rising to 1.086
when counting production rows alone. The population means above have SDs
within 2.5% of the online results and mean differences within 1.27 combined
Monte Carlo standard errors, so a substantially wider marginal distribution
does not explain their slower ESS.

The [runner](../build/frozen-efficiency-20261013/run.R),
[setup](../build/frozen-efficiency-20261013/setup.R),
[baseline records](../build/frozen-efficiency-20261013/reference/baseline/),
[local kernel](../build/frozen-efficiency-20261013/independence-radial-kernels.cpp)
and [fixed-mean sampler](../build/frozen-efficiency-20261013/sampler-fixed-only.cpp)
retain the measured configuration. The table retains the original measured
costs. Removing unused adaptation refits subsequently reduced DDM25 to
2,340,222 rows, saving 17,408, with identical draw and map hashes in the
[consolidated run](../build/frozen-efficiency-20261013/selected-ddm25.rds).

The [consolidated analytic probe](../build/frozen-efficiency-20261013/analytic-selected.rds)
spent 108,804 likelihood rows and reached a maximum moment discrepancy of 1.648
estimated standard errors, with 500 warm-up, 1,000 discarded adaptation and
3,072 retained sweeps. Existing native sampler/checkpoint, stationarity, guide,
likelihood-block and bridge tests, and the R API tests, passed. The empirical
comparisons use one seed per model; the consolidation check repeats DDM25's
original seed.


## Frozen chart mixture with guided covariance slices (2026-10-14)

The selected configuration is `four-guided-scalar`. It retains the learned
powered Student reference and all three guided references: powered shear,
shear, and affine coordinates. Their weights are fitted on discarded states.
The affine component supplements the earlier charts instead of replacing one.
Scalar covariance updates now slice the full collapsed quadratic guide,
including its linear term, transport the Gaussian conditional residuals, and
correct the true likelihood change minus the guide change. The population-mean
proposal is unchanged. All fitting and tuning stop before retained sampling.

These runs use the same four chains, eight cores, seeds and 500/1,000/3,500
warmup/adaptation/retained schedule as the preceding comparison. Ratios use
minimum bulk ESS per total paid row against `8080280`. Every diagnostic family
has bulk ESS above 100 and maximum Rhat below 1.05.

| Model | Seconds | Likelihood rows | Min bulk ESS | Max Rhat | ESS per row ratio | Rows per callback / grouped fraction |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 12.662 | 2,302,472 | 752.81 | 1.00656 | 1.578 | 1.146 / 13.71% |
| DDM100 | 45.890 | 8,950,522 | 532.25 | 1.00822 | 2.029 | 1.135 / 12.78% |
| LNR | 23.056 | 2,471,815 | 406.16 | 1.01545 | 2.079 | 1.373 / 29.60% |
| LBA | 25.655 | 2,804,860 | 447.57 | 1.01064 | 7.909 | 1.322 / 26.09% |
| Crossed 8 x 5 | 7.450 | 6,671,852 | 967.68 | 1.00415 | 1.285 | 1.174 / 16.04% |
| Crossed 32 x 20 | 51.471 | 97,457,840 | 522.96 | 1.01188 | 1.343 | 1.131 / 12.53% |

The overall minimum improves on all six online baselines, but some families
remain slower. DDM25 and DDM100 population-mean ESS per row are 28.5% and 40.5%
lower. Large-cross participant-scale ESS per row is 37.9% lower. Its `log_sv`
scale draws have 27.9% greater SD than the online run, while the means differ by
1.41 combined Monte Carlo errors; the observed tail coverage differs. Small-cross
mean and item families lose about 10–13%, mostly from preliminary cost. The full
[family comparison](../build/frozen-efficiency-20261013/candidate-family-comparison.csv)
also records production-only ratios, phase costs, callbacks and batching.

The affine replacement alone improved LBA and crossed models but lost DDM100
scale efficiency. Conditional shear/power fits, separate learned/guided maps,
smoothed coordinate allocation, and restricted slice fallback did not provide
a better broad configuration. Adding an auxiliary Gaussian observation to the
new covariance slice recovered large-cross scale movement but reduced overall
ESS per row on all six models relative to the selected method, including a
65.3% LBA reduction. Those auxiliary-run wall times include execution suspension
and are not usable timing comparisons. A partial-centering prototype failed
bitwise continuation across core counts; its proposed repair was not retested
and is not included in the sampler.

The guided covariance transition passed the existing native transition and
sampler checks and an analytic Huang–Wand/Gaussian probe (164,944 likelihood
rows; largest moment discrepancy 1.955 estimated ensemble-batch standard
errors). The four-component conditional-map probe checks Gaussian, banana and
skew-banana targets, both directions of the maps, and their Jacobians. Its
sources and outputs are retained with the experiments. The consolidated native
sampler/checkpoint and transition checks passed. Checkpoints now use format 8.

The [runner](../build/frozen-efficiency-20261013/run.R) and compact
`four-guided-scalar-*.rds` records retain the selected runs. Experimental source
variants and per-run paid-row records remain under
`build/frozen-efficiency-20261013/`; compiled experimental artifacts are removed.
Five accidentally repeated runs of the damped-allocation binary are labelled
`stale-damped-repeat`, excluded from method comparisons, and retained in cost
accounting. No model-specific selection rule or additional public tuning option
was introduced.

## Population-move audit (2026-10-14)

The audit replayed all six selected runs with the same seeds, four chains,
eight cores and 500/1,000/3,500 warmup/adaptation/retained schedule. A separate
instrumented copy of `sampler.cpp` recorded population coefficients before and
after each update. It did not change transitions or add likelihood calls. All
six retained-draw hashes match the selected `four-guided-scalar` records exactly.
The preceding cleanup removed the unused terminal independence-guide refit, so
total likelihood counts are slightly lower than those original records.

For each coordinate and update, the reported movement is the sum of squared
accepted changes, with rejections contributing zero, divided by that coordinate's
retained posterior variance. `esjd_sweep` also divides by the number of retained
chain sweeps; `esjd_per_1000_rows` instead divides by the update's paid likelihood
rows and multiplies by 1,000. Zero-cost updates have no per-row ratio. The hierarchy
entry measures the net change over its four Gibbs scans; crossed hierarchy measures
its eight structural/Gibbs scans.

Recenterings move population coefficients while preserving fitted predictors.
To distinguish that job from moving the likelihood, the audit also records
`fitted_location = beta + (X'X)^(-1) X'Z b`, using the compiled factor designs.
This is the projection of fitted linear predictors, excluding their constant
offset, onto the population design. With the identity designs in nested examples
it is the average fitted participant coefficient vector. It retains the named
contrasts in crossed examples. Recenterings preserve these values to at most
6.22e-15 in this audit.

The following ratios compare fixed-mean proposals with local updates on those
fitted locations, after posterior scaling and likelihood-row normalization.
Costs include the whole fixed-proposal family and the whole local-update family.
The coordinate table also provides the rate charging only the coordinate's own
fixed block, which differs when crossed models schedule separate fixed blocks.

| Model | Total rows | Production rows | Fixed share of production rows | Fixed/local movement per row, min / median / max |
|---|---:|---:|---:|---:|
| DDM25 | 2,289,672 | 1,367,595 | 25.59% | 0.876 / 1.344 / 28.266 |
| DDM100 | 8,899,322 | 5,383,920 | 26.00% | 0.659 / 1.134 / 67.489 |
| LNR | 2,446,127 | 1,177,459 | 22.59% | 0.172 / 0.490 / 1.088 |
| LBA | 2,792,548 | 1,403,547 | 18.95% | 0.010 / 0.024 / 0.069 |
| Crossed 8 x 5 | 6,651,372 | 3,890,105 | 14.40% | 0.129 / 0.477 / 5.100 |
| Crossed 32 x 20 | 97,130,160 | 58,183,572 | 15.40% | 0.062 / 0.187 / 18.014 |

The fixed proposal has a distinct measured role for `log_sv` in both DDM and
crossed models. On DDM25, its population-coefficient ESJD is 0.757 per sweep,
versus 0.063 for the initial centered draw and 0.062 for the subsequent hierarchy
scans. Its fitted-location ESJD is 0.727, versus 0.036 for local updates. Local
updates do not undo that fixed movement: their within-sweep cross-product projected
onto the preceding fixed jump is 0.0017 of the fixed squared jump.

LBA's fixed population-coefficient ESJD is only 0.000478–0.001757 per sweep,
versus 1.16–1.82 for the initial centered update. More decisively, its movement
per row in every fitted-location coordinate is below local updating, ranging
from 1.02% for `v_lMdiff` to 6.86% for `B_lRright`. Its `t0` rate is 2.48%.
The median is 2.36%. This is a small measured contribution across all nine named
coordinates, rather than an artefact of prior scaling. LNR is intermediate;
`t0_Eaccuracy` reaches 1.088 times the local rate and `t0_Eneutral` reaches 0.895.

HMC and scalar covariance transports leave population coefficients unchanged.
Their indirect fitted-location movement is included in the coordinate table;
these measurements do not assess their primary covariance-update role.
Within-sweep cross-products describe observed compensation, not an ablation.
Expected squared jumping distance measures short-range movement rather than
long-run ESS; see [Schmon and Gagnon (2022)](https://doi.org/10.1007/s11222-022-10080-8).
No transition or sampling frequency was changed in this audit.

[Coordinate comparison](../build/population-movement-20261014/comparison.csv),
[individual update measurements](../build/population-movement-20261014/coordinate-movement.csv),
[within-sweep overlap](../build/population-movement-20261014/within-sweep-overlap.csv),
and [costs and diagnostics](../build/population-movement-20261014/summary.csv) retain
the results. The same directory contains the source patch, instrumented source,
runner and compact per-model records. Reproduce from LMM with
`python3 build/population-movement-20261014/instrument.py` followed by
`Rscript build/population-movement-20261014/run.R <model>`.
Benchmark runs charged 120,209,201 likelihood rows; the two instrumentation
comparisons charged another 67,016, for 120,276,217 in total. Callback counts,
callback seconds, batching, preparatory rows and instrumented wall time are in
the summary. Wall times include measurement overhead and are not speed comparisons.

## Learned fixed-proposal frequency (2026-10-14)

Fixed population-mean proposals now learn their frequency from paid movement
in warmup and adaptation, then keep that frequency throughout retention.
The rule compares fitted-location movement per likelihood row with the net
movement of local and covariance updates. It retains a block when any of its
coordinates benefits, smooths the rates and frequency across learning windows,
and has no model labels, performance thresholds or elimination step.
[CONTROLLER.md](../CONTROLLER.md) gives the calculation and deterministic schedule.

All six benchmarks used four chains, eight cores, 500 warmup, 1,000 adaptation
and 3,500 retained iterations. Seeds were 20260924, except LBA used 927.
The comparison uses the preceding audit's cleaned likelihood costs and its
hash-matched selected baseline draws. No starts, guides or draws were reused.
ESS is rank bulk ESS, and the denominator includes every preparatory and retained
likelihood row. Each benchmark was run separately.

| Model | Frozen fraction of opportunities | Total rows | Minimum ESS / million rows, before | After | Change | Maximum Rhat |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 0.979 | 2,280,528 | 328.79 | 349.25 | +6.2% | 1.008 |
| DDM100 | 0.989 | 8,876,070 | 59.81 | 54.73 | -8.5% | 1.015 |
| LNR | 0.664 | 2,316,728 | 166.04 | 144.35 | -13.1% | 1.018 |
| LBA | 0.197 | 2,531,379 | 160.27 | 168.17 | +4.9% | 1.013 |
| Crossed 8 x 5 | 0.726–0.987 | 6,518,850 | 145.49 | 151.11 | +3.9% | 1.004 |
| Crossed 32 x 20 | 0.496–0.995 | 93,704,212 | 5.384 | 4.987 | -7.4% | 1.007 |

The crossed frequencies are fractions of each block's existing rotating
opportunities, not fractions of all sweeps. Both crossed fits retain `log_sv`
most frequently. Blocks without a certified centered update retain their
regular frequency. LBA's production cost falls 15.4%, and its total cost falls
9.4%. LNR's corresponding reductions are 7.6% and 5.3%.

Coordinate-matched median ESS/row changes are -2.7%, -0.8%, +3.3%, +4.3%, -0.6%
and +3.1%, respectively. Family minima show larger changes. Small-crossed
population-mean ESS/row falls 35.3%, on `log_sv`, despite that block retaining
98.7% of its opportunities. LBA population means fall 24.5%, participant scales
rise 142.5%, and total-log-likelihood ESS/row falls 31.7%. Large-crossed individual
and participant-effect minima rise 4.6% and 44.1%, while its population-mean
minimum falls 13.0%. These are the measured single-seed results; the mechanism
is retained with the same rule on every model.

The allocation borrows the idea of learning update frequencies from
[Chimisov, Latuszynski and Roberts](https://arxiv.org/abs/1801.09299), whose
Gaussian-analogue spectral-gap criterion applies to Gibbs and Metropolis-within-
Gibbs scans. Their conditionals or value-based Metropolis steps still incur their
usual evaluation costs. This implementation uses paid jump distances instead
of a full joint covariance/spectral-gap calculation for the overlapping BYOM
kernels, and adds no likelihood queries. The retained schedule freezes rather
than relying on an adaptive-Gibbs convergence argument; the failure examples in
[Latuszynski, Roberts and Rosenthal](https://arxiv.org/abs/1101.5838) concern
continued adaptation, which is absent here. Each scheduled corrected kernel
and each skipped identity step preserve the same posterior.

[Summary](../build/fixed-frequency-20261014/adaptive-summary.csv),
[family results](../build/fixed-frequency-20261014/adaptive-families.csv), and
[coordinate results](../build/fixed-frequency-20261014/adaptive-coordinates.csv)
retain the comparisons. The summary includes production cost, callbacks,
callback seconds, same-factor batching and wall time. The six new fits charge
116,227,767 likelihood rows. A DDM25 replay after generalizing the location
projection to redundant designs reproduces its draws and frequency exactly,
charging another 2,280,528 rows, for 118,508,295 benchmark rows in total.
The directory also contains compact fit diagnostics,
options, installed-library hashes, the source patch and runner. Reproduce from
LMM with `Rscript build/fixed-frequency-20261014/run.R <model> adaptive`, followed
by `Rscript build/fixed-frequency-20261014/compare.R adaptive`.
Existing native sampler and R API checks cover cache/accounting, continuation,
parallel execution and the analytic Gaussian case. No production validation or
new tests were added.

## Separate learning windows from mechanism selection (2026-10-14)

Learning windows now have a dedicated seeded random stream. The local controller
selects and scores mechanisms only during warmup. Its traces, feature projections
and reward observations are then released. Adaptation directly uses full-block
mapped slice, while guide fitting, map refits, proposal-scale tuning,
covariance-coordinate allocation and fixed-proposal frequency learning continue.
Retained transitions are unchanged. The cleanup adds no likelihood probes.

The comparison uses the immediately preceding fixed-frequency runs above. All
six fresh fits used the same seeds, four chains, eight cores, 500 warmup, 1,000
adaptation and 3,500 retained iterations, and ran separately. Each fit scored
eight warmup windows; the independent clock completed 21 learning windows in
total. Existing sampler, controller and R API checks passed, including exact
checkpoint continuation and release of the warmup reward buffers.

| Model | Total rows | Minimum ESS / million rows, before | After | Change | Maximum Rhat | Seconds, before / after |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 2,280,431 | 349.25 | 477.58 | +36.7% | 1.0046 | 13.17 / 12.41 |
| DDM100 | 8,856,194 | 54.73 | 49.11 | -10.3% | 1.0145 | 47.43 / 46.78 |
| LNR | 2,306,683 | 144.35 | 200.76 | +39.1% | 1.0083 | 22.75 / 22.17 |
| LBA | 2,473,723 | 168.17 | 249.32 | +48.3% | 1.0124 | 25.45 / 24.82 |
| Crossed 8 x 5 | 6,567,002 | 151.11 | 119.85 | -20.7% | 1.0048 | 7.82 / 7.30 |
| Crossed 32 x 20 | 92,831,220 | 4.987 | 6.632 | +33.0% | 1.0068 | 51.25 / 49.96 |

Coordinate-matched median ESS/row changes are +4.8%, +1.8%, -0.3%, +20.7%,
-5.2% and +2.9%, respectively. Small-crossed participant correlation and effect
minima fall 36.5% and 36.2%; its population-mean minimum rises 31.5%.
All declared families have minimum bulk ESS above 434 and maximum Rhat below
1.015. The scheduling stream changes warmup choices and learned geometry, so
the single-seed ESS differences and wall times include changed trajectories.
The timing comparison does not isolate the removed controller work.

[Summary](../build/window-clock-20261014/clock-summary.csv),
[family results](../build/window-clock-20261014/clock-families.csv) and
[coordinate results](../build/window-clock-20261014/clock-coordinates.csv) retain
the measurements. The summary includes production rows, physical callbacks,
callback seconds, mean rows per callback and the fraction in same-factor batches
larger than one. These six fits charge 115,315,253 likelihood rows, including
46,829,562 preparatory rows and 68,485,691 retained-sampling rows. The directory
contains the source patch relative to the preceding implementation, compact fit
records with library hashes, and the runner. Reproduce from LMM with
`Rscript build/window-clock-20261014/run.R <model> clock`, followed by
`Rscript build/window-clock-20261014/compare.R clock`.

## Sampler cleanup (2026-10-14)

The audit found unused state and copies around the learning phases. Each native
window now shares one mechanism-selection vector. Intermediate adaptation states
omit predictor matrices, since guide observations already carry their endpoint
pairs and map fitting uses coefficients and covariance. Construction populations
and bootstrap samples are released after initialization; the independence guide
is released after warmup. Production releases guide fitting pairs, archives and
shadows while retaining diagnostic counts. The final guide update selects from
existing candidates without fitting an unused replacement. Redundant controller
phase and guide-window bookkeeping was removed. Checkpoints now use version 12.

Existing native sampler, guide and R API checks passed, including continuation
through every phase and stored-predictor output. DDM25, LNR and crossed 32 x 20
were replayed sequentially with the preceding section's configurations and seeds.
All three reproduce the preceding draw hashes, full ESS/Rhat diagnostics and
likelihood-row counts exactly. Final shadow fits fall from 525 to 500, 399 to 380,
and 13,440 to 12,800. Wall times are 12.43, 22.32 and 50.08 seconds, compared with
12.41, 22.17 and 49.96 seconds; this audit establishes no measurable speedup.

[Results](../build/cleanup-20261014/cleanup-summary.csv) include callbacks, callback
seconds, same-factor batching and preparatory/production costs. The replays charge
97,418,334 likelihood rows, comprising 39,285,679 preparatory and 58,132,655
retained-sampling rows. Compact records, source patches and runners are in the
same directory. Reproduce with `Rscript build/cleanup-20261014/run.R <model> cleanup`
and `Rscript build/cleanup-20261014/compare.R cleanup`.

## Adaptive warmup and adaptation limits (2026-10-15)

`warmup` and `adapt` now specify upper bounds. `early_stop=FALSE` retains fixed
lengths. The first readiness assessment needs 128 states; subsequent assessments
use the existing learning windows, about 65–90 sweeps in these runs. They reuse
at most 512 coefficient states and request no likelihood values. All retained
transitions keep the existing likelihood corrections and frozen tuning.

The initial phase needs maximum rank-normalized split Rhat below 1.2 and minimum
bulk ESS of `2 * (d + 1)`, where `d` is the largest fixed-block or local-update
dimension. Before freezing, the requirements are Rhat below 1.1 and both location
and folded ESS of at least `12 * (d + 1)`. Folding measures absolute deviations
from the pooled median. Every sampled fixed, individual and covariance coordinate
is included, and a coordinate constant within any chain prevents early stopping.
Final proposal scales must change by less than 0.15 in log units and fixed
proposal frequencies by less than 0.15 in probability. Two consecutive windows
must qualify. Warmup uses the final criterion when no adaptation phase follows.
These are empirically tuned fitting tolerances, not posterior accuracy guarantees.

The diagnostics use the rank-normalization and folding construction of
[Vehtari et al.](https://arxiv.org/abs/1903.08008). They consume stored states,
require no likelihood derivatives or additional queries, and assess location,
spread and dependence. Their diagnostic theory does not calibrate this stopping
rule during shared adaptation. The recent
[Universal Warmup Path](https://arxiv.org/abs/2607.23788) separates geometry
identification, representativeness and utility within a declared budget. Its
experiments use gradient-based HMC and ESS per gradient, with predetermined
window boundaries; they do not implement early stopping. BYOM's rule is a
value-only empirical design with finite discarded learning and fixed retained
kernels. Its success is judged by retained ESS and likelihood cost below.

The trials first required Rhat below 1.05 and information of `8 * (d + 1)`
throughout. None of DDM25, LNR or LBA stopped early. Including noisy covariance
allocation changes also delayed stopping. Logit changes in fixed proposal scales
were misleading near their upper bound; log-scale changes measure relative
proposal noise instead. A weaker final information requirement of `4 * (d + 1)`
stopped LBA at 793 adaptation sweeps, reducing its minimum ESS/row by 31.6%.
Requiring `8 * (d + 1)` retained LBA's full length, but DDM25's population-mean
minimum ESS/row fell 29.3% despite its overall minimum improving 1.7%.
Increasing the initial information requirement from two to three per dimension
did not recover the overall DDM25 result. Increasing final information to sixteen
recovered most of its mean-family loss but used all 1,000 adaptation sweeps.
The retained multiplier of twelve recovered that family while allowing a smaller
reduction in adaptation. Folded ESS was added to cover exploration of spread;
it did not change the three tested phase boundaries under the multiplier of eight.
No model-specific stopping rules were introduced.

The final comparison uses four chains, eight cores, limits of 500 warmup and
1,000 adaptation sweeps, and 3,500 retained draws per chain. Seeds are 20260924
except LBA's 927. Fits ran separately from scratch. The fixed-length reference
is the preceding window-clock/cleanup implementation. Likelihood rows include
construction, warmup, adaptation, rejections and retained sampling.

| Model | Warmup / adapt used | Total rows | Min ESS / million rows, fixed / adaptive | Maximum Rhat |
|---|---:|---:|---:|---:|
| DDM25 | 268 / 931 | 2,156,256 | 477.58 / 489.36 | 1.0037 |
| DDM100 | 410 / 1,000 | 8,714,021 | 49.11 / 52.22 | 1.0154 |
| LNR | 500 / 1,000 | 2,306,683 | 200.76 / 200.76 | 1.0083 |
| LBA | 500 / 1,000 | 2,473,723 | 249.32 / 249.32 | 1.0124 |
| Crossed 8 x 5 | 268 / 760 | 6,066,131 | 119.85 / 116.06 | 1.0048 |
| Crossed 32 x 20 | 500 / 1,000 | 92,831,220 | 6.632 / 6.632 | 1.0068 |

Minimum ESS/row changes are +2.5%, +6.3%, unchanged, unchanged, -3.2% and
unchanged. Coordinate-matched median changes are +4.6%, -0.3%, unchanged,
unchanged, +9.3% and unchanged. DDM25's population-mean family minimum improves
7.8%. Small-crossed participant-scale minimum ESS/row falls 20.9%, while its
median falls 6.9%; its other non-density family minima improve. DDM100's
factor-log-likelihood minimum falls 14.9%. All families retain minimum ESS above
450 and maximum Rhat below 1.016. These are single-seed comparisons.

The native sampler checks exercise both early phase boundaries and exact
checkpoint continuation, with core counts changing on resume. The analytic
Gaussian posterior and R API checks pass. Checkpoints use version 13 and save
the readiness state and actual phase counters. Retention releases the fitting
buffers and does not assess readiness. The installed R API reports phase lengths,
readiness histories and check time in `fit$learning`.

[Summary](../build/adaptive-phases-20261015/final-summary.csv),
[family results](../build/adaptive-phases-20261015/final-families.csv) and
[coordinate results](../build/adaptive-phases-20261015/final-coordinates.csv.gz)
record the comparisons. The summary includes production cost, callbacks,
callback seconds, mean rows per same-factor callback, grouped-row fraction and
wall time. Compact records retain the options, library hashes, phase histories
and diagnostics. The directory contains the starting patch, final source patch,
intermediate trials and runner. Reproduce a final fit from LMM with
`Rscript build/adaptive-phases-20261015/run.R <model> final`, then summarize with
`Rscript build/adaptive-phases-20261015/compare.R final`.

| Model | Seconds, fixed / adaptive | Readiness-check seconds | Rows / callback | Rows in batches > 1 |
|---|---:|---:|---:|---:|
| DDM25 | 12.41 / 11.95 | 0.146 | 1.149 | 13.95% |
| DDM100 | 46.78 / 44.85 | 0.546 | 1.130 | 12.43% |
| LNR | 22.17 / 23.35 | 0.255 | 1.386 | 30.43% |
| LBA | 24.82 / 25.16 | 0.161 | 1.370 | 28.93% |
| Crossed 8 x 5 | 7.30 / 6.58 | 0.053 | 1.190 | 17.29% |
| Crossed 32 x 20 | 49.96 / 50.11 | 0.215 | 1.132 | 12.61% |

The checks take 0.4–1.3% of fitting time and run only during learning.
The final six fits charge 114,548,034 likelihood rows, of which 46,064,333 are
preparatory and 68,483,701 belong to retained sampling. LNR, LBA and crossed
32 x 20 reproduce the fixed-length reference draw hashes exactly. Across all
40 benchmark fits, including development trials and replays, the recorded cost
is 611,950,349 likelihood rows. No readiness calculation charges likelihood rows.

## Single-subject fitting (2026-10-17)

Models without random effects now use the existing learned transport and
Student-t generalized elliptical slice kernel after guided warmup.
`coefficient_model(..., group=NULL)` constructs one coefficient vector with its
Gaussian prior and retains the observation design for reporting. The fixed-only
path previously skipped `adapt` and retained guided Metropolis proposals.
The new path refits the triangular shear and power warp during discarded
adaptation, then freezes them. Quadratic-guide learning stops when the fixed-only
transport takes over. Native chains use the existing parallel executor.

For the frozen map `z=T(beta)` and Student reference `q`, the slice residual is
`log L(beta) + log N(beta; mu, Sigma) + log|det D T^-1(z)| - log q(z)`.
The shear has unit determinant; the power warp supplies the inverse Jacobian.
The likelihood is evaluated at every slice candidate and cached at accepted
states. No likelihood derivatives or extra map-training evaluations are needed.
This uses the augmentation in [Nishihara et al. (2014)](https://www.jmlr.org/papers/v15/nishihara14a.html)
and the transformed-target principle in [Cabezas and Nemeth](https://arxiv.org/abs/2210.10644).
The current [AGESS paper](https://arxiv.org/abs/2605.21659) addresses adaptive
reference mismatch with diminishing adaptation; this implementation instead
freezes its learned map. [Multiproposal ESS](https://arxiv.org/abs/2602.22358)
provides a parallel value-only extension with additional candidate evaluations.
That alternative was reviewed, not implemented or benchmarked here. None of
these papers establishes the likelihood-efficiency gains measured below.

The cases use the first Forstmann participant, retaining 60 evenly spaced trials
within each of the three speed/accuracy conditions, without RT rounding.
DDM has eight coefficients (`v~S`, `a~E`, `t0~1`, `sv~1`, `Z~1`), LNR eleven
(`m~lM*E`, `s~lM`, `t0~E`), and LBA nine (`v~lM`, `sv~lM`, `B~E+lR`, `A~1`,
`t0~1`, fixing the base `sv` coefficient to zero). All Gaussian coefficient
priors have identity covariance and zero means except `t0`, whose mean is
`log(.25)`. Both engines call the same native EMC2 likelihood context, including
its bounds, mappings and per-trial `log(1e-10)` floor.

The EMC2 comparison uses `joint_move` commit
`8b257e3d2bf3cdf7501bdb361d7cbb2f407e26a3` with the existing local build settings.
A separate installation adds atomic likelihood counters only. The EMC2 working
tree was not changed. Its stages are preburn 50, burn 450, adapt 1,000 and sample
3,000, with the default particle settings. BYOM uses warmup/adapt limits 500/1,000
and its automatic construction. Both use four chains, 3,000 retained draws per
chain, seed 20261017 and an eight-core limit. Runs were sequential. Timings cover
fitting; likelihood costs include initialization, adaptation and rejection.
Diagnostics below cover every sampled coefficient.

| Model | Sampler | Seconds | Likelihood rows | Minimum ESS | Median ESS | Maximum Rhat |
|---|---|---:|---:|---:|---:|---:|
| DDM | Previous fixed-only BYOM | 0.321 | 42,508 | 2,660 | 4,282 | 1.0022 |
| DDM | Transported BYOM | 0.344 | 52,876 | 6,079 | 6,680 | 1.0011 |
| DDM | EMC2 | 2.473 | 1,212,308 | 5,616 | 6,547 | 1.0008 |
| LNR | Previous fixed-only BYOM | 0.518 | 49,197 | 13 | 29 | 1.2304 |
| LNR | Transported BYOM | 0.658 | 86,819 | 1,056 | 1,592 | 1.0044 |
| LNR | EMC2 | 5.169 | 2,393,101 | 2,242 | 3,395 | 1.0011 |
| LBA | Previous fixed-only BYOM | 0.564 | 46,778 | 59 | 336 | 1.0718 |
| LBA | Transported BYOM | 0.707 | 72,117 | 1,536 | 2,284 | 1.0051 |
| LBA | EMC2 | 6.054 | 1,767,682 | 1,999 | 3,638 | 1.0019 |

Relative to EMC2, minimum ESS per total likelihood row improves by 24.82, 12.98
and 18.83 times for DDM, LNR and LBA; minimum ESS per second improves by 7.78,
3.70 and 6.58 times. EMC2 retains higher absolute ESS on LNR and LBA. The largest
posterior-mean difference is 2.73 combined estimated Monte Carlo standard errors
across 28 coefficients. These are single-seed comparisons on 180-trial datasets.
DDM stopped at 204 warmup and 208 adaptation sweeps; LNR and LBA used both limits.

| Model | BYOM preparation / production rows | BYOM rows/callback | EMC2 rows/callback | BYOM grouped rows |
|---|---:|---:|---:|---:|
| DDM | 31,452 / 21,424 | 2.025 | 65.872 | 54.46% |
| LNR | 51,315 / 35,504 | 1.585 | 130.032 | 39.71% |
| LBA | 44,937 / 27,180 | 1.719 | 96.049 | 44.93% |

EMC2 groups 100% of rows into same-subject batches larger than one. BYOM uses
more callbacks but many fewer likelihood rows. Native and R checks passed,
including the analytic Gaussian posterior, mapped coefficient reporting, cache
consistency and exact checkpoint continuation across both learning phases and
changing core counts. The batched-chain test caught and repaired an indexing
error in the first implementation. Hierarchical DDM25 and LNR replayed their
previous draw hashes exactly, using 2,156,256 and 2,306,683 rows respectively.
The final constructor and removal of unused guide learning also preserve the
three successful single-subject draw hashes.

[Summary](../build/single-subject-20261017/summary.csv) and
[coordinate diagnostics](../build/single-subject-20261017/coordinates.csv) retain
cost breakdowns, callback seconds, ESS and Rhat. Compact records include priors,
seeds, phase histories and library hashes. The source patches and instrumented
EMC2 installation are in the same directory. From LMM, run
`Rscript build/single-subject-20261017/run.R lnr final` or replace `final` with
`emc2` or `baseline`; replace `lnr` with `ddm` or `lba`. Run `collect.R` in that
directory from LMM to rebuild the tables.

## EMC2 trend mapping, 2026-10-17

EMC2's BYOM branch now supplies native trend operations to BYOM's mapping plan.
The same declarations drive likelihood mapping and individual draw extraction.
This changes mapping infrastructure, not sampler transitions.

All 21 built-in kernels agree with native EMC2 at matched effective settings,
with maximum absolute mapping error 2.22e-16. Separate premap, pretransform,
posttransform, shared-kernel and delta-reset cases agree within 5.56e-17.
Two native setup errors were corrected. Accumulator push mode now receives its
boundary flags before kernel initialization, and belief kernels retain the
requested grid resolution. Push mode was checked against the ordinary delta
recurrence for identical accumulator inputs. Native DBM/TPM comparisons used
100 grid points because the original initialization overwrites other requests.

Checks cover condition-dependent kernel parameters, shared weights, chained
parameter dependencies, coding before compression, individual prior extraction,
formula averaging and serialization. Compressed and uncompressed likelihoods
agree within 1e-12; one-core and eight-core likelihood batches are identical.
A four-chain delta-trend fit with 30 warmup, 30 adaptation and 30 retained sweeps,
seed 41, used 61,262 likelihood rows and returned finite log likelihoods. This is
an integration check, not an efficiency or convergence comparison. The existing
BYOM coefficient-model and EMC2 mapping/posterior checks passed.

Scripts, native reference values and logs are in
[build/trends-20261017](../build/trends-20261017). From LMM, run
`Rscript build/trends-20261017/check.R`, `kernels-check.R` or `integration.R`
with the same directory prefix for the latter two. The integration EMC2 library
is private to that directory; the default native EMC2 installation is unchanged.

## Sequential predictive feedback, 2026-10-17

EMC2 owns a native trial loop, response generators and feedback callbacks.
BYOM adds a generic mapping cursor with prediction, feedback advancement and
state reset. The full-history and incremental paths call the same trend-kernel
prediction/update methods. Designs and operation buffers are prepared once;
feedback changes data channels without rebuilding designs. AccumulatR exposes
its existing race generator through a reusable one-trial native workspace.

With seed 41, generated feedback replayed through ordinary fitting mapping
agrees within 1e-12 for all ten sequential kernel families on LNR, delta push
mode, DDM and LBA. Changing the original responses and rewards leaves generated
responses, times and trajectories identical at the same seed. Further checks
cover shared kernels across mapping phases, condition-dependent learning rates,
accumulator-dependent initial values and final-trial resets. The refactor also
corrects Rescorla-Wagner's previously skipped reset on the final selected row.
All 21 built-in full-history kernel comparisons against native EMC2 still pass
at their matched effective settings. Native custom row-wise mapping passes too.

AccumulatR native and batch generation are identical at matched seeds with zero
trend weight, including ranked outcomes, missing responses and mixture
components. Nonzero-weight feedback replay passes for these cases. An
8-process predictive run with eight participants, two replicates and seed 45
preserves separate state and reproduces each generated trajectory on replay.
The existing BYOM coefficient-model and EMC2 mapping/posterior checks, native
incremental mapping check and AccumulatR simulation-context check passed.

The native DDM generator uses Drugowitsch's alternating-series rejection method,
following WienR. Across three drift/boundary/start settings with 12,000 draws
each, choice probabilities and mean decision times differ from their analytic
values by at most 1.63 estimated standard errors. The settings and individual
results are in `diffusion.csv`; this checks those moments, not the entire density.

A seed-53 LNR timing probe with delta feedback, 50 replicates and two accumulators
per trial took 0.032, 0.049 and 0.108 seconds for 1,000, 2,000 and 4,000 trials per
replicate, respectively. These timings include native mapping setup, simulation
and returned data assembly after observation preparation and callback compilation.
They are scaling measurements, not comparisons with the original R simulation.
Trials within a participant remain ordered; predictive parallelism distributes
participants across independent processes.

Reproduce from LMM with `Rscript build/sequential-20261017/check.R`, followed by
`more.R`, `diffusion.R` or `timing.R` in that same directory. Scripts and compact
logs are in [build/sequential-20261017](../build/sequential-20261017). EMC2 is installed
only in the private integration library under `build/trends-20261017/library`.
Custom ordered kernels with only a full-history callback still require an
incremental implementation before they can use generated feedback.

## Single-coordinate population proposals, November 2026

Four chains ran on R26 with eight cores, 500 warmup and 1,000 adaptation sweeps as upper bounds, and 2,000 retained draws per chain. The two builds used identical seeds (927 for Forstmann LBA and 20260924 for the other fixtures). The comparison build was `7d65301`. ESS is rank bulk ESS. Rows include construction and calibration. A row evaluates one likelihood factor at one parameter vector.

| Model | Worst Rhat, original / new | Minimum ESS, original / new | Minimum ESS per million rows, original / new | New rows | New callbacks | Mean rows per callback | Grouped rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| DDM25 | 1.010 / 1.010 | 601 / 554 | 287.6 / 255.9 | 2,165,916 | 1,802,649 | 1.20 | 17.9% |
| DDM100 | 1.021 / 1.033 | 279 / 350 | 27.6 / 33.7 | 10,380,050 | 8,994,978 | 1.15 | 14.4% |
| LNR | 1.007 / 1.007 | 342 / 342 | 136.0 / 131.1 | 2,610,985 | 1,872,028 | 1.39 | 30.7% |
| Forstmann LBA | 1.031 / 1.017 | 141 / 399 | 44.1 / 121.9 | 3,268,912 | 2,368,760 | 1.38 | 29.5% |
| Crossed DDM 8 × 5 | 1.011 / 1.010 | 568 / 518 | 102.7 / 91.5 | 5,661,698 | 4,593,855 | 1.23 | 20.3% |
| Crossed DDM 32 × 20 | 1.009 / 1.006 | 407 / 713 | 4.5 / 7.7 | 92,107,680 | 79,639,149 | 1.16 | 14.6% |

LNR retained identical draws and spent 95,456 rows on calibration. The LBA fit scheduled one added proposal per chain in 2,000 sweeps. Its ESS difference is a single-run result.

The separate Bisset2014 interaction validation used the paper's 23 participants,
26,595 trials, priors, 1 ms resolution and corrected AccumulatR likelihood.
Both runs used four chains, seed 20261125, 30 cores and the replication's
1,000-draw checkpoint interval. Diagnostics included population means,
covariance elements and participant deviations. The validation continued from
a discarded adaptation checkpoint. All construction, warmup, adaptation and
resume costs are included.

| Bisset interaction | Original, 5,000 | New, 5,000 | Original, 11,000 |
|---|---:|---:|---:|
| Maximum Rhat | 1.116 | 1.086 | 1.084 |
| Minimum bulk ESS | 25 | 38 | 47 |
| Median bulk ESS | 362 | 552 | 592 |
| Population mean of S1.sigma, bulk ESS | 39 | 217 | 53 |
| Population variance of S1.tau, bulk ESS | 34 | 94 | 47 |

The new run first passed Rhat < 1.1 at 5,000 retained draws per chain. It took
14,062,712 participant rows (8,668,528 retained-stage rows) and 12,980,829
callbacks in 23.7 sampler minutes. The original first passed at 11,000 with
24,454,382 rows (19,166,458 retained-stage rows) and 23,475,539 callbacks in
38.6 minutes. Mean same-participant batch size rose from 1.042 to 1.083 and
the fraction of rows in batches larger than one rose from 4.23% to 8.11%.
Both timings include sampling under the R26 load at the time of the run.

Calibration used 106,720 participant rows in 3,335 callbacks. It assigned
38.5% of sweeps to the S1.sigma mean, 33.9% to its scale and 20.1% to the
S1.mu scale. The slowest remaining quantity at the new endpoint was
participant 17's t0 deviation. The largest difference between the twelve
population means at the two stopping points was 1.65 combined estimated
Monte Carlo standard errors (root sum of squared standard errors).

The scripts and CSVs are under `run/population-axis` in the R26
`StimSelect_BYOM` analysis. The standard comparisons used `bench.R` with
`baseline` and `frozen`; `bisset-frozen.R` and `matched.R` ran and compared
the Bisset fits.

### Calibration cost and transfer

We compared the exhaustive pilot in `2ae0da4` and the descending width search on the same discarded states, with the same random directions. Elapsed seconds include construction of the scalar geometry. Each pilot ran once, exhaustive first. The fraction of fit rows includes all phases. The six cognitive benchmarks used the configurations above.

| Model | Calibration rows | Rows saved vs exhaustive pilot | Calibration wall seconds | Calibration share of fit rows | Change in minimum ESS per row vs sampler before scalar proposals |
|---|---:|---:|---:|---:|---:|
| DDM25 | 58,400 | 24.7% | 0.236 | 2.72% | -10.2% |
| DDM100 | 214,400 | 30.9% | 0.715 | 2.08% | +23.2% |
| LNR | 83,904 | 12.1% | 0.329 | 3.23% | -3.2% |
| Forstmann LBA | 63,840 | 3.7% | 0.244 | 1.95% | +176.9% |
| Crossed DDM 8 × 5 | 88,320 | 33.0% | 0.029 | 1.57% | -10.2% |
| Crossed DDM 32 × 20 | 1,720,320 | 18.4% | 0.541 | 1.88% | +72.1% |
| Crossed Poisson | 184,320 | 22.6% | 0.009 | 0.75% | +13.3% |
| Bisset interaction | 90,528 | 15.2% | 6.050 | 0.64% | See stopping comparison above |

Every selected width matched the exhaustive pilot. The largest cumulative-probability difference across these fits was below 1e-14. For Bisset, the first 128 retained draws of each chain matched exactly for fixed coefficients, deviations, covariance coordinates and factor log likelihoods. Its calibration share uses the completed 5,000-draw fit, substituting the measured new calibration cost.

The additional model used a Poisson log link, 120 subjects with correlated random intercepts and slopes in the fitted model, 12 crossed item intercepts, and 240 counts with unequal exposures. We used seed 20261127 for simulation and fitting, four chains and 2,000 retained draws per chain. The sampler before scalar proposals had minimum bulk ESS 854, median 6,404 and maximum Rhat 1.0042. The new sampler had 975, 6,370 and 1.0035. Its 24,703,964 factor rows used 19,693,825 callbacks, 1.25 rows per callback, with 22.1% of rows grouped. Scalar proposals accounted for 6.06% of retained-stage rows. Total retained-stage rows fell 0.02% relative to the earlier sampler.

For a production-only comparison on Bisset we restored the same four chains
at draw 128 and ran 300 further sweeps per chain on 30 cores. Using the
original full-scan frequency with scalar proposals disabled took 52.30 and
53.31 seconds (510,960 participant rows each). The learned mixture took 52.81
and 51.76 seconds (520,083 rows each). We alternated the order as
original, mixture, mixture, original. The observed 0.52-second difference
between the averages is smaller than the within-configuration timing ranges.

The width search and replay scripts, calibration timings, counts and diagnostics
are in `run/population-axis/audit` on R26. The allocation calculation uses one
background vector and one diagonal gain vector. A 768-coordinate arithmetic
probe on R26 took 0.45 ms per solve, compared with 28.3 ms for the dense
calculation, with maximum probability difference below 2e-16.

## Native fixture validation

The first native runs used 24 candidate vectors per factor, spanning ordinary
parameters and support boundaries. Maximum absolute differences from the
original Python/native likelihoods were 6.37e-12 (DDM25), 2.82e-11 (LNR), and
5.68e-14 (crossed DDM). Actual parity values and row counts are in the run's
separate parity JSON; sampler costs exclude those validation evaluations.

Unary diagnostics include all six original families: native hierarchy coordinates,
reported means/variances/covariances/correlations, participant-cloud features,
conditional population means, log densities, and every participant parameter.
Crossed diagnostics include each fixed block, each effect family, all log scales
and correlations, and each factor's and total log likelihood. The native runner
also reports some additional families, identified by name in the JSON.

Likelihood factor rows include discovery, construction, warmup, rejected proposals
and retained sampling. Observation rows follow the historical contract: DDM trial
counts and LNR multiplicity-weighted trial counts. The first LNR run originally
counted compressed trial rows; its total weighted count was recovered exactly
from per-factor counters and immutable multiplicities, without another sampling
run. Its per-stage counts remain explicitly labelled `compressed_trial_rows`,
because a stage-by-factor table was not recorded. Factor rows and all batching
and callback statistics are unaffected. Future runs use weighted observation
counts directly. Checkpoints of that first run preserve its original counters.
