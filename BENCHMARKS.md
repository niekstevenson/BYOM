# Benchmark evidence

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

The [compact artifact](build/optimization-20261003/evidence.rds) contains every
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

The compact [comparison artifact](build/comparison-20261002/evidence.rds) contains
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

[build/adoption/evidence.rds](build/adoption/evidence.rds) contains configurations,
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
[build/conditional-followup/evidence.rds](build/conditional-followup/evidence.rds).
The original conditional study is in
[build/conditional/evidence.rds](build/conditional/evidence.rds). Detailed earlier
reports, removed implementations and the original EMC2 comparison are preserved
in commit `9021a48`. Current executable fixture instructions are in
[examples/benchmarks/README.md](examples/benchmarks/README.md).

The refresh ordering follows the requirements for
[Metropolis–Hastings within partially collapsed Gibbs](https://arxiv.org/abs/1309.3217):
draw auxiliaries, integrate covariance out for sequential effect updates, then
restore covariance. This uses likelihood/density values and preserves the target
for fixed tuning; it does not license simultaneous collapsed updates using stale
scatter. Recent [conditional-conductance results](https://arxiv.org/abs/2403.09416)
explain scaling under model assumptions, not a universal LBA guarantee. Their
query cost depends on the constituent kernels; our likelihood counts are measured.
