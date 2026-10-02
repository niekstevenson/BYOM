# Benchmark evidence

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
