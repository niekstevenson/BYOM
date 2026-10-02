# EMC2 integration status

The EMC2 `BYOM` branch replaces estimation and parameter mapping with BYOM.
`lba.R` is the user's original Forstmann example, moved out of EMC2's `R/`
package-source directory. This list records incomplete integration work; it is
not a claim of feature parity with original EMC2.

## Remaining work

- **LBA sampling efficiency:** the latest runtime run reaches maximum rank
  Rhat 1.044 and minimum bulk ESS 80.76 at 1,000 warm-up + 4,000 retained draws.
  The slowest participant threshold coordinate (`B:zk1t`) still misses ESS 100.
  The sequential eight-worker comparison with current EMC2 dev is recorded in
  [BYOM's benchmark record](../../BENCHMARKS.md#lba-versus-emc2-dev-2026-10-01).
  The mechanism experiments and the original EMC2 target defect are recorded
  below. Likelihood and prior parity passed; original EMC2 is not ground truth.
- **Joint multiple-task models:** deferred by request (2026-09-30).
- **Observation models:** native replacements for the removed `DDMGNG()` and
  `multinomial_probit()` likelihoods. These are separate from the intentionally
  excluded SEM and individual-fitting group models.
- **Custom likelihoods:** BYOM currently accepts compiled providers; old EMC2
  custom R likelihood callbacks have no equivalent adapter.
- **Model comparison and calibration:** bridge evidence/Bayes factors, subject
  comparison, SBC and recovery helpers need implementations using the new draw
  representation. Their old implementations were removed.
- **User documentation:** migrate the supported specification, estimation and
  predictive workflows from the removed EMC2 vignettes. Restore useful design
  profiling through the current API.
- **Mapping extensions:** EMC2 trend execution and nonidentity coefficient
  pretransforms remain deferred; BYOM has staged native mapping declarations.
- **Design construction:** observation `design_matrix()` supports standard R
  formulas at setup. The separate `byom_model()` native mixed-formula grammar
  remains restricted.
- **Compression precision:** inherited string-based duplicate keys can merge
  numerically distinct covariates at extreme precision; replace those keys with
  exact row identities without changing ordinary compression semantics.

Intentionally outside the current baseline: SEM, standalone individual fitting,
group priors other than full Huang–Wand, and EMC2 crossed-group front-end support.

## Repaired in this audit

- Restored EMC2's `rt_resolution = 1/60` default. Rounding precedes duplicate
  compression and approximates the likelihood; `NULL` preserves recorded RTs.
- Restored standard observation formulas and contrasts through R's established
  formula machinery, once during setup; numerical mapping remains in C++.
- Native likelihoods reuse prepared trial multiplicities, including compressed
  repetitions, rather than summing through the original-length expansion.
- BYOM's mapping executor reads earlier operation outputs directly, removing a
  duplicate channel buffer and its copies. It now evaluates repeated built-in
  design/link values once and expands them at the likelihood boundary. Custom
  mapping stages retain their complete ordered rows.
- BYOM's `cores` argument parallelizes native guide fitting, chain algebra and
  EMC2 likelihood candidate batches. Observation preparation happens once on the
  main thread; workers use private C++ buffers and a shared immutable mapping or
  AccumulatR plan. Shared adaptation remains synchronized. Runtime comparisons
  are recorded in [BYOM's benchmark record](../../BENCHMARKS.md).

## Benchmark scope

Baseline: EMC2 `AccumulatR` commit `7d31b163`. Data: all 15,818 Forstmann trials,
19 participants, the nine-coefficient LBA design in `lba.R`. Matched priors:
population mean N(0, I), full Huang–Wand with df 2 and scale 0.3.
Each run called seed 927; no concurrent timing workloads. Original EMC2's default
forked worker RNG streams are not fixed by `set.seed()` alone, so its run is not
claimed to be exactly replayable. Full artifacts and scripts are
under `LMM/build/emc2-performance/` in the working checkout.

The bounded comparison uses three chains and 1,000 retained iterations:
original EMC2 50 preburn / 100 burn / 150 adaptation, BYOM 300 warm-up plus
adaptive construction. Original burn and adaptation used fixed horizons;
its normal burn criterion had not passed at 100 iterations. Its adaptation
uniqueness criterion did pass by 100 despite allowing 150. This bounded run is
not a comparison of unchanged default stopping policies.
Original uses three worker processes; BYOM is serial. All initialization and
adaptation likelihood costs are included.

## Observed results, 2026-09-30

| Run | Fit seconds | Total likelihood rows | Maximum rank Rhat | Minimum bulk ESS |
|---|---:|---:|---:|---:|
| Original, bounded 3-chain comparison | 101.31 | 11,676,103 | 1.0425 | 87.56 |
| BYOM before repairs, matched 3 chains / 300 warm-up / 1,000 retained / rounded RTs | 38.96 | 1,179,033 | 2.3480 | 3.74 |
| Original, literal `fit(emc)` defaults | 115.58 | 12,876,979 | 1.0118 | 315.80 |
| BYOM before repairs, default horizons / exact RTs | 239.63 | 2,498,977 | 1.7067 | 6.22 |
| BYOM after repairs, default horizons / restored rounded RTs | 59.77 | 2,275,029 | 2.0409 | 5.37 |

The original default run executed 50 preburn, 300 burn, 100 adaptation and 1,000
retained iterations per chain. BYOM's default horizons are four chains, 1,000
warm-up and 2,000 retained iterations, plus adaptive population construction
(150 sweeps before repairs, 100 after). BYOM timing includes a checkpoint every
100 iterations. Setup took 0.28–0.33 seconds, separately from the fit times above.
Diagnostics cover nine population means, nine scales, 36 correlations and 171
complete participant coefficients. These are single-run observations.

The apparent fourfold wall-time improvement does **not** establish improved
sampling efficiency: BYOM remains poorly mixed. For example, participant na1t's
log(t0) lag-one correlation is 0.993–0.997 after repairs, versus 0.211–0.339 in
original EMC2. BYOM's chain means remain separated and drift toward the original
fit. No sampler kernel or adaptation rule was changed in the mapping/compression audit.
The subsequent sampler investigation is recorded below.

Original default mean same-participant batch: 155.69 rows; grouped fraction 100%;
82,707 callbacks; 242.21 summed callback seconds across parallel workers.
Repaired BYOM: 3.72 rows; 93.73%; 611,757 callbacks; 47.30 callback seconds.
Repaired BYOM's construction, warm-up and production consumed 712,285, 469,545
and 1,093,199 likelihood rows respectively. Total compact observation evaluations:
original 2,986,204,956; repaired BYOM 521,202,605.

Compression reduces this data from 15,512 exact unique trials to 4,433 rounded
unique trials. The rounding changes the approximated likelihood; it is the
original default, not a target-preserving numerical optimization.

On identical 192-candidate panels, three repetitions over all 19 participants
(10,944 candidate/site evaluations), the mapping and reduction repairs improve
throughput about 22–25% at fixed RT precision. At batch 192, rounded likelihoods
took 0.281 seconds before and 0.224 after; original EMC2 took 0.192 seconds.
At batch 4, repaired BYOM took 0.222 seconds versus original's 0.325 seconds.
Thus the new evaluator has less callback overhead but still trails the original
at large batches. These measurements are separate from sampler cost and mixing.

The full LBA panels match original likelihoods within 9.1e-12. An additional
small probe passed all 14 retained endpoints: DDM, LBA, LNR, RDM, ordered
probit/logit, multinomial logit, CDM, SDM, HSDM, PSDM, PHSDM, MRI and MRI_AR1.
Its maximum original-parity error was 1.14e-13; compressed and uncompressed
results differed by at most 3.56e-15 at the same RT resolution. The probe covered
138 candidate/site evaluations per package, not end-to-end posterior convergence
for every endpoint. Existing staged-mapping, coefficient-model and R API checks
also passed, including in-place stages and transformed/interaction-only designs.


## Sampler investigation, 2026-09-30

Retained change: guide regression weights each squared prediction residual by
`1/(1+abs(actual likelihood difference))^2`, then refits the gradient after
projecting fitted curvature to positive semidefinite form. Only `src/guides.cpp`
changes. All fixed-kernel target corrections and the existing controller remain.
No new likelihood calls, tuning arguments or model-specific rules are added.
Continued adaptive convergence is still not established for arbitrary targets.

Matched single-seed comparisons include construction and rejected evaluations:

| Example | Iterations (warm-up + retained) | Rows before → after | Minimum ESS before → after | Maximum Rhat before → after | Min ESS/row ratio |
|---|---:|---:|---:|---:|---:|
| Full Forstmann LBA | 1,000 + 2,000 | 2,275,029 → 2,101,207 | 5.37 → 16.05 | 2.041 → 1.181 | 3.24 |
| DDM25 | 1,000 + 4,000 | 2,205,232 → 2,190,252 | 393.73 → 548.63 | 1.019 → 1.011 | 1.40 |
| LNR | 1,000 + 4,000 | 2,387,162 → 2,294,881 | 102.00 → 136.62 | 1.035 → 1.035 | 1.39 |
| Crossed DDM | 500 + 1,500 | 3,174,985 → 3,135,616 | 132.02 → 217.33 | 1.039 → 1.025 | 1.67 |

LBA seed: 927; native fixture seed: 20260924; four chains throughout. LBA
diagnostics use the 225 coordinates above; native fixtures additionally include
predictor, density, conditional-mean and derived population summaries. Ratios
compare minima within an example, not interchangeable diagnostic families across
examples. These runs do not establish repeated-seed performance or LBA convergence.
Some investigation jobs ran concurrently; timing is not the selection criterion.
All cost, batching, stage and callback measurements are in the saved artifacts.

The LBA baseline installed only 6 of 665 proposed guide refits. The repair installs
250. For comparison, baseline DDM installs 73/1,325 and LNR 60/988. Their recent
proposal-pair absolute likelihood differences have 95th percentiles 3.81 and 5.95,
versus 878 for LBA; differences over 1,000 occur 5/6,400, 0/4,864 and 228/4,864
respectively. Existing-guide prospective loss averages .140, .273 and .606.
Successful DDM/LNR fits therefore did not establish robust guide repair: their
initial geometry remained substantially more useful. Earlier LBA charts were
1.9–48 times too precise along the inspected t0 ridge.
Fresh finite differences repaired local curvature, but full runs using them still
mixed poorly. A controller failure also remains: some mechanisms are judged by
observations from before their guide changed and are rarely retried afterward.

Removing identifiable support-invalid pairs alone did not recover good refits.
Many huge finite likelihood drops are not identifiable support violations, and
summed likelihoods do not identify every floored observation. Removing or smoothly
weighting large drops helps, but post-fit curvature projection also changes the
optimal gradient. Simply retaining its old fitted value was inconsistent with the
regression objective. The two-part repair above improved full runs even though
held-out prediction improvements on the saved pairs were modest.

Experimental full runs refreshed all four charts each learning window. With the
original controller this gave ESS 15.04 / Rhat 1.214 at 2,479,237 rows. Forcing local
MH gave 25.08 / 1.123 at 1,941,205 rows; extending that same chain to 4,000 retained
gave 40.33 / 1.081 at 2,682,585 rows. Mixture-chart PCN and empirical random walks
(with and without covariance shrinkage) did not improve the 2,000-draw minimum
beyond the simple refreshed MH run. These variants are not installed or retained
in the sampler. They isolate limitations; they do not rule out better-tuned or
conditional empirical proposals.

A four-candidate i-SIR prototype, also with all-chart refreshes, reached minimum
ESS 75.74 and maximum Rhat 1.0445 at 1,000 warm-up + 4,000 retained iterations and
3,822,509 likelihood rows. Mean same-factor batch size was 9.77, grouped fraction
99.75%. Population mean/scale/correlation minimum ESS was 685/371/341. This improves
on refreshed single-proposal MH at the same horizon but still misses individual
ESS 100. It remains an isolated prototype, not part of the automatic sampler.
Its fixed-kernel HW/Gaussian stationarity and selected-cache check passed.

Experiment sources, exact patches, isolated libraries, paid diagnostic costs and
saved fits: `build/lba-deep-audit/`. Existing guide mathematics checks passed.
No EMC2 source changes were made during this sampler investigation.

## Original EMC2 target check

Original EMC2 is not an exact posterior reference. Its sample-stage
`new_particle()` includes a proposal centered on the current participant vector,
then importance-resamples candidates and the incumbent using that same forward
mixture density. The usual independent-resampling cancellation requires a proposal
fixed conditional on the other parameters; the current-centered component breaks
that argument, and there is no reverse-center correction.

An isolated test calls the actual original function with a nine-dimensional
standard-normal posterior, 20,000 independent exact starts, 150 proposals and
the default proposal proportions. Adaptation is frozen. One transition gives an
average second moment of 0.95385, a paired change of -11.13 standard errors.
Changing only the random-walk center to a fixed zero vector gives 1.00227 and
-1.14 standard errors. The two tests used 6,040,020 analytic likelihood rows in
40,000 callbacks, including the proposal-count minimum enforced by EMC2.

This demonstrates a stationary-target failure in that original transition. It
does not quantify bias in the LBA fit, prove BYOM convergence, or excuse a target
mismatch. Matching original EMC2's posterior means is therefore not a correctness
criterion. Scripts, results and the detailed-balance calculation are under
`build/lba-followup/original-kernel/`; the original package was not edited.

## Automatic batched proposals

The retained follow-up adds one local mechanism: eight-candidate independent
resampling with exact likelihood/prior/proposal weights. Fresh finite-difference
charts are paid for only where that mechanism is selected. Its guide is separate
from the passive guide used by existing local and global transitions; overwriting
the latter with fresh local charts damaged global movement on DDM.

The existing reward remains. Selection first chooses a slice dimension, then
compares a fresh reward draw for it against Metropolis and independence resampling.
Exploration is balanced across these three families. This removes the advantage
slice previously received merely from having many candidate dimensions. No
mechanism is permanently excluded or selected by a performance cutoff.

Models with compiled likelihood-invariant shifts between random terms also use
eight structural/covariance Gibbs scans between paid updates. These address
crossed variance allocation without likelihood calls. Applying the extra scans
to nested LBA reduced its ESS; nested models retain their previous schedule.
The distinction is the existence of an algebraic shift in the design, not a
benchmark name or an observed ESS threshold.

Four chains, unchanged seeds and diagnostic families, all initialization,
adaptation, refresh and rejection rows included:

| Example | Warm-up + retained | Minimum ESS | Maximum Rhat | Total rows | Min ESS/row versus robust guide repair |
|---|---:|---:|---:|---:|---:|
| LBA | 1,000 + 4,000 | 89.75 | 1.0421 | 3,425,506 | 3.63× |
| DDM25 | 1,000 + 4,000 | 599.79 | 1.0082 | 2,183,167 | 1.10× |
| LNR | 1,000 + 4,000 | 225.34 | 1.0189 | 2,230,258 | 1.70× |
| Crossed DDM | 500 + 1,500 | 257.06 | 1.0264 | 3,263,893 | 1.14× |

The matched LBA baseline was extended to 4,000 retained: ESS 21.87, Rhat 1.1301,
3,032,348 rows. The other baselines are the robust-guide runs above. This is one
seed per benchmark, not evidence of uniformly improved performance. The retained
combination was tested as the same nested schedule on LBA/DDM/LNR and the extra
scan schedule on crossed DDM. Setup fixes for fewer chains and frozen adaptation
do not affect these four-chain online comparisons.

| Example | Warm-up rows | Production rows | Mean rows/callback | Grouped rows | Callbacks | Callback seconds | Wall seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| LBA | 566,959 | 2,146,262 | 5.57 | 96.94% | 615,096 | 72.41 | 93.21 |
| DDM25 | 426,946 | 1,459,187 | 4.38 | 98.47% | 498,935 | 29.41 | 44.32 |
| LNR | 356,293 | 1,146,820 | 4.54 | 96.42% | 491,534 | 34.75 | 61.23 |
| Crossed DDM | 602,798 | 1,609,528 | 5.19 | 98.26% | 629,206 | 3.63 | 12.41 |

Remaining total rows are initialization, population construction and initial
geometry. Some jobs ran concurrently; timings are descriptive. Full stage,
observation-row and callback costs are saved with each fit.

Other tested approaches remain experiments, not sampler options. Always-on K8
with fresh charts reached LBA ESS 354.14 / Rhat 1.0193 at 5,342,509 rows, but lost
60–75% of ESS/row on the transfer benchmarks. K32 used 14,462,509 rows for ESS
320.04. K8 without fresh charts gave ESS 5.67 / Rhat 1.887: batching alone did
not fix bad geometry. A learned conditional K4 proposal reached ESS 147.28 but
lost 18–55% on transfers. Random-direction and eigenvector line slices remained
poor at the tested widths. Spectral rewards, longer surrogate trajectories,
rotating chart refreshes, frozen adaptation, sequential batched Metropolis and
uniform population reduction were also tested; they are not retained.

The fixed iSIR transition passed an independently initialized Huang–Wand/Gaussian
stationarity probe, including selected likelihood caches and row accounting.
Existing continuation and cache tests pass with the new version-5 checkpoint;
old checkpoints are intentionally unsupported. BYOM was installed with the
retained changes. No EMC2 source was changed. Continued-adaptation convergence
remains unproved; the original-kernel defect does not resolve that limitation.

Exact sources, configurations and results: `build/lba-followup/`, especially
`controller/local-guide-family/`, `controller/local-guide-family-free8/`,
`target-probe/` and `original-kernel/`. Independent resampling uses the extended-
target construction studied by Andrieu, Lee and Vihola
([primary paper](https://arxiv.org/abs/1312.6432)); it needs density values, not
gradients. Here each update costs eight rows per affected likelihood factor,
evaluated together, plus separately charged guide construction.
