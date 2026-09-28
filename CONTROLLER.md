# Learning guides and local mechanisms during MCMC

Use `sample_mcmc(model, 4000, warmup=1000, adapt_mechanisms=True)` to learn
through both warm-up and retained sampling. `True` and `"online"` are equivalent;
`"warmup"` learns the same mechanisms but freezes before retention. `False`
keeps the original sampler and remains the default. The benchmark equivalents
are `--adapt-mechanisms` and `--adapt-mechanisms warmup`.

The controller uses the compiled factor graph, paid likelihood values and
observed trajectories. It contains no benchmark labels or native coordinate
names. Local updates query only their incident factors. Guide fitting stays
factorwise, with no dense covariance across all sites.

## Guide learning without new likelihood queries

`graph_guidance.py` separates recent fitting, prospective prediction and
historical coverage. Each has a bounded buffer of 256 current/proposed endpoint
pairs per factor, including rejected proposals. Unsupported endpoints are
counted separately. The regression response is the likelihood difference minus
the current quadratic's predicted difference; constants cancel. The design has
linear and symmetric quadratic differences, with columns scaled to remove
coordinate units.

Generalized cross-validation chooses a ridge penalty for the correction,
including zero penalty and the unchanged chart as candidate endpoints. This
replaces fixed mismatch, movement, persistence and percentage-improvement
thresholds. All recent pairs train a shadow candidate. It cannot replace a chart
until it has predicted proposals observed after its construction. A uniform
reservoir represents up to 256 of those later pairs across the whole next
window, instead of retaining only its final proposals. Birth counters prevent
training observations from becoming prospective evidence after a short window
or checkpoint resume. The first window can promote an existing chart but cannot
install a regression.

These are dependent, adaptively generated observations, so GCV is practical
regularization and prospective scores remain conditional on the regions the
sampler visits. Neither supplies an IID validation theorem. Curvature is
projected to positive semidefinite form before evaluating the candidate.

Existing charts and the new candidate are compared using
`1 - exp(-abs(actual_difference - predicted_difference))`. This bounded overlap
proxy uses the natural scale of a log Metropolis correction. A Bayesian
bootstrap weighting of the prospective pairs selects a chart; there is no
required 20% improvement and no permanent exclusion after a poor window.
The bootstrap is a soft selection heuristic, not calibrated posterior odds
for improved ESS.

The separate archive merges historical pairs with the new window reservoir.
It represents pair midpoints and unoriented directions in fixed first-window
median/MAD coordinate scales. An arctangent transform bounds the influence of
remote rejected points. Greedy max-min compression retains geometric coverage,
starting from a central representative; exact duplicate encodings keep the
older witness. The largest distance matrix is 512 by 512 per factor at an
update, not at each likelihood call. The archive is a set of observed coverage
witnesses, not a posterior sample or a global quadratic training distribution.

Promoting an existing chart swaps it with chart zero and preserves the bank.
Installing a regression selects companion charts by their combined prediction
coverage on the archive. Old chart zero has no automatic privilege over an
older chart that better preserves historical geometry. The bank does not grow;
a single-chart guide cannot preserve a companion. Replacement rebuilds guide
objects and clears geometry caches. The existing corrected mixture combines
incident factor charts by common component index; this is not a Cartesian
mixture of independently selected factor charts.

Finite memory can still lose rare regions, and bounded coordinates can merge
very remote regions. The existing mixture-proposal mechanism remains unchanged.
An archive preserves visited information; it cannot discover an unvisited mode
or establish containment of the adaptive kernels.

Routine guide learning costs **zero additional likelihood rows**. Initial
finite-difference construction is unchanged and fully charged. The old selective
finite-difference refit path was removed from this controller. Thus adaptation
frequency no longer makes an automatic commitment to buying more probes.

## Learning slice dimension and frequency

`graph_selection.py` considers Metropolis and every slice dimension `1..d` for
a random-effect level of dimension `d`. The slice subset is uniform in whitened
coordinates. Its exact auxiliary/likelihood correction is unchanged, and every
rejected bracket is billed.

One method per level is held for a learning window, shared across chains.
Predictor projections avoid rewarding coefficient shifts that leave likelihoods
unchanged. Linear, squared and cross-product features are whitened using the
first window; feature scales are fixed at the same time so every historical
reward uses the same units.
Displacements at lags 1, 4 and 16, divided by lag, penalize reflection without
exploration. A lower feature quantile supplies a mixing proxy, divided by actual
row cost. Global sweep costs are allocated by factor incidence.

The mean log reward across chains contributes one observation per learning
window. Empirical variation between window averages supplies uncertainty;
chains sharing the same learning conditions do not count as separate window
replicates. For a fixed chain count and the same observed windows, this preserves
the previous cumulative mean reward exactly. For tried methods, an empirical-Bayes
inverse-chi-square model moderates each level/method's window variance using
within-cell residuals across the same term. Residual marginal likelihood fits
the pooling scale and strength, including the common-variance limit. Differences
between mean rewards do not enter that fit. Student-t draws propagate the
remaining variance uncertainty; no fixed pseudo-count is added. This avoids
treating two nearly identical window rewards as strong precision evidence.
With fewer than two replicated cells or no positive residual information, the
provisional pooled/local variance rule remains in use. Observations from other
levels inform untried dimensions as before.

The mean reward itself can change as guides and local states change. Each
level/method therefore has a scalar random-walk mean, with observation noise
and process variance sharing its fitted cell variance. A term-wide drift
fraction is fitted by the innovation marginal likelihood, including both the
zero-drift and zero-observation-noise endpoints. The clock is completed learning
windows. Variance pooling is fitted to these innovation residuals, with the
innovation determinant included when comparing drift rates. Flat initial means
use the first observation without counting it as residual evidence.

At zero drift this recovers the stationary moderated model. Positive fitted
drift increases uncertainty while a tried method is unobserved, and new rewards
update its estimated current quality. There is no fixed forgetting horizon or
forced refresh interval. Historical cumulative `scores` remain available;
`current_scores` report the filtered estimates actually used for selection.
The Student-t draws concern latent current means, not noisy future rewards.
Simulated reward draws estimate how
often each method looks best. These frequencies replace the
80:20 preference, cubic reward exponent, 20% Metropolis floor and slow-motion
trigger. All methods retain inverse-window-count exploration. This learns both
dimension and slice frequency; it does not equate slice's eventual acceptance
with efficient movement.

The uncertainty model is heuristic: adjacent windows remain dependent, warm-up
is transient, and changing guides alter the reward distribution. The fitted
variance-prior parameters and drift rate are plug-in estimates, not integrated uncertainty.
Its winner
frequencies are not posterior probabilities of optimal ESS. Final retained
ESS and Rhat remain necessary evidence about the whole composed sampler.

## Continued adaptation and its mathematical scope

Windows begin at 64 sweeps (four times the largest reward lag). Subsequent
window lengths are `64 + j + U{0,...,floor(sqrt(64+j))}` after `j` completed
windows. The randomized, slowly growing clock keeps learning throughout a
5,000-sweep run and reduces update frequency eventually. Its RNG and partial
window are checkpointed. This is an AIR-inspired schedule, not an automatic
proof of convergence for these models.

Online mode keeps learning charts and method choices after retention begins.
It also continues the existing diminishing-gain Metropolis scale and covariance
Hamiltonian step-size updates, and refreshes scalar-coordinate allocations
from the rolling covariance history. Scale adaptation counts actual Metropolis
updates, not slice acceptances. The declared target and true likelihood stay
unchanged.

For any fixed choice of guide, method and tuning, the component transitions
preserve the declared Huang–Wand target. That fact does **not** establish
stationarity of the entire history-dependent process. Adaptive convergence
results need additional conditions such as containment or simultaneous drift;
these have not been proved for this generic black-box family. Exact correction
remains in each transition, but online sampling has a weaker guarantee than
freezing before retention. The `"warmup"` mode supplies that comparison without
changing controller algorithms.
The modes also differ in switching cadence: online learning holds a method
through an attribution window, whereas frozen sampling draws from its fixed
mixture every sweep. Their end-to-end comparison does not isolate adaptation
from that cadence change.

Not every constant has disappeared. The three 256-pair memory bounds, geometric
archive metric, feature family,
reward lags/quantile, first-window whitening, 256 cheap uncertainty draws and
initial window length remain design/resource choices. Existing Metropolis/HMC
acceptance targets and numeric stability bounds also remain. Learning all such
choices recursively would add another controller; the present change focuses
on the former mechanism vetoes and the warm-up boundary.

## Accounting and continuation

`result.mechanism_diagnostics` records mode, phase, guide regressions and chart
choices, historical and current local rewards and uncertainty scales,
fitted drift and variance-prior parameters,
window boundaries, probabilities and
actual production usage/rows. All true likelihood calls retain standard factor,
kernel and stage accounting. Regression and bootstrap work have no hidden oracle
calls. Mean same-site batch sizes and grouped fractions remain separate metrics.

Checkpointing saves both controller RNGs, partial learning windows, paid-pair
buffers, shadow candidates, archive metric, complete window-mean reward observations,
installed guides, scales,
covariance-history allocations and chain
states. Online learning never resets or finalizes merely because a requested
retained horizon ends, so extending a run follows the same trajectory as a
single uninterrupted run (apart from the separately charged cache verification).
Enabled controller checkpoints from earlier controller versions require their
original code; the controller fingerprint now records version 6 and the
adaptation mode. Version 3 counted chain rewards separately, so its stored
counts and scatter cannot be reinterpreted as window-average statistics.
Version 4 used unmoderated window variances; version 5 added stationary variance
moderation. Version 6 adds learned reward drift. The reported uncertainty
is the Student-t scale (a standard deviation at the normal/common-variance limit),
not generally the Student-t standard deviation. In each window's
`variance_prior`, null means insufficient residual information; null `degrees`
denotes the fitted common-variance limit, and `scale` is a variance scale.
With drift fraction `h`, the cell variance multiplies process variance `h`
per window and observation variance `1-h`. Reward observations add storage
linear in levels times completed windows, without covariance matrices across
participants.

The [online-adaptation review](../output/lmm-online-20260925/LITERATURE.md) and
[memory-study review](../output/lmm-memory-20260925/LITERATURE.md) record
the oracle, query cost, batching and theorem assumptions of the motivating
papers. Single-seed benchmark comparisons measure practical behavior;
convergence diagnostics alone do not establish the absence of adaptive bias.

## Sparse uncertainty and stale reward evidence (version 6)

The [targeted LNR investigation](../output/lmm-lnr-repair-20260928/DIAGNOSIS.md)
found two distinct problems. In version 4, uncertainty dropped by more than
10-fold after just two similar rewards in 51 of 186 level/method cells.
Moderating those variances improved saved-path prediction and fresh DDM runs,
but worsened LNR minimum ESS/row by 26.2%. Better uncertainty alone was
insufficient.

Some methods also retained only early warmup evidence after many guide changes.
A controlled LNR probe discarded completed warmup reward statistics while
preserving guides, tuning, RNG state, window clocks and the pending window.
Minimum ESS/row improved 69.2% over the variance-only repair. The previously
dormant zk1t Metropolis route was retried, and its observed reward roughly
doubled. This supports stale warmup evidence as a practical problem on this
trajectory; it does not establish a universally good forgetting interval.
The reset is an experimental artifact, not an added public mechanism.

Version 6 instead fits reward drift throughout learning. It adds no oracle
calls, reward features, benchmark rules or fixed forgetting rate. The zero-query
prospective check showed a modest predictive-density gain, with mixed results
for sparsely observed cells. The
[model derivation and primary literature](../output/lmm-lnr-repair-20260928/DYNAMIC_REWARD_LITERATURE.md)
state its working assumptions and distinguish current-mean uncertainty from
future-reward uncertainty.

Fresh runs use four chains, seed 20260924, one worker/BLAS thread, and the same
construction budgets as the version 4 references. All rows below include
construction, population, warmup, rejection and retention. DDM and LNR use
1,000 warmup + 4,000 retained sweeps; the small crossed case uses 500 + 1,500,
and the larger crossed case uses 500 + 4,500. Population construction adds
100 sweeps for LNR and 50 for the other cases.

| Model | Total rows | Min ESS | Max Rhat | ESS/row vs version 4 | ESS/row vs version 3 |
|---|---:|---:|---:|---:|---:|
| DDM25 | 2,189,939 | 473.90 | 1.00596 | +22.2% | +12.1% |
| LNR | 2,354,161 | 167.29 | 1.03693 | +53.7% | -22.4% |
| Crossed DDM 8 × 5 | 3,178,900 | 189.12 | 1.03243 | -5.2% | +96.0% |
| Crossed DDM 25 × 12 | 43,717,856 | 532.26 | 1.01257 | +21.4% | +17.7% |

Every LNR family's minimum ESS/row improved over version 4, by 3.3–128.1%.
This is partial recovery: most remain less efficient than version 3. DDM's
density family loses 6.3% against version 4 despite the overall improvement.
Small crossed participant effects lose 11.0%, while participant correlations
and item effects gain 15.1% and 18.5%. These tradeoffs did not trigger a hard
mechanism veto. The larger crossed limiting fixed log_sv coordinate gains
21.4%, but participant and item effects lose 5.4% and 3.3%; participant
correlations gain 6.8%. All four final runs meet ESS > 100 and Rhat < 1.05
for every declared family. The dynamic policy did not retry zk1t Metropolis on this run;
its local improvement came with other allocations. Aging increases uncertainty,
not a guarantee of revisiting every method in a finite run.
In LNR, the fit used zero drift in six identified early windows and positive
drift throughout production. It revisited kd6t Metropolis after no repeat since
sweep 64; filtered and historical rankings differed in 14.2% of production
level/window comparisons. Seventy of 266 level/method cells still received no
trial. The [recorded policy behavior](../output/lmm-lnr-repair-20260928/DYNAMIC_LNR_BEHAVIOR.md)
separates those facts from causal claims about posterior ESS.

The [complete lineage record](../output/lmm-lnr-repair-20260928/FINAL_REPORT.md)
includes the variance-only and reset experiments, all diagnostic families,
stage costs, batching, physical callbacks and timing. Same-site mean batches
for the four dynamic runs are 3.814, 3.747, 4.576 and 3.851; grouped fractions are
95.80%, 93.10%, 96.91% and 96.50%. The eight fresh benchmark lineages spent
61,520,919 factor rows, including the variance-only and reset experiments.
No second seed or reused initialization was used. These single-seed results do not establish general
superiority, target accuracy or performance with hundreds of participants.
The focused mathematical filter/likelihood check, sparse-variance and chain
replication checks, and existing online checkpoint continuation check pass.

## Window-average uncertainty evidence (version 4)

Version 4 merges one chain-averaged log reward per learning window; the reward,
method menu, exploration and all other adaptation are unchanged. Four fresh
candidate runs used four chains, seed 20260924, one worker and one BLAS thread.
The version 3 references were completed memory-v1 runs whose sampler source and
benchmark inputs matched exactly. No reference draws or fitted proposals
initialized the candidates. DDM and both crossed cases used 50 population
sweeps; LNR used 100, in addition to the displayed iterations.

| Model | Warmup + retained | Total new rows | Min ESS | Max Rhat | ESS/row vs version 3 |
|---|---:|---:|---:|---:|---:|
| DDM25 | 1,000 + 4,000 | 2,193,320 | 388.51 | 1.01543 | -8.2% |
| LNR | 1,000 + 4,000 | 2,359,915 | 109.14 | 1.05600 | -49.5% |
| Crossed DDM 8 × 5 | 500 + 1,500 | 3,204,337 | 201.17 | 1.03683 | +106.9% |
| Crossed DDM 25 × 12 | 500 + 4,500 | 43,654,554 | 437.86 | 1.00810 | -3.0% |

Every ESS/row comparison includes construction, warmup, rejection and retention.
The result is mixed. Small crossed participant-effect and participant-scale
ESS/row rose 120.4% and 108.4%. In the larger crossed case participant and item
effects rose 10.9% and 9.7%, but participant correlations fell 9.3%; fixed log_sv
remained limiting and fell 3.0%. Every declared LNR family's minimum ESS/row
fell, by 29.1–52.1%, and its individual-effect maximum Rhat reached 1.056.
DDM's minimum ESS/row fell 8.2% while maximum Rhat improved. These single-seed
results do not establish a general efficiency improvement or a target-accuracy
improvement; they did not trigger a mechanism veto or benchmark-specific rule.

Mean same-factor batch sizes were 3.798, 3.712, 4.477 and 3.866 in table order;
95.66%, 92.80%, 96.40% and 96.63% of rows were grouped. The four new benchmark
runs spent 51,412,126 factor rows. Full stage costs, physical callbacks,
callback seconds, wall time and all family diagnostics are recorded in the
[comparison](../output/lmm-window-rewards-20260928/REPORT.md).

A zero-query replay on identical baseline reward histories confirms unchanged
mean rewards but non-monotone uncertainty changes. Median new/old standard
errors were near one. With exactly two visits they were only 0.758 on DDM and
0.657 on LNR: the sample variance of two window means is itself noisy. This
explains an estimator limitation, not the causal reason for the observed mixing
changes. The [replay](../output/lmm-window-rewards-20260928/REWARD_UNCERTAINTY_REPLAY.md)
separates that arithmetic from the different candidate trajectories.

The chain-duplication test and existing online checkpoint continuation/accounting
test passed. All candidate checkpoints count exactly one reward observation per
scored window. No reward-feature extension, extra likelihood probe, additional
seed, or larger model was introduced in this study. The change adds no storage
dimension and retains factorization; hundreds of participants remain untested.

## Persistent-memory evidence

These results use `output/lmm-memory-20260925/source/memory-v1/LMM`, before
the version 4 window-average uncertainty change.
Four chains used seed 20260924, one worker and one BLAS thread, with fresh
construction and starts. Comparisons reuse completed results, not fitted guides
or posterior draws. Every row includes construction, warm-up, rejection and
production. The reference below is the previous online controller, `3f6f322`.

| Model | Warm-up + retained | Total likelihood rows | Min ESS | Max Rhat | ESS/row change |
|---|---:|---:|---:|---:|---:|
| DDM25 | 1,000 + 4,000 | 2,197,146 | 423.95 | 1.01902 | +3.9% |
| LNR | 1,000 + 4,000 | 2,354,779 | 215.76 | 1.02536 | +48.6% |
| Crossed DDM, 25 × 12 | 500 + 4,500 | 43,947,173 | 454.43 | 1.01368 | +1.8% |
| Curved skew ridge | 500 + 4,500 | 1,160,680 | 261.79 | 1.01518 | −13.7% |

Population construction used 100 sweeps for LNR and 50 for the other models,
separately from those counts. All four final runs met ESS > 100 and Rhat < 1.05
in every declared family. These are single-seed observations, not general
improvement guarantees. The ridge loss remains part of the evidence; it did not
trigger a hard mechanism veto. All ridge family minima lost efficiency against the
previous online controller, while every LNR family improved. DDM's cheap gain
became small at the longer horizon, and its maximum Rhat increased.
The large crossed result was mixed by family: participant effects lost 18.9%
ESS per row and participant correlations lost 6.3%, while participant scales
gained 16.3%. Item effects and scales lost 4.2% and 7.6%. Its limiting fixed
`log_sv` coordinate gained 1.8%, matching the aggregate result; aggregate
efficiency remained 190.1% above the original non-controller baseline.

At 500 warm-up plus 1,500 retained sweeps, minimum ESS per row improved by
56.4% on DDM25, 152.8% on LNR and 67.9% on crossed DDM 8 × 5. LNR still had
ESS 49.24 and Rhat 1.08781; crossed DDM had ESS 97.26 and Rhat 1.03755.
The small crossed result remained 40.6% less efficient than the original
non-controller baseline. Its participant-effect and item-family minima also
lost efficiency against the previous online controller, despite the improvement
in its overall worst coordinate.

Two fresh cheap ablations retained prospective scoring and the larger 256-pair
regression fit, but chose companions using only the current window. Removing
persistent archive selection reduced ESS per row by 27.4% on DDM25 and 50.3%
on LNR; every declared family minimum fell. DDM's Rhat nevertheless improved
to 1.01892. This supports an incremental archive contribution on these tested
trajectories. It isolates the whole archive policy, including geometric
compression, rather than historical age alone. Comparisons against `3f6f322`
also include prospective selection, whole-window reservoirs and training on
256 instead of 128 pairs, so they cannot attribute all changes to memory.

An independent nonlinear target with two unequal-width Gaussian-mixture
likelihoods has analytic conditional moments and a scalar quadrature reference.
Both implementations installed substantive guide changes during retention.
The new sampler used 92,997 rows, ESS 957.99 and Rhat 1.00447, losing 25.2%
ESS per row against the previous controller. Its tau-mean error was −0.00211,
or −0.19 descriptive joint-chain batch-error units. Its joint right-region
probability was low by 0.02035, or −1.83 such units at batch size 100
(−2.27 to −1.40 across the reported batch sizes). Those are mixed accuracy
observations, not a bias verdict or a resolution of the earlier quadratic
probe's tau discrepancy. Tau-squared has infinite posterior variance; its
batch error is not a calibrated finite-variance MCSE. See the
[known-target comparison](../output/lmm-memory-20260925/KNOWN_MIXTURE_COMPARISON.md).

Zero-query inspection found that almost all final cheap-run archive pairs were
absent from the recent FIFO. Companion charts improved pointwise archive
prediction coverage. This confirms distinct stored information, not posterior
mass coverage or effective use by the common-index mixture proposal. Pair ages
were not recorded, and some differences can come from within-window reservoir
sampling. See the [memory inspection](../output/lmm-memory-20260925/MEMORY_BEHAVIOR.md).

Routine guide learning bought no extra likelihood rows. Same-factor mean batch
sizes for the longer DDM, LNR, crossed and ridge runs were 3.792, 3.727, 3.804
and 3.908; respectively 95.65%, 92.90%, 96.13% and 95.13% of rows were grouped.
The full crossed run installed 1,583 regressions and promoted 4,915 old charts.
The study billed **57,343,270 likelihood rows across 11 fresh lineages**,
including both nonlinear probes and both ablations. Historical references were
not billed again. The
[complete ledger](../output/lmm-memory-20260925/RESULTS.md) reports every lineage,
family comparison, stage cost, physical callback count, callback time, wall time
and reproduction configuration. No second seed or broad validation campaign was
run. Compilation and four focused checks passed, covering future-only candidate
selection, persistence after FIFO turnover, reflection-sensitive rewards, row
accounting and exact checkpoint continuation through partial adaptation windows.

## Previous online-controller evidence (`3f6f322`)

That implementation matches the study's frozen `source/online-v2/LMM`.
All runs used four chains, seed 20260924, one worker and one BLAS thread, with
fresh construction and starts. Only immutable data and completed comparison
results were reused. The table reports the minimum rank bulk ESS and maximum
rank-normalized split Rhat across all declared diagnostic families. Rows include
initial construction, warm-up, rejected proposals and retained sampling.
Population construction used 100 sweeps for LNR and 50 for the other models,
separately from the displayed warm-up and retained counts.

| Model | Warm-up + retained | Total likelihood rows | Min ESS | Max Rhat | ESS/row vs original baseline | ESS/row vs previous controller |
|---|---:|---:|---:|---:|---:|---:|
| DDM25 | 1,000 + 4,000 | 2,197,967 | 408.32 | 1.01063 | −3.9% | −10.7% |
| LNR | 1,000 + 4,000 | 2,363,630 | 145.76 | 1.03387 | +154.6% | +15.2% |
| Crossed DDM, 25 × 12 | 500 + 4,500 | 44,024,207 | 447.11 | 1.01124 | +185.0% | +245.2% |
| Curved skew ridge | 500 + 4,500 | 1,156,514 | 302.23 | 1.01412 | +214.0% | +300.3% |

The previous controller is `f1940a1`, not the new controller with learning
stopped at warm-up. All four final runs met ESS > 100 and Rhat < 1.05. These
thresholds describe the results; they did not decide whether to retain a
mechanism. The DDM cost regression is retained alongside substantial gains on
LNR, crossed effects and the curved ridge. No second seed was run.

The cheap 500 + 1,500 comparisons against the **new** warm-up-only mode improved
ESS per row by 136.7% on DDM25 and 49.0% on LNR. Those runs also differ in method
switching cadence, as described above. The small 8 × 5 crossed run remained
weak: 3,209,074 rows, ESS 58.01, Rhat 1.07962, and ESS per row 2.4% below the
previous controller and 64.6% below the original baseline. A strong larger
crossed result does not erase that failure to mix well at the cheap horizon.

Family-level results matter. On the full crossed model, participant effects
and correlations improved ESS per row by 344% and 331% versus the original
baseline; fixed `log_sv` became limiting and was 1.6% worse per row. Every
declared LNR and ridge family improved against that baseline. DDM was mixed:
native/reporting and raw families lost efficiency, while conditional and
individual families improved. See the
[family comparisons](../output/lmm-online-20260925/FINAL_FAMILIES.md).
These combined runs do not isolate guide learning, slice selection and scale
adaptation as separate causes.

| Model | Mean rows per same-factor callback | Fraction in batches > 1 |
|---|---:|---:|
| DDM25 | 3.796 | 95.72% |
| LNR | 3.736 | 93.05% |
| Crossed DDM, 25 × 12 | 3.796 | 96.10% |
| Curved skew ridge | 3.978 | 95.74% |

Batching worsened relative to the previous controller, whose corresponding
means were 4.278, 4.546, 4.222 and 4.625. Slice brackets finish at different
steps across chains. That is a real trade-off even where ESS per row improves.
The full crossed run installed 2,562 regression charts and promoted 6,740
existing charts; it had 45 retained learning windows. Routine guide learning
bought no new likelihood rows in any run.

A small analytic Huang–Wand Gaussian target provides an independent moment
comparison. The final version used 91,203 rows; its independent callback counter
reconciled with reported costs. Its largest standardized discrepancy was
E[tau]: 1.419905 versus quadrature 1.400871, or 2.71 descriptive joint-chain
batch-error units. This is visible uncertainty, not evidence of zero adaptive
bias. The tau-squared moment has infinite posterior variance, so its reported
batch error is not a calibrated finite-variance MCSE. See the
[moment report](../output/lmm-online-20260925/runs/known-target-online-v2/REPORT.md).
Saved-parameter means on the four larger targets shifted by at most 0.206
baseline posterior standard deviations; those baselines are not ground truth.

The new study charged **65,053,442 likelihood rows across 16 lineages**, including
both code versions, four fresh warm-up-only controls and two small analytic
probes. Historical controls and saved prefixes were not billed twice.
The first version exposed inconsistent reward normalization and cancellation
in the quadratic regression; these were corrected before the final longer
runs. Both versions remain in the research record. Physical callbacks, callback
seconds, wall time, stage costs, mechanism usage and reproduction details are
in the [complete ledger](../output/lmm-online-20260925/COLLECTION.md),
[matched comparisons](../output/lmm-online-20260925/COMPARISONS.md) and
[run harness](../output/lmm-online-20260925/HARNESS.md).

Focused checks covered reflection-sensitive rewards, paid-row accounting and
checkpoint continuation through partial warm-up and retained learning windows,
including exact continuation when extending the retained horizon. Compilation
and those checks passed; no broad validation suite or multiple-seed campaign
was used.

For example, reproduce the final LNR configuration from the repository root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m benchmarks.run_lmm lnr \
  --adapt-mechanisms --population-sweeps 100 --warmup 1000 --iterations 4000 \
  --chains 4 --seed 20260924 --workers 1 --output output/online-lnr
```

## Previous warm-up-only controller evidence

The previous controller, committed as `f1940a1`, used the study's `source/soft` algorithm. Comparisons
use four chains and seed 20260924, matching data, population construction budget,
warm-up and retained horizon. Every row count includes construction, warm-up,
failed proposals and retained sampling. Prior baseline results were reused as
comparisons; their draws and fitted proposals did not initialize the new runs.
Population construction used 100 sweeps for LNR and 50 for the other rows below,
separately from the displayed warm-up and retention counts.
No second seed was run. The table uses the minimum rank bulk ESS and maximum
rank-normalized split Rhat across the declared diagnostic families.

| Model | Warm-up + retained | Baseline → controller rows | Baseline → controller min ESS | Baseline → controller max Rhat | ESS/row change |
|---|---:|---:|---:|---:|---:|
| DDM25 | 1,000 + 4,000 | 2,059,022 → 2,082,978 | 397.87 → 433.24 | 1.01274 → 1.01540 | +7.6% |
| LNR | 1,000 + 4,000 | 2,062,131 → 2,105,058 | 49.95 → 112.71 | 1.06485 → 1.04124 | +121.1% |
| Crossed DDM, 8 × 5 | 500 + 1,500 | 3,042,775 → 3,069,724 | 155.51 → 56.87 | 1.04185 → 1.06079 | −63.7% |
| Crossed DDM, 25 × 12 | 500 + 4,500 | 41,502,080 → 42,045,978 | 147.91 → 123.70 | 1.03007 → 1.04137 | −17.5% |
| Curved skew ridge | 500 + 4,500 | 1,074,862 → 1,082,580 | 89.46 → 70.67 | 1.06287 → 1.04416 | −21.6% |

The LNR gain is substantial in this run; the smaller DDM gain is weak evidence
on one seed. The small crossed regression is substantial too. On the curved
ridge, Rhat improved while minimum ESS fell, illustrating why these diagnostics
are reported together. These results justify retaining an opt-in controller,
not a claim of reliable improvement on every new model. No diagnostic threshold
acts as a benchmark veto.

The longer DDM run promoted six existing charts and bought no refits; slice
accounted for 4.0% of local updates. LNR promoted 21 charts, accepted three of
14 factor refits, and used slice for 4.9% of local updates. The combined runs do
not isolate which mechanism caused the ESS changes. Crossed 8 × 5 used no guide
updates: its change came from local trials, scale learning and retained mixture
choices. The small likelihood-cost increases alone do not explain its ESS loss.
The crossed loss is concentrated in participant effects and covariance
diagnostics; the item families improved. LNR improved every declared family's
minimum ESS per row, whereas DDM and the curved ridge have mixed family-level
changes. Selecting by a single worst coordinate can conceal those differences.
The larger crossed run likewise bought no refits. It improved participant
effects and scales, while participant correlations became the limiting family;
the worst ESS per row fell 17.5%. Slice usage was 2.8% for participant updates
and 4.3% for item updates. This is weaker evidence against the allocation than
the short crossed run alone suggests, and does not justify removing slice.

Same-site mean batch sizes were 4.278 (DDM25), 4.546 (LNR), 4.998 (small crossed)
and 4.625 (ridge); respectively 98.95%, 97.06%, 98.69% and 99.35% of rows were
in batches larger than one. Slice can finish chains at different bracket steps,
so batching is slightly worse than the baseline despite remaining highly grouped.
The 25 × 12 crossed run averaged 4.222 rows per same-factor callback, with
99.07% of rows grouped.
Physical callbacks, callback seconds, wall time, stage costs and all earlier
variants are in the [complete ledger](../output/lmm-controller-20260925/COLLECTION.md).
The [matched comparisons](../output/lmm-controller-20260925/COMPARISONS.md) keep
source versions and saved pilot prefixes distinct.

The earlier hard-eligibility controller, altered exploration coverage,
worst-feature reward, whole-term reward and damped-guide experiments are retained
as research artifacts, not additional production options. Their results do not
rule out the algorithm families. In particular, damping improved DDM but reduced
cheap LNR mixing, and broader slice trials did not fix the tested LNR reward.
Fitting the damping strength from paid likelihood differences improved the
cheap LNR pilot, so it also received matched 1,000 + 4,000 comparisons. Those
reduced ESS per row by 19.2% on LNR and 36.3% on DDM25 relative to that study's
soft controller. That old/new interpolation rule was not retained in that
implementation; the decision used both longer comparisons, rather than a
single diagnostic cutoff. See the
[regularization experiment](../output/lmm-controller-20260925/REGULARIZED_GUIDE.md).

That previous study charged **115,421,995 likelihood rows**, including its
fresh ridge baseline and all tested variants. Historical baseline results and
saved prefixes are not counted twice. Paid selective refit probes account for
44,572 of those rows; rejected fits are included. Most research cost went to
measuring retained mixing, not constructing guides or running checks.

Focused checks covered the slice auxiliary conditional and held coordinates,
rejected-bracket row/cache accounting, the reflection pathology of movement
rewards, and exact checkpoint continuation through a partial learning window.
These establish implementation boundaries, not posterior convergence or a
guarantee that the finite-window controller finds the best mixture.
