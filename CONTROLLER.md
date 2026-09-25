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

`graph_guidance.py` retains at most 256 current/proposed endpoint pairs per
factor, including rejected proposals. Unsupported endpoints are counted
separately. The regression response is the likelihood difference minus the
current quadratic's predicted difference; constants cancel. The design has
linear and symmetric quadratic differences, with columns scaled to remove
coordinate units.

Generalized cross-validation chooses a ridge penalty for the correction,
including zero penalty and the unchanged chart as candidate endpoints. This
replaces fixed mismatch, movement, persistence and percentage-improvement
thresholds. Even pairs train the regression; odd pairs evaluate it. These are
dependent observations, so GCV is a practical regularization estimate, not an
IID validation theorem. Curvature is projected to positive semidefinite form
before evaluating the resulting candidate.

Existing charts and the new candidate are compared using
`1 - exp(-abs(actual_difference - predicted_difference))`. This bounded overlap
proxy uses the natural scale of a log Metropolis correction. A Bayesian
bootstrap weighting of the validation pairs selects a chart; there is no
required 20% improvement and no permanent exclusion after a poor window.
The bootstrap is a soft selection heuristic, not calibrated posterior odds
for improved ESS.

Promoting an existing chart swaps it with chart zero and preserves the bank.
Installing a regression preserves old chart zero and retains other charts by
coverage of the paid validation differences. The bank does not grow. A
single-chart guide has no spare slot to preserve the old chart. Replacing a
guide clears its geometry caches.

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

Each chain's whole-window log reward contributes one observation. Empirical
reward means and variation supply uncertainty, with observations from other
levels of the same term informing untried dimensions. Simulated reward draws
estimate how often each method looks best. These frequencies replace the
80:20 preference, cubic reward exponent, 20% Metropolis floor and slow-motion
trigger. All methods retain inverse-window-count exploration. This learns both
dimension and slice frequency; it does not equate slice's eventual acceptance
with efficient movement.

The uncertainty model is heuristic: chains share learning, warm-up is transient,
and changing guides alter the reward distribution. Its winner frequencies are
not posterior probabilities of optimal ESS. Final retained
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

Not every constant has disappeared. The 256-pair memory bound, feature family,
reward lags/quantile, first-window whitening, 256 cheap uncertainty draws and
initial window length remain design/resource choices. Existing Metropolis/HMC
acceptance targets and numeric stability bounds also remain. Learning all such
choices recursively would add another controller; the present change focuses
on the former mechanism vetoes and the warm-up boundary.

## Accounting and continuation

`result.mechanism_diagnostics` records mode, phase, guide regressions and chart
choices, local rewards and uncertainty, window boundaries, probabilities and
actual production usage/rows. All true likelihood calls retain standard factor,
kernel and stage accounting. Regression and bootstrap work have no hidden oracle
calls. Mean same-site batch sizes and grouped fractions remain separate metrics.

Checkpointing saves both controller RNGs, partial learning windows, paid-pair
buffers, installed guides, scales, covariance-history allocations and chain
states. Online learning never resets or finalizes merely because a requested
retained horizon ends, so extending a run follows the same trajectory as a
single uninterrupted run (apart from the separately charged cache verification).
Enabled controller checkpoints from `f1940a1` require that version of the code;
the controller fingerprint now records version 2 and the adaptation mode.

The [primary-source review](../output/lmm-online-20260925/LITERATURE.md) records
the oracle, query cost, batching and theorem assumptions of the motivating
papers. Single-seed benchmark comparisons measure practical behavior;
convergence diagnostics alone do not establish the absence of adaptive bias.

## Current online-controller evidence

The final implementation matches the study's frozen `source/online-v2/LMM`.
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
