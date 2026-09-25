# Automatic guide refinement and local kernel selection

Enable with `sample_mcmc(model, iterations, adapt_mechanisms=True)` or the
benchmark flag `--adapt-mechanisms`. All decisions use the compiled factor graph,
paid likelihood values and observed transitions. No model name, coordinate name
or benchmark-specific threshold enters the controller.

The existing population construction remains unchanged. A controller then learns
during discarded warm-up, in 64-sweep windows. It shares evidence across chains,
but decides separately for each likelihood factor and random-effect level.
The learned guide and local mixtures are fixed during retention. Warm-up may
contain many updates; a single midpoint is no longer imposed. This first version
does not adapt during retained sampling or stop automatically on ESS/Rhat.

## Guide decisions

`graph_guidance.py` keeps at most 256 supported paid current/proposed pairs per
factor, including rejected proposals from local, fixed, scalar and covariance
moves. It separately counts unsupported endpoints. The residual is
`(log L(new) - log L(old)) - (q(new) - q(old))`, so arbitrary quadratic constants
cancel. Monitoring needs no new likelihood queries.

A factor must have at least 32 fresh pairs and mismatch at two consecutive
window boundaries. The initial trigger is a 75th-percentile absolute residual
above 0.5 log units and median scaled movement above 0.01. These are generic
heuristics, not posterior-accuracy bounds. In a crossed model, many smaller
factor errors may accumulate without passing an individual-factor threshold.

Distinct alternating paid pairs are used for anchor selection and validation;
these are dependent chain observations, not an independent test set. The
controller first looks for an existing chart whose clipped squared residual
loss is at least 20% lower than chart zero's. A successful promotion swaps the
charts for that factor at zero likelihood cost, preserving the entire bank.
Otherwise, it buys one local finite-difference chart at a cached endpoint,
costing exactly `2 * response_dimension**2` rows for each selected factor. All
probes for a factor share a callback. Nonfinite probe sets are rejected.

A new chart also needs at least 20% validation-loss improvement. When installed,
old chart zero is preserved in the mixture, and other old charts are retained
by their incremental coverage of validation differences. Unchanged factors
retain their numerical arrays. The number of charts does not grow. The
single-chart case has no spare slot to preserve a previous chart.

New guides clear conditional-geometry caches. Their probes are charged under
`quadratic:refresh` in `warmup`; successful and rejected fits are both billed.
Refits cease one full window before retention so changed geometry is exercised
during warm-up. Lower prediction loss is not a guarantee of higher joint ESS.

## Local transition decisions

`graph_selection.py` compares the existing Student Metropolis transition with
Student-augmented elliptical slice updates of approximately one quarter, one
half and all local coordinates, removing duplicate dimensions. The subset is
chosen uniformly in whitened coordinates. Every rejected bracket is a charged
likelihood evaluation; finished chains leave the pending batch.

Each level uses one method throughout a learning window, shared across chains.
The controller observes the whole composed trajectory through local predictor
projections, so structural shifts preserving likelihood predictors cannot win
merely by moving coefficient representations. Whitening is fixed from the first
window. Linear, squared and pairwise-product features share pooled scales across
all candidate methods. Previously observed arms are rescored under those same
scales. The score uses normalized squared displacement at lags 1, 4 and 16,
divided by the lag and measured likelihood cost. It aggregates across lags and
takes a lower feature quantile. Even lags and quadratic features penalize
back-and-forth reflection without exploration.

This is a short-window mixing proxy, not an ESS estimate and not optimization
of the single worst diagnostic coordinate. Whole-sweep likelihood overhead is
allocated to levels by incident-factor counts, so global paid moves are not
treated as free. Chart construction is separately charged to the full run.

Slow levels receive repeated trials; scheduled exploration also revisits other
levels. Once each arm has two observations, exploration is bounded and most
windows use the learned allocation. Level estimates are shrunk toward the
other levels of their term. Retained weights change smoothly with estimated
relative efficiency and amount of evidence: a 14% and a 16% estimated gain do
not receive qualitatively different treatment. Confidence is `n / (n + 2)`
for `n` observed windows; relative score enters cubically, with an initial
80:20 preference for the original transition versus all slice alternatives.
The normalized allocation receives 78% of the mixture, uniform exploration
receives 2%, and the original transition receives another 20%. Thus every
candidate keeps some probability and the reference kernel retains at least
20%. The weights are fixed before retention, so this exploration introduces
no retained adaptation. With zero warm-up the original kernel is used.
Proposal-scale adaptation uses only Metropolis updates and its own
count; slice's eventual acceptance of one is not an acceptance-rate signal.

An earlier version used a two-window/15%-gain eligibility cutoff. It is
preserved in the study's `source/v1` snapshot, not the active allocation rule.
Benchmark decisions consider the sizes of gains and regressions and their
costs across examples; passing a diagnostic threshold is not a rule that a
mechanism must win on every model.

## Target, accounting and continuation

For a fixed guide, each Metropolis and Student-augmented slice kernel preserves
the declared collapsed Huang–Wand conditional. Selection probabilities are fixed
before retention and do not depend on the state being updated. Sharing a random
method choice across chains is a state-independent mixture of product invariant
kernels. The usual local/fixed/hierarchy composition therefore retains its
target; neither guide prediction nor a controller reward replaces the true
likelihood. This argument does not assert that finite warm-up establishes
convergence.

`result.mechanism_diagnostics` records guide evidence and decisions, paid refit
attempts, free promotions, local trial scores, learned probabilities, and actual
retained usage/rows by method. Standard stage/factor/kernel accounting includes
all probes and failed brackets. Checkpoints save partial windows, guide buffers,
scores, selected mixtures and the controller's separate RNG. Resume with the
same `adapt_mechanisms` setting. Disabling the controller preserves the original
transition and checkpoint fingerprint.

Primary-source rationale and the limits of movement-based selection are in the
[literature audit](../output/lmm-controller-20260925/CONTROLLER_LITERATURE.md).
The [study directory](../output/lmm-controller-20260925/) preserves source
snapshots, controls, configurations, charged summaries and named draws.

## Development evidence

The active implementation is the study's `source/soft` algorithm. Comparisons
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
reduced ESS per row by 19.2% on LNR and 36.3% on DDM25 relative to the active
controller. The additional regularization is therefore not in the active
implementation; this decision uses both longer comparisons, rather than a
single diagnostic cutoff. See the
[regularization experiment](../output/lmm-controller-20260925/REGULARIZED_GUIDE.md).

The complete new study charged **115,421,995 likelihood rows**, including its
fresh ridge baseline and all tested variants. Historical baseline results and
saved prefixes are not counted twice. Paid selective refit probes account for
44,572 of those rows; rejected fits are included. Most research cost went to
measuring retained mixing, not constructing guides or running checks.

Focused checks covered the slice auxiliary conditional and held coordinates,
rejected-bracket row/cache accounting, the reflection pathology of movement
rewards, and exact checkpoint continuation through a partial learning window.
These establish implementation boundaries, not posterior convergence or a
guarantee that the finite-window controller finds the best mixture.
