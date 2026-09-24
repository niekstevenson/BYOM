# Mixed-model sampler and benchmark results

The objective is one generic sampler with strong all-family ESS and Rhat at
few site-likelihood evaluations, within 5000 retained iterations. Adaptive
spending is useful only when the measurements justify it. No benchmark labels
or likelihood-specific directions enter the engine.

The [historical comparison](EXPERIMENTS_REFINEMENT.md) audits 77 completed unary
runs and 30 configurations tested on both DDM and LNR. The strongest replicated
common starting point is four Student charts, ordinary local updates plus
occasional independent jumps, an auxiliary Gaussian scalar slice each sweep,
and supplementary covariance HMC every second sweep. This combination was
strong on DDM too. The earlier prior-scalar transport is cheaper but less
consistent across the two LNR seeds. These remain empirical tradeoffs; neither
version has established satisfactory LNR mixing at 5000 retained draws.

Four controlled changes did not justify replacing this starting point: passive
warm-up budget allocation, conditional calibration of independent jumps,
calibration of routine local steps, and a learned HMC direction metric. Sixteen
fresh runs used the same 5000-draw horizon. The metric improved a small corrected
endpoint probe but worsened both full LNR replications. Their full source and
tests are archived with their results; these unsuccessful runtime additions have
been removed. The command below now runs the restored common baseline.

| Common baseline, seed05 / seed06 | Total site rows | Maximum Rhat | Minimum bulk ESS |
|---|---:|---:|---:|
| DDM25 | 3,412,900 each | 1.0293 / 1.0149 | 297.70 / 347.15 |
| LNR | 2,609,764 each | 1.0985 / 1.0564 | 37.21 / 68.35 |

LNR is unresolved. These are the strongest replicated common starting-point
results, not evidence that it reliably converges in 5000 iterations. The older
automatic DDM runs remain cheaper Pareto comparators: 2,169,500/1,783,700 site
rows for ESS 241.63/158.93. There is no single measured winner on every objective.
The [93-run plot](../output/lmm-refinement-study/refinement-cost-mixing-with-D.png)
and current ledger show the tradeoffs without selecting only favorable seeds.

The automatic allocator, state-dependent local repair and experimental joint
fixed/random proposal have now been removed, including their options, counters
and dedicated tests. Their source and results remain archived for research
reproducibility. The historical automatic results above are comparisons, not
active configurations. The [adaptive ledger](EXPERIMENTS_ADAPTIVE.md) records
why they were not retained.

A subsequent controlled test reduced independent chart jumps from 20% to 5%
only during retained sampling, preserving the 20% warm-up and its fitted geometry.
Minimum ESS fell on both LNR seeds (37.21/68.35 to 15.77/19.16) and both DDM25
seeds (297.70/347.15 to 83.71/339.13), at identical likelihood-row costs. The
baseline therefore keeps 20%; the temporary rate option was removed. The
[comparison artifacts](../output/lmm-refinement-study/jump-rate-study/results.json)
and [plot](../output/lmm-refinement-study/jump-rate-study/jump-probability-comparison.png)
preserve the four fresh runs. This establishes neither an optimal jump frequency
nor which of the fixed/random blocks benefits most from the independent branch.

That baseline cleanup passed all 51 then-current LMM tests. A Gaussian and a crossed quartic
example reproduce the archived baseline's full untimed checkpoint records
exactly, including draws, caches, RNG states, tuning and cost accounting. Both
old checkpoints continue identically; cache-validation evaluations are charged.
These are implementation checks, not new DDM/LNR benchmark results. The
[cleanup replay](../output/lmm-refinement-study/baseline-cleanup/after-parity.json)
records the checks.

The subsequent [framework-integration experiments](EXPERIMENTS_REFINEMENT.md#framework-surrogate-integration-9-september-2026)
add a generic optional held-group population constructor and share the GESS
primitive with `framework/`. The constructor handles the actual factor graph,
including level-dependent centered maps. It accepts an explicit sweep budget;
proposal-fit scores do not reject a finite handoff, and there is no hidden
100-sweep ceiling. This is not yet a successful automatic budget allocator.

| Population100 + guided warm-up1000, seed05 / seed06 | Total site rows | Maximum Rhat | Minimum bulk ESS |
|---|---:|---:|---:|
| DDM25 | 2,820,601 / 2,822,038 | 1.0179 / 1.0162 | 394.67 / 367.09 |
| LNR | 2,643,784 / 2,703,624 | 1.0914 / 1.6156 | 37.56 / 6.65 |

These also retain 5,000 draws per chain. Population warm-up improves the DDM
comparison, but the common policy is inconsistent across LNR seeds. The LNR06
entry follows a repair for a numerical support-boundary stall; the original
failed attempt and diagnostic probes are charged separately in the experiment
ledger. Stable displacement arithmetic repairs the cached zero-move identity,
not the separate LNR basin-mixing problem. The optional constructor therefore
does not replace the common baseline above.

A direct local Matérn port also underperformed, but omitted population
construction and removed independent jumps. The later combined implementation
keeps those jumps, fits shared Matérn surrogates from already-paid warm-up pairs,
and uses four cheap MH steps followed by one exact true-likelihood endpoint
correction. Keeping the baseline fixed-effect proposal was the most promising
matched change: LNR ESS rose from 36.69 to 71.21 while DDM fell from 451.77 to
408.92, with slightly fewer rows in both. That one seeded result did not
reproduce in fresh corrected-source runs:

| Local-only surrogate, seed05 / seed06 | Total site rows | Maximum Rhat | Minimum bulk ESS |
|---|---:|---:|---:|
| DDM25, population100 + guided1000 | 2,782,347 / 2,783,508 | 1.0092 / 1.0149 | 422.12 / 445.92 |
| LNR, population100 + guided1000 | 2,584,721 / 2,650,843 | 1.1086 / 1.6483 | 28.18 / 6.56 |
| DDM25, original6000 warm-up | 3,366,931 / 3,359,340 | 1.0166 / 1.0200 | 327.97 / 353.90 |
| LNR, original6000 warm-up | 2,567,326 / 2,566,743 | 1.1660 / 1.1372 | 18.36 / 22.44 |

These are complete from-scratch, four-chain, 5,000-retained-sweep bills.
The original warm-up holds covariance at its calibrated diagonal for its first
3,000 sweeps. Both surrogate policies use the same corrected executable source;
their construction and paid training data differ. Returning to the original
warm-up did not recover the historical LNR baseline's performance. Historical
non-surrogate controls use an older numerical source, so this is a whole-policy
comparison rather than an isolated causal estimate of the surrogate effect.
The paired study and fresh validation use different numerical source and
checkpoint paths, so their ESS differences are not a causal estimate of one
code repair. Larger fits improved held-out prediction at all 19 LNR sites yet
worsened retained ESS. Acceptance, movement and predictive error consequently
remain diagnostics, not automatic eligibility gates. The complete standard
framework LNR pipeline also reached only ESS 22.61 / Rhat 1.1243 at 9,253,345
site rows and 10,000 underlying retained transitions per chain.

The [integration evidence](../output/lmm-refinement-study/surrogate-integration/final-evidence/integration-evidence.md)
separates controlled comparisons, fresh validation, all six diagnostic families,
pointwise observation costs, batching and failed work. Surrogate experiments
remain isolated from the common baseline; neither the family nor alternative
subchain lengths or budget policies is ruled out by these finite tests.
The active changes retain the numerical support-boundary and frozen-guide
restoration fixes, explicit population construction, and removal of unwarranted
performance gates and fitting-budget ceilings. No reliable automatic allocation
rule or improved common LNR sampler has been established by this integration.

`LMM.sample_mcmc` supports value-only additive factor graphs with full
Huang–Wand covariance priors. Unary, crossed and supported nested models use the
same graph engine. The API still defaults to prior-pCN; the explicit development
configuration below identifies what a benchmark actually runs. HMC uses analytic
gradients of Gaussian reference algebra and an exact true-likelihood correction.
It never requires derivatives of the supplied likelihood.

## Selected baseline algorithm

The target is the true factor likelihood times Gaussian fixed-effect priors,
Gaussian random effects and a full Huang--Wand covariance prior for each random
term. Graph compilation discovers exact fixed/random associations, including
level-dependent maps, and identifies which likelihood factors each move affects.

Warm-up first explores with prior-based proposals. In the benchmark configuration
the covariance is held at its calibrated diagonal for the first 3000 sweeps.
At that midpoint, paid finite differences fit four quadratic likelihood charts
per factor using the four chain endpoints. Full covariance updates then resume.
Proposal step sizes and scalar-coordinate selection probabilities are learned
in discarded warm-up and frozen before retention. No optional-work allocator or
extra repair runs during retained sampling.

Each retained sweep follows this order:

1. **Free fixed-effect update.** For every certified association, draw the
   Gaussian fixed-effect conditional and counter-shift its random effects so
   every likelihood predictor stays unchanged.
2. **Paid population update.** Update one associated fixed block cyclically,
   holding random deviations fixed; unmatched fixed blocks always receive
   their ordinary update. In the unary benchmarks this is one full-data pass.
3. **Local effects.** Update random terms sequentially, with independent
   per-level acceptances inside a term. The conditional proposal combines the
   frozen likelihood chart with the current Gaussian prior and graph neighbors.
   An 80% Student-pCN / 20% independent four-chart mixture gives one candidate
   per block. The true likelihood, prior and normalized proposal correction
   determine acceptance. A crossing uses an A pass followed by a B pass.
4. **Free hierarchy updates.** Apply certified crossed counter-shifts and draw
   each covariance's exact Huang--Wand auxiliary/inverse-Wishart conditionals.
5. **Covariance HMC every second sweep.** Take three cheap leapfrog steps in
   all covariance coordinates and transport effects coherently. Only the final
   endpoint requires a true likelihood pass. One acceptance decision includes
   both Hamiltonian error and the true-minus-quadratic likelihood correction.
6. **Scalar transport every sweep.** Select one scale per random term, draw
   auxiliary Gaussian observations, and slice-sample that scale using cheap
   Gaussian algebra. Transport its effects with their conditional Gaussian
   residuals held fixed, then make one true-likelihood-corrected decision.

Accepted coefficients, predictors and likelihood caches commit together.
Rejected endpoints are charged; incumbent likelihoods are reused. All chains'
candidates for a given site are grouped in the same callback.

For one random term and one fixed block, the retained cost is **three full-data
passes on odd sweeps and four on even sweeps: 3.5 on average**. The free updates
cost none. For two crossed terms touching all factors and one fixed block,
the corresponding average is six passes: two local, one fixed, two scalar,
and one averaged HMC pass. A factor pass counts only the affected factors;
site rows and trial contributions are recorded separately. Construction and
warm-up are additional costs included in the benchmark totals above.

## Run a benchmark

From the repository root, run the restored common unary configuration with:

```sh
.venv/bin/python -m benchmarks.run_lmm ddm25 --chains 4 --warmup 6000 --iterations 5000 --seed 20260905 --workers 1 --proposal quadratic_t --guide-components 4 --interweave both --covariance-transport hamiltonian --scale-selection warmup --diagonal-warmup --output output/ddm25-current
```

Replace `ddm25` with `lnr` for the same sampler configuration, or change the seed
to `20260906` for the second replication. Diagonal warm-up starts covariance
at its declared calibration and holds it for half the warm-up: this is a fresh
fit, **not a full-prior initialization**. It does not change the retained target.

Run the configuration actually evaluated on crossed DDM with:

```sh
.venv/bin/python -m benchmarks.run_lmm_crossed balanced --chains 4 --warmup 1000 --iterations 5000 --seed 20260905 --workers 1 --proposal quadratic --interweave both --data output/lmm-crossed-study/balanced-both-5000/data.npz --output output/crossed-balanced-current
```

The saved data hold the comparison dataset fixed. For a new dataset, omit
`--data`; choose `core`, `sparse` or `confounded` for the other designs. The
[crossed specification](../benchmarks/CROSSED_DDM.md) explains their effect maps,
simulation and likelihood conventions. Use a new output directory. Outputs
include named draws, diagnostics, full cost records and a resumable checkpoint;
`--resume` requests the total retained length with the original configuration.
The new scheduling comparisons and their complete costs are recorded separately
in [EXPERIMENTS_EFFICIENCY.md](EXPERIMENTS_EFFICIENCY.md).

## Historical common control and crossed comparators

Each entry is **maximum rank Rhat / minimum rank bulk ESS over every declared
diagnostic family**. Passing requires Rhat < 1.05 and ESS > 100 throughout.
Seeds one and two are `20260905` and `20260906`. A dash means no replication
of that configuration. All runs use four chains; rows include initialization,
construction, discarded warm-up, rejected proposals and retained sampling.

| Benchmark | Tested configuration | Draws/chain | Seed one | Seed two | Complete factor rows/run | All families pass? |
|---|---|---:|---:|---:|---:|---|
| Crossed core | Quadratic + both interweaves | 3,000 | 1.0060 / 727.8 | — | 24,006,600 | Yes, one seed |
| Crossed balanced | Quadratic + both interweaves | 5,000 | 1.0578 / 102.4 | — | 36,039,600 | No |
| Crossed sparse | Quadratic + both interweaves | 5,000 | 1.0255 / 183.6 | 1.0300 / 126.7 | 15,016,500 | Yes, both seeds |
| Crossed confounded | Quadratic + both interweaves | 5,000 | 1.0678 / 51.7 | — | 21,623,760 | No |
| DDM25 | Common identity-mass control | 5,000 | 1.0293 / 297.70 | 1.0149 / 347.15 | 3,412,900 | Yes, both seeds |
| LNR | Common identity-mass control | 5,000 | 1.0985 / 37.21 | 1.0564 / 68.35 | 2,609,764 | No, either seed |

The core fixes five DDM nuisance channels, so its pass does not establish a
pass for the full DDM. Balanced and confounded remain limited by weak DDM
channels and population dependence. LNR's early gross contaminant basin was
repaired, but population scales, local-cloud correlations and some individual
nondecision times still mix slowly. Its older successful standard-sampler
results used a different likelihood floor and are not same-target controls.

The newer combination also costs more than the earlier scalar-only transport
with the same discovery and chart jumps:

| Earlier scalar control | Seed one | Seed two | Complete rows/run |
|---|---:|---:|---:|
| DDM25 | 1.0165 / 238.79 | 1.0360 / 149.08 | 3,012,900 |
| LNR | 1.0773 / 42.41 | 1.1760 / 18.87 | 2,305,764 |

The retained combination spends about 13% more rows. DDM25's minimum ESS rises
in both seeds, but LNR improves only in seed two. The old control used a
conditional-prior scalar proposal; current `covariance_transport="scale"` uses
the auxiliary slice, so this historical control is reproducible from its source
archive, not by switching one current option. No uniformly best configuration
or stationary ESS-per-row ranking for the incompletely mixed LNR runs follows.

All table runs report 100% grouped rows at the declared factor callback
boundary, with mean same-factor batch size 4.0007–4.0396. **Historical crossed
packing separated same-cell candidates inside the Wiener routine's chunks:**
declared grouping did not imply internal grouping. The later packing replay
verified identical values and internal grouping from one to four candidates;
the full sampler results were not rerun after that fix.

| Headline configuration | Physical callbacks | Callback seconds | Sampler wall seconds |
|---|---:|---:|---:|
| Core | 20,002 | 72.54 | 105.85 |
| Balanced | 30,002 | 109.87 | 188.01 |
| Sparse | 30,002 | 100.15–102.96 | 159.08–166.03 |
| Confounded | 30,002 | 67.99 | 155.63 |
| DDM25 | 850,050 | 154.61–154.86 | 261.53–261.97 |
| LNR | 646,038 | 72.57–72.89 | 186.50–187.74 |

Crossed callbacks pack multiple factors. **Raw factor rows are not comparable
units across these benchmarks:** DDM25 has 25 participant factors of 200 trials;
balanced has 300 participant–item cell factors of 16 trials. One full data pass
therefore counts 12 times as many factor rows in balanced, while requesting
4,800 rather than 5,000 trial contributions. Core/confounded also have 16 trials
per factor; sparse has varying counts.

Updating all A levels conditional on B touches each occupied cell once, then
updating all B levels conditional on the updated A touches each cell once more.
Those two local waves cost 9,600 trial contributions per chain and sweep in
balanced, versus 5,000 for the single local wave in DDM25: the expected roughly
twofold cost. The reported balanced configuration additionally pays for one
fixed-effect block and one scale/effect transport per random term, making five
full data passes per sweep. Thus its complete factor-row count is
`4 chains × 300 factors × 5 passes × (1,000 warm-up + 5,000 retained)` plus
39,600 initialization/construction rows, or 36,039,600. The extra three passes
are mixing moves, not an unavoidable consequence of crossing.

| Cost at the actual tested schedules | DDM25 | Crossed balanced |
|---|---:|---:|
| Full data passes per retained sweep | 3.5 on average | 5 |
| Retained sampling factor rows, four chains × 5,000 draws | 1,750,000 | 30,000,000 |
| Retained sampling trial contributions | 350,000,000 | 480,000,000 |
| Warm-up sweeps/chain | 6,000 | 1,000 |
| Complete run trial contributions | 682,580,000 | 576,633,600 |

Trial contributions count requested observation rows, including support-screened
rows; they are not a count of executed Wiener density evaluations. Different
update schedules and warm-up lengths preclude a controlled efficiency ranking,
and concurrent runs prevent interpreting wall times as isolated speed comparisons.
Stage costs remain in the detailed records.

## Detailed records and implementation

Fixed designs in the span of a random term are discovered from their values,
including maps `H_g` that differ by level. These Gaussian fixed-effect updates
reuse the likelihood cache and cost zero observations. Formula-generated
independent priors can be split to expose eligible columns; an explicitly
correlated fixed prior stays intact. Discovery currently checks one random
family at a time, rather than an arbitrary combined span across families.

The fixed-on-scale and joint fixed/random experiments are retired. See the
[historical mathematical record](RESEARCH_EFFICIENCY.md) for their corrections
and the numerical nullspace-coverage check. The general, likelihood-free
level-dependent association implementation remains active.

The earlier consolidation removed 457 lines of runtime Python code: duplicated model,
covariance and archive utilities, unused proposal wrappers, and the redundant
`MCMCResult` alias. The public result type is `GraphMCMCResult`. Supported
formula, community and structural-update paths remain in the common engine.
The retained transition, adaptation schedule and likelihood budgets were not
changed.

That consolidation passed all 75 tests; its covariance boundary checks passed after
restoring the original rejection of nonfinite values. Eight Gaussian, quartic,
crossed and unary cases reproduce the pre-cleanup draws, covariance views,
costs and transport counters bitwise. All eight pre-cleanup checkpoints also
continue identically under the consolidated implementation. A further 48
single/batch covariance comparisons include the DDM/LNR dimensions and large
partial coordinates. These are implementation checks, not new benchmark fits;
the [replay artifacts](../output/lmm-lnr-study/consolidation-check/continuation-audit.json)
and [check script](../output/lmm-lnr-study/check-consolidation.py) record them.

- [EXPERIMENTS_REFINEMENT.md](EXPERIMENTS_REFINEMENT.md): cross-version audit, controlled refinements, costs and decisions.
- [DESIGN.md](DESIGN.md): current target, proposals, exact corrections, batching and checkpoints.
- [RESEARCH_EFFICIENCY.md](RESEARCH_EFFICIENCY.md): level-dependent absorption, shared fixed/term updates and adaptive cadence.
- [EXPERIMENTS_EFFICIENCY.md](EXPERIMENTS_EFFICIENCY.md): completed observation-cost comparisons, including unsuccessful schedulers.
- [RESEARCH_CROSSED.md](RESEARCH_CROSSED.md#fixed-effects-inside-local-updates-audit-of-2026-09-06): fixed-effect absorption audit, proposals that share a likelihood pass, and their literature and correctness boundaries.
- [extensions.md](extensions.md): implemented model scope and explicit boundaries.
- [EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md): crossed comparisons, prior controls and complete artifacts.
- [EXPERIMENTS_LNR.md](EXPERIMENTS_LNR.md): all 55 follow-up runs, failed alternatives, four paid probes and the standard lineage.

The follow-up ledger records 156,018,811 unique likelihood rows including its
standard lineage and probes. The earlier crossed study is separate; its early
uncheckpointed probe costs are incomplete. Neither ledger is a complete
all-session total. The active refinement record is [EXPERIMENTS_REFINEMENT.md](EXPERIMENTS_REFINEMENT.md);
historical proposed directions are not an experiment schedule. Passing chain diagnostics is not a proof of
posterior accuracy or mode coverage.
