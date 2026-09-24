# Factor-graph MCMC development implementation

`LMM.sample_mcmc` is the active interface in this directory. It accepts either
a `FactorGraphModel` or the shared unary `HuangWandModel`, which is compiled to
the same graph engine. The standard `framework/` sampler remains separate;
shared numerical repairs and validation changes are recorded in the experiment
ledger.
Common model declarations, covariance algebra, safe array writing and rank-ESS
calculations are shared utilities; `LMM.Site` adds observation multiplicity.
See [README.md](README.md) for current commands and the consolidated benchmark
results. This page specifies the implementation, not a claim that every option
is efficient or that the current combination solves LNR.

## Target and graph

For factor (f) and response-parameter channel (p),

\[
\eta_f^{(p)} = X_f^{(p)}\beta
+ \sum_k Z_{kf}^{(p)}u_{k,g_k(f)},
\qquad u_{k,g}\mid\Sigma_k\sim N(0,\Sigma_k).
\]

Each fixed block has a proper Gaussian prior. Each random term has its own full
Huang--Wand covariance hierarchy. A likelihood evaluator receives integer data
indices and complete predictor rows, and returns deterministic log likelihoods.
It may return `-inf`; NaN, `+inf`, hidden randomness, and shape changes violate
the evaluator contract.

The compiler validates dimensions and incidence, creates flat named slices,
and records both directions of factor/block incidence. The state caches the
complete predictor and every factor score. Candidate changes are constructed
as sparse predictor deltas over incident factors.

## Population construction

`population_sweeps=N` optionally requests an explicit construction budget before
ordinary warm-up. Zero preserves chain initialization. A positive budget uses
`2 * max(32, largest_paid_block_dimension + 2, ceil(chains/2))` complete members
and full Huang--Wand covariance throughout. Each half is updated with generalized
elliptical slice sampling using robust Student references fitted only to the
held opposite half. Certified coordinates `alpha_g = b_g + sum H_g beta` recover
the framework's local coordinates for unary models and extend to crossed terms.
Conditional targets remain the live Gaussian prior and all incident true factors.
Every rejected bracket is charged; accepted predictor/log-likelihood panels are
installed directly without a duplicate endpoint call. Eight free Gaussian
association/covariance scans per member update the hierarchy each sweep.

After exactly N sweeps, the existing finite-difference procedure fits the chart
bank once. Within each fixed population stratum, select the complete member
minimizing the worst conditional squared Mahalanobis distance per dimension.
This distance only ranks starts: there is no radius cutoff, regret-based early
stop or implicit maximum of 100 sweeps. All coefficients, covariance, predictors,
likelihood caches and the selected RNG travel together. This selected population
is initialization, not retained posterior output. Ordinary warm-up follows, then
the established exactly corrected production sampler.

N is a declared experimental budget, not an established optimal automatic
allocation. Construction log-likelihood traces, true rows, batches and eventual
retained diagnostics measure its value. A finite warm-up and a favorable
proposal-distance score do not establish convergence. The
[budget comparison](../output/lmm-refinement-study/surrogate-integration/population-budget-study/PLAN.md)
tests this explicitly. The preceding fatal 99% Student-radius screen was removed:
Student proposals have full support, so that heuristic could not justify
rejecting an otherwise valid handoff before measuring actual retained mixing.

## Prior-based transition

The underlying prior-based transition is:

1. Update each fixed block by Gaussian-prior pCN and one joint likelihood
   decision per chain.
2. Update random-effect terms sequentially. All levels within one ordinary term
   are conditionally independent, so they are proposed and scored in one batch
   and accepted independently. A later term always sees committed earlier
   updates.
3. Update each Huang--Wand covariance by its exact auxiliary/inverse-Wishart
   conditional without likelihood calls.

The incumbent factor scores are never reevaluated during an ordinary proposal.
Accepted coefficient, predictor, and score changes commit together; rejection
changes none of them. Prior-pCN needs only the affected likelihood ratio because
its proposal is reversible for the live Gaussian prior.

Discarded warm-up can adapt pCN scales. The scales, term order, structural
routes, and graph communities are fixed during retained sampling.

## Conditional proposal geometry and interweaving

The low-level default remains `proposal="prior"`. The selected benchmark
baseline uses `quadratic_t`, four charts, both interweaves and supplementary
Hamiltonian transport. Its complete sweep is outlined in the
[README](README.md#selected-baseline-algorithm). The same graph engine supports
the following proposal geometry:

- `proposal="quadratic"` fits one frozen quadratic per likelihood factor
  halfway through discarded warm-up. It uses `2*p**2` new predictor rows per
  factor, batched together; the center value is already cached. Finite
  differences need values only. Negative-curvature directions and their
  gradient components are discarded; a factor with nonfinite probes gets a
  constant guide. A proper live Gaussian prior completes each conditional
  reference. The proposal is pCN for that reference, and acceptance uses the
  exact difference in `log_likelihood - quadratic`. Neighboring coefficients
  and each term's covariance enter the reference at every transition. No
  Gaussian likelihood or approximate posterior is assumed. Construction needs
  at least two warm-up sweeps; with adaptation enabled, guide scales restart at
  0.5 and adapt in the remaining warm-up. With adaptation disabled, supplied
  scales are preserved. Guide arrays are frozen and checkpointed.
- `proposal="quadratic_rw"` uses the same frozen factor curvature and live
  Gaussian-prior precision for a symmetric random walk about the incumbent.
  It accepts using the true likelihood difference plus the Gaussian block
  prior ratio. Its covariance is independent of that block's current value
  conditional on neighbors and covariance parameters, so no proposal-density
  ratio is omitted. This removes the fitted-center pull and Gaussian-reference
  tail barrier, but still uses local curvature and may lose pCN's efficiency
  on nearly Gaussian targets. It has the same construction and endpoint-row
  costs as conditional quadratic pCN. The guide mode is frozen and serialized.
- `proposal="quadratic_joint"` uses the same exact correction for all fixed
  and random coefficients jointly. It scores each factor once, rather than
  once per incident term. Dense Cholesky costs cubic time in the coefficient
  dimension. All blocks share the minimum configured scale; adaptation starts
  them equally and keeps them equal. Accumulation of approximation error over
  many factors can make this move less effective despite its lower row count.
- `proposal="quadratic_t"` uses a Student-t reference with five degrees of
  freedom and the same live conditional center and precision as the quadratic
  proposal. A conditional gamma draw makes the pCN proposal reversible for
  that reference. Acceptance uses the true likelihood, Gaussian block prior,
  and Student-t reference ratio directly. This avoids a Gaussian reference's
  quadratic tail penalty without assuming a Student-t posterior. Construction
  and likelihood endpoint costs are unchanged; the t scale matrix is the
  Gaussian reference covariance, so the t covariance is larger by `5/3`.
- `joint_nullspace=True` replaces sequential centered associations and crossed
  shifts with one exact Gaussian draw over their combined certified directions.
  It costs zero likelihood rows. It does not discover additional near-null or
  disconnected-component directions from a numerical design SVD.

`guide_components=K>1` gives `quadratic_t` a frozen bank of K normalized
Student-t references, with K no larger than the number of chains. Each factor's
halfway warm-up endpoints are ordered by likelihood; component zero retains
the original best-point geometry. Construction costs `2*K*p**2` new rows per
factor, with all finite-difference panels in the same factor-scoring call.
Each conditional block update chooses one of two kernels with fixed probabilities:

- With probability 0.8, use the ordinary component-zero Student-pCN proposal
  and its component-zero reference-density correction. The other conditional
  charts need not be computed for this branch.
- With probability 0.2, choose a chart uniformly, independently of the current
  block, draw `lambda ~ Gamma(5/2, rate=5/2)`, and propose
  `m_k + chol(Q_k)^(-T) normal / sqrt(lambda)`. This is an independent draw
  from `q_mix = sum_k t5(m_k,Q_k^(-1))/K`. Correct using the whole normalized
  mixture density at both endpoints, including each precision determinant.

Both branches add their reference correction to the exact true-likelihood and
Gaussian-prior difference. Their distinct reference densities must not be
interchanged. Each separately preserves the same conditional posterior, so the
fixed 80/20 kernel mixture also preserves it. Every chart's conditional center
and precision remain fixed through that attempt. This replaces the earlier
current-responsibility chart selection followed by a local t-pCN step; that
route is no longer active. The default K=1 retains its original kernel and RNG
route, without the branch coin.

The bank is a mixture of complete conditional-block references assembled by
chart index, not a product of factor-wise mixtures. Scalar transport uses
component zero. Production still scores one endpoint per chain and incident
factor. Expected conditional factorizations are `0.8+0.2*K`; storage and
construction increase with K. Selecting a remote chart can bridge separated
regions, but poor chart coverage, volume mismatch and unfavorable hierarchy
density can still prevent accepted moves. No endpoint or proposal fitting is
adapted during retention. Checkpoint and benchmark metadata distinguish the
`independent_jumps` kernel from the retired mixture behavior.

A known-basin curvature probe paid **2,704 new likelihood rows in two callbacks**
to fit four charts at already-paid terminal states for two LNR factors.
Normalized-mixture corrections repaired supplied endpoint log-MH ratios, while
refitting component zero alone did not. This establishes a feasible coverage
correction at those known regions; it does not estimate acceptance under actual
proposal draws, show fresh warm-up discovers those regions, or establish mixing.
The 2,704 rows are additional research cost, not a fresh sampler comparison;
the parent run is already charged. See the controls and limitations in
[RESEARCH_LNR.md](RESEARCH_LNR.md#independent-chart-jumps-the-representation-and-displacement-must-both-change).

The cached-cloud regression constructor was removed after its bounded LNR
comparisons failed to improve mixing. Its implementation and results remain in
the experiment source archives.

The first factorwise Matérn/GESS proposal was retired after its matched
2,000-warm-up comparisons reduced minimum ESS on both DDM25 and LNR. It omitted
population construction and removed independent chart jumps, so that result
does not rule out combining these mechanisms. Later isolated tests preserve
both and use a finite cheap MH subchain with a true endpoint correction; their
results are in [the refinement ledger](EXPERIMENTS_REFINEMENT.md). Eight fresh
corrected-source runs tested the random-effect-only variant with population
warm-up and with the original 6,000-sweep warm-up. DDM remained well mixed,
but neither common policy improved the replicated LNR baseline. Those surrogate
implementations remain in the experiment artifacts, without an active runtime
option in this directory. This conclusion concerns the tested proposal and fit
policies, not surrogate methods as a family. The shared
GESS primitive remains available; the first tested integration and
its target/cost derivation are preserved in the
[experiment archive](../output/lmm-refinement-study/surrogate-integration/source-surrogate-integration.zip).

`interweave="location"` adds a noncentered fixed-coefficient move: one fixed
block per sweep, in a deterministic cyclic schedule, is updated while deviations
are held fixed. An associated block would otherwise move only through the
centered countershift. This distinction matters when weak likelihood information
and a small random-effect variance make that countershift nearly immobile.
Unassociated fixed blocks already receive their ordinary update and are not
duplicated. The schedule phase is determined by the completed warm-up and
retained sweep count, including on resume.

`interweave="scales"` composes the centered covariance Gibbs scan with one
noncentered scale proposal per term. Each chain selects one scale coordinate,
uniformly by default. Holding correlations fixed, its conditional HW prior
is a scaled beta-prime law for squared scale. The proposal rescales every
associated deviation; the Gaussian density and transformation Jacobian cancel,
and the conditional-prior proposal leaves only the true incident likelihood
ratio. It costs one additional factor pass per term. `interweave="both"`
composes location and scale moves. These moves are exact but have no guarantee
of better efficiency, especially when the likelihood sharply identifies scales.

`covariance_transport="scale"` replaces that scale pass, once the quadratic is
fitted, with an exact surrogate-data transport. Each term level draws an
auxiliary observation `y = N' u + normal(0,I)`, where `H=N N'` is its frozen
incident curvature. Its natural parameter is `b=N y`. One slice transition in
log scale targets the conditional HW prior times the integrated Gaussian
observation likelihood. The initial bracket width is one, and randomized
stepping out permits up to 31 expansions; shrinkage continues until the slice
condition holds. Holding the resulting Gaussian conditional residual fixed
lets other effect coordinates compensate along likelihood ridges. The final
acceptance uses only the true likelihood change: the Gaussian normalizer is
already included in the reversible slice proposal.

Singular curvature uses one fixed PSD noise factor and the same matrix in the
conditional precision. This option needs conditional quadratic geometry and
scale interweaving. Before fitting, the original scale move is used when
covariance updates are enabled. Transport costs the same incident-factor rows
as the replaced pass. A rank-one observation covariance decomposition reduces
repeated scalar density evaluations to vector calculations after one matrix
setup per level. Those evaluations are counted separately and never call the
likelihood. Checkpoints identify this kernel as `gaussian_slice`.

The projected fixed-quadratic marginal scalar reference,
`gaussian_marginal_slice`, was a separate exact experiment with correction
`Delta true likelihood - Delta reference quadratic`. Its second-seed full
comparison worsened LNR and lowered DDM25's minimum ESS, despite favorable
conditional endpoint probes. It was removed from the active scalar path;
its archived source, numerical projection argument and scoped evidence remain
in [RESEARCH_SCALAR_SLICE.md](RESEARCH_SCALAR_SLICE.md) and
[EXPERIMENTS_LNR.md](EXPERIMENTS_LNR.md). The retained auxiliary route is not a
claim of an adequate general LNR solution.

`covariance_transport="hamiltonian"` keeps that scalar transport every sweep
and adds a full-covariance Hamiltonian transport beforehand on every even
complete sweep. The two exact kernels serve distinct covariance jobs.
It integrates the HW auxiliaries and the fixed first chart's quadratic
likelihood, holding the actual conditional Gaussian residuals fixed through
three cheap leapfrog steps. The quadratic's linear term includes the live
contributions of complementary graph blocks, held fixed during the move.
The trajectory uses the existing log-scale/partial-correlation coordinates,
identity momentum covariance, and analytic derivatives of the Gaussian
likelihood marginal and marginal HW prior. It requires no black-box likelihood gradients or new
empirical metric fit. Its initial step size is 0.05, adapts toward acceptance
0.65 only in discarded warm-up, and freezes before retention.

There is one final decision using the true minus quadratic incident likelihood
difference, the cheap marginal density difference including its coordinate
Jacobian, and the kinetic-energy difference. For an exact quadratic likelihood,
the residual correction vanishes and covariance separates from the preserved
Gaussian residuals. There is no separate cheap acceptance or extra
Gaussian-prior correction. Normal Hamiltonian trajectories add one
incident-factor endpoint pass, with additional Gaussian matrix work and
separately counted cheap gradient evaluations. Energy defects and proxy,
residual, and corrected acceptance probabilities distinguish integration error
from quadratic mismatch; they are diagnostics, not separate acceptance stages.
Rejected true endpoints remain
charged. Absolute sweep parity and warm-up step adaptation survive checkpoints.
The diagonal warm-up hold suspends these covariance changes; after release,
the option can compose with the frozen Student chart jumps. Its measured
benefit is configuration-dependent: it pays for both kernels, and a short identity-mass
trajectory can remain limited by covariance stiffness or a poor
frozen quadratic. This replaces the tested incumbent-auxiliary HMC reference;
checkpoints identify the kernel as `likelihood_marginal` and the schedule as
`supplement_scalar`. See the exact target,
correction and limits in
[RESEARCH_COVARIANCE_HMC.md](RESEARCH_COVARIANCE_HMC.md).

`scale_selection="warmup"` learns fixed coordinate probabilities from the last
at-most-512 discarded warm-up log-scale snapshots with covariance updates
enabled. Within each random term, `w_j=1/max(bulk_ESS_j,1)` and
`p_j=0.2/d+0.8*w_j/sum(w)`, using the generic rank bulk ESS calculation.
Every scale also receives the ordinary centered HW update;
this changes only the allocation of specialized scalar transport passes.
The probabilities are frozen before retained sampling and checkpointed, so
they cancel in each coordinate's forward/reverse MH ratio. No extra likelihood
rows are needed. This is a warm-up allocation heuristic, not a convergence
claim or an optimality guarantee for the composed sampler. It requires at least
six covariance-updating warm-up sweeps, two chains and scalar interweaving;
default selection is uniform. Partial histories and frozen probabilities
survive checkpoint resume.

The full-covariance Bartlett-row and virtual-effect Gibbs transports were
retired after the bounded comparisons failed to improve the required mixing
objectives. Their derivations, measured limitations and archived implementations
remain in the [LNR experiment record](EXPERIMENTS_LNR.md). Ordinary centered
Huang--Wand covariance sampling remains part of the active sampler.

These experimental routes currently use ordinary term waves. Quadratic guides
and interweaving reject unsupported combinations with strict nested routes or
community blocks; joint coefficient proposals already update fixed locations.
No new option is selected from retained draws. Kernel/stage accounting includes
all construction and noncentered proposals, including rejection.

See [the research derivations](RESEARCH_CROSSED.md),
[crossed benchmark definitions](../benchmarks/CROSSED_DDM.md), and
[the measured development record](EXPERIMENTS_CROSSED.md). A target-preserving
transition is not a convergence result or proof of an efficient general sampler.

## Initialization experiment

`diagonal_warmup=True` (runner flag `--diagonal-warmup`) is an empirical
experiment, not yet an established efficiency improvement. It initializes each
term at `Sigma=diag(A**2)`, using that term's declared HW calibration `A`, and
draws coefficients conditionally. It holds covariance fixed for `warmup//2`
discarded sweeps, suspending centered covariance draws and all covariance
transports. Covariance-preserving coefficient and location kernels remain exact
conditional updates, but from this start explore only the posterior conditional
on the chosen covariance. The full-state kernel is invariant but reducible in
this temporary phase; initialization is not a full HW prior draw. The default
`diagonal_warmup=False` preserves the existing initialization and schedule.

At halfway, fit any requested likelihood guide at the paid discovery endpoints
and release the full HW covariance and requested interweaving updates for the
remaining warm-up and retention. Selection histories use only post-release
states. No bridge weight is needed because temporary conditional draws are
discarded; all likelihood rows are charged. Skipping scalar passes reduces the
first-half row bill, while changed initialization also changes random-number
use. Neither validity nor diagonal calibration guarantees adequate discovery or
removal of transient bias after release. The experiment changes both the start
and the hold schedule, so success would not identify their separate effects.
See the [pretest derivation](RESEARCH_LNR.md#calibrated-diagonal-discovery-before-covariance-learning)
for the measured motivation, with completed comparisons in
[EXPERIMENTS_LNR.md](EXPERIMENTS_LNR.md).

## Structural routes

Compiler-certified identities enable three exact efficiency kernels:

- A centered association samples an associated fixed block conditional on
  centered random effects, then counter-shifts the deviations. Predictors and
  likelihood caches are unchanged. Maps may be common `(d,p)` matrices or
  level-dependent `(G,d,p)` arrays. The compiler discovers and certifies
  `X_g=Z_g H_g` from the declared designs; Gaussian prior precision contributes
  `sum_g H_g.T @ inv(Sigma) @ H_g`. A correlated fixed block is kept whole.
- An invariant crossed shift samples the exact Gaussian conditional along a
  direction that adds to every level of one term and subtracts from another.
  Predictors and likelihood caches are unchanged.
- A strict aligned two-level nesting updates leaf coordinates in one factor
  pass, samples the fixed and parent coordinates with Gaussian message algebra,
  and recovers child deviations while holding leaf predictors fixed.

Automatic population cadence, state-dependent local repairs and experimental
fixed/term coupling are retired. Their source and research records are archived;
they are not options in the current sampler. A joint nullspace plan rejects
numerical rank reduction that would leave
any skipped fixed-effect direction without an update.

For a general crossing, optional graph communities jointly propose their random
effects and score the union of incident factors once. Communities come from a
deterministic observation-weighted heavy-edge coarsening under a caller-supplied
maximum coefficient dimension. Cut factors are rescored in each neighbouring
community, so this directly exposes the row-count/acceptance tradeoff.

Sparse Cholesky is deliberately confined to exact Gaussian prior conditionals
such as nesting. No Gaussian approximation, TMB calculation, or Laplace target
is used for the arbitrary black-box likelihood.

## Cost and persistence

All likelihood work goes through `FactorGraphScorer`. It records factor endpoint
rows, underlying observation rows, physical evaluator callbacks, logical
same-factor calls, grouped same-factor rows, callback seconds, and attribution
by factor, evaluator, kernel, and stage. Packing several factors into one
physical callback does not inflate within-factor grouping.

Per-factor costs remain additive: when one physical callback contains several
factors, its callback count is owned by the lowest-index factor in that call.
Every participating factor still records its own logical call and rows.
`wall_seconds` is cumulative sampler/control time across checkpoint
continuations, captured immediately before the terminal archive write and
result-view materialization. Those two terminal operations are excluded;
callback seconds are measured independently at the likelihood boundary.

Checkpoints are atomic NumPy archives loaded without pickle. Their fingerprint
covers the graph, priors, incidence, structural routes, fixed schedule, and a
caller-supplied immutable target identity for opaque callbacks. State arrays
have a content digest. Resume rebuilds the predictor, exactly reevaluates every
stored factor endpoint, verifies its cache, charges that work, and resumes from
the stored random streams.

Frozen quadratic guides are restored through validation-only `from_record`
construction: their stored arrays are preserved exactly. New guide construction
may repair small negative rounding eigenvalues, but only in affected factor
matrices. Reapplying that repair to saved guides changes the proposal and breaks
bitwise continuation, even when the resulting kernel still has an exact MH
correction. Both single-guide and four-chart continuation paths are tested.

The bundled benchmark runner derives that opaque target identity from the
likelihood callback source and its captured data and settings. Changing the
benchmark data or callback implementation therefore invalidates a checkpoint
before continuation.

Results expose named fixed, random-effect, and packed covariance draws; factor
scores; predictor means and standard deviations; optional predictor draws;
proposal and structural movement; and full cost records. Covariance Cholesky
views are vectorized and materialized only if requested. Results do not classify
a development run using convergence or Monte Carlo error thresholds.

## Formula boundary

`factor_graph_from_formula` supports fixed effects and interactions, random
intercepts and slopes, correlated `|` and independent `||` terms, crossing,
partial crossing, grouping interactions, `a/b` nesting expansion, and multiple
response-parameter formulas. Fixed-only columns across response channels are
placed in one joint block, avoiding one factor pass per channel. Unsupported
transformations, multiple membership, and ambiguous categorical interaction
contrasts fail explicitly. The formula frontend splits its independent fixed
columns by exact association set and automatically records centered,
crossed-shift, and strict two-level nested routes when their identities are
proved. It only constructs the same inspectable graph IR; it is not a separate
sampler.

The existing unary LNR, DDM25, DDM100, and skew-ridge sources can be exercised
through this engine with, for example,
`python -m benchmarks.run_lmm lnr --iterations 1000 --output PATH`. This is a
separate runner; the existing `framework` runner and sampler transition remain
unchanged. The adapter also carries exposed trial multiplicities into
underlying-observation cost accounting.

See [extensions.md](extensions.md) for the implemented scope and representation
boundaries. Historical research directions in the linked notes are on hold.
