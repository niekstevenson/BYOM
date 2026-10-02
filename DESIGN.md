# Retained algorithm

The active implementation is BYOM's native C++ core under `src/`, with public
headers under `inst/include/byom/`. R prepares model declarations and calls this
single implementation.

For each factor f, the predictor is the sum of fixed-design and random-effect
contributions. The target is the product of the supplied factor likelihoods,
proper Gaussian fixed-block priors, and independent Huang–Wand hierarchies for
random-effect terms. For a term with G levels of dimension d,

\[
b_g\mid\Sigma\sim N_d(0,\Sigma),\qquad
 a_j\sim IG(1/2,A_j^{-2}),\qquad
 \Sigma\mid a\sim IW_d(\nu+d-1,2\nu\operatorname{diag}(a^{-1})).
\]

Inverse-gamma parameters are shape and rate. The implementation stores log
marginal scales and unconstrained partial correlations. All covariance
transformations use the density and Jacobian for those coordinates.

## Construction and warm-up

1. Initialize complete states from the declared priors until their likelihoods
   are finite. Retry whole states and charge every scored row.
2. Use an even population of `2 * max(32, largest block dimension + 2,
   ceil(chains / 2))`. Update one half using robust Student references fitted to
   the held half, then exchange roles. Generalized elliptical slice sampling
   evaluates unresolved brackets in batches. The random-term updates integrate
   covariance out; free Gaussian association and covariance updates recouple
   the population after each half-sweep.
3. For automatic duration, compare fitted geometry every 50 sweeps with its
   state 25 sweeps earlier. Compare the largest reference-density regret with
   199 whole-member bootstrap pairs; stop when its upper-tail fraction exceeds
   0.05. This uses no new likelihood rows and has no hard sweep limit. It is a
   proposal-stability heuristic: high fitting noise can mask continuing drift.
   It neither certifies convergence nor proves all additional warm-up useless.
4. Fit four quadratic likelihood charts using paid, batched central differences
   around population endpoints. Each chart costs `2*d_response**2` rows per
   factor; centers reuse cached values. Clip negative curvature to zero and
   drop the corresponding gradient components. Select complete starting states
   within population strata by distance to the conditional reference.
5. Discard 1,000 warm-up sweeps by default. Tune local scales toward acceptance
   0.35 and covariance Hamiltonian step sizes toward 0.65. Use the last 512
   covariance states to set scalar-coordinate probabilities from inverse rank
   bulk ESS, with a 20% uniform component. Online mode continues this tuning;
   warm-up-only mode freezes it before retention.

A fixed population budget or zero population is available for controlled
experiments. Fewer than four available states use fewer charts. No benchmark
label enters initialization, stopping, fitting or transition selection.

The held-half construction transitions preserve a product of target densities:
the fitted reference is fixed while its active half changes. The empirical
stopping rule and starting-state selection still produce initializations, not
posterior draws. Only the subsequent MCMC is retained.

## One retained sweep

1. Update every certified fixed/random association conditionally while keeping
   predictors unchanged. The compiler permits level-specific maps H_g; these
   Gaussian draws require no likelihood evaluation.
2. Update each unmatched fixed block, plus one associated fixed block selected
   cyclically. The latter is an additional mixing move, not a requirement for
   the target. Score only factors incident to the updated block.
3. For each random term, draw its auxiliary variables conditional on the old
   covariance, hold covariance while updating levels independently, then redraw
   covariance. Every `collapsed_every` iterations (default 32), also update all
   levels with covariance integrated out and restore covariance afterward.
   Perform `hierarchy_sweeps` predictor-preserving Gibbs sweeps (default 4).
   Apply certified invariant shifts without querying the likelihood.
4. For each term, use one scalar scale/effect transport every sweep and one
   covariance/effect Hamiltonian transport every `transport_every` sweeps
   (default 2). Both use quadratic guidance and exact endpoint corrections.
   Hamiltonian step size adapts toward `transport_acceptance` (default 0.65).

The controller learns factorwise guide regressions and local Student/slice
choices from paid proposals and trajectories. Global transport cadence remains
fixed. `adaptation="online"` continues all learning during retention;
`adaptation="warmup"` freezes it. Each fixed transition preserves the target;
this alone does not establish convergence of the online process. See
[CONTROLLER.md](CONTROLLER.md) for selection, memory and adaptation assumptions.

## Covariance-marginal level update

With the auxiliary variables fixed, let

\[
V_{-g}=2\nu\operatorname{diag}(a^{-1})+\sum_{h\ne g} b_hb_h^T,
\qquad \kappa=\nu+G-1.
\]

Then

\[
b_g\mid b_{-g},a\sim t_\kappa(0,V_{-g}/\kappa),\qquad
\log p(b_g\mid b_{-g},a)=
-\tfrac{\kappa+d}{2}\log(1+b_g^TV_{-g}^{-1}b_g)+C.
\]

A square-root scan combines updated prefixes with untouched suffixes using
Givens updates and scaled QR, without subtracting nearly equal Gram matrices.
Both construction and retained sampling form all leave-one-out factors in
O(G d^3) work and O(G d^2) storage per chain, replacing repeated O(G^2 d^2)
factorizations. The old covariance is used to draw a and report displacement, but
never in a proposal after being marginalized. Restoration uses

\[
\Sigma\mid b,a\sim IW_d(\nu+d-1+G,
  2\nu\operatorname{diag}(a^{-1})+\sum_g b_gb_g^T).
\]

Local proposals mix 80% Student-pCN with 20% independent four-chart jumps.
The proposal Student degrees of freedom are five, distinct from Huang–Wand
nu or the predictive kappa. Within each learning window, chart geometry combines
fixed likelihood curvature with the live held complement. The Student-pCN branch is reversible
for its reference; independent jumps use the normalized mixture-density ratio.
Each branch applies its own true likelihood, true conditional prior and proposal
correction. Neither a chart nor its Gaussian approximation replaces the target.

Collapsing covariance couples the levels through V, so levels update
sequentially. Their incident factors remain disjoint within a term; a complete
term sweep still costs one factor pass. Crossed terms and additional transports
produce additional passes. Native worker-capable likelihoods let chains execute
whole sweeps independently, with private state, RNGs, scoring counters and likelihood
scratch. One join per sweep preserves the existing acceptance-scale updates.
Proposal pairs are replayed in the original kernel/level/bracket/factor/chain order:
changing their arrival order changes reservoir sampling and therefore guide learning.
Each chain can dispatch candidate batches and affected factors to the full shared
thread pool, capped at `cores`; it is not restricted to a fixed fraction of cores.
Separate scratch slots prevent overlap between chains. A singleton local proposal
stays serial: splitting its PDF/survival work was slower on the profiled LBA.
The controller and guides still exchange information at their existing windows.
Serial callbacks retain within-factor chain batching. Construction remains batched.

Fixed-block conditional precision, its Cholesky factor and design projections are
cached for each guide chart and rebuilt only when guides refresh. Conditional means
still use the current predictors. This changes neither the proposal nor its correction.

## Correctness and accounting

The local sweep uses
\(p(b_g\mid\Sigma,\mathrm{rest})\propto L_g(b_g)N(b_g;0,\Sigma)\).
Each level's guide combines likelihood curvature with \(\Sigma^{-1}\); MH, slice
and multiple-candidate weights all use the Gaussian conditional prior. The
auxiliary update, product of local conditional kernels, and covariance update
form an ordinary Gibbs composition. Collapsing is retained during population
construction. An additional collapsed sweep every `collapsed_every` iterations
temporarily integrates covariance out, updates effects sequentially, then restores
covariance before any subsequent move. `hierarchy_sweeps` centered hierarchy Gibbs sweeps each
iteration preserve predictors and need no likelihood calls. These are compositions
of existing invariant kernels, not simultaneous collapsed proposals using stale
scatter matrices. The cadences are empirical defaults, not optimality claims.
Global transports and adaptation are unchanged. Extra collapsed movement is
reported separately under `<term>:refresh`; its paid rows enter the controller's
shared overhead, while each selected mechanism retains its direct row charge.

Compiled membership assigns at most one level of a term to each factor, so
levels write disjoint predictor and likelihood caches. Crossed terms still
update sequentially. Workers have private scoring counters and native scratch;
covariance precision is computed once per chain and term. A chain seeds each
level's temporary RNG in model order. Paid proposals are replayed in deterministic
level/bracket/factor/chain order after the workers join. Execution order therefore
does not change draws or adaptation. Ordinary callbacks use the same conditional
kernel on the calling thread. Structural setup is done once, before sampling. Input dimensions, model identities,
prior validity and callback shape are checked at setup or resume. Mapping and
matrix kernels trust those compiled contracts. During sampling, bounds and density
comparisons decide acceptance; nonrepresentable transport endpoints are rejected
once, before calling the likelihood.

Every true query goes through `Scorer`. Costs include rejected
brackets, construction probes, warm-up, retained endpoints and resume checks.
Cached accepted predictors and likelihoods are authoritative; proposals change
only incident factors, and unchanged rows reuse their cache. Rejected endpoints
never partially overwrite a state. Bounded factorwise buffers retain proposal
pairs for guide learning; window-average rewards retain the evidence for local
method selection.

Checkpoints store the complete state, RNG streams, paid construction, guides,
stopping context, tuning, draws and cost. An archive digest protects that record;
resume checks model/settings, rebuilds predictors, and re-evaluates the current
likelihood cache. The verification rows are charged.

The focused tests cover proposal reversibility, Huang–Wand and transport
mathematics, level-specific identities, graph compilation, cost/cache integrity,
continuation through all phases and native likelihood fixtures.

## Parameter draws and population moments

`MappingPlan` executes provider-defined likelihood operations. Reporting uses
only the model's Gaussian designs and declared identity/exp/probit/logit links,
with affine offsets and multipliers. Arbitrary likelihood operations and trend
trajectories are not part of this restricted moment calculation.

For each joint population draw, design row q has Gaussian mean and variance

\[
m_q=\sum_b X_{qb}\beta_b,\qquad
v_q=\sum_k Z_{qk}\Sigma_k Z_{qk}^{T}.
\]

Absent terms contribute zero. Population means integrate all random terms.
`draws(selection="individual")` instead uses the joint sampled effects at each
original row. Coefficient-scale queries return fixed coefficients, per-term
random deviations, or ordinary per-term covariance moments.

Population dispersion for grouping structure g is

\[
C^{(g)}_{qt}=\operatorname{Cov}_{b_g}\!\left(
 E_{b_{-g}}[h_q(\eta_q)\mid b_g],
 E_{b_{-g}}[h_t(\eta_t)\mid b_g]\right).
\]

All terms with the same grouping tuple are included in b_g. Evaluate the existing
Gaussian pair-moment identities with total marginal variances v_q and v_t, but
cross covariance only from that grouping:

\[
c^{(g)}_{qt}=\sum_{k:\,\mathrm{group}(k)=g}Z_{qk}\Sigma_k Z_{tk}^{T}.
\]

This is the conditional-expectation covariance identity using independent
nuisance-effect replicas, sharing only the new focal unit; see
[Gamboa et al., §5.1](https://www.math.univ-toulouse.fr/~klein/sobol_vect061113.pdf).
It integrates other populations rather than
averaging a finite collection of fitted levels. On the linear scale the result
is c^(g). For an exponential link it is M_q M_t expm1(c^(g)), where M are the
fully integrated population means. Under nonlinear links these group covariances
are not generally additive: their sum is not the total covariance of a new
combination of random units.

A reporting formula retains named design variables and averages omitted
nongroup condition combinations with equal weight, dividing each combination's
weight among its original rows. For population means, all random terms are
integrated before row means are averaged; a grouping bar is rejected. Population
dispersion returns one result per grouping tuple automatically, with an optional
bar selecting one tuple. Formula compilation records these tuples; explicit
graphs declare each term's `grouping_variables` when there are multiple grouping
columns. Fitted membership labels do not enter population dispersion.

Population queries without a formula use distinct numerical design rows:
fixed designs, random designs and term presence determine equality. Their size
therefore does not grow with replicated fitted levels. Individual queries keep
original rows; their formula queries preserve fitted grouping identities unless
a bar selects a focal tuple. No new design rows are constructed.

For transformed and integrated cell means M and focal covariance C^(g),
condition averaging produces WM and WC^(g)W-transpose. This is covariance of
condition averages, not a mixture over a randomly selected condition.
Correlations are recomputed from the resulting covariance. Each result is
conditional on a joint population draw, distinct from posterior uncertainty
across those draws.

Identity, exp and probit means are m, exp(m+v/2) and Phi(m/sqrt(1+v)). All their
pairwise covariances have Gaussian identities. Probit covariance integrates
Plackett's correlation derivative, described in
[Komelj, §2](https://arxiv.org/html/2312.00011v2), with a stable correlation angle
near singularity. Normal log tails use the [NIST erfc expansion](https://dlmf.nist.gov/7.12).
These numerical special functions require no participant simulation or model
likelihood queries. Logit is supported only for individual draws.

Means-only queries avoid joint covariance allocation. Linear summaries aggregate
focal Gaussian loadings first; natural summaries accumulate scalar means and pairwise
covariances, using signed log arithmetic before weighting. Correlations with
zero variance are undefined. Full covariance output necessarily grows with the
number of requested row/parameter pairs.

Prior generation directly samples the Gaussian/Huang–Wand hierarchy without
likelihood filtering. Omitting level effects preserves fixed/covariance draws
under the same seed. Queries retain one result per prior/posterior draw;
heavy-tailed covariance priors do not guarantee finite averages of exponential
population moments across those draws.

## Primary foundations

[Huang and Wand (2013)](https://www.matt-p-wand.net/publicns/Huang13.pdf) supplies the covariance
prior. [Nishihara, Murray and Adams (2014)](https://www.jmlr.org/papers/v15/nishihara14a.html)
supplies value-only generalized elliptical slice sampling with a held Student
reference and exact slice correction; its bracket query cost is variable.
[Schär et al. (2024)](https://proceedings.mlr.press/v235/schar24a.html) studies
parallel affine tuning and motivates sharing learned geometry, but does not
establish this constructor's stopping rule or its LNR performance. The measured
comparison and its limits are recorded in [BENCHMARKS.md](BENCHMARKS.md).
