# Retained algorithm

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
   bulk ESS, with a 20% uniform component. Freeze these quantities before
   retention. This 512-state window is not surrogate training compression.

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
   covariance. Update levels sequentially with covariance integrated out, then
   restore covariance. Apply certified invariant shifts without querying the
   likelihood.
4. For each term, supplement these moves with one scalar scale/effect transport
   every sweep and a covariance/effect Hamiltonian transport every second sweep.
   Both use quadratic guidance and exact endpoint corrections. The Hamiltonian
   step here is a covariance transport, not the rejected experimental learned
   local trajectory.

The baseline retains these fixed cadences. `adapt_mechanisms=True` additionally
learns factor-specific guide regressions and local Student/slice choices in
windows through both warm-up and retained sampling. Regression reuses paid
rejected proposals without new probes. A shadow regression must predict later
paid proposals before promotion; a separate factor-level archive preserves
geometric evidence when choosing companion charts. Every slice dimension is
considered; reward uncertainty determines allocation with continued exploration. Proposal
scales, Hamiltonian step sizes and scalar-coordinate allocations also keep
learning. `adapt_mechanisms="warmup"` freezes all learning before retention.
Global transport cadence remains unchanged. Each fixed transition preserves
the target, but this does not establish convergence of the history-dependent
online process; see [the controller design](CONTROLLER.md) for its scope and costs.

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

A scaled QR factorization forms V without subtracting nearly equal Gram
matrices. The old covariance is used to draw a and report displacement, but
never in a proposal after being marginalized. Restoration uses

\[
\Sigma\mid b,a\sim IW_d(\nu+d-1+G,
  2\nu\operatorname{diag}(a^{-1})+\sum_g b_gb_g^T).
\]

Local proposals mix 80% Student-pCN with 20% independent four-chart jumps.
The proposal Student degrees of freedom are five, distinct from Huang–Wand
nu or the predictive kappa. Chart geometry combines frozen likelihood
curvature with the live held complement. The Student-pCN branch is reversible
for its reference; independent jumps use the normalized mixture-density ratio.
Each branch applies its own true likelihood, true conditional prior and proposal
correction. Neither a chart nor its Gaussian approximation replaces the target.

Collapsing covariance couples the levels through V, so levels update
sequentially. Their incident factors remain disjoint within a term; a complete
term sweep still costs one factor pass. Chains are batched within each factor.
Crossed terms and additional transports produce additional passes.

## Correctness and accounting

Every true query goes through `FactorGraphScorer`. Costs include rejected
brackets, construction probes, warm-up, retained endpoints and resume checks.
Cached accepted predictors and likelihoods are authoritative; proposals change
only incident factors, and unchanged rows reuse their cache. Rejected endpoints
never partially overwrite a state. No surrogate training archive or rejected
endpoint tape is retained by the baseline.

Checkpoints store the complete state, RNG streams, paid construction, guides,
stopping context, tuning, draws and cost. An archive digest protects that record;
resume checks model/settings, rebuilds predictors, and re-evaluates the current
likelihood cache. The verification rows are charged.

The focused tests cover proposal reversibility, Huang–Wand and transport
mathematics, level-specific identities, graph compilation, cost/cache integrity,
standalone imports and continuation through all phases. Frozen successful runs
provide an independent numerical parity reference for the cleanup.

## Primary foundations

[Huang and Wand (2013)](https://www.matt-p-wand.net/publicns/Huang13.pdf) supplies the covariance
prior. [Nishihara, Murray and Adams (2014)](https://www.jmlr.org/papers/v15/nishihara14a.html)
supplies value-only generalized elliptical slice sampling with a held Student
reference and exact slice correction; its bracket query cost is variable.
[Schär et al. (2024)](https://proceedings.mlr.press/v235/schar24a.html) studies
parallel affine tuning and motivates sharing learned geometry, but does not
establish this constructor's stopping rule or its LNR performance. The measured
comparison and its limits are recorded in [BENCHMARKS.md](BENCHMARKS.md).
