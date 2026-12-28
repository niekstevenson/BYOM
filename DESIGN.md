# Model and sampling algorithm

R prepares the model specification. The C++ code in `src/` fits the model
using the interfaces in `inst/include/byom/`. See [Adaptive guides and local
transitions](CONTROLLER.md) for details of proposal training.

For each factor f, the predictor is the sum of fixed-design and random-effect
contributions. The target is the product of the supplied factor likelihoods,
proper Gaussian fixed-block priors, and independent Gaussian random-effect
hierarchies. The default for a term with G levels of dimension d is Huang–Wand,

\[
b_g\mid\Sigma\sim N_d(0,\Sigma),\qquad
 a_j\sim IG(1/2,A_j^{-2}),\qquad
 \Sigma\mid a\sim IW_d(\nu+d-1,2\nu\operatorname{diag}(a^{-1})).
\]

Inverse-gamma parameters are shape and rate. The implementation stores log
marginal scales and unconstrained partial correlations. All covariance
transformations use the density and Jacobian for those coordinates.

For LKJ terms, the marginal SDs have independent half-normal or half-t
priors. The correlation matrix has density proportional to
\(|R|^{\eta-1}\). In column j (zero-based), each Fisher-transformed partial
correlation z contributes \(-(2\eta+d-j-2)\log\cosh z\) plus its normalizer.

The conditional covariance move uses the Cholesky factor \(L\) in a random
coefficient order. For effects B, log SDs \(s_i=\log\|L_{i,:}\|\) and
their log-scale prior densities \(p_i\), its log target is

\[
-\tfrac12\|L^{-1}B^T\|_F^2+
\sum_{i=0}^{d-1}\left[
  \log p_i(s_i)-(d+2\eta-1)s_i+
  (2(d-i)+2\eta-2-G)\log L_{ii}
\right].
\]

The reference measure is \(dL/\prod_i L_{ii}^{d-i}\). Right multiplication
by a lower triangular matrix with positive diagonal preserves this measure.
The drift sandwiches a unit lower triangular Cayley transform between two
diagonal half steps. Reversing momentum inverts the drift. Momentum kicks
are translations at fixed L. A Metropolis correction using the target above
and Gaussian momentum therefore preserves the conditional posterior.
The trajectory reuses a square root of \(B^TB\) when G exceeds d.

## Construction, warmup and adaptation

1. Initialize complete states from the declared priors until their likelihoods
   are finite. Retry whole states and charge every scored row.
2. The initial population has `2 * max(32, largest block dimension + 2,
   ceil(chains / 2))` members. For a direct coefficient likelihood with native
   gradients, one identity fixed design and at most one matching Huang–Wand
   term, BYOM can optimize a smaller panel of starts separately by level.
   A Gaussian penalty regularizes the fit. Jitter the solutions, restore
   the hierarchy and run 32 population sweeps.
3. Each population sweep updates one half using robust Student references fitted to
   the held half, then exchanges roles. Generalized elliptical slice sampling
   evaluates unresolved brackets in batches. Only Huang–Wand terms integrate
   covariance out. Gaussian association and covariance updates recouple
   the population after each half-sweep.
   Without gradient initialization, compare geometry every 50 sweeps with its
   state 25 sweeps earlier. Stop when the upper-tail fraction for the largest
   reference-density regret exceeds 0.05 in 199 whole-member bootstrap pairs.
   This measures stability of the fitted references using existing states.
4. Fit four quadratic likelihood charts using paid, batched central differences
   around population endpoints. Each chart costs `2*d_response**2` rows per
   factor; centers reuse cached values. Clip negative curvature to zero while
   retaining the estimated gradient. Select complete starting states
   within population strata by distance to the conditional reference.
5. Use up to 500 discarded warmup sweeps by default. Tune local scales toward
   acceptance 0.35, surrogate Hamiltonian steps toward 0.65 and joint coordinate
   steps toward 0.75. Reuse the covariance coordinates in the recent fitting
   history to set scalar-coordinate probabilities from inverse rank bulk ESS,
   with a 20% uniform component.
6. Fit a triangular map per level and likelihood block from up to 512 recent
   states per chain. During adaptation (default cap 4,096 sweeps), compare
   guides trained on shorter and longer histories against later states.
   Two consecutive reviews without a gain normally end adaptation.
7. Calibrate the sampling moves once. If chains still disagree and there is
   room within `adapt`, use these moves on discarded sweeps and compare
   refitted proposals with their predecessors at the same held-out states.
   Freeze all proposals and release the training history before retention.
   [Proposal training](CONTROLLER.md#schedule) gives the stopping rules.

During construction, each half of the population provides a fixed reference
for updating the other half. These transitions preserve a product of target
densities. The stopping rule and starting-state selection use the resulting
population to initialize the chains. Posterior sampling begins after adaptation.

## One retained sweep

Calibration allocates sweeps between local Hamiltonian updates and ordinary
sweeps. Local trajectories alternate Gaussian rotations with kicks fitted
from likelihood values or gradients. Each block has its own Metropolis
correction using the true likelihood. Centered population means and
covariances update conditionally. An ordinary sweep proceeds as follows.

1. For each random term, jointly draw every fixed coefficient whose design
   can be offset at every level. Condition on the remaining coefficients under
   the full prior. Offset the deviations and apply any raw input changes to
   the cache. The compiled observation parameters stay fixed. Only whole
   blocks preserving raw inputs qualify for the separate transport checks.
2. Update each unmatched fixed block. Visit associated fixed blocks in a cyclic
   rotation at their learned frequencies. These Student proposals hold random
   effects fixed and score only factors incident to the updated block.
3. For each Huang–Wand term, draw its auxiliary variables conditional on the old
   covariance. At the term's learned frequency, integrate covariance out and update
   levels sequentially or in corrected batches of `collapsed_batch`. Otherwise
   hold covariance and update levels independently. Both paths redraw covariance afterward.
   LKJ terms always update levels conditionally. Each local likelihood
   block tries an independent mixture proposal with full-block mapped slice as fallback.
   Perform four likelihood-preserving hierarchy sweeps.
   Apply certified invariant shifts without querying the likelihood.
4. For each term, use one scalar scale/effect transport every sweep and one
   surrogate Hamiltonian covariance/effect transport every two sweeps. Both carry random effects through the frozen guide's
   Gaussian conditionals and correct the endpoint with the actual likelihood,
   hierarchy density and carry Jacobian. Hamiltonian proposals use three cheap
   leapfrog steps and include the kinetic-energy change in their correction.
5. Supplement these with joint population/effect coordinate transport at its
   learned frequency. This includes overlapping fixed coefficients and holds
   the other random-effects terms conditional. Tuning uses one pass.
   From calibration onward, two passes over the same shuffled coordinates
   use Laplace momentum, actual likelihood differences, the declared priors and
   the affine carry's Jacobian. Each step either conserves their sum with kinetic
   energy or reflects its momentum. The population metric, step sizes and
   allocation are learned during discarded windows and frozen before sampling.
   When scans use most of the adaptation budget, scale their width by the ratio
   of other likelihood rows to scan rows, preserving the allocation earned by
   movement per row.
6. A learned direction can shift two fixed coefficients together or redraw
   a covariance row in that basis, carrying the deviations with it.
   A separate pilot can allocate part of the scan budget to single-coefficient
   moves. A mean proposal shifts one fixed coefficient. A scale proposal
   multiplies one population SD and its deviations
   by the same factor, preserving their standardized values and the correlation
   matrix. The Gaussian determinant and effect Jacobian cancel. The Metropolis
   correction uses the declared covariance prior ratio and the affected likelihoods.
   Widths and frequencies use measured movement and likelihood-row cost. The
   pilot reuses the same discarded states and directions across widths. It tests
   the widest step first and skips smaller steps once even accepting every
   proposal would give less movement than the best step already evaluated.

Both sweep types can then jump between modes and exchange states with heated
replicas. Selected joint proposals follow on the target replica. A joint
Hamiltonian move follows weakly identified directions using a midpoint
gradient or batched numerical slopes. A learned transport moves fixed
coefficients, deviations and covariance together using only an endpoint
likelihood. Both correct against the true posterior. See the
[sampler vignette](vignettes/sampler.Rmd) for their parameterizations.

`iterations` sets the minimum retained draws per chain. BYOM checks the
requested Rhat (default 1.1) and minimum bulk ESS (optional) at that minimum
with at least six draws per chain, then after each 25% increase and at
`max_iterations` (default `20 * iterations`). All monitored quantities must
pass together. Disabling both checks gives a fixed draw count.

## Separated posterior regions

At calibration, probe each local block along the regression directions of
its conditional Gaussian prior. Split each profile at its valleys and rank
adjacent peaks by how evenly they divide the area and how deep the valley is.
Fit a quadratic to the log density around each peak. Integrate the resulting
Gaussian over those intervals, including the tail for a peak at the edge of
the grid. Use trapezoids elsewhere. The effective number of scores,
$(\sum_s w_s)^2/\sum_s w_s^2$, sets the refit budget. When chains agree,
discount that budget by $1-\exp(-N \max_s w_s)$ for $N$ discarded training
draws. The scores rank blocks and do not estimate mode probabilities.

An annealed particle search supplies starts alongside discarded draws.
Fit likelihood quadratics at conditional maxima from several population
states. Use the particles and quadratics only to construct proposals.

For a selected block, combine those quadratics with the current conditional
prior to form a Student mixture $q=\sum_i w_i q_i$. Draw the source label
with probability $w_i q_i(x)/q(x)$ and a different destination with probability
$w_j/(1-w_i)$. Carry the standardized residual from component $i$ to $j$.
The component determinants cancel the map Jacobian. The Metropolis ratio is

\[
\frac{\pi(y)}{\pi(x)}\frac{q(x)}{q(y)}\frac{1-w_i}{1-w_j}.
\]

Here $\pi$ uses the conditional Gaussian density and every likelihood factor
incident to the block. In a crossed model, the other terms stay fixed. They
contribute to both likelihood evaluations through the cached predictors.

For models with random effects, when maximum Rhat exceeds 1.1 at calibration, use three
independent particle searches per selected block and three heated replicas per
chain. A discarded pilot spaces the powers by cumulative swap rejection.
Each replica targets $p(\theta)L(\theta)^\beta$. A retained sweep updates the
cold state and independently schedules each heated replica with probability
one quarter. Alternating even and odd pairs exchange whole states within
each ladder with log ratio $(\beta_i-\beta_j)(\log L_j-\log L_i)$. Swaps
reuse raw likelihoods. Only the cold states enter the returned draws.

## Covariance-marginal level update for Huang–Wand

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
O(G d^3) work and O(G d^2) storage per chain. The covariance at the start of
the sweep determines the draw of a and the reference for measuring displacement.
The sampler integrates out that covariance during the level updates and
redraws it from

\[
\Sigma\mid b,a\sim IW_d(\nu+d-1+G,
  2\nu\operatorname{diag}(a^{-1})+\sum_g b_gb_g^T).
\]

With `collapsed_batch > 1`, exclude the complete batch B from the scatter and
use its one-level predictive marginals r_g, with degrees of freedom
`nu + G - size(B)`, as independent local priors. Run the
reversible local kernels concurrently, then accept the batch with
`min(1, exp(R(new) - R(old)))`, where `R = log h_B - sum(log r_g)` and h_B is
the joint collapsed prior conditional on the levels outside B. Detailed balance
of the local kernels cancels every likelihood and proposal term. The correction
uses a whitened Gram determinant and adds no likelihood evaluations. Rejection
restores effects, predictors and likelihood caches together. Multiple local
blocks use a palindromic sweep to preserve reversibility. Batches proceed in model
order, followed by the same covariance restoration. The thread pool is shared
with the chains and capped by `cores`. Map fitting uses the same outside-batch
prior geometry during discarded adaptation.

During warmup, local Metropolis proposals mix 80% Student-pCN with 20% independent four-chart jumps.
The proposal Student degrees of freedom are five, distinct from Huang–Wand
nu or the predictive kappa. Within each learning window, chart geometry combines
fixed likelihood curvature with the live held complement. The Student-pCN branch is reversible
for its reference; independent jumps use the normalized mixture-density ratio.
Each branch applies its own true likelihood, true conditional prior and proposal
correction. Neither a chart nor its Gaussian approximation replaces the target.

For a mapped local update, `o = eta - D*x` is the held contribution
from other coefficients. Let u be the affine coordinates of the updated
block x, z the result of triangular polynomial shifts of u, and P the
coordinatewise Yeo–Johnson map. The shifts have unit Jacobian. The affine
determinant stays constant during the update. Given o and the conditional
prior (together denoted C), four Student densities define the reference

\[
q(u\mid C)=\bigl[w_0 t_0(P(z))+w_1 t_1(P(z))\bigr]\lvert\det DP(z)\rvert
 +w_2 t_2(z)+w_3 t_3(u),\qquad \sum_k w_k=1.
\]

The subscripts label components. The learned reference \(t_0\) has five
degrees of freedom and regresses on the held hierarchy and predictor
contribution. The other three have 30 degrees of freedom. They combine the
likelihood quadratic with the held Gaussian or collapsed Student precision
in powered, shear and affine coordinates respectively. Discarded states
calibrate their residual locations and scales.
Training uses the corresponding Gaussian or collapsed conditional prior. For
collapsed rows, Huang–Wand auxiliaries are drawn conditional on each saved
covariance, and the reference uses scatter excluding the updated level.
Contiguous training folds select regression regularization and the mixture
weights. Each powered density includes its Jacobian in q. All map parameters
are fitted during discarded warmup or adaptation.

Draw a slice height under the residual `likelihood * conditional prior / q` and
first propose independently from q. Accept if the proposal lies inside the slice.
Otherwise select component k with probability proportional to its weighted density
at the incumbent, including its power Jacobian where applicable. Whiten the
chosen component's coordinates to obtain v. Match its
Student radial quantile to a Gaussian radial quantile

\[
y=\frac{v}{\lVert v\rVert}
  \sqrt{F_{\chi^2_d}^{-1}\!\left(F_{F(d,\nu_k)}
  (\lVert v\rVert^2/d)\right)}.
\]

The map is continuous at v = 0. Full-block elliptical slice uses standard Gaussian
directions in y and the same height, inverting the radial and component maps for
each likelihood evaluation.
Its residual remains `log likelihood + log conditional prior - log q` for the
complete mixture in common affine coordinates. The radial Jacobian cancels with
the selected reference density; the constant affine Jacobian also cancels.
The power Jacobian remains in each powered component of q. At a fixed height,
the independent rejection probability depends only on that height and the held
context, so following a rejection with this slice update preserves the conditional target.

Collapsing covariance couples levels through V, so levels or corrected batches
update in sequence. Crossed terms also update in sequence. Native chains use
private states and RNGs. While collecting guide pairs, workers join after
each sweep for ordered replay. Once proposals are frozen, ordinary chains
can run several sweeps together. Mode jumps and replica exchange run at
sweep boundaries. All workers share one pool capped at `cores`.

Fixed-block conditional precision, its Cholesky factor and design projections are
cached for each guide chart and rebuilt only when guides refresh. Conditional means
are calculated from the current predictors.

## Correctness and accounting

On a conditional sweep, the local target is
\(p(b_g\mid\Sigma,\mathrm{rest})\propto L_g(b_g)N(b_g;0,\Sigma)\).
Each level's guide combines likelihood curvature with \(\Sigma^{-1}\); MH, slice
and multiple-candidate weights all use the Gaussian conditional prior. The
auxiliary update, product of local conditional kernels, and covariance update
form an ordinary Gibbs composition. When a collapsed sweep is due it replaces
that sweep, integrates covariance out, updates levels or corrected batches, and restores
covariance before any subsequent move. Both paths use the same mapped slice
transition with their respective conditional priors. Four centered
hierarchy sweeps preserve predictors and need no likelihood calls.
Certified crossed shifts add eight such structural/covariance scans before
global transport. Local movement and likelihood rows are recorded under each term.

Compiled membership assigns at most one level of a term to each factor, so
levels write disjoint predictor and likelihood caches. Crossed terms still
update sequentially. Workers have private scoring counters and native scratch;
conditional covariance precision is computed once per chain and term. On conditional
sweeps, a chain seeds each level's temporary RNG in model order. Evaluated proposals
are replayed in deterministic
level/bracket/factor/chain order after the workers join. Execution order therefore
does not change draws or adaptation. Ordinary callbacks use the same conditional
kernel on the calling thread. Structural setup is done once, before sampling. Input dimensions, model identities,
prior validity and callback shape are checked at setup. Mapping and
matrix kernels trust those compiled contracts. During sampling, bounds and density
comparisons decide acceptance; nonrepresentable transport endpoints are rejected
once, before calling the likelihood.

Every true query goes through `Scorer`, including rejected brackets,
construction probes and calibration pilots. Refinement and
retention use the same sweep loop. Each query is charged to its active stage.
Only retained sweeps contribute to the draw arrays and posterior means.
Cached accepted predictors and likelihoods are authoritative; proposals change
only incident factors, and unchanged rows reuse their cache. Rejected endpoints
never partially overwrite a state. Bounded factorwise buffers retain proposal
pairs for guide learning; window-average rewards retain the evidence for local
method selection.

Native checkpoints store the complete state, RNG streams, construction results,
guides, fitted local maps, stopping context, tuning, draws and cost. Unfinished
adaptation includes the partial window, recent coefficient states and the
bounded training history. Training checkpoints replace the previous snapshot
atomically. Once frozen, the maps and geometry are saved once. Further saves
append new draws, running sums and the continuation state. Each record has
a checksum. Resume ignores an unfinished final append, verifies the model
and settings, and restores the saved predictors and log likelihoods directly.

The focused tests cover proposal reversibility, Huang–Wand and transport
mathematics, level-specific identities, graph compilation, cost/cache integrity,
continuation through all phases and native likelihood fixtures.

## Parameter draws and population moments

`MappingPlan` executes provider-defined likelihood operations. Population summaries use
only the model's Gaussian designs and declared identity, exp, probit or logit links,
with affine offsets and multipliers. Arbitrary likelihood operations and trend
trajectories are not part of this restricted moment calculation.

For each joint population draw, design row q has Gaussian mean and variance

\[
m_q=\sum_b X_{qb}\beta_b,\qquad
v_q=\sum_k Z_{qk}\Sigma_k Z_{qk}^{T}.
\]

Absent terms contribute zero. Population means integrate all random effects.
On the linear scale, `fixed` gives the fixed contribution, `random` gives the
sum of all random contributions and `combined` gives the full predictor.
Only `fixed` and `combined` can be transformed to the natural scale.
On the coefficient scale, `combined` adds the fixed contribution once per
level of each grouping factor. `random` returns deviations by random-effects
term. Coefficient variances, covariances and correlations use the same terms.

Population dispersion for grouping factor g is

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
weight among its original rows. For population means, all random-effects terms are
integrated before row means are averaged; a grouping bar is rejected. Population
dispersion returns one result per grouping tuple automatically, with an optional
bar selecting one tuple. Formula compilation records these tuples; explicit
graphs declare each term's `grouping_variables` when there are multiple grouping
columns. Fitted membership labels do not enter population dispersion.

Population queries without a formula use distinct numerical design rows:
fixed designs, random designs and term presence determine equality. Their size
therefore does not grow with replicated fitted levels. Combined and random contributions keep
original rows. A formula keeps the observed combinations of levels unless
a bar selects a grouping factor. No new design rows are constructed.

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
Logit moments use deterministic Gaussian integration. For covariance with
an identity or exp link, Stein's identity or exponential tilting reduces the
calculation to one dimension. For probit and logit pairs, BYOM conditions on
the logit predictor. These calculations require no participant simulation or
model likelihood queries.

Means-only queries avoid joint covariance allocation. Linear summaries aggregate
focal Gaussian loadings first; natural summaries accumulate scalar means and pairwise
covariances, using signed log arithmetic before weighting. Correlations with
zero variance are undefined. Full covariance output necessarily grows with the
number of requested row/parameter pairs.

Prior generation directly samples the declared hierarchy without
likelihood filtering. Omitting level effects preserves fixed/covariance draws
under the same seed. Queries retain one result per prior/posterior draw;
heavy-tailed covariance priors do not guarantee finite averages of exponential
population moments across those draws.

## Marginal likelihood

`bridge_sampling()` fits the proposal on the first half of each chain and
estimates log evidence on the second half. The default `method = "auto"`
uses cached likelihoods to assess overlap on the second quarter after
fitting Warp-III on the first quarter. If every available representation
predicts fewer than one overlapping draw, BYOM uses an annealed bridge
when the model has free covariance parameters.

### Annealed bridge

A Gaussian approximation to each likelihood factor allows BYOM to integrate
out the coefficients conditional on the covariance parameters. A sequence of
Metropolis-corrected Hamiltonian steps connects a Gaussian proposal to this
marginal density. Forward paths start from the proposal and reverse paths
from the saved posterior draws.

At the posterior endpoint each path uses one draw of the shared coefficients.
Conditional on that draw, BYOM averages likelihood corrections separately for
each independent block. Levels with identical sets of likelihood factors
share a block. Each reverse block includes the saved coefficients and their
cached likelihood. Repetitions reuse the reverse paths.

### Warp-III

With any LKJ or custom covariance term, Warp-III uses the conditional
representation. For Huang–Wand models it compares the conditional and
collapsed representations. For a normalized proposal g and unnormalized
target q, the population version of the validation score is

\[
-2\log E_{q/Z}\!\left[\sqrt{g/q}\right]
=\log Z-2\log\int\sqrt{(q/Z)g}.
\]

Both representations have the same evidence Z. The lower score corresponds to
greater estimated Hellinger affinity before reflection. The comparison uses
cached likelihoods. When Warp-III is selected, BYOM refits the chosen
representation on the first half of each chain.

With `observed`, both maps operate on the free coefficients. For a measured
vector y and its population mean m, the corresponding deviation is y − m.
The conditional precision includes the dependence on m. In the collapsed map
a change in m contributes its negative to the deviation. Both targets include
the joint density of task outcomes and measurements.

The conditional representation fits factor likelihood quadratics to cached
values, combines their precision with the Gaussian coefficient priors, and
uses a sparse Cholesky map conditional on covariance coordinates. This retains
joint likelihood/hierarchy conditioning when it predicts validation draws well.
Its fitted guide is only a change of coordinates; the true likelihood and
normalized joint prior determine the target.

The collapsed representation uses the following construction.
For each Huang--Wand term, it draws the auxiliary scales conditional on the
saved covariance, then integrates out that covariance exactly. With d random
coefficients, G levels, v = ν + d − 1 and Ψ = 2ν diag(1/a), the resulting density is

\[
p(B\mid a)=\pi^{-Gd/2}
\frac{\Gamma_d((v+G)/2)}{\Gamma_d(v/2)}
\frac{|\Psi|^{v/2}}{|\Psi+B^\top B|^{(v+G)/2}}.
\]

The independent inverse-gamma priors on a and the Jacobian for log a complete
the normalized density. This replaces d(d+1)/2 covariance coordinates by d
auxiliary coordinates. The evidence and cached likelihoods are unchanged.
The user seed controls both augmentation and proposal generation in separate
streams. Repetitions share the augmentation and the fitted map.

The first half of each chain fits the entire transformation; the other half
supplies posterior bridge evaluations. A bounded-memory selector chooses
independent rows of the factor predictor design. Sparse QR constructs an
invertible basis containing those predictors and all complementary coefficient
directions, including unobserved and crossed effects. The triangular factor
supplies its exact constant Jacobian.

Write the coefficients as x = x_ref(η) + N h, with h spanning directions
invisible to the likelihood. A frozen fitting-half mean h0 defines
B0 = B(x_ref(η) + N h0). For each term,

\[
W=(\nu+d-1+G)(\Psi+B_0^\top B_0)^{-1}
  =E[\Sigma^{-1}\mid B_0,a].
\]

Combining W with the fixed Gaussian prior gives a positive Gaussian conditional
precision P and mean m for h. The map z = chol(P)ᵀ(h − m) adds inverse
log-Jacobian −log|chol(P)|. Its metric depends on η and a, never the current h,
so the complete map remains triangular and exactly invertible. W approximates
conditional curvature; it never replaces the collapsed target density.

Within each factor's selected predictor coordinates, triangular polynomial
shifts subtract fitted conditional means. Two contiguous folds within each
chain's fitting half select identity, linear or quadratic predictions and the
elimination order. Removing each selected target from subsequent parent sets
makes the map invertible by reversing the shifts, with unit Jacobian. This
straightens curved relationships without deleting residual variation. Each fold's
full polynomial feature matrix is QR-compressed once; column subsets retain the
same least-squares predictions and residual norms without forming normal
equations. Rank-revealing QR excludes numerically dependent columns. The immutable
predictor basis is shared between selection and final fitting; inverse mapping
reuses the already computed reference and nullspace basis. It is a
small sample-fitted triangular transport, following the structural principle of
[Spantini, Bigoni and Marzouk](https://jmlr.org/papers/v19/17-747.html);
it does not assume likelihood derivatives or replace the target likelihood.

Coordinatewise [Yeo--Johnson powers](https://doi.org/10.1093/biomet/87.4.954)
then reduce marginal skewness. Powers are fitted by Gaussian profile likelihood
on the training draws and restricted to [0, 2], making each map a bijection of
the real line. All maps include their exact Jacobians. Fitting adds no likelihood
evaluations.

Finally, a mean m and factor L describe the transformed training draws.
[Oracle-approximating shrinkage](https://arxiv.org/abs/0907.4698) regularizes the
empirical correlation matrix before Cholesky factorization. This approximation
changes the proposal, not the target. The Gaussian fixed-effect and collapsed Huang--Wand densities retain all
normalizing constants and coordinate Jacobians.

Let q include the inverse Jacobians of the predictor and power maps. The
final symmetrized density is

\[
q_W(z)=\frac{|L|}{2}\{q(m+Lz)+q(m-Lz)\}.
\]

Its integral equals the original evidence. An optimal bridge against the
standard normal is solved by safeguarded Newton iteration in log space. Both
bridge contributions are even, so posterior draws need no randomized signs.
Cached original likelihoods are reused; reflected posterior evaluations are
also shared across repetitions. Each repetition generates independent Gaussian
proposals and evaluates both signs. A shared worker pool batches candidates
within each factor; non-worker providers remain on the calling thread. All
new likelihood rows and callbacks are counted separately from sampling.

The conditional log-evidence MCSE combines independent proposal variance and
posterior bridge-contribution variance corrected by its mean ESS, then applies
the log-normal variance conversion. It assumes adequately sampled posterior
draws and overlap; solver convergence alone establishes neither. Repetition
spread omits the uncertainty shared through posterior draws and the fitted warp.
Dense warp fitting costs O(n_fit d^2 + d^3) work and O(d^2) covariance storage;
shrinkage cannot remove poor overlap caused by high dimension or multimodality.
Every likelihood normalization constant matters, even when MCMC could omit it.

The transformation follows [Meng and Schilling (2002)](https://doi.org/10.1198/106186002457).
The bridge-contribution mean ESS and log-scale uncertainty follow
[Micaletto and Vehtari (2026)](https://arxiv.org/html/2508.14487v3).
BYOM fits the proposal using likelihood values alone.

## References

[Huang and Wand (2013)](https://www.matt-p-wand.net/publicns/Huang13.pdf)
describe the default covariance prior.
[Nishihara, Murray and Adams (2014)](https://www.jmlr.org/papers/v15/nishihara14a.html)
describe generalized elliptical slice sampling with a fixed Student reference.
The number of likelihood evaluations depends on the slice bracket.
[Schär et al. (2024)](https://proceedings.mlr.press/v235/schar24a.html)
study parallel affine tuning, which motivates sharing proposal geometry
across chains. BYOM's stopping rule is empirical.

## Writing a likelihood

See `?native_likelihood` for the provider interface. The
[quartic example](examples/custom_likelihood.cpp) illustrates how to
pass an owning external pointer to BYOM.

```r
library(BYOM)
Rcpp::sourceCpp("examples/custom_likelihood.cpp")
provider <- native_likelihood(quartic_likelihood_pointer(c(-0.2, 0.3, 0.7)))
model <- byom_model(location ~ 1, data.frame(row = 1:3), provider)
```

The capacity passed to `prepare(workers)` is the number of private scratch
slots. Each concurrent chain can use spare threads in the shared pool.
The total thread count is bounded by `cores`. Each `evaluate_worker` call
holds one slot exclusively until its batch is complete.

`MappingPlan` applies `Premap`, `Map`, `Pretransform`, `Transform` and
`Posttransform` in order. A premap operation can adjust coefficients for
each trial before matrix multiplication. The plan resolves named dependencies
once and reuses intermediate results within each evaluation. A sampler move
can skip a likelihood evaluation only when it preserves every input to the
plan.

## Building the package and guide

`R CMD build` generates the interactive guide from the help pages in `man/`.
To refresh the local guide, run this in R from the package directory.

```r
dir.create("inst/doc", showWarnings = FALSE)
knitr::knit("vignettes/BYOM.Rhtml", "inst/doc/BYOM.html")
```

For the standalone C++ build, CMake finds Eigen and Boost through
RcppEigen and BH or the paths `EIGEN_INCLUDE_DIR` and `BOOST_INCLUDE_DIR`.
It links TBB from a system installation or RcppParallel.
See [Running the sampler benchmarks](examples/benchmarks/README.md) for
the example datasets.

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native -j 4
ctest --test-dir build/native --output-on-failure
./build/native/byom_native_example
```
