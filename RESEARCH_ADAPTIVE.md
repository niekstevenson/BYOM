# Spending likelihood work on measured slow local directions

Historical research record. The automatic allocator, local repair and experimental fixed/random coupling described here have been removed from the active sampler. Their source archives preserve the tested implementations; see [README.md](README.md) for the retained baseline.

Research and mathematical audit: 2026-09-08. V4 tested a learned local directional
slice; v5 tested empirical Student independence with a warm-up allocation rule.
Their paid comparisons did not establish a robust efficiency improvement. V6
introduced exact current-state local work selection. The current candidate,
V7, retains that local kernel and restores the earlier full-covariance global
allocation rule. Its fresh comparison exactly reproduces the passing DDM
control; LNR still has no overall mixing improvement. Separation and limits
are described at the end. Full-run evidence is recorded in
[EXPERIMENTS_ADAPTIVE.md](EXPERIMENTS_ADAPTIVE.md). Earlier scheduler failures are recorded in
[RESEARCH_EFFICIENCY.md](RESEARCH_EFFICIENCY.md) and
[EXPERIMENTS_EFFICIENCY.md](EXPERIMENTS_EFFICIENCY.md).

## What the existing evidence supports

The final v3 LNR runs are limited by individual nondecision-time coordinates.
Their scheduler observes fixed coefficients, covariance parameters and local
cloud summaries, but omits individual local coefficients. It also estimates
movement from accepted single-event outer products. An exact population move
can score well on these quantities while an individual likelihood direction
barely relaxes. This is a specific reason to change the measured features and
add a local mechanism; it does not establish that all remaining dependence is
local or that more local evaluations will improve total cost.

The failed empirical cloud quadratic treated a sample covariance as likelihood
geometry. A normalized proposal learned from samples, with its complete MH
density correction, is mathematically different. Nevertheless, previous
hierarchy-conditioned regression maps and poorly overlapping frozen references
also failed. Another fitted density is therefore not the smallest first test.
The current independent chart jumps remain a separate mode-discovery mechanism.

## Measure relaxation in identifiable coordinates

For a random-effect level, stack its incident designs and predictors as
\(\eta=D u+c\). Define

\[
a=(D^TD)^+D^T\eta=\Pi_Du+(D^TD)^+D^Tc.
\]

This feature is unchanged by any exactly predictor-preserving reassignment
between fixed and random effects. It therefore avoids rewarding a centered
fiber move as local likelihood exploration. It is not a draw from a separate
conditional distribution: complementary effects contribute through \(c\).
Unidentified prior directions still require the ordinary base kernel.

For centered saved features \(\phi_t\), let \(C_\ell\) denote lag-\(\ell\)
cross covariance. A finite lag-window estimate of asymptotic covariance is

\[
\widehat\Gamma=C_0+\sum_{\ell=1}^{L}w_\ell
(C_\ell+C_\ell^T),\qquad
\widehat\tau(v)=\frac{v^T\widehat\Gamma v}{v^TC_0v}.
\]

The largest generalized eigenvalue identifies the slowest estimated linear
combination in the supplied feature space. This is the finite-feature
construction of [Fang, Cao and Skeel (2017)](https://arxiv.org/pdf/1705.03831),
not an estimate over all measurable functions. Increasing the lag window also
increases estimation error; a short trapped trace cannot reveal an unvisited
mode. Use a fixed-kernel late warm-up epoch when interpreting lags. Mixing
different adaptation regimes adds another source of distortion.

If \(v\) is a unit slow vector after whitening a level's covariance \(C\),
then \(f(a)=v^TC^{-1/2}(a-\bar a)\). The coefficient direction
\(d=C^{1/2}v\) is its covariance-preconditioned gradient, \(C\nabla f\).
Its length supplies an initial line-search width. This targets a learned
linear relaxation direction; it cannot follow an arbitrarily curved ridge.
The covariance and lag eigenspaces need numerical rank handling, and a
direction must not be manufactured from a feature with no estimated variation.

Crucially, \(\Gamma(P)\) is **not linear in the frequencies of kernels composing
\(P\)**. Weighting event movement by a lag-derived slow vector can be a useful
utility heuristic, but substituting a lag-scaled matrix into the old linear
program does not turn it into an ESS predictor. The strongest small empirical
check is actual relaxation during discarded fixed-schedule epochs, including
the cost of the additional move. Include local features when checking whether
a change merely transfers the bottleneck from the hierarchy to individuals.

## First discriminator: an exact learned directional slice

### Implemented budget rule (v4)

The controller keeps 512 eligible warm-up sweeps. It monitors the existing
population/cloud features, every identifiable local coefficient, and eight
linear combinations selected by whitened block-mean covariance. Rank bulk ESS
of these traces supplies a lag estimate. With the original requested chain
count \(C\) and retained horizon \(N\), define
\(j_*=400/(CN+100)\) and \(\tau_*=CN/100\). In each monitored direction the
required standardized movement is

\[
j_{\rm required}=\max\{j_*,\widehat J_{\rm sweep}\widehat\tau/\tau_*\}.
\]

Two linear programs first maximize the minimum fraction of these requirements
met by measured event movements, then minimize actual observation rows. The
second program requires full coverage when feasible; otherwise it approaches
the largest available coverage. This is a locally calibrated allocation model,
not a promise of ESS 100. Frequencies are rounded to checked discrete schedules.
The controller does not extend the user's requested retained length.

Each local refresh can run from zero up to four times per sweep. Discarded
warm-up continues occasional probes of disabled options. A new direction gets
a total pilot frequency of one quarter until it has measured attempts; its
likelihood cost includes all slice brackets. The first fit occurs after 256
eligible sweeps. Directions are then refitted at most every 512 sweeps, with
an intervening 256-sweep allocation update. Refitting clears measurements for
the old direction and returns its rate to the pilot. Final freezing does not
refit. Thus the production rate is learned for the direction actually retained.
At most 256 eligible warm-up sweeps cannot train and measure a local refresh;
its reported effective rate is zero.

All fits, cadence learning and their data are checkpointed. Retained sampling
uses a deterministic clock independent of its current state. Its slice bracket
work remains adaptive within the exact conditional transition. Finite warm-up
does not guarantee useful direction discovery or exclude a later bottleneck.

### Conditional transition

Hold all complementary coefficients and \(\Sigma\) fixed. For a frozen
nonzero direction \(d\), propose on the affine line \(u(t)=u+t d\). Relative
to the cached incumbent, its exact log density is

\[
\Delta h(t)=\sum_{f\in I(u)}[\ell_f(\eta_f+tD_fd)-\ell_f(\eta_f)]
-t\,u^T\Sigma^{-1}d-\tfrac12t^2d^T\Sigma^{-1}d.
\]

Draw the slice height \(\log U\), randomize a width-one interval around zero,
and split seven possible outward expansions with
\(J\sim\operatorname{Uniform}\{0,\ldots,7\}\), \(K=7-J\).
Apply the randomized bounded stepping-out and shrinkage construction from
[Neal (2003)](https://glizen.com/radfordneal/ftp/slc-samp.pdf). The expansion
bound controls the bracket, not the number of rejection attempts. Shrinkage
retains zero in the interval until an accepted point is obtained. This is a
conditional slice kernel for the declared posterior, requiring neither a
surrogate density nor likelihood derivatives.

The read-only audit of [archived graph_refresh.py](../output/lmm-refinement-study/baseline-cleanup/LMM/graph_refresh.py) verifies the full
live Gaussian-prior ratio, randomized expansion budgets, incident-factor
predictor updates and atomic final cache return. Its 512-wave numerical guard
raises; it does not convert an unfinished slice into an unproved self-loop.
During retention the direction, width and cadence must be frozen or have a
separate adaptation argument. Selecting a direction from the current local
state without such an argument is not justified by each fixed-direction
kernel being invariant. The ordinary base update retains other directions.

Every expansion endpoint and rejected shrinkage endpoint costs one row at
each incident factor for that active chain. With \(n_c\) evaluated points in
chain \(c\), the row bill is \(|I(u)|\sum_c n_c\); observation-weighted cost
uses \(\sum_{f\in I(u)}n_f^{\rm obs}\) in place of \(|I(u)|\).
Active chains share each factor callback. As chains finish, batches become
ragged and may have one row. The move can reduce autocorrelation while losing
the grouping objective, or spend many rows on a poorly aligned line. Report
all three objectives and actual bracket-cost distributions.

The focused boundary tests are an exact-start Gaussian conditional transition,
an independent nonlinear likelihood/cache replay, and ragged callback/row
accounting. Full sampler checks must add checkpoint continuation, frozen
learned directions and all declared diagnostic families. Passing the boundary
tests establishes neither an ESS gain nor adequate warm-up geometry.

## Relevant current primary sources and their actual boundaries

| Source | Oracle and target guarantee | Queries, grouping and optimized quantity | Relevance here |
|---|---|---|---|
| [Marco and Tokdar, AGESS (2026)](https://arxiv.org/html/2605.21659v1) | Target values; elliptical reference adaptation with ergodicity under stated regularity and tail assumptions. | Several target values per ellipse bracket; active-chain batching. Studies mixing times in special Gaussian cases and empirical sampling efficiency. | Existing live t5 reference permits a smaller fixed-reference local GESS test if the directional move fails. The paper explicitly shows reference mismatch can defeat ESS efficiency. |
| [Baptista and Zahm, GRiLS (2026)](https://arxiv.org/html/2607.07519v1) | Values; state-dependent Gaussian proposals with forward/reverse MH correction. Complementary ensemble blocks estimate moments. | One endpoint per proposal; parallel block updates. Diffusion/Poincaré analysis and empirical efficiency; algebra and ensemble construction still cost. | A density-ratio-dependent pCN persistence is not a learned nonlinear ridge direction. Its Gaussian covering assumptions do not automatically hold for a hierarchical heavy-tailed target. |
| [Laitinen and Vihola, adaptive i-SIR (2025)](https://arxiv.org/html/2512.00220v1) | Values and a sampleable, evaluable dominating proposal. Exact fixed-proposal i-SIR; their bounded, diminishing adaptation of proposal count has a stated SLLN. | All new proposals can share a same-factor batch. Including one cached incumbent, an N-point pool costs N−1 new rows. Optimizes cost-weighted approximate asymptotic variance. | Directly addresses how much batched work to spend. It cannot repair poor reference coverage; more proposals are not automatically better per likelihood row. |
| [Bou-Rabee et al., NURS (2025)](https://arxiv.org/abs/2501.18548) | Values; a reversible locally adaptive line-orbit construction. | Multiple orbit points permit same-factor grouping. Theory and examples study convergence and efficiency without gradients. | A stronger grouping-oriented alternative to sequential slice search, but considerably more machinery than the first directional discriminator. A straight orbit still needs useful direction geometry. |
| [Schär, Habeck and Rudolf, PATT (2024)](https://proceedings.mlr.press/v235/schar24a.html) | Values through a base sampler; pooled affine mean/covariance tuning, with a finite-update strong-law result. | No additional likelihood rows for fitting saved moments; dense affine algebra and all chain construction remain charged. Studies transformed-kernel sampling efficiency. | Supports learning scale/directions from existing history. Affine tuning alone does not represent a curved conditional ridge. |
| [Sejdinovic et al., KAMH (2014)](https://proceedings.mlr.press/v32/sejdinovic14.html) | Target values; derivatives of the chosen kernel, not of the target. A frozen sample bank gives state-local Gaussian proposals with full MH correction. | One endpoint per proposal; Gaussian covariance/determinant work at both endpoints. Studies adaptive nonlinear geometry and empirical efficiency. | A normalized learned tangent proposal is materially different from the failed cloud likelihood surrogate. It is a later option only if the saved geometry supports nonlinear tangents; reference-bank coverage remains a limitation. |

## If the first discriminator fails

The smallest different local mechanism reuses \(q(u)=t_\nu(m,Q^{-1})\),
\(\nu=5\), with live \(m,Q\) depending only on the held complement. Set
\(g(u)=L_{I(u)}(u)N(u;0,\Sigma)/q(u)\). Draw

\[
\lambda\mid u\sim\operatorname{Gamma}\left(
\frac{\nu+d}{2},\frac{\nu+(u-m)^TQ(u-m)}2\right)
\]

in shape/rate form, then use Gaussian elliptical slice sampling at fixed
\(\lambda\) and covariance \(Q^{-1}/\lambda\), slicing \(g\).
The identity \(\pi(u)p(\lambda\mid u)=g(u)p(\lambda)q(u\mid\lambda)\)
establishes the augmented target. This tests angular exploration without
another fitted density. It inherits variable bracket cost and reference
mismatch; no local GESS implementation or efficacy result is claimed here.

Aggressive adaptation can occur in discarded construction, followed by a
frozen schedule and kernels. Continuing to learn during retention would need
more than the fixed-kernel invariance proof. [AirMCMC (2018)](https://arxiv.org/html/1801.09309v1)
allows increasingly rare kernel changes with convergence results under
simultaneous or local drift conditions. Those are substantive assumptions,
not a generic guarantee for arbitrary black-box likelihoods. The current
bounded change should not acquire a new production-adaptation theorem by
analogy. No additional target evaluations were used for this literature and
source audit.

## Next discriminator after the directional-slice cost result

The first v4 LNR run improved its minimum ESS relative to v3 but spent more
observation rows; local slice work alone exceeded one billion observation
rows. The corresponding DDM run lost mixing efficiency. These observations
motivate a **one-endpoint empirical Student independence proposal**, rather
than another bracket search. The separate no-refresh comparisons are still
pending at this decision point; these results do not isolate the scheduler
from the slice. Full accounting belongs in
[EXPERIMENTS_ADAPTIVE.md](EXPERIMENTS_ADAPTIVE.md).

Let the retained design SVD give an orthonormal coefficient basis
\(V\in\mathbb R^{d\times r}\). On one level, write
\(u=n+Vz\), \(n=(I-VV^T)u\), and define

\[
b=V^TD^+\eta=z+c,\qquad
c=V^TD^+(\eta-Du).
\]

The second expression makes the held-complement dependence explicit. Use the
same retained SVD when computing the inverse and basis. Fit a normalized
\(q_b=t_5(m,S)\) to this level's already-paid warm-up values of \(b\), with
\(S=(3/5)\widehat{\operatorname{Cov}}(b)\) plus a small fixed positive-definite
regularization. The factor \(3/5\) matches the Student covariance, because
\(\operatorname{Cov}(t_5(m,S))=(5/3)S\). Fit in the r-dimensional coordinates,
not a singular d-dimensional ambient covariance. Coordinate scaling before
regularization avoids arbitrary coefficient units determining its strength.

At a fixed complement and null component, draw
\(b'\sim q_b\), set \(z'=b'-c\), and recover \(u'=n+Vz'\). The acceptance
log ratio is

\[
\Delta\ell_{I(u)}
-\tfrac12(u'^T\Sigma^{-1}u'-u^T\Sigma^{-1}u)
+\log q_b(b)-\log q_b(b').
\]

This follows from ordinary conditional independence MH. The orthonormal
coordinate map has unit subspace volume factor; the full Gaussian-prior
ratio retains correlations between updated and preserved coordinates.
The normalized Student log density uses dimension r, determinant \(|S|\),
and \(-(5+r)\log(1+\delta^TS^{-1}\delta/5)/2\). Direct draws use a marginal
\(\operatorname{Gamma}(5/2,5/2)\) shape/rate precision, **not** the
incumbent-conditioned Gamma distribution of t-pCN/GESS. Numerical rank pruning
only restricts this optional move: exact endpoint likelihood scoring and the
ordinary full-dimensional base kernel remain necessary.

There is no derivative oracle and no extra fitting likelihood call. Fitting
costs dense moment/decomposition algebra on the retained history. One attempt
costs C new rows per incident factor, all grouped across C chains. If cadence
requests K consecutive attempts, the complement and n stay fixed and q is
identical for all K. Generate their independent endpoints together, score CK
rows per factor once, then replay K ordinary MH decisions sequentially from
the current accepted incumbent. This is exactly the Kth power of the same
conditional independence kernel; it is not a multiple-try acceptance rule or
speculative rejection-path search. All K rows are charged even when rejected.

The positive Student tails ensure proposal support in the chosen subspace,
not useful coverage or a generic convergence rate. Classical independence-MH
rate guarantees depend on bounded target/proposal weights
([Mengersen and Tweedie, 1996](https://www.stat.rice.edu/~dcox/Stat552/Mcmc/MengersonTweedieAnnStat1996.pdf)).
Warm-up may miss modes; a single ellipse can put most endpoints off a bent
ridge. Pooling over changing complementary states can overestimate a live
conditional variance, and a collapsed population covariance can reject even
good likelihood endpoints. Exact density correction fixes none of these
efficiency problems. Learning proposals from saved states has established
precedent in [Giordani and Kohn](https://arxiv.org/abs/0801.1864), but their
mixture method and adaptation theory are not automatically inherited here.

This is preferable as the next small test to t-GESS, which retains a variable
bracket bill, or KAMH, which adds endpoint-dependent covariance algebra and a
new kernel-bandwidth fit. Independence can cross a curved path without
evaluating the intervening valley; a single Student ellipse still does not
model that curvature. Required checks are: independent Student log-density
and MH replay; a correlated Gaussian prior with a rank-deficient design and
preserved null component; crossed complementary coefficients; atomic accepted
and rejected caches; CK-row batched replay against sequential decisions; and
frozen-fit checkpoint continuation. No efficacy result for this proposal is
claimed before those boundaries and fresh runs are checked.

## V5 controller: collective means and gated local references

The completed DDM v4 run exposed a specific missing constraint, independently
of its local proposal. In its frozen paid warm-up history, the standardized
`log_sv` fixed-mean movement credited to the free structural update was 0.05649
per sweep. The fixed coordinate met the controller's requirement at coverage
1.01597. The identified absolute mean, however, received zero movement from
that update: its required movement was 0.03759 and its selected event-movement
sum only 0.01900, coverage 0.50541. The eight selected slow combinations retained
73.3% of this collective direction's variance and did not protect it. Holding
all other measured v4 rates fixed would require population-location frequency
about 0.248, rounded to 1/4 rather than 1/16. This is a zero-likelihood projection
audit, not a new sampling comparison; its inputs and calculations are in
`output/lmm-adaptive-study/collective-lag-audit.json` and
`audit-collective-lag.py`. Old slice utilities are not evidence for the new
Student proposal.

The controller therefore adds an explicit feature for each term,

\[
\bar a=\frac1{|\mathcal G|}\sum_{g\in\mathcal G}D_g^+\eta_{I_g},
\]

where \(\mathcal G\) comprises its active levels. In the unary model this is
exactly the mean of the absolute local parameters, \(\beta+\bar u\). In a crossed
model it is a defined linear predictor projection, not an assertion that the
term's latent mean is identified separately from every other term. Features
are computed directly from the cached predictors. Consequently an exactly
predictor-preserving structural move has exactly zero recorded movement in
this feature. No conditional-mean approximation or additional likelihood
calculation is required.

Local proposals now have a first-activation gate. With the original planned
retained horizon \(N\), \(C\) chains and the repository's planning ESS value
100, the existing threshold gives

\[
 j_*=\frac{400}{CN+100},\qquad
 \tau_*=\max\{1,4/j_*-1\}=\max\{1,CN/100\}.
\]

At a discarded-warm-up allocation point, a previously inactive level needs at
least 256 saved snapshots and estimated bulk autocorrelation time above
\(\tau_*\) for some identifiable coefficient or its leading lag-slow linear
combination. Until then it has no fitted reference, its refresh count is zero,
and it incurs no local proposal likelihood pilot. This is an empirical
activation rule, not an ESS theorem or a guarantee that all difficult levels
will be detected. Previously activated levels remain eligible even if their
lag subsequently falls; their rates are chosen by the same measured-cost
allocation. Improvement does not itself erase their utility or force them off.

For an activated level, let \(V\) be an orthonormal basis of the numerical
identifiable design space and let \(b=V^TD^+\eta\). The controller fits its mean
\(m\) and empirical covariance \(\widehat C\) from the latest, already-paid
history. The Student-5 **scale** covariance is exactly

\[
 S=0.6\left[0.99\widehat C+
       0.01\operatorname{diag}\!\left(
       \max\{\widehat C_{ii},\epsilon\,[V^T\operatorname{diag}(A^2)V]_{ii}\}
       \right)\right].
\]

Here \(\epsilon\) is floating-point machine precision. The implementation
forms a correlation matrix, shrinks it, then rescales its Cholesky factor;
this avoids numerical problems from disparate coefficient units. The tiny
prior-scale floor only regularizes the proposal covariance. It changes no
prior or target density. When the floor is inactive, \((5/3)S\) is precisely
the 1% diagonal-shrunk empirical covariance.

`reference(term, level)` supplies the stored basis, mean and scale Cholesky,
plus \(V^TD^+\) derived from the compiled design. The kernel uses this last map
on the held predictor complement \(\eta-Du\), so its normalized Student density
and coefficient reconstruction use the same coordinates. Activation and fit
sweeps are stored separately for every level. A reference can be refitted no
more often than every 512 learned sweeps; replacing it clears that key's old
movement evidence and resets its total pilot frequency to 1/4. The intervening
256-sweep allocation measures and then exercises its current reference. Final
freezing optimizes the measured references without fitting new ones. Checkpoint
schema 5 persists the original threshold, histories, references, per-reference
attempt counts, fit/activation times and rates. Production performs no learning.

The remaining allocation is still the v4 lag-calibrated event-response
heuristic. It does not assume that asymptotic variance is linear in kernel
rates, and its reported coverage is not predicted actual ESS. Nine controller
checks and two integrated continuation checks passed before the next paid
trial. They include zero refresh work for fast local histories, the Student
covariance and projection law, and bitwise continuation across reference
fitting and retained batched updates. The full LMM gate comprised 69 passing
tests. These establish the tested implementation boundaries, not improvement
on DDM or LNR; that remains the purpose of the fresh v5 comparison.

## V6: exact online work selection on a learned Student line

The production work count now changes with the current state. The fitted
reference, direction and effort parameter still come from discarded warm-up;
this is not a claim that arbitrary rolling-history retraining preserves the
target. Exact online choices are possible either when their inputs stay fixed
during a conditional update, or when their state dependence is included in an
explicit target or acceptance ratio. The construction below uses both facts.

### Learned geometry and held quantities

Retain the v5 identified coordinates \(b=V^TD^+\eta=z+c\), with \(z=V^Tu\).
The orthonormal basis \(V\), null component \(n=(I-VV^T)u\), and complementary
offset \(c=V^TD^+(\eta-Du)\) give \(u=n+V(b-c)\). A fitted normalized reference
is \(q_b=t_5(m,LL^T)\) in dimension \(r=\operatorname{rank}(D)\).
For its selected slow covector \(g\) in the original identifiable coordinates,
set

\[
v=\frac{L^TV^Tg}{\|L^TV^Tg\|},\qquad
x=L^{-1}(b-m)=h+vt,\qquad t=v^Tx,\quad v^Th=0.
\]

During this update, hold \(h,c,n,\Sigma,V,m,L,v\) fixed. Changing only \(t\)
moves the coefficients along \(VLv\), proportional to the fitted covariance
times the slow covector. It is a straight line, not a learned curved ridge.
The exact Student conditional is

\[
q(t\mid h)=t_{r+4}\!\left(0,\frac{5+\|h\|^2}{r+4}\right),\qquad
s_h^2:=\operatorname{Var}_q(t\mid h)=\frac{5+\|h\|^2}{r+2},
\]

where the second Student argument denotes its scale squared. In particular,
a conditional draw uses Gamma shape \((r+4)/2\), rate \((5+\|h\|^2)/2\),
then a standard normal divided by the square root of that precision.

### The work count is an auxiliary variable

Let \(\pi_h(t)\) be the exact line conditional, proportional to the incident
likelihood times the full live Gaussian coefficient prior. With fitted effort
\(e\in[0,4]\), define

\[
p(t)=1-\exp\!\left[-\frac{e t^2}{4s_h^2}\right],\qquad
w_k(t)=\binom4k p(t)^k[1-p(t)]^{4-k},\quad k=0,1,2,3,4.
\]

Draw \(K\sim w_\cdot(t)\) once per chain and level. The joint target is
\(\widetilde\pi_h(t,k)=\pi_h(t)w_k(t)\). Conditional on the chosen \(k\),
run exactly \(k\) transition slots preserving \(\pi_h(t)w_k(t)\), retaining the
same \(k\) throughout. Their finite power preserves that conditional target;
the initial draw of \(k\) is its Gibbs update. Summing over \(k\) therefore
recovers the declared posterior. The \(k=0\) branch is identity with zero queries.
Separate chain-specific indices give a product augmentation. A shared index
depending on the whole ensemble would require the corresponding joint ratio.

Ordinary conditional-q proposals would require an additional
\(\log w_k(t')-\log w_k(t)\) in every inner acceptance. Instead, sample the
**budget-conditioned reference**

\[
q_k(t\mid h)=q(t\mid h)w_k(t)/Z_k(h),\qquad
Z_k(h)=\int q(t\mid h)w_k(t)\,dt.
\]

Then the selector and unknown normalizer cancel. The exact MH log ratio is
just \(\Delta\log\pi_h-\Delta\log q(t\mid h)\), or equivalently
\(\Delta\ell_{I(u)}-\tfrac12\Delta(u^T\Sigma^{-1}u)
+\log q_b(b)-\log q_b(b')\). This retains prior correlations with preserved
coordinates. Conditional Student normalizers and the constant line Jacobian
cancel because all held quantities are identical in both directions.

Draw from \(q_k\) by cheap rejection from \(q\), accepting with
\(w_k(t)/B_k\), where
\(B_k=\binom4k(k/4)^k(1-k/4)^{4-k}\) and \(B_4=1\).
No black-box likelihood is called during that rejection search. Handle zero
probabilities without evaluating \(0\log0\). Each slot tries at most
\(M=128\) cheap scalar candidates. If none is accepted, that slot is identity
and uses no likelihood row. A raw-q fallback with the canceled MH ratio would
be incorrect. At \(e=0\), only \(K=0\) is drawn.

This finite guard is exact. With \(a_k=Z_k(h)/B_k\), its failure probability
is \(f_k=(1-a_k)^{128}\), which depends only on held \(k,h,e\) and the fitted
reference, not on the current line coordinate. Conditional on success, the
accepted proposal still has density \(q_k\). Thus each guarded slot is
\(f_k I+(1-f_k)P_k\), where \(P_k\) is the ordinary MH kernel with proposal
\(q_k\) and target \(\pi_h w_k\). Both parts preserve that target. This
argument relies on the search cap being fixed for the conditional slot;
an arbitrary incumbent-dependent cap would require another argument.

### Cost, fitting and what this does not establish

Successful reference draws are independent conditional on the same held
quantities and index. Prefetch their true likelihood values together, then
replay the successful slots in order from the current accepted incumbent;
failed slots leave that incumbent unchanged. If \(S_c\le K_c\) slots succeed
in chain \(c\), charge \(\sum_c S_c\) rows at every incident factor, including
rejected MH proposals;
multiply by each factor's observation count for observation-row cost. Only
active chains contribute rows, so grouping is ragged and must be measured.
Store the usual final sweep state, not a variable-length unweighted stream
of internal states from branches receiving different amounts of work.

Under the fitted reference, \(E[S\mid h]\le E[K\mid h]\le e\), and the
expected number of cheap scalar candidates is at most
\(\sum_{k=1}^4 kB_k=6.4375\). Without the guard, the actual-posterior
expectation would be
\(\sum_k kB_k E_\pi[w_k\mid h]/E_q[w_k\mid h]\), which can be large.
The implemented guard multiplies each summand by \(1-f_k\) and bounds the
work deterministically by 512 cheap candidates per chain and level. Many
guard failures mean few paid proposals, not effective exploration. Wall time includes this Gaussian/Student work. The current run summaries
do not separately instrument its scalar-draw count; it uses no likelihood
rows. When \(\pi_h=q\), every paid endpoint is accepted; failed
cheap searches remain identity slots. This is a useful mathematical boundary
check, not an efficiency claim.

The schema-6 controller fits after at least 256 eligible warm-up snapshots,
then at most every 512 learned sweeps. It selects the largest estimated bulk
autocorrelation time among identifiable local coordinates and one learned
slow projection, and sets
\(e=\min\{4,\max\{0,\widehat\tau/\tau_*-1\}\}\), with the original requested
horizon giving \(\tau_*=CN/100\). Fitting uses cached trajectories only.
There are no paid local-refresh pilots in warm-up, and refresh keys are
excluded from the global allocation program: measured local jitter cannot
purchase removal of population passes through that response model. The
reference, direction, effort and original threshold are checkpointed. Their
production values remain fixed while current \(t,h\) select new work counts.

The lag estimate can be noisy or miss an unvisited mode. Large standardized
\(|t|\) is a proposed work score, not an established difficulty oracle.
Conditioning on \(k>0\) suppresses the center of the line, so the construction
does not automatically speed tail-to-center escape; sign-changing moves can
still cross the center without evaluating the intervening path. Held \(h\)
sets a conditional reference scale, not an estimate of true ridge geometry.
The ordinary full-dimensional base kernels preserve exploration off this
single line. Neither this invariance proof nor a fitted lag threshold is a
guarantee of ESS 100 or better likelihood cost on DDM, LNR or crossed graphs.

[Maire and Vandekerkhove (2018 preprint; 2022 publication)](https://arxiv.org/pdf/1806.09000)
give exact state-dependent kernel selection, including folded MH corrections;
their general construction needs target values, while efficiency comparisons
have additional geometric assumptions. The auxiliary-count powers and the
conditional-reference cancellation above are the specific derivation used here.
[AutoStep (ICML 2025)](https://proceedings.mlr.press/v267/liu25br.html) likewise
shows that local tuning can be part of an exact transition; its random-walk
instance needs only values, but its selection search can consume additional
target calls. [Grazzi, Livingstone and Riou-Durand (2026)](https://doi.org/10.1007/s42081-026-00369-7)
analyse randomized MH step sizes and proposal marginalization; their
state-independent randomization does not justify arbitrary history-dependent
weights. None supplies an empirical performance guarantee for this controller.

## V7 consolidation: separate global allocation from online local work

V7 restores the v3 global allocation calculation, restricted to its original
feature prefix: fixed coefficients, packed covariance parameters, and effect
cloud means, log standard deviations and correlations. Its normalization and
accepted-event outer products use the same last 256 completed warm-up sweeps.
The full covariance-whitened movement matrix retains compensating cross terms;
it is not the v4/v5 coordinate-plus-eight-projection response rule. The original
cost-constrained smallest-eigenvalue program, replacement constraints and
explicitly checked discrete candidate schedules are retained. Its finite-feature
movement threshold is a planning heuristic, not an actual ESS or spectral-gap
guarantee. The derivation remains in
[RESEARCH_EFFICIENCY.md](RESEARCH_EFFICIENCY.md).

Individual identifiable features are appended after that global prefix and
use a separate 512-sweep history for the V6 free Student fit, slow direction and
effort. Refresh keys and local-coordinate deltas do not enter the global
optimization. There are still no paid local-refresh warm-up pilots. Retained
global cadence is frozen; the local kernel chooses its current-state count
online using the unchanged auxiliary-target proof above. The separate
identified-mean feature chunks and the unused full-vector refresh branch have
been removed. Active local refresh is the conditional Student line with the
128-candidate guard.

Schema 7 records the deterministic global-prefix dimension and validates it
against the compiled graph on resume, alongside the complete feature names,
512-sweep history, 256-sweep event tape, local fit records and original horizon
threshold. Global schedule selection preserves the local reference records.
This is one generic configuration for all models, not a benchmark-labelled
population-rate fallback. The restored global rule and the online local kernel
have separate invariance arguments; combining them does not establish better
mixing or economical local work. The completed V7 comparison reproduces the
entire passing DDM V3 saved trajectory and non-timing cost counters. LNR's
individual minimum ESS improves from 22.79 to 35.93 at 1.66% additional
observations, while its limiting collective correlation has ESS 17.37.
These facts do not establish an overall LNR win; see the full experiment ledger.

A separate zero-likelihood analysis of V6 explains a limitation of one learned
line without attributing all failures to it. For kmat t0_Eneutral, the learned
line accounts for only 0.126% of retained coordinate variance; its held
component has ESS 19.26, close to the actual coordinate's 18.98. The line itself
has ESS 38.12. This is evidence of insufficient directional coverage in that
run, not proof of curvature, stationarity or the isolated causal effect of a
kernel. It uses already-paid stored draws only; no new likelihood calls or
from-scratch cost credit were introduced. Reproduction and input hashes are in
[the probe](../output/lmm-adaptive-study/v6-held-directions-probe.json).
V7 has a different global warm-up path, so the V6 variance decomposition must
not be presented as a measured V7 result.

## Refinement audit, 2026-09-09

The best saved LNR results are earlier than V7; the cross-study table in
[EXPERIMENTS_ADAPTIVE.md](EXPERIMENTS_ADAPTIVE.md#cross-study-comparison-and-adaptivity-audit-2026-09-09)
separates versions, seeds and diagnostic families. The next useful comparison
is the actual V4 directional-slice operator under the V3 global allocator,
with no local moves during global warm-up learning. Excluding refresh events
from the allocation objective is insufficient isolation if refreshes still
change the warm-up states and random stream. Common warm-up states, direction
fits and global schedules are needed for an operator comparison. Any reused
checkpoint is a paid diagnostic input; its construction and warm-up must still
be charged to each claimed complete pipeline. This comparison is proposed,
not executed, and does not imply that its new combination will recover V4's
observed improvement.

The same online-selection principle can also apply to an optional global MH
proposal. For proposal density q(y|x) and activation probability p(x), a skipped
move is identity; an activated proposal uses

\[
\alpha(x,y)=1\wedge
\frac{\pi(y)q(x\mid y)p(y)}{\pi(x)q(y\mid x)p(x)}.
\]

This folds the forward/reverse activation probabilities into the existing
MH test. If p uses cached state features and cheap algebra, evaluating it adds
no black-box queries. It provides exact state-responsive global spending; it
does not supply a reliable difficulty statistic or permit arbitrary history
learning. Compound nonreversible transitions cannot simply inherit this
formula without their own reverse construction. The current global scheduler
does not implement this gate. The observed LNR change from every-second to
every-sweep HMC motivates testing allocation quality before raising its budget.

For a later online-budget slice, draw K with mass w_K(x), hold K fixed and
apply slice transitions to the line density proportional to pi(x) w_K(x).
The augmented target sums to pi(x). This is the same selection boundary
identified by [Maire and Vandekerkhove (2022)](https://arxiv.org/pdf/1806.09000),
using [Neal's value-only slice transition](https://arxiv.org/pdf/physics/0009028)
for the conditional update. **K bounds completed slice updates, not likelihood
rows**: expansion and shrinkage endpoints remain charged and sequential within
a chain. The capped independent-proposal rejection argument in V7 does not
license truncating a slice search into an identity step. Changing the operator
and the allocation law together would again confound their effects.

Freezing is sufficient, not necessary. [AutoStep (2025)](https://proceedings.mlr.press/v267/liu25br.html)
demonstrates exact local tuning inside retained transitions; its value-only
random-walk version also pays for the density evaluations used in selection.
[Roberts and Rosenthal (2007)](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/AdaptiveMC/RobRosCouplingErgod2007JAP.pdf)
allow continuing history-based learning under diminishing-adaptation and
containment conditions. These sources supply mathematical routes, not a
likelihood-row improvement guarantee for this model. The current code has
neither retained-history retuning nor new production activation of levels
missed by warm-up. This audit and primary-source recheck use no likelihood rows.
