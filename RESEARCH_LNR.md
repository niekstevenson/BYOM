# LNR: mathematical diagnosis before new experiments

Analysis dated 2026-09-05. This note was written before the new sampler runs in
this study. The question is efficiency on the **current** LNR target, with DDM
as a regression check. Diagnostic thresholds are descriptive, not a stopping
rule. Existing trajectories may diagnose a failure, but their states and fitted
proposals will not be supplied free to new runs.

## What actually failed

The current unary graph is exactly

\[
\pi(\mu,\Sigma,u)\propto p(\mu)p_{HW}(\Sigma)
\prod_{s=1}^{19}N_{13}(u_s;\mu,\Sigma)L_s(u_s).
\]

LMM stores deviations \(b_s=u_s-\mu\). This has unit Jacobian. Its certified
centered update changes \(\mu\) and countershifts all \(b_s\), preserving
\(u_s\) and every likelihood cache. That is the ordinary centered Gaussian mean
conditional in different storage coordinates. There is no crossed graph in this
LNR experiment and no decoder Jacobian to add.

The previous 1,000-warmup/3,000-retained, four-chain experiments were mostly
**discovery failures**, not a near-converged sampler narrowly missing an ESS
threshold. In their last 100 saved iterations, total log likelihoods were:

| Route | Chain 1 | Chain 2 | Chain 3 | Chain 4 |
|---|---:|---:|---:|---:|
| Prior pCN | -25,348 | 4,804 | 7,835 | -25,948 |
| Quadratic pCN | -43,170 | 985 | 8,087 | -34,855 |
| Prior pCN + location/scale interweaving | 8,646 | 8,687 | 8,726 | 8,709 |
| Quadratic pCN + location/scale interweaving | 6,360 | 8,749 | 7,902 | 8,554 |

These are cached likelihood summaries, requiring no new likelihood evaluations.
Higher likelihood is not itself posterior accuracy: the hierarchy density,
coverage and chain stability also matter. Nevertheless, differences of tens of
thousands of log units establish that the first two routes did not even explore
comparable data-fitting regions. Their minimum ESS per row is consequently not
a trustworthy stationary-efficiency estimate.

## The older success is not a same-target comparison

The archived successful static-qPCN and full-portfolio runs used an older LNR
likelihood that replaced the entire trial density by a numerical floor of
\(10^{-10}\) when a shift fell below 0.05, among other invalid-density cases.
This was a floor, not a hard support exclusion. Current
`benchmarks/lnr.py` instead uses a 1% uniform RT-and-choice contaminant on
\([0.25,1.5]\), with no lower shift cutoff. The observations and Huang–Wand
prior agree; the likelihoods do not. Old posterior draws cannot validate the
current target, and copying their fitted proposal would also omit construction
cost in a from-scratch comparison.

On a trial explained only by the contaminant, the new log density is about
\(-5.52146\), whereas the old numerical floor gives \(-23.02585\). This changes
the relative posterior weight of poorly fitting regions substantially; it is
not merely a numerically smoother implementation of the same likelihood.

There are also important algorithmic differences:

| Job | Earlier standard sampler | Tested LMM routes |
|---|---|---|
| Discover a useful region | 64-state, two-group robust GESS population | Four prior-start chains using prior pCN |
| Represent local geometry | Full-covariance robust Student-t fitted to a cloud | One finite-difference Hessian at a best-likelihood endpoint |
| Handle distant states | Heavy-tailed reference and slice brackets; whole-state reduction screen | Gaussian reference fixed at warmup midpoint |
| Retained local move | One exact t-qPCN endpoint, or corrected surrogate GESS | One prior/quadratic pCN endpoint |
| Hierarchy | Repeated centered scans; optional selected repairs | Centered mean/covariance updates; optional common location and scale moves |
| Horizon | Successful archived LNR runs used 20,000 retained draws | 3,000 retained draws |

The old static runs paid roughly 439,000–445,000 warmup rows and 1,140,000
production rows. The failed LMM prior run paid 304,076 rows **in total**. Neither
the target nor the budget was controlled. The historical result is evidence
that robust construction can be useful, not proof that a particular kernel
change caused the present regression.

## Why this likelihood is hostile to a single quadratic

For a winning racer, ignoring the competing survivor term briefly, put
\(t=RT-\exp(h)>0\), \(\sigma=\exp(s)\),
\(z=(\log t-m)/\sigma\). Its log density is

\[
a=-\log t-s-\tfrac12z^2-\tfrac12\log(2\pi).
\]

Even a roughly constant \(z\) implies the curved compensation
\(m=\log(RT-\exp(h))-z\exp(s)\). As the shift approaches an RT, the derivative
of \(\log t\) with respect to \(h\) is \(-\exp(h)/t\), which can be enormous.
The condition design couples these directions across trials and the losing
racer contributes a further nonlinear log-survival term. A single tangent
ellipse cannot generally follow this entire surface.

The contaminant adds another failure mechanism. Now let \(a\) denote the full
race log density, including the losing racer's survivor contribution. For one
trial write

\[
\ell=\log\{(1-\epsilon)\exp(a)+\epsilon g\},\qquad
w=\frac{(1-\epsilon)\exp(a)}{(1-\epsilon)\exp(a)+\epsilon g}.
\]

Where differentiable,

\[
\nabla\ell=w\nabla a,\qquad
\nabla^2\ell=w\nabla^2a+w(1-w)\nabla a\nabla a^T.
\]

Thus curvature can change sign in the mixture transition, while both slope
and curvature vanish on contaminant-dominated plateaus. All 15,818 observed
trials lie inside the contaminant RT window. A finite parameter vector with
excessively large winner shifts can therefore have finite likelihood even
when its race component explains none of those trials. Merely finding a finite
initial state supplies almost no discovery guarantee.

The cached trajectories show this concretely: sampling every tenth retained
draw, the prior route's chains 1 and 4 put the winner shift above its RT for
40.97% and 34.21% of trials; quadratic pCN gives 52.41% and 35.43%. The
interwoven prior route reduces this fraction below 0.04% in every chain.

## Why an exact Gaussian correction can become a barrier

For one coefficient block \(x\), condition on its neighbors and covariance.
Let \(P\) be its Gaussian prior precision, and write incident predictors as
\(\eta_f=D_fx+c_f\). The frozen quadratic is

\[
\widetilde\ell_f(\eta)=g_f^T(\eta-a_f)
-\tfrac12(\eta-a_f)^TW_f(\eta-a_f),\quad W_f\succeq0.
\]

Combining it with the live prior gives

\[
Q=P+\sum_fD_f^TW_fD_f,\qquad
q(x\mid c,\Sigma)=N(m_Q,Q^{-1}).
\]

The existing proposal is
\(x'=m_Q+\sqrt{1-\rho^2}(x-m_Q)+\rho Q^{-1/2}\xi\),
and its exact log acceptance ratio is

\[
\Delta\sum_f[\ell_f-\widetilde\ell_f].
\]

This is correct, but correctness does not ensure useful movement. Far from
the anchor, a Gaussian surrogate falls quadratically, while the true mixture
may approach a finite plateau. The residual \(\ell-\widetilde\ell\) becomes
very large. A move toward the surrogate center raises the surrogate much
faster than it raises the true likelihood, producing a huge negative
correction. The chain can stick in the reference's tails.

The failed quadratic run's mean summed residuals by chain are approximately
415,000, 758,000, 5,300 and 679,000 log units. Its fitted precisions have
ranks 8–12 of 13, maximum eigenvalues about 5,200–180,000, and frozen step
scales about 0.054–0.145. This is a sharp, partly rank-deficient local
approximation fitted before all chains reached a useful region. Clipping
negative Hessian eigenvalues ensures a proper Gaussian proposal; it does not
make the proposal globally accurate.

## Ranked changes and their mathematical scope

### 1. Separate discovery from geometry fitting

Use the already exact location/scale interweaving during a longer discarded
discovery period, then fit geometry and calibrate it. This directly addresses
the observed plateau escapes. The first test uses 6,000 warmup iterations:
3,000 before the existing midpoint fit and 3,000 after it. This is a fixed
experimental schedule, not a benchmark-specific default or convergence rule.

Location interweaving holds deviations fixed and changes the common mean,
so it can move every site's predictor coherently. This reaches directions
that a centered mean Gibbs step, which fixes all predictors, cannot reach.
The scale interweaving holds standardized effects fixed and pays for their
reconstruction. Its Gaussian effect density and transformation Jacobian
cancel; the existing conditional Huang–Wand scale proposal cancels the
remaining covariance-prior ratio. The likelihood still receives an exact
Metropolis test. Both moves cost incident-factor rows, so adding them every
sweep is not automatically efficient.

**Test:** compare prior and quadratic routes at this same warmup and retained
horizon, with all initialization and warmup costs included. This distinguishes
late fitting from a changed proposal. It does not establish an optimal warmup
length.

### 2. Use curvature without treating the quadratic as a global density

Keep exactly the same paid \(W_f\) and live \(Q\), but propose

\[
x'=x+\rho Q^{-1/2}\xi.
\]

Conditional on the other blocks and covariance, \(Q\) does not depend on
\(x\). The proposal is symmetric, so accept with

\[
\log\alpha=\min\{0,\Delta\sum_f\ell_f
-\tfrac12[(x'-m_0)^TP(x'-m_0)-(x-m_0)^TP(x-m_0)]\}.
\]

There is no surrogate-density penalty and no drift toward its fitted center.
This is a generic exact preconditioned random walk, not an approximate-target
method. Each attempt still costs one new row per incident factor and chain;
the same factor-disjoint levels can share a wave. Fixed curvature construction
costs \(2p^2\) extra rows per factor, batched within that factor. The likelihood
cache and full Gaussian prior remain authoritative.

**Why test first:** it isolates the specific reference-tail barrier with a
small change. **Limitation:** it retains the same local tangent covariance and
loses the Gaussian pCN center-directed move. It may improve LNR yet slow
Gaussian-like DDM. Keep it as an explicit alternative and compare DDM before
changing any default. State-dependent curvature recomputation during retained
sampling would destroy symmetry and require forward/reverse proposal terms;
that is not this method.

### 3. Restore robust cloud geometry, generalized to graph conditionals

For a frozen full-support reference \(q_g\) on one graph block, use a kernel
reversible for \(q_g\) and correct with
\(\Delta[\sum_{f\in N(g)}\ell_f+\log p_g-\log q_g]\).
For \(q=t_\nu(m,S)\), draw

\[
\lambda\mid x\sim\operatorname{Gamma}\left((\nu+d)/2,
(\nu+(x-m)^TS^{-1}(x-m))/2\right)
\]

in shape-rate form; Gaussian pCN with covariance \(S/\lambda\) then gives
the exact t-reversible proposal. It needs one true endpoint per block, with
no likelihood calls for robust moment fitting itself. A held-group population
can fit these references while retaining a product-target invariance argument:
condition on group B, update group A with its fixed reference, then swap.
Fitting from the member being updated has no such argument.

For crossed models the reference must describe the block **conditional on
neighbors**, or the acceptance must include their live contribution. A site
marginal cannot simply replace that conditional. Predictor-aligned block
coordinates can remove location symmetries before fitting; deficient designs
still need proper prior directions. Strongly coupled blocks may need joint
references. These are substantive design and construction costs, not a free
port of unary proposal arrays.

This is the strongest larger redesign if the small correction above remains
limited. It should be tested against its full population-construction bill,
including all slice brackets, and a cheap one-endpoint production route.

### 4. Spend expensive queries on curvature only where it amortizes

For \(p=13\), one full Hessian costs 338 rows per factor; an endpoint kernel
costs four rows per factor per sweep in the present four-chain run. That is
84.5 sweeps of local endpoint work before any speed benefit. Repeated finite
differences or gradient-based trajectories must repay this bill. Regression
on already paid accepted **and rejected** proposals may estimate useful
directions without fresh queries, but training support matters more than the
nominal regression family.

A frozen nonlinear surrogate admits an exact endpoint correction if the cheap
proposal is reversible for \(\widetilde\pi\):
\(\alpha=1\wedge\exp\Delta(\log\pi-\log\widetilde\pi)\).
Repeated applications of the same reversible kernel remain reversible;
arbitrary ordered compositions of different block kernels need not. For a
graph-wide surrogate sweep, use a reversible random-scan mixture, or average
the forward schedule and its reversal before applying this simple correction.
Otherwise a path/forward-reverse correction is required.

This can follow curved LNR ridges while preserving exactness. It comes after
successful discovery: a surrogate trained on plateaus learns plateaus. Cheap
surrogate work, construction time and all true endpoints must be reported.

### 5. Exploit the graph without confusing invariance and mixing

The factor graph already saves rows through incidence caching and simultaneous
updates of disjoint levels. Global acceptance instead aggregates surrogate
errors: if roughly independent factor residual changes each have variance
\(v\), the total variance grows roughly as \(Fv\). A single huge block may
save callbacks while forcing tiny steps. Block size should follow residual
coupling, not merely the number of edges.

Certified likelihood-null directions are different: their conditional target
is Gaussian. For a null basis \(B\), draw displacement with precision
\(B^TPB\) and natural parameter \(-B^TP(x-m)\). This costs zero likelihood
rows and can remove linear allocation ridges exactly. It cannot discover a
better LNR likelihood region because it deliberately leaves every predictor
unchanged. Repeating covariance Gibbs scans has the same limitation.

## Primary-source context and applicability

The formulas above are derived for this implementation. Literature supports
the mechanisms, not a prediction that any will improve this benchmark.

| Primary source | Oracle / guarantee | Query and batching implications |
|---|---|---|
| [Murray, Adams & MacKay (2010), elliptical slice sampling](https://proceedings.mlr.press/v9/murray10a.html) | Likelihood values and Gaussian simulation; exact invariant transition | Random number of bracket endpoints; batch pending chains within a factor, charge every bracket |
| [Nishihara, Murray & Adams (2014), generalized ESS](https://jmlr.org/papers/v15/nishihara14a.html) | Density values, fitted Student-t reference; exact held-group transitions | Paid population exploration; fitting is query-free; within-factor population batching |
| [Marco & Tokdar (2026), adaptive generalized ESS](https://arxiv.org/abs/2605.21659) | Values; adaptive ergodicity under stated regularity conditions | Identifies reference mismatch as an efficiency bottleneck; variable slice cost; theorem is not a finite-budget LNR guarantee |
| [Cabezas & Nemeth (2023), transport ESS](https://proceedings.mlr.press/v206/cabezas23a.html) | Evaluable invertible transport and exact transformed target, including Jacobian | Sampling uses transformed density values; training method and all queries need separate accounting; nonlinear geometry has an upfront cost |

## Beyond the first discriminator: transport the conditional geometry

The following are mathematical candidates, not additional authorized runs or
claims of improvement. Their ranking is conditional: robust block geometry is
the next local job; covariance transport earns a test only if locally mobile
chains still show a covariance bottleneck. None removes the observed need to
leave the contaminant plateaus first.

### A graph-conditional t reference can follow changing neighbors

A reference need not equal the true block conditional to be valid. It needs
an evaluable density and a reversible proposal, while the acceptance ratio
must include the live Gaussian prior and every incident likelihood. Let \(c\)
contain only held neighbors and live covariances. A frozen fit may define
\(q_g(x\mid c)\); keeping \(c\) fixed during the block attempt gives the exact
correction

\[
\Delta\left[\sum_{f\in N(g)}\ell_f(D_fx+c_f)
              +\log p_g(x\mid c)-\log q_g(x\mid c)\right].
\]

One concrete construction fits a joint t distribution to a block coordinate
\(x\) and a low-dimensional, fixed summary \(b(c)\) of its neighbors. If its
frozen location and scale are partitioned as \(m_x,m_b,S_{xx},S_{xb},S_{bb}\),
the analytic conditional reference is

\[
q_g(x\mid b)=t_{\nu+r}\left(
m_x+S_{xb}S_{bb}^{-1}(b-m_b),
\frac{\nu+\delta_b}{\nu+r}
 [S_{xx}-S_{xb}S_{bb}^{-1}S_{bx}]
\right),\qquad
\delta_b=(b-m_b)^TS_{bb}^{-1}(b-m_b),
\]

where \(r=\dim b\). This is a proposal model, not an assertion that this
summary makes the true conditional a t distribution. In the unary centered
association, fitting the absolute coefficient \(u=\mu+b_s\) directly removes
the moving population location from the likelihood coordinates. For a
general crossing, a constant translation cannot remove all neighbor effects.

The t augmentation above works unchanged with these conditional parameters.
Its scale variable expands Gaussian proposal variance in the reference's
tails: \(E[1/\lambda\mid x]=(\nu+\delta_x)/(\nu+d-2)\).
Thus a heavy-tailed reference addresses a different failure from shrinking
a Gaussian step. It does not guarantee travel between undiscovered modes,
and \(\rho=1\) in augmented t-qPCN is not an independent t draw because
\(\lambda\) depends on the incumbent.

Fitting from an already paid tape costs algebra, not new black-box rows;
obtaining adequate coverage of that tape remains paid work. Held-group
construction costs
\(\sum_{t,c,g}|N(g)|B_{t,c,g}\) rows, where \(B\) is the number of slice
trials, including rejections. Same-factor batches contain the pending
population members at each bracket wave. Frozen t-qPCN production costs
\(C\sum_g|N(g)|\) rows per sweep. High-dimensional neighbor summaries can
exhaust the population's covariance information; shrinkage restores positive
definiteness but cannot supply missing coverage.

### Covariance transport using the posterior Gaussian reference

Stack all coefficients as \(x\), write predictors \(Ax\), and let \(\theta\)
denote covariance parameters, with Huang–Wand auxiliaries either included or
held fixed. The prior is \(N(x;m_0,P_\theta^{-1})\). A frozen likelihood
quadratic has linear term \(t\) and precision \(W\) in predictor space, giving

\[
Q_\theta=P_\theta+A^TWA,\quad
h_\theta=P_\theta m_0+A^Tt,\quad
m_\theta=Q_\theta^{-1}h_\theta,\quad
q_\theta(x)=N(x;m_\theta,Q_\theta^{-1}).
\]

With \(Q_\theta=C_\theta C_\theta^T\), fix
\(z=C_\theta^T(x-m_\theta)\) while changing \(\theta\), then reconstruct
\(x'=m_{\theta'}+C_{\theta'}^{-T}z\). The exact density in these coordinates is

\[
p_{\rm HW}(\theta)\,\widetilde Z(\theta)\,\phi(z)\,
\exp\left\{\sum_f[\ell_f(A_fx_\theta(z))
                    -\widetilde\ell_f(A_fx_\theta(z))]\right\},
\]

\[
\log\widetilde Z(\theta)
=\tfrac12(\log|P_\theta|-\log|Q_\theta|)
 +\tfrac12h_\theta^TQ_\theta^{-1}h_\theta
 -\tfrac12m_0^TP_\theta m_0+\text{constant}.
\]

The \(x\)-to-\(z\) Jacobian cancels the normalized conditional Gaussian;
the integrated surrogate factor \(\widetilde Z\) does **not** cancel on its
own. A cheap kernel reversible for \(p_{\rm HW}(\theta)\widetilde Z(\theta)\)
followed by reconstruction needs only the exact residual difference as its
outer correction. Otherwise include that density and the full forward/reverse
proposal ratio. Packed covariance coordinates require their actual HW density
and coordinate Jacobian.

This can transport full covariance correlations and crossed Gaussian
dependence. Its intended benefit is to respect directions tightly constrained
by the likelihood while moving weakly informed directions with the covariance;
when likelihood information vanishes, it reduces to prior whitening. It costs
one true row per affected
factor and chain per outer endpoint, even if several reversible cheap
hyperparameter transitions are composed first. Dense \(Q\) factorization and
storage cost \(O(D^3)\) and \(O(D^2)\), potentially at every proposed covariance.

This is a stronger coupling mechanism than independently rescaling one
deviation coordinate. It also inherits the current quadratic's tail failure:
global residual differences can be enormous, and summing them across factors
can reject otherwise reasonable moves. Murray and Adams already identify
fixed approximate-posterior whitening as unreliable when the true posterior
lies in the approximation's tails. Their alternative motivates the next
construction. [Covariance hyperparameter sampling (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/file/4d5b995358e7798bc7e9d9db83c612a5-Paper.pdf)

### Surrogate-data transport anchors that move to the incumbent

Introduce artificial Gaussian observations
\(g=Ax+\epsilon,\ \epsilon\sim N(0,R)\), for fixed positive-definite \(R\).
The graph extension below follows directly by Gaussian conditioning of this
declared augmentation. Its auxiliary variable preserves the true likelihood:

\[
\pi(x,\theta,g)\propto p_{\rm HW}(\theta)
N(x;m_0,P_\theta^{-1})N(g;Ax,R)\prod_f L_f(A_fx).
\]

Draw \(g\) from its exact conditional at the incumbent. Conditional Gaussian
algebra gives \(x\mid g,\theta\sim N(m_{\theta,g},Q_{\theta,g}^{-1})\) for
the prior-plus-auxiliary part, where

\[
Q_{\theta,g}=P_\theta+A^TR^{-1}A,\qquad
m_{\theta,g}=Q_{\theta,g}^{-1}(P_\theta m_0+A^TR^{-1}g).
\]

Holding \(g\) and its whitened coefficient residual \(z\) fixed, the exact
hyperparameter target is

\[
p_{\rm HW}(\theta)\,
N(g;Am_0,\underbrace{R+AP_\theta^{-1}A^T}_{K_\theta})\,
\prod_f L_f(A_fx_{\theta,g}(z)).
\]

Consequently a proposal reversible for the first two factors has a
likelihood-only endpoint correction. A generic proposal includes the Gaussian
marginal and HW/proposal ratio. In particular,
\(\log|K_\theta|=\log|R|+\log|Q_{\theta,g}|-\log|P_\theta|\);
dropping these determinant terms would change the target.

This remains exact for an inaccurate choice of \(R\). Small auxiliary noise
holds the observed predictors nearly fixed; large noise approaches prior
noncentering. Directions in the observation nullspace remain prior-governed.
The useful distinction is that the conditional center follows the incumbent
through \(g\), instead of a possibly remote fixed likelihood mode. Choosing
\(R\) to balance these limits is an efficiency problem, not a license to
recompute it from the proposed state without correcting the augmented target.

Auxiliary Gaussian draws and solves use no black-box rows. An outer endpoint
scores affected factors once per chain; slice searches pay every endpoint.
Full graph versions have the same potential dense algebra as the preceding
transport. This can improve covariance/coefficient dependence after local
discovery, but it does not supply missing nonlinear local geometry or ensure
mode discovery. The source compares effective samples per likelihood query,
covariance construction and second; its GP experiments do not establish a
crossed-HW improvement here. [Murray & Adams (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/file/4d5b995358e7798bc7e9d9db83c612a5-Paper.pdf)

### Collapsing one HW covariance: exact t algebra, lost wave independence

There is also a likelihood-free way to remove a covariance from the local
conditional. For a term with \(n\) zero-mean deviations of dimension \(d\),
condition on its HW auxiliaries \(a\). In the code's IW convention,

\[
\Sigma\mid a\sim IW_d(\nu+d-1,\Psi_0),\qquad
\Psi_0=2\nu\,\operatorname{diag}(1/a_j).
\]

Integrating \(\Sigma\), the prior conditional of one deviation given the
others is

\[
u_i\mid U_{-i},a\sim
t_{\nu+n-1}\left(0,
\frac{\Psi_0+\sum_{j\ne i}u_ju_j^T}{\nu+n-1}\right).
\]

The degrees of freedom are \(\nu+n-1\), not \(\nu+n-d\) or a selectable t5.
A proposal reversible for this conditional can be corrected by the incident
likelihood difference alone. This removes the live covariance from that
conditional without approximating HW; every endpoint has the usual
incident-factor cost.

The tradeoff is substantial: integrating the shared covariance couples
**all** levels of that term, even when their likelihood factors are disjoint.
Independent simultaneous level updates using the same stale leave-one-out
scatter would generally be wrong. Sequential collapsed updates preserve the
conditional but lose the present within-term independence. A valid
partially-collapsed sweep redraws \(\Sigma\mid U,a\) after the collapsed
coefficient block, before any conditional that uses \(\Sigma\), then updates
its auxiliaries. This is a lower-ranked alternative for a demonstrated
covariance bottleneck; it neither learns the likelihood ridge nor inherits
the deliberately heavy tails of a robust fitted t5 reference.

## Additional current sources: what they actually optimize

| Primary source | Oracle and target guarantee | Query structure, metric and boundary |
|---|---|---|
| [Schär, Habeck & Rudolf, PATT (ICML 2024)](https://proceedings.mlr.press/v235/schar24a.html) | Affine coordinate learning; values suffice with a gradient-free base kernel; retained adaptation needs the paper's conditions or freezing | Moment fitting is algebra; every base-kernel query still counts. Studies sampling quality and computing cost. Affine changes repair orientation and scale, not curved ridges or unseen modes. |
| [Baptista & Zahm, GRiLS (July 2026)](https://arxiv.org/html/2607.07519v1) | Density values and mean/covariance geometry; only the MH-adjusted version supplies the required exact correction. Complementary ensemble blocks can fit geometry without using the updated block | Density-ratio-dependent pCN needs one new target value and both forward/reverse Gaussian densities. State-dependent contraction loses ordinary q-pCN cancellation. Spectral and low-dimensional multimodal experiments are promising; useful moment and tail coverage are assumptions, not consequences of four failed chains. |
| [Senn et al., multiproposal ESS (February 2026)](https://arxiv.org/html/2602.22358v1) | Values and Gaussian auxiliary simulation; exact augmented selection and bracket rule | \(M\) paid candidate rows per chain per bracket wave. Larger same-factor batches and sometimes farther moves; claimed wall gains assume parallel expensive likelihoods. It does not make speculative candidates free or establish lower total rows. |

These papers motivate specific mechanisms. They do not justify adding an
ensemble, transport, and multiple-proposal stage simultaneously: that would
obscure whether the measured improvement came from discovery, reference
coverage, conditional movement, or covariance coupling.

## Fixed experimental order

1. Verify the new symmetric proposal, Gaussian-prior correction, cache updates,
   same-factor costs, and frozen checkpoint continuation with focused tests.
2. Fresh current-target LNR: prior, quadratic pCN and curvature RW, all with
   location/scale interweaving, 6,000 warmup and 5,000 retained draws, four
   chains, seed 20260905. Keep every run, including failures.
3. DDM25: compare the two geometry routes under the same schedule and seed.
   Also retain the prior route as a simple reference if needed to interpret a
   regression. No DDM-specific tuning enters the sampler.
4. Inspect discovery, per-chain density and local movement, posterior agreement,
   diagnostic families, all paid rows, grouping and time. Replicate an actual
   improvement with a second seed; do not lengthen a run until a threshold
   happens to pass.

The implementation remains experimental until these measurements exist. A
successful invariance test does not establish useful posterior exploration;
a low Rhat does not independently validate the target.

## Next bounded hypothesis: incumbent-anchored HW scale transport

The first comparison does not support replacing quadratic pCN universally by
curvature RW: LNR improves under RW while DDM loses efficiency. The next
hypothesis addresses a separate covariance/coefficient coupling problem while
keeping the existing one-factor-pass scale-proposal budget. Its mathematics
was audited before implementing or running this new transition.

For one term, hold its correlation matrix \(R\), all other coefficients and
all other covariance terms fixed. Write its \(n\) deviations as \(u_i\),
with prior precision \(P=\Sigma^{-1}\). From the already paid frozen factor
curvatures construct

\[
H_i=\sum_{f\in N(i)}D_{fi}^TW_fD_{fi}\succeq0.
\]

No quadratic anchor or linear likelihood term is used. For each level generate
the artificial observation

\[
b_i\mid u_i\sim N_{\mathcal R(H_i)}(H_i u_i,H_i),\qquad
Q_i=P+H_i,\quad m_i=Q_i^{-1}b_i,\quad
z_i=C_i^T(u_i-m_i),\quad Q_i=C_iC_i^T.
\]

The subscript specifies a Gaussian distribution on the fixed range of \(H_i\);
it need not have a density with respect to \(d\)-dimensional Lebesgue measure.
For \(H_i=B_iB_i^T\) with \(B_i\) full column rank, generate
\(b_i=H_i u_i+B_i\xi_i,\ \xi_i\sim N(0,I_{\operatorname{rank}H_i})\).
Its density with respect to Lebesgue measure on that range is

\[
p(b_i\mid u_i)=
(2\pi)^{-r_i/2}|H_i|_+^{-1/2}
\exp\{-\tfrac12b_i^TH_i^+b_i+b_i^Tu_i-\tfrac12u_i^TH_i u_i\},
\]

where \(r_i=\operatorname{rank}H_i\), \(H_i^+\) is the pseudoinverse and
\(|H_i|_+\) is the product of its positive eigenvalues. The support and its
reference measure do not depend on \(u_i\) or the proposed covariance.
For \(H_i=0\), the auxiliary distribution is a point mass at zero.

Completing the square gives the exact integrated auxiliary density

\[
\log p(b_i\mid\Sigma)
=\tfrac12\{\log|P|-\log|Q_i|+b_i^TQ_i^{-1}b_i\}
 +c(H_i,b_i).
\]

Thus the augmented target, expressed using \(z_i\), is proportional to

\[
p_{\rm HW}(\Sigma)\prod_i
  \left[p(b_i\mid\Sigma)\phi(z_i)\right]
\prod_f L_f(\eta_f(u(\Sigma,b,z))).
\]

The Gaussian prior normalization and coefficient transformation Jacobian are
already represented in \(p(b_i\mid\Sigma)\phi(z_i)\); neither should be added
again. Holding \(b_i,z_i\) fixed, select one scale coordinate independently of
the state and use the existing exact marginal HW conditional-prior proposal

\[
\frac{(\tau_j')^2}
 {\nu (R^{-1})_{jj} A_j^2}
\sim\operatorname{BetaPrime}\left(\tfrac12,\tfrac{\nu+d-1}{2}\right).
\]

At fixed \(R\) this proposal is independent of the incumbent \(\tau_j\).
The HW marginal prior and its proposal ratio cancel, including the change
from \(\tau_j\) to the stored log-scale coordinate. HW auxiliaries are
integrated out in this particular prior proposal, as in the existing scale
kernel; it must not be combined with an additional auxiliary-conditioned HW
prior factor.

With \(P'=(\Sigma')^{-1}\), set
\(Q_i'=P'+H_i,\ m_i'=(Q_i')^{-1}b_i\) and reconstruct
\(u_i'=m_i'+(C_i')^{-T}z_i\). The complete acceptance log ratio is

\[
\Delta\sum_{f\in N(\mathrm{term})}\ell_f
+\frac12\sum_i\left[
 \log|P'|-\log|Q_i'|-\log|P|+\log|Q_i|
 +b_i^T(m_i'-m_i)\right].
\]

All singular-auxiliary constants cancel because \(H_i,b_i\) and their support
remain fixed. Positive-definite \(P\) makes every \(Q_i\) positive definite.
There is no residual \(\ell-\widetilde\ell\) penalty tied to a remote fitted
likelihood mode. The full matrices \(Q_i\) can change every coordinate of
\(u_i\), even though the proposed covariance parameter is one marginal scale.

**Boundary cases and cost.** With \(H_i=0\), \(b_i=m_i=0\) and \(Q_i=P\).
For fixed \(R\), precision Cholesky whitening then preserves
\(\operatorname{diag}(\tau)^{-1}u_i\), reducing to the old coordinate-rescaling
proposal and likelihood-only correction in real arithmetic: if
\(D=\operatorname{diag}(\tau)\) and \(B=\operatorname{chol}(R^{-1})\), then
\(\operatorname{chol}(P)=D^{-1}B\) and \(z_i=B^TD^{-1}u_i\).
This identity is restricted to fixed \(R\), and is not a claim of bitwise
agreement between different numerical factorizations. Large \(H_i\) holds its
observed directions close to the incumbent. That can avoid destructive
likelihood changes, but the integrated auxiliary density becomes informative
about covariance, so an independent prior scale proposal can still reject
strongly. This is not a free exact posterior covariance draw.

Construction of \(H_i\) reuses the existing paid Hessian rows. The new
auxiliary draws, solves, determinants and transport require no black-box
evaluations, with dense algebra \(O(Cnd^3)\) per attempted term-scale update.
All affected factors are scored once per chain, giving exactly
\(C|N(\mathrm{term})|\) endpoint rows, grouped by factor across chains. This
matches the existing scale move's likelihood pass. Accept or reject the term
effects, covariance, predictors and scores as one state; rejected endpoints
remain charged.

**Consequential checks before the paid comparison.**

- For a correlated full covariance and rank-deficient \(H_i\), compare the
  displayed ratio directly with the Gaussian prior ratio, auxiliary density
  ratio and transport Jacobian
  \(\tfrac12\sum_i(\log|Q_i|-\log|Q_i'|)\).
  Reversing the deterministic transport must reconstruct the incumbent.
- Verify the \(H=0\) reduction using a shared proposed scale. Under a constant
  likelihood and nonzero \(H\), acceptance need not equal one: the auxiliary
  marginal correction is still required.
- Use the same frozen PSD matrix in the auxiliary mean, auxiliary noise and
  \(Q_i\). If eigenvalue truncation is used, it defines one fixed \(H_i\)
  throughout; state-dependent rank decisions or inconsistent noise precision
  would invalidate the calculation.
- Verify one incident-factor pass, atomic rejection/cache integrity, and
  continuation with saved random streams. A small known-target transition
  check should include singular \(H\), not only a full-rank diagonal example.

Only after these checks does this mechanism earn a comparison against the
existing scale move. It tests covariance transport after discovery; it does
not establish unseen-mode exploration, nonlinear local reference accuracy, or
an improvement on both LNR and DDM.

## Full covariance transport: a prior-reversible Bartlett row

The scale-only experiment leaves a correlation bottleneck. Its transport holds
\(R\) fixed, although the separate centered HW scan still updates \(R\).
The next bounded hypothesis therefore changes covariance orientation directly
while retaining the same auxiliary observations, coefficient transport and one
incident-factor pass. This is a new mechanism, not a claim that an arbitrary
increase in covariance block size improves mixing.

Refresh the HW auxiliaries while holding the incumbent \(\Sigma,U\) fixed:

\[
a_j^{-1}\mid\Sigma\sim
\operatorname{Gamma}\left(\frac{\nu+d}{2},
 \ \text{rate}=\nu(\Sigma^{-1})_{jj}+A_j^{-2}\right).
\]

With \(\Psi=2\nu\operatorname{diag}(a_j^{-1})\) and
\(\kappa=\nu+d-1\), the conditional prior is
\(\Sigma\mid a\sim IW_d(\kappa,\Psi)\). This is the original full HW
augmentation, rather than the auxiliary-integrated scale proposal used above.
[Huang & Wand (2013)](https://matt-p-wand.net/publicns/Huang13.pdf)

Let \(P=\Sigma^{-1}\), take its canonical lower Cholesky \(K\), and set

\[
T=\operatorname{diag}(\sqrt{\Psi_{jj}})\,K .
\]

Since \(P\mid a\sim W_d(\kappa,\Psi^{-1})\), the Bartlett coordinates are
independent under this conditional prior:

\[
T_{jk}\sim N(0,1)\ (k<j),\qquad
X_j=T_{jj}^2\sim\chi^2_{\kappa-j},\quad j=0,\ldots,d-1 .
\]

These degrees of freedom descend with the zero-based row index. The existing
direct inverse-Wishart square-root helper uses a different reversed Bartlett
construction with ascending degrees; its indexing must not be copied here.
The smallest degree is \(\kappa-d+1=\nu>0\).

Select a row uniformly, independently of the state. For a fixed
\(0<\rho<1\), write \(r=1-\rho^2\), update its off-diagonal entries by

\[
T_{j,0:j}'=\sqrt r\,T_{j,0:j}
             +\sqrt{1-r}\,\xi,\qquad \xi\sim N(0,I_j),
\]

and update its squared diagonal using

\[
\alpha=\frac{\kappa-j}{2},\quad
B\sim\operatorname{Beta}(\alpha r,\alpha(1-r)),\quad
G\sim\operatorname{Gamma}(\alpha(1-r),\text{rate}=1/2),\quad
X_j'=BX_j+G,\quad T_{jj}'=\sqrt{X_j'}.
\]

The diagonal step has an explicit reversibility proof. Write
\(X=V+W\), where independent
\(V\sim\operatorname{Gamma}(\alpha r,1/2)\) and
\(W\sim\operatorname{Gamma}(\alpha(1-r),1/2)\).
Conditional on \(X\), \(V=BX\) with the beta distribution above.
Replacing \(W\) by an independent copy \(W'\) gives
\((X,X')=(V+W,V+W')\), an exchangeable pair.
The off-diagonal Gaussian pCN pair is likewise exchangeable. Independence of
the Bartlett coordinates makes the row kernel reversible for the product
prior; uniform mixing over rows preserves that reversibility. The beta
parameters are strictly positive for the stated \(\nu,\rho\). At \(\rho=0\)
or \(1\), use their identity or independent-draw limits rather than calling a
beta generator with a zero shape.

For the proposal reconstruct
\(K'=\operatorname{diag}(\Psi_{jj}^{-1/2})T'\) and
\(\Sigma'=(K'K'^T)^{-1}\), then transport every deviation using the same
fixed \(b_i,z_i,H_i\) as before. The covariance Cholesky is **not** generally
\((K')^{-1}\): \(\Sigma'=(K')^{-T}(K')^{-1}\). A correctly oriented solve
followed by canonical covariance Cholesky, or an equivalent QR, is required.

In coordinates \((a,T,b,z)\), the augmented target is proportional to

\[
p(a)\,p_{\rm Bartlett}(T)\prod_i
 \{\phi(z_i)p(b_i\mid\Sigma(T,a))\}
\prod_f L_f(\eta_f(u(\Sigma(T,a),b,z))).
\]

The covariance-coordinate Jacobian is already part of the Bartlett prior.
Thus the conditional-prior-reversible row proposal cancels that entire prior
and proposal contribution, leaving exactly

\[
\log\alpha_{\rm MH}
=\min\left\{0,\ 
\Delta\sum_f\ell_f
+\frac12\sum_i
 \left[\Delta\log|P|-\Delta\log|Q_i|+b_i^T\Delta m_i\right]\right\}.
\]

No marginal-HW correction should be added on top of this auxiliary-conditioned
calculation. The preliminary \(a\)-refresh is valid because it holds the
original \(\Sigma,U\) fixed; holding \(T\) fixed while changing \(a\) would
instead change \(\Sigma\) and would not be this Gibbs update. Both \(a\) and
\(b\) may be discarded after the accepted or rejected transition.

The new random draws, factorizations and gamma/beta algebra cost no black-box
rows. All incident factors receive one endpoint per chain, as with the scale
transport. A row can move correlations and marginal scales together; it
remains tied to the chosen precision-Cholesky order and may reject if its
auxiliary marginal is too informative. A fixed \(\rho\), such as one declared
value of 0.35 or 0.5, is an experimental step length, not a proven optimum.

The focused pre-run checks are the descending Bartlett degrees and whitening
identity; the beta-gamma stationary/exchangeable pair; the direct full
IW-plus-auxiliary-plus-Jacobian ratio against the displayed correction; and
the existing singular-\(H\), cache, accounting and continuation boundaries.
Use a correlated matrix, since a diagonal example cannot detect the incorrect
inverse-Cholesky orientation. New sampler comparisons retain at most 5,000
draws, with all construction and rejected proposals charged. Target invariance
does not establish that this orientation move improves the observed bottleneck.

## Amortizing several covariance rows into one likelihood endpoint

After the one-row covariance comparison, a distinct hypothesis is to perform
several *cheap* covariance transitions before paying for one true endpoint.
This changes work per likelihood pass, rather than the number of retained
iterations. The construction below is exact with a fixed inner count.

Draw \(a\mid\Sigma\) and \(b_i\mid u_i\) at the incumbent as above, then hold
\(a,b,z\) fixed throughout the inner path. Its cheap covariance target is

\[
\widetilde\pi_{a,b}(\Sigma)
\propto p_{IW}(\Sigma\mid a)\prod_i Z_i(\Sigma,b_i),\qquad
\log Z_i=\tfrac12\{\log|P|-\log|Q_i|+b_i^TQ_i^{-1}b_i\}
+c(H_i,b_i).
\]

One random-row Bartlett proposal is reversible for \(p_{IW}(\Sigma\mid a)\).
Accepting it with \(1\wedge\exp\Delta\sum_i\log Z_i\) therefore defines a
kernel \(M_{a,b}\) reversible for \(\widetilde\pi_{a,b}\).
Its fixed \(K\)-step power is also reversible:

\[
\widetilde\pi_{a,b}(d\Sigma)M_{a,b}^K(\Sigma,d\Sigma')
=\widetilde\pi_{a,b}(d\Sigma')M_{a,b}^K(\Sigma',d\Sigma).
\]

Reconstruct \(u_i'=m_i'+(C_i')^{-T}z_i\) only at that path's endpoint.
The augmented target differs from this cheap reference by the true likelihood
alone, so the outer acceptance probability is exactly

\[
1\wedge\exp\left\{
\sum_{f\in N(\mathrm{term})}
[\ell_f(\eta_f(u'))-\ell_f(\eta_f(u_{\rm incumbent}))]\right\}.
\]

The initial auxiliary draws introduce no missing ratio: they are exact Gibbs
updates before the conditional coordinate transformation. Conversely, changing
\(a\) inside the stated covariance-only kernel would invalidate this proof.
A joint coarse kernel that also refreshes \(a\) needs its own explicit
reversibility argument. Likewise, an ordered forward-only sweep of different
row kernels is not automatically reversible; repeated applications of the
same random-row kernel avoid that issue. Stopping the inner path when its
movement looks sufficient would not be the fixed power used here.

At \(K=1\), splitting the test is a disadvantage for the same basic candidate:

\[
\min(1,e^{\Delta\log Z})\min(1,e^{\Delta\ell})
\leq\min(1,e^{\Delta\log Z+\Delta\ell}).
\]

The current single combined correction can accept cancellations that the
two-stage version rejects. Thus splitting alone does not earn an efficiency
claim. Taking, for example, \(K=d\) can instead move through several cheap
covariance states before correction. Uniform random rows give one proposal
per row *in expectation*, not a guaranteed complete row sweep.

Each accepted inner move updates only the coarse covariance, its Gaussian
conditional factors/means and cached \(\log Z\). Each inner rejection keeps
that coarse state. The incumbent coefficients and true likelihood cache remain
unchanged until the final outer decision; outer rejection restores that entire
incumbent. A final endpoint equal to the incumbent may still incur the declared
factor pass, so such unproductive paths should be reported.

The exact likelihood bill remains \(C|N(\mathrm{term})|\) rows per outer
attempt, with the same within-factor chain grouping. The cost is moved into
Gaussian algebra: naive dense evaluation costs \(O(KCnd^3)\), plus the final
coefficient reconstruction. Existing conditional factors and normalizers can
be cached after each accepted inner move; effects need not be reconstructed
or scored at intermediate states. Inner proposals, acceptances, unchanged
endpoints, Gaussian-algebra time and wall time should accompany likelihood
rows. With well-vectorized cheap likelihoods, this algebra can dominate.

The potential gain is covariance movement per paid endpoint. A poor \(H\),
slow mixing within the auxiliary-conditioned covariance law, or a large final
likelihood change can erase it. This candidate therefore earns a comparison
of fixed \(K=d\) against the current one-row combined-correction kernel only
after its augmented-target,
rejection/cache and one-pass accounting boundaries are checked; new sampler
tests remain capped at 5,000 retained draws.

## Conjugate coarse Gibbs supersedes the unimplemented inner sweep

The repeated-Bartlett construction above was derived, but no sweep mode was
implemented. A simpler proposal draws the entire covariance through an exact
Gaussian/inverse-Wishart auxiliary pair. It has the same one-endpoint
likelihood budget and needs no inner count or covariance step length.

Draw the HW auxiliaries \(a\mid\Sigma\) and Gaussian observations \(b_i\mid u_i\)
at the actual incumbent, holding its covariance and effects fixed. Compute
\(Q_i=P+H_i,\ m_i=Q_i^{-1}b_i\) and preserve the actual coefficient residuals
\(z_i=C_i^T(u_i-m_i)\), where \(Q_i=C_iC_i^T\).
Throughout the following proposal, \(a,b,z\) and the frozen \(H_i\) remain fixed.

Introduce *virtual* effects \(V_i\) solely to define a covariance proposal.
The joint cheap density is

\[
\widetilde\pi(\Sigma,V\mid a,b)
\propto p_{IW}(\Sigma\mid a)
\prod_{i=1}^{n}N(V_i;0,\Sigma)\,p(b_i\mid V_i).
\]

Its covariance marginal is exactly
\(\widetilde\pi(\Sigma\mid a,b)\propto
p_{IW}(\Sigma\mid a)\prod_i Z_i(\Sigma,b_i)\).
Its two conditional draws are

\[
V_i\mid\Sigma,a,b\sim N(m_i,Q_i^{-1}),\qquad
\Sigma'\mid V,a,b\sim IW_d\left(
\nu+d-1+n,\ 2\nu\operatorname{diag}(1/a_j)+V^TV\right).
\]

In the second conditional \(p(b_i\mid V_i)\) is constant in \(\Sigma\);
this is why it contributes neither a second precision matrix nor another
degree of freedom. The existing covariance-draw primitive accepts the
virtual \(V\) as its effect rows and supplies this conditional directly.
For a lower precision factor \(C_i\), virtual Gaussian noise is
\(C_i^{-T}\xi_i\), not \(C_i^{-1}\xi_i\).

The marginal data-augmentation kernel \(\mathcal K:\Sigma\to V\to\Sigma'\)
is reversible, even though the ordered two-block Gibbs update on the
*joint* variables need not be reversible. Its marginal detailed balance is

\[
\widetilde\pi(\Sigma\mid a,b)\mathcal K(\Sigma,d\Sigma')
=\int \widetilde\pi(V\mid a,b)\,
 \widetilde\pi(\Sigma\mid V,a,b)\,
 \widetilde\pi(d\Sigma'\mid V,a,b)\,dV .
\]

The expression is symmetric in the two covariance arguments. This supplies
the required endpoint-proposal guarantee without an evaluated transition
density or a Bartlett path correction.

Now reconstruct the **actual** proposed effects from the original \(z_i\):

\[
Q_i'=(\Sigma')^{-1}+H_i,\qquad m_i'=(Q_i')^{-1}b_i,\qquad
u_i'=m_i'+(C_i')^{-T}z_i.
\]

The virtual draws \(V_i\) are discarded; replacing \(u_i'\) by \(V_i\), or
recomputing \(z_i\) from \(V_i\), would be a different transition. The exact
augmented target in \((\Sigma,a,b,z)\) is the cheap covariance marginal
times \(\prod_i\phi(z_i)\) and the true likelihood. Therefore accept with

\[
1\wedge\exp\left\{
\sum_{f\in N(\mathrm{term})}
[\ell_f(\eta_f(u'))-\ell_f(\eta_f(u_{\rm incumbent}))]\right\}.
\]

There is no missing \(\log Z\) term: it is essential to the cheap marginal
law and is already canceled by its reversible Gibbs proposal. There is no
missing \(z\) density or coefficient Jacobian: the preserved standard-normal
factor comes from the earlier conditional Gaussian change of coordinates.
The \(a\)-refresh is the exact HW Gibbs conditional before changing
coordinates, not a covariance proposal that needs a separate correction.

Singular \(H_i\) changes none of this argument. The density \(p(b_i\mid V_i)\)
uses the same fixed-range measure and pseudodeterminant as above; those
constants are independent of the covariance. Proper \(P\) makes \(Q_i\)
positive definite, and \(2\nu\operatorname{diag}(1/a_j)+V^TV\) is positive
definite for \(\nu>0\) and positive finite \(a_j\).

One proposal draws all \(n\) virtual effects and one full covariance, then
scores each incident factor once per chain. Gaussian algebra is
\(O(Cnd^3)\) with the existing dense per-level solves, rather than repeating
that work for \(K\) covariance rows. No virtual effect requires a likelihood
evaluation. Rejection must retain the original actual covariance, effects,
predictors and true-score cache atomically.

The pre-run checks are the conditional Gaussian solve orientation, IW scale
and \(\nu+d-1+n\) degrees, marginal detailed balance on a small known target,
singular-\(H\) support, actual-versus-virtual state separation, and the
one-pass/cache/continuation boundary. With \(H=0\) and constant likelihood,
the outer correction must accept every numerically valid proposal.
Large \(H\) can make the move nearly a centered covariance update; small
\(H\) can permit destructive likelihood changes. Full covariance movement
therefore earns an experiment, not an efficiency guarantee. New sampler
comparisons remain capped at 5,000 retained draws.

## Local conditional t-qPCN using the existing live geometry

If covariance transport is insufficient, the next local hypothesis replaces
the Gaussian reference tails while retaining its live conditional center and
orientation. It uses the same frozen factor curvature, the same Gaussian
prior, and one true incident-factor endpoint. It does not fit another Hessian,
import archived proposals, or adapt geometry during retained sampling.

For one coefficient block of dimension \(d\), let \(c\) denote all held
neighbors and covariances. The existing guide gives
\(Q(c)=P(c)+H_g\succ0\) and \(m(c)\). Define the proposal reference

\[
q_c(x)=t_{\nu_q}(m,Q^{-1}),\qquad \nu_q=5,
\]

where \(\nu_q\) is a proposal parameter, independent of the declared HW
degrees of freedom. \(Q^{-1}\) is the t **scale matrix**, so this reference
has covariance \(\nu_q Q^{-1}/(\nu_q-2)=5Q^{-1}/3\). It is not
covariance-matched to the Gaussian reference despite reusing \(Q\).

Put \(\delta(x)=(x-m)^TQ(x-m)\). The mixture representation

\[
\lambda\sim\operatorname{Gamma}(\nu_q/2,\text{rate}=\nu_q/2),\qquad
x\mid\lambda\sim N(m,(\lambda Q)^{-1})
\]

gives

\[
\lambda\mid x\sim
\operatorname{Gamma}\left(\frac{\nu_q+d}{2},
                    \text{rate}=\frac{\nu_q+\delta(x)}2\right).
\]

For \(Q=CC^T\), draw this conditional scale, then propose

\[
x'=m+\sqrt{1-s^2}(x-m)+s\,C^{-T}\xi/\sqrt\lambda,\qquad
\xi\sim N(0,I).
\]

At fixed \(\lambda\), this pCN kernel is reversible for the conditional
Gaussian. Integrating its exchangeable pair over the gamma prior proves

\[
q_c(x)K_c(x,dx')=
\int p(\lambda)N_\lambda(x)K_\lambda(x,dx')\,d\lambda
=q_c(x')K_c(x',dx).
\]

Consequently, for the actual block conditional
\(\pi_c(x)\propto N(x;m_0,P^{-1})\prod_{f\in N(g)}L_f(D_fx+c_f)\),
the exact MH log ratio is

\[
\Delta\sum_{f\in N(g)}\ell_f
+\Delta\log N(x;m_0,P^{-1})
-\Delta\log q_c(x).
\]

Compute these three differences directly. In particular, do not obtain the
Gaussian prior term by subtracting two large surrogate-quadratic residuals.
The t contribution, with all conditional parameters fixed, is

\[
-\Delta\log q_c(x)
=\frac{\nu_q+d}{2}
 \{\log(1+\delta(x')/\nu_q)-\log(1+\delta(x)/\nu_q)\}.
\]

Use the live full Gaussian prior and the actual coefficient-block dimension.
No determinant of \(Q\) is missing: it is identical in both t densities during
this conditional attempt. Computing \(m,Q\) from held neighbors is valid;
recomputing either from the proposed block, changing the reference scale
during the attempt, or forgetting an incident likelihood would require a
different forward/reverse proposal calculation.

The mechanism addresses the previously observed Gaussian-reference tail
barrier. For a large radial displacement with \(\delta(x')\approx c\delta(x)\),
\(0<c<1\), the Gaussian reference contributes approximately
\(-\tfrac12(1-c)\delta(x)\); the t reference contributes only
\(\tfrac12(\nu_q+d)\log c\). A remote Gaussian center can therefore impose an
arbitrarily large penalty that the t reference does not reproduce.
The actual likelihood and Gaussian prior still receive their full correction.
Keeping the pCN drift distinguishes this move from curvature RW.

This does not fix a wrong conditional center, a curved ridge that a single
matrix cannot represent, or an undiscovered mode. The conditional t scale also
changes with radius:
\(E[1/\lambda\mid x]=(\nu_q+\delta(x))/(\nu_q+d-2)\).
Large reference-tail states can therefore generate very large proposals,
which the true likelihood may reject. At \(s=1\) the proposal is still not an
independent t draw, because its scale was conditioned on the incumbent.

Its production likelihood cost remains
\(C\sum_g|N(g)|\) rows per local sweep, with the same independent-level waves
and within-factor chain batching. Gamma draws and log-t evaluations require
no likelihood calls; the existing finite-difference construction remains
fully charged. Calibration of \(s\), if used, belongs only to discarded
warmup and must be frozen before retention.

The pretest boundary is the conditional t-reversibility and explicit
Gaussian-prior correction for a non-diagonal \(Q\), followed by cache,
one-endpoint accounting and checkpoint continuation. A known t reference
target makes the exact correction zero; the Gaussian limit
\(\nu_q\to\infty\) recovers the previous Gaussian reference formula.
Tests should vary the held covariance and neighbor offset between separate
conditional attempts, while keeping them fixed within each attempt. The
subsequent LNR and DDM comparisons each retain at most 5,000 draws and must
report any gain or regression with the complete construction bill.

## A cached-cloud likelihood quadratic: bounded construction experiment

The next construction hypothesis is to replace the single-point finite-difference
fit with regression of the **factor log likelihood itself** over already paid
late-warmup states. The local transition, prior, graph incidence, exact MH
correction and retained horizon can remain unchanged. This isolates how the
quadratic geometry is learned; it is not a claim that an empirical posterior
covariance is the factor likelihood's inverse Hessian.

At the existing halfway fit boundary, retain the last
`min(512, completed_warmup_sweeps)` coherent accepted predictor/likelihood
snapshots from all chains. For four chains this gives at most 2,048 pairs
`(eta_f, cached_log_L_f)` per factor. Record one endpoint per completed sweep,
before any guide exists; do not select histories by their eventual retained
diagnostics. Rejected steps can repeat states and are kept with their natural
residence weights. Pooling correlated states is legitimate for deterministic
regression but does not create 2,048 independent observations. An undiscovered
region or a chain confined to a thin subset remains undiscovered by this fit.

For one factor, keep finite pairs and let `a` be their predictor mean. Form

\[
C_0=N^{-1}\sum_{n=1}^N(\eta_n-a)(\eta_n-a)^T,\qquad
C=C_0+\epsilon\,{\operatorname{tr} C_0\over p}I,
\quad B B^T=C,
\quad z_n=B^{-1}(\eta_n-a).
\]

A declared numerical ridge such as `epsilon=1e-6` makes whitening possible;
it adds no regression observations or likelihood curvature. A zero or
nonfinite empirical trace gives a constant guide. No decoder Jacobian is
introduced: both predictors and the supplied likelihood are already on the
declared unconstrained coordinates.

Fit the affine-quadratic function

\[
\widehat\ell(\eta_n)=c+g_z^Tz_n-\tfrac12z_n^TW_z z_n.
\]

Use linear features `z_j`, diagonal quadratic features `-z_j^2/2`, and
off-diagonal features `-z_j z_k` for `j<k`; their coefficients are respectively
`g_z[j]`, `W_z[j,j]` and `W_z[j,k]=W_z[k,j]`. There are
`q=p+p(p+1)/2` nonconstant features: **104 for p=13**, or 105 coefficients
if the intercept is counted. Eliminate the intercept by centering both the
feature columns and the cached log likelihood. Solve the centered regression
by QR/SVD (`lstsq` with a declared relative singular-value cutoff, for example
`1e-10`), never by forming normal equations.

The bounded safeguard is to require at least `q+1` finite pairs and full
numerical rank `q` of the centered feature matrix. Otherwise return
`g=0,W=0` for that factor and record the insufficient-support reason; do not
silently invent curvature or trigger uncounted finite-difference probes.
The rank and retained singular-value ratio should be recorded. Duplicate or
nearly collinear histories can violate this condition despite having many
stored rows. Full rank does not guarantee useful extrapolation outside the
observed cloud, so it is a numerical safeguard, not a posterior diagnostic.

Transform the fitted coefficients back before applying the current guide's
projection rule:

\[
g=B^{-T}g_z,\qquad W=B^{-T}W_zB^{-1}.
\]

Symmetrize `W`; write `W=V diag(lambda) V^T`, then set

\[
W_+=V\operatorname{diag}(\max(\lambda,0))V^T,\qquad
g_+=V\operatorname{diag}(1_{\lambda>0})V^Tg.
\]

This matches the existing PSD-curvature and gradient-range projection in
original predictor coordinates. Projecting in whitened coordinates would
define a different construction and should not be substituted silently.
Return the immutable guide `(a,g_+,W_+)`; its irrelevant additive constant is
dropped. A positive-definite true Gaussian likelihood is recovered exactly
up to numerical precision on a full-rank cloud, regardless of whitening.
Nonconcave true likelihoods remain approximated by a PSD proposal geometry;
the exact endpoint correction continues to target their true likelihood.

The proposal conditional still has `Q=P_live+sum D'W_+D`. Because the
regression response is cached **log L**, it does not fold population-prior
curvature into `W_+` and then add it again through `P_live`. In contrast,
the inverse covariance of warmup posterior states generally combines
likelihood geometry, hierarchy dependence, transient between-chain offsets
and incomplete mixing. It cannot simply replace factor curvature. A frozen
normalized empirical proposal with its own explicit MH density correction
would also be exact, but tests a different proposal representation and is a
less isolated construction comparison.

All history rows remain charged to their original warmup. Construction adds
**zero new black-box rows**, versus `2*p^2*F` for the finite-difference guide
(6,422 on current LNR, 3,200 on DDM25). Dense fitting costs approximately
`O(F*N*q^2)` arithmetic, and the history needs `O(C*512*F*(p+1))` storage.
Record fit wall time and rank/PSD diagnostics; an algebraically expensive
zero-query fit is not automatically efficient.

Checkpoint the pending bounded history and its fill count before the fit,
then release it once the frozen guide is serialized. Restoring RNGs does not
replace restoring the exact construction data. History collection consumes
no random draws, so the existing first-half warmup can remain bitwise
unchanged. The history is not updated during retained sampling.

Before a paid comparison, check Gaussian coefficient recovery on a rotated,
poorly scaled but full-rank synthetic cloud; constant/rank-deficient fallback;
zero scorer-cost increment; and continuation across the halfway construction
boundary. Existing nonlinear MH/cache tests still govern the guide's use.
Then compare the constructor with the original one at the same fixed
6,000-warmup/5,000-retained horizon, recording the small saved construction
bill. No retained posterior states from the present study are reused as free
construction data for that fresh comparison. The current saved-state
whitening probe is only descriptive evidence for testing directional
geometry; it does not establish stationary covariance, a need for nonlinear
transports, or that this regression will improve mixing.

## Frozen allocation of scalar transport passes: derivation before testing

The remaining scalar transport selects one of `d` scale coordinates per paid
incident-factor pass. Uniform selection therefore gives approximately `5000/d`
specialized transport attempts per chain over a 5,000-draw run. This is **not**
the number of total scale updates: every centered Huang--Wand covariance draw
already changes every marginal scale. The allocation hypothesis concerns the
additional move coupling a scale with its local coefficients.

Let `K_j` denote the already corrected scale-transport kernel for coordinate
`j`. Each preserves the full declared posterior. For a fixed positive vector
`p`, the mixture `K_p=sum_j p_j K_j` also preserves it, and is reversible when
the component kernels are reversible. The selection probability is identical
in the forward and reverse coordinate move, so no extra MH factor is required.
The same statement applies to the original prior-whitened scalar scale move.
It does not authorize state-dependent selection during retained sampling.
Freeze one vector per random term from discarded warmup, and retain it in the
checkpoint. Repeated composition with the other invariant kernels remains
invariant; it need not be reversible as a whole.

For an independent-coordinate idealization, let `t_j` be the integrated
autocorrelation time of a scalar observable when its coordinate kernel is
attempted every iteration. Random selection makes its marginal kernel
`(1-p_j)I+p_j K_j`. Spectral integration, or summing the geometric series for
each eigenvalue, gives the exact identity

\[
 \operatorname{IAT}_j(p_j)=\frac{t_j+1}{p_j}-1.
\]

Consequently minimizing the worst coordinate IAT gives
`p_j=(t_j+1)/sum_k(t_k+1)`. Minimizing the *sum* of standardized asymptotic
variances instead gives `p_j proportional sqrt(t_j+1)`. Under a uniform pilot,
`t_j+1=(IAT_j(uniform)+1)/d`; replacing long IAT by `N/ESS_j` motivates inverse
ESS weights for the minimax objective. These are different optimization
criteria. The proposed small implementation uses

\[
 w_j=\frac{1}{\max(\widehat{\operatorname{ESS}}_j,1)},\qquad
 p_j=\frac{0.2}{d}+0.8\frac{w_j}{\sum_k w_k},
\]

using rank bulk ESS of the final at-most-512 post-guide warmup log-scale
states, pooled across chains. With fewer than two chains or six states use
uniform selection. The twenty-percent uniform component preserves support;
it is not a nonregression guarantee. Adding the uniform component is a simple
regularization, not the exact constrained minimax solution. The latter would
have a probability floor and solve a water-filling equation.

This formula is a **heuristic for the actual composed kernel**. Its coordinate
relaxation includes baseline local/HW movement plus the transport's contribution,
schematically `b_j+p_j a_j`. One uniform pilot does not identify `b_j` and `a_j`
separately. A slow coordinate may have an ineffective transport, in which case
more attempts waste the paid pass. Moreover, the transport changes multiple
local coordinates, correlations can govern the slow mode, and short nonstationary
warmup histories do not consistently estimate a long IAT. None of the idealized
formulae proves a corresponding increase in the worst diagnostic family's ESS.

The zero-query inspection uses existing production states **only to diagnose
this mechanism**. In the current Student-reference plus scalar-transport LNR
run, the two condition-shift log scales have ESS 42.15 and 39.28; the other
eleven range from 382.41 to 4,551.13. The same two coordinates are worst in all
five inspected 512-draw production windows. The worst raw local-spread ESS is
29.43. Thus there is a concentrated target for reallocation, but improving
the scale traces alone would not establish that the local cloud mixes.
Any experiment must generate its own fresh warmup and weights; these inspected
production states and their hypothetical weights are not free construction data.

A proposed shorter proxy, `Var(x)/(0.5 E[(x[t]-x[t-32])^2])`, identifies the
same pair in those five windows but does not allocate similarly. Its pair
probabilities range from `(0.141,0.106)` to `(0.077,0.434)` with the same uniform
mixture. For a stationary scalar series the population score is
`1/(1-rho(32))`; it approximates IAT divided by 64 only for one slow AR-like
mode. Adding fast conditional HW noise attenuates `rho(32)` even when a local
spread remains stuck. In the final inspected window the proxy leaves one of
the two slow scales almost at its uniform selection frequency. This is why
the retained proposal uses the existing generic rank-ESS helper rather than
treating fixed-lag mobility as an interchangeable IAT estimator.

Allocation construction requires no new likelihood values. For a term whose
incident set has `F_t` factors, each subsequent pass still costs `C*F_t` rows,
grouped as `C` rows per same-factor callback under the current chain batching.
Different chains may choose different coordinates without changing that bill.
The extra work is bounded history storage `O(C*512*d)` and one diagnostic
calculation per term. Checkpoint pending history, fill count and frozen weights;
include the reused diagnostic source in experiment source archives. Validate
nonuniform-kernel correction, scalar-mode restrictions, exact continuation
across freezing, and unchanged row/callback accounting before a fresh run.

Primary-source context, refreshed for this decision:

| Source | Oracle and guarantee | Cost/batching and relevant metric |
|---|---|---|
| [Chimisov, Latuszynski and Roberts, *Adapting the Gibbs Sampler* (2018)](https://arxiv.org/abs/1801.09299) | Conditional simulation for Gibbs, density values for their Metropolis-within-Gibbs variant; Gaussian spectral-gap formula and adaptive ergodicity under stated conditions. | Learns covariance and selection probabilities from the chain; does not provide free black-box evaluations or a same-site batching guarantee. Optimizes a Gaussian pseudo-spectral gap, exact for Gaussian Gibbs. Supports allocation as a distinct design choice; does not validate inverse marginal ESS for our joint transports. |
| [Ascolani, Roberts and Zanella, *Scalability of Metropolis-within-Gibbs schemes for high-dimensional Bayesian models* (2024 preprint; accepted 2025)](https://arxiv.org/abs/2403.09416) | General invariant conditional kernels; value-only MH examples are included. Bounds depend on conditional conductance and the underlying Gibbs structure. | An analysis of mixing/conductance, not a guarantee of reduced site rows or larger same-site batches. Separates update quality from conditional decomposition, explaining why extra selection frequency cannot repair every poor transport. |
| [Latuszynski and Rosenthal, *Adaptive Gibbs samplers* (2010 preprint)](https://arxiv.org/abs/1001.2797) | Adaptive Gibbs/MH selection; counterexample to naive adaptive convergence plus sufficient conditions. | Adaptation itself can reuse states, but validity is not automatic. Freezing after discarded warmup avoids an unproved continuously adaptive production kernel. |

## Several local Student references: derivation before testing

The allocation experiment moved the measured bottleneck: its first LNR seed
has native hierarchy `Rhat=1.024, ESS=128`, while individual `na1t` coordinates
`s`, `m_lMTRUE`, and `t0` have ESS about 15.5--16.2. The raw local cloud also
fails. This supports testing local geometry, but does not establish that four
elliptical charts cover the actual ridge. The tested one-quadratic regression
still represents only one quadratic and therefore does not settle that question.

Build `K=4` frozen factor quadratics at the four paid first-half warmup chain
endpoints, ordering endpoints separately for each factor by cached likelihood,
best first. Different chain endpoints need not occupy distinct useful regions;
the number of components is not a coverage guarantee. Preserve component zero
as the scalar transport's frozen curvature, isolating the local proposal change.
No production state is used for construction.

For one coefficient block `x` of dimension `d`, hold every other block and its
live covariance fixed. The `k`th factor quadratics and this block's Gaussian
prior give precision `Q_k=P+sum_f D_f' W_fk D_f` and mean `m_k=Q_k^{-1}b_k`,
where `b_k` includes the live other-block predictor contributions. Define

\[
 q_k(x)=t_5(x;m_k,Q_k^{-1}),\qquad
 q(x)=K^{-1}\sum_{k=1}^K q_k(x).
\]

Here `Q_k^{-1}` is the t scale matrix, not its marginal covariance. Both
`m_k` and `Q_k` are fixed under the current conditional move. With
`C_k C_k'=Q_k` and `delta_k(x)=||C_k'(x-m_k)||^2`, all component log densities
can share the same dimension/dof constant, leaving

\[
 h_k(x)=\sum_i\log(C_{k,ii})-\frac{5+d}{2}\log(1+\delta_k(x)/5).
\]

The precision determinant term **cannot be discarded across components**.
Use log-sum-exp for the mixture density and component probabilities.
Draw `k` with probability `exp(h_k(x))/sum_l exp(h_l(x))`, then

\[
 \lambda\mid x,k\sim\operatorname{Gamma}((5+d)/2,(5+\delta_k(x))/2),
\]
\[
 y=m_k+\sqrt{1-s^2}(x-m_k)+s C_k^{-T}\xi/\sqrt\lambda,
 \qquad \xi\sim N(0,I).
\]

The gamma argument above uses the **rate** convention. The common step `s`
is frozen before retention, as in the current Student-reference proposal.
For fixed `k,lambda`, this pCN kernel is reversible for
`N(m_k,Q_k^{-1}/lambda)`. The joint reference density
`K^{-1}Gamma(lambda;5/2,5/2)N(x;m_k,Q_k^{-1}/lambda)` has marginal `q(x)`.
Sampling `(k,lambda)|x` followed by its reversible conditional-normal move
therefore yields a marginal proposal `T` satisfying
`q(x)T(x,dy)=q(y)T(y,dx)`. Correct it with

\[
 \log\alpha=\min\{0,
 \Delta\log L_{\mathrm{incident}}+
 \Delta\log N(x;m_{\mathrm{prior}},P^{-1})-
 \Delta\log q(x)\}.
\]

Use the **full mixture** at both endpoints, not the selected component's t
density. This correction is valid for arbitrary deterministic black-box
likelihood values; a poor chart affects efficiency, not the target. Numerical
geometry for the reverse evaluation must be the same conditional geometry.
There is no additional decoder Jacobian or Huang--Wand prior term because this
local move holds the covariance and all other blocks fixed.

For crossed graphs this is a mixture of `K` complete block references formed
by combining the incident factors' `k`th quadratics. It is **not** the
conditional of a product of factor-wise mixtures. The latter expands over
`K^(number of incident factors)` assignments and has assignment-dependent
normalizers. Best-first ordering can combine anchors from different chains
across factors; this is valid proposal geometry, but may miss useful mixed
assignments. There is no need to construct that exponential product to preserve
the true target with the proposed block correction.

Four overlapping local charts can supply different tangents and centers along
a curved ridge. They do not themselves create efficient jumps between separated
modes: if responsibilities are nearly one-hot and each pCN move stays in its
chart, changing chart labels is also slow. Conversely, nearly identical charts
only multiply algebra and construction cost. Heavy tails preserve proposal
support but do not guarantee meaningful overlap in dimension thirteen. A common
step size can be limited by the worst component. Endpoint charts also cannot
discover a ridge region that none of the warmup chains reached. These are the
main ways this bounded experiment could fail; another fitted single quadratic
would not test them.

Each central value is already cached. Construction costs `2*K*p^2` new rows
per factor, combined in one same-factor callback. For LNR this is 25,688 total
rows (19,266 more than one chart), with 1,352 rows per construction callback.
For DDM25 it is 12,800 total rows, 9,600 additional. Every production block
proposal still evaluates only one new endpoint per chain and incident factor;
ordinary same-factor chain batching is unchanged. Algebra/storage for the
references increase roughly by `K`, including up to `K` dense conditional
factorizations per chain/block. Record wall time as well as the full row bill.

The smallest consequential checks are: (1) the mixture proposal's pointwise
reversibility identity, including unequal determinants and shifted/rotated
components; (2) agreement of the actual MH ratio with independent normalized
mixture densities on a nonlinear exact target, including fixed and random
block caches; (3) four-anchor construction accounting and component-zero
agreement with the current guide; (4) checkpoint continuation through guide
construction. For check (1), the component transition has an explicit density:

\[
 T_k(x,\cdot)=t_{5+d}\left(
 m_k+\sqrt{1-s^2}(x-m_k),
 s^2\frac{5+\delta_k(x)}{5+d}Q_k^{-1}\right),
\]

so `T(x,y)=sum_k q_k(x)T_k(x,y)/sum_l q_l(x)` allows a direct independent
detailed-balance check without likelihood queries. One component or duplicate
components must reduce to the existing single-reference probability law.
A subsequent fresh `K=4` comparison tests curvature coverage at the same
bounded retained horizon; it does not establish generic multimodal robustness.

Current primary-source context:

| Source | Oracle/target guarantee | Actual cost and relevance |
|---|---|---|
| [Nishihara, Murray and Adams, *Parallel MCMC with Generalized Elliptical Slice Sampling* (2014)](https://www.jmlr.org/papers/v15/nishihara14a.html) | Density values; Gaussian-mixture augmentation and exact residual correction. Their ensemble construction uses held groups. | Slice search has a variable number of true evaluations; parallel chains are central to their implementation. Supports the reference-augmentation mathematics, but the four-chart one-endpoint MH transition above is our derived specialization. |
| [Marco and Tokdar, *Adaptive Generalized Elliptical Slice Sampling* (2026)](https://arxiv.org/abs/2605.21659) | Density values; adaptive reference construction with ergodicity under stated conditions. Explicit mixing-time comparison is for Gaussian targets. | Empirical multivariate ESS per second; bracket evaluations remain paid. Motivates reference-geometry mismatch as a bottleneck, without proving a four-chart mixture solves local LNR ridges. |
| [Baptista and Zahm, *Gradient-free Riemannian Langevin Sampler* (2026)](https://arxiv.org/abs/2607.07519) | Reference moments and density evaluations; exact MH with the appropriate forward/reverse proposal densities. | Builds geometry from a reference representation; construction/representation quality remains an assumption and cost. It is a distinct, potentially richer local-geometry mechanism, not evidence that this finite chart bank already supplies a Riemannian metric. |

## Calibrated diagonal discovery before covariance learning

The seed-20260906 failure is different from the seed-20260905 local ridge.
The saved `rt3t` state in chain zero gains about 1,451 cached log-likelihood
units when replaced by other chains' same-index states, but incurs a median
Gaussian-prior penalty of 1.71 million under its current hierarchy. No local
proposal correction can make this endpoint favorable under that conditional
target. This is a hierarchy/discovery feedback barrier, not evidence that a
likelihood chart alone should jump out of it.

The zero-query `output/lmm-lnr-study/probe-diagonal-barrier.py` reproduces a
decomposition at those same 1,500 cached endpoint comparisons, keeping the bad
chain's mean fixed. Its `.json` records inputs, source hashes and the full
definitions. These comparisons are not sampler moves or acceptance rates.

| Covariance used only in the Gaussian-prior algebra | Median conditional log-target change | Fraction positive |
|---|---:|---:|
| Current scales and correlation | -1,707,378 | 0% |
| Current scales, identity correlation | -2,577 | 5.5% |
| Calibrated scales `A`, current correlation | +46,859 | 99.2% |
| `diag(A^2)` | +1,679 | 100% |

The actual bad-chain coordinate median scales range from approximately 0.0031
to 5.19, with median minimum correlation eigenvalue 0.00113. Thus the problem
includes both very small and runaway scales, not uniformly small covariance.
`diag(A^2)` is a **calibrated** covariance; calling it universally broad would
be incorrect. Under that diagonal covariance, the median prior change itself
is +226.64. This supports testing the proposed calibration on the measured
barrier, while saying nothing about how often a real local proposal reaches
those favorable endpoints or the posterior mass of the competing basins.

Source inspection also corrects the standard-framework comparison. It starts
`2*max(d+2,32,ceil(chains/2))=64` ensemble members for these benchmarks. Initial
means are `prior_mean+0.35*prior_cholesky*noise`; initial scales are
`A*exp(offset)` with offsets from -0.7 to +0.7, and small partial-correlation
noise is added to a diagonal correlation start. The caller passes
`candidates=1, maximum_candidates=64`: 64 is a finite-support retry cap, not
64 candidates per member. The contaminant likelihood normally makes the first
candidate finite. The two-group GESS discovery sweep then updates each
member's hierarchy immediately with `max(8, global_scans)` centered HW scans.
It does **not** hold its initial covariance fixed. Its larger held-group
Student-reference population is another discovery difference. See
`framework/kernel.py:initialize`, `framework/construction.py:population_size`,
`framework/sampler.py`'s GESS stage, and `framework/gess.py:_update_group`.

The proposed new procedure sets each term's initial covariance deterministically
to `Sigma_A=diag(A^2)`, draws its coefficients conditionally at that covariance,
and holds it through the first half of discarded warmup. Initial fixed
coefficients retain their declared initialization rule. During this phase,
local coefficient moves, centered associations and covariance-preserving
location moves remain available, while **all covariance changes** are skipped:
centered covariance Gibbs draws and prior/noncentered scale transports alike.
Its temporary coefficient target is

\[
 \pi_A(\beta,U)\ \propto\ L(\beta,U)\,p(\beta)
 \prod_{t,i}N(U_{ti};0,\operatorname{diag}(A_t^2)).
\]

The initialization is not a draw from the full HW prior. During discovery,
the coefficient kernels are exact conditional updates. Viewed on the full
state space, leaving the covariance untouched and applying its conditional
kernel still preserves the full posterior, but is reducible during this phase;
from this start it explores only `pi_A`. This differs from overwriting an
arbitrary current covariance by `Sigma_A` inside every transition, which would
not preserve the full target. Every likelihood evaluation is charged. At
halfway, fit the likelihood-only
guide at the paid discovery endpoint, then release the full HW covariance
updates and all requested interweaving kernels for the remaining warmup and
retention. After release the sampler explores the covariance coordinates of
the original declared target, without a permanent restriction. No bridge weight or
Jacobian is needed because the temporary draws are not used as posterior
samples or evidence particles. The guide's exact MH correction permits any
frozen construction distribution. This validity argument does not prove that
the remaining warmup erases transient bias.

The proposed hold prevents early anisotropic feedback while local likelihood
geometry is found. It can still fail if `A` is too small in a relevant direction,
if a collective mean/location basin is the problem, if first-half local moves
do not explore, or if covariance learning immediately recreates the bad basin
after release. A calibrated diagonal start and a long hold change two features;
success would not separately identify their contributions. It should not be
presented as a result already established by the standard implementation.

Under the current `interweave=both` one-term schedule, omitting 3,000 first-half
scalar passes saves `3000*C*F` rows: 228,000 for LNR and 300,000 for DDM25.
Other coefficient passes and guide construction remain fully charged. Initial
diagonal states use the same finite-support evaluation/counting rule, while
skipping the covariance random draw legitimately changes the RNG trajectory.
The release phase, pending guide state, scale adaptation and later selection
history must resume coherently. Selection weights must use the post-release
history rather than the deliberately constant first-half scales.

Before a paid test, check fixed covariance through the discovery boundary,
unchanged cache semantics and the exact missing scalar-pass bill; subsequent
HW covariance validity; and checkpoint continuation across release. Compare
fresh runs through the same bounded retained horizon, recording whether every
chain leaves the contaminant region before and after release as well as all
declared diagnostic families. Cached successful states in the algebraic probe
are not reused as free initializations.

The primary-source search supplies context rather than a theorem for this
specific hold. [Papaspiliopoulos, Roberts and Skold (2007)](https://arxiv.org/abs/0708.3797)
analyze hierarchy/local dependence and complementary centered/noncentered
parameterizations; neither is uniformly efficient. Their theory concerns
sampling parametrizations, not this temporary discovery target. The current
[Ascolani, Roberts and Zanella analysis](https://arxiv.org/abs/2403.09416)
likewise separates conditional-update quality from the surrounding Gibbs
decomposition. [Pathfinder (2022)](https://jmlr.org/papers/v23/21-0889.html)
demonstrates the separate value of approximate initialization before exact
MCMC, but uses gradients/quasi-Newton optimization and pays density evaluations
for its approximation; its Wasserstein and query-cost results do not transfer
to this value-only diagonal procedure. The calibrated hold is motivated here
by the explicit saved-state barrier calculation, with efficiency still untested.

## Occasional independent Student proposals after the diagonal discovery test

**Subsequent zero-query decision: do not run the unchanged single-reference
independence proposal.** The recorded calculation in
`output/lmm-lnr-study/local-independence-counterfactual.json` includes the
previously missing Student proposal correction. At the same supplied endpoints,
median `log q(y)-log q(x)` is +40.30 for `rt2t` and +31.28 for `kd9t`. The
resulting median independence log-MH ratios are -16.58 and -33.44; none of the
1,500 contrasts per site has a positive log ratio. These are supplied-endpoint
probabilities, not an expectation under actual proposals, but are sufficient
to reject the intended direct-jump explanation for this unchanged reference.
No paid sampler test of that candidate was made. The derivation below remains
the exactness analysis; the following section considers a materially different
proposal representation.

The completed diagonal LNR run removes the former gross contaminant basin but
leaves a smaller chain-two discrepancy. The zero-query
`output/lmm-lnr-study/probe-diagonal-residual-barrier.py` compares 1,500 cached
same-index substitutions from the other three chains, every tenth retained
state, while holding chain two's actual hierarchy fixed. For `rt2t`, median
likelihood and Gaussian-prior changes are respectively +33.00 and -8.31; the
combined change has median +24.50 and is positive in 87% of comparisons. For
`kd9t` these medians are +15.19, -16.33 and -1.50, with 45.4% positive. These
are conditional-density contrasts, not acceptance rates or posterior-mass
estimates. Unlike the earlier million-unit penalty, the remaining `rt2t`
discrepancy is usually conditionally accessible if a proposal reaches the
other chains' region. `kd9t` remains partly constrained by the hierarchy.

This motivates one small distinction before adding another fitted geometry:
the present local Student-pCN step can retain almost all of its current
displacement when its frozen step size is small. A four-chart reference alone
does not remove that persistence. An occasional independent draw from the
existing single conditional reference tests whether the displacement rule is
the remaining obstacle. It does not claim that the reference puts enough mass
on the useful part of a curved ridge; cached endpoint proposal-density ratios
should be examined before deciding to run it.

For a conditional coefficient block `x`, hold the other coefficients and
covariances fixed. The existing frozen likelihood guide and live Gaussian
prior define fixed `m,Q` for this entire update. Write

\[
 \pi_b(x)\propto e^{\ell_b(x)}N(x;\mu_b,P_b^{-1}),\qquad
 q_b(x)=t_\nu(x;m,Q^{-1}),\quad \nu=5,
 \qquad \delta(x)=(x-m)^\top Q(x-m).
\]

An **independent** reference candidate is generated by

\[
 \lambda\sim\operatorname{Gamma}(\nu/2,\text{rate}=\nu/2),\qquad
 y=m+\operatorname{chol}(Q)^{-\top}\xi/\sqrt\lambda,
 \quad \xi\sim N(0,I).
\]

Its density is `q_b(y)`, independent of the current block value. Integrating
the normal-Gamma construction gives the normalized multivariate Student
density. Since `q_b(x)q_b(y)` is symmetric, this proposal is `q_b`-reversible.
The exact log MH ratio is therefore

\[
 A(x,y)=\ell_b(y)-\ell_b(x)
 -\tfrac12\bigl[\|y-\mu_b\|_{P_b}^2-\|x-\mu_b\|_{P_b}^2\bigr]
 +\tfrac{\nu+d}{2}
 \left[\log(1+\delta(y)/\nu)-\log(1+\delta(x)/\nu)\right].
\]

There is no additional covariance or decoder Jacobian. Normalizing constants
and `log|Q|` cancel only because the same conditional reference is used at both
endpoints. In a crossed graph, `ell_b` includes **every incident factor** of
the block; all their candidate predictors must be scored and their caches
committed or rejected together. Geometry may depend on the held complement,
but must not be recomputed as a function of the proposed block value.

With a fixed probability `epsilon=0.2`, choose this independent proposal;
otherwise use the present Student-pCN proposal. Both are reversible for the
same `q_b`, so their state-independent mixture is also `q_b`-reversible and
uses the same displayed MH ratio. Equivalently, mixing their separately
corrected kernels preserves `pi_b`. No state-dependent selection probabilities
or online retained adaptation are introduced. Drawing the coin independently
for each chain/block preserves the existing vectorized scoring wave.

Setting the current Student-pCN step to one would **not** implement this
proposal. That kernel first draws
`lambda|x ~ Gamma((nu+d)/2, rate=(nu+delta(x))/2)`. Even when its explicit
linear persistence vanishes, the marginal candidate is

\[
 y\mid x \sim
 t_{\nu+d}\left(m,\frac{\nu+\delta(x)}{\nu+d}Q^{-1}\right),
\]

which retains the current radius in its scale. The independent branch must
use the unconditional Gamma law above, and its draw must ignore the adapted
pCN step size.

Each branch produces one candidate per chain and incident factor. Replacing
20% of local proposals adds **zero likelihood rows, callbacks, sequential
depth or guide-construction rows**; it adds only cheap random-number work.
Same-factor grouping remains the existing chain batch. Adaptation, warmup,
rejections and all retained endpoints remain charged. A fresh run is needed;
the cached contrasts are not reusable paid initialization or proof of success.

The key failure boundary is the mass that `q_b` assigns to useful endpoints.
Writing `w=pi_b/q_b`, acceptance is `min(1,w(y)/w(x))`; a useful set `B` has
one-step entrance probability
`epsilon * integral_B q_b(y) min(1,w(y)/w(x)) dy` from `x` through the new
branch. Large favorable endpoint log ratios do not bound this integral. A
thin curved ridge can have negligible proposal mass despite acceptable
densities at a few saved points. Heavy tails prevent a support failure but
cannot repair a remote center or missing ridge shape. Fixed mixture validity
also does not guarantee that diverting 20% of the existing proposals improves
ESS per row on DDM or LNR.

The relevant independence-sampler result is domination: if the normalized
target satisfies `pi_b(x) <= M q_b(x)` for a finite known `M`, independence MH
minorizes the target with constant `1/M`. The bound can be useless when `M`
is enormous, and neither finiteness nor a useful value is established here
for arbitrary black-box likelihoods. The Gaussian-prior/Student-tail pairing
alone is insufficient without assumptions on the likelihood. This is the
distinction between exactness and a useful convergence rate in
[Mengersen and Tweedie (1996)](https://www2.stat.duke.edu/~scs/Courses/Stat376/Papers/ConvergeRates/GeneralState/MengersenTweedieAnnStat1996.pdf).
The paper uses target and proposal density values, one target evaluation per
independent candidate, and studies geometric/uniform convergence rather than
same-site batching or finite-budget ESS. Mixtures and compositions of invariant
kernels are established in
[Tierney (1994)](https://www.ma.imperial.ac.uk/~das01/MyWeb/SCBI/Papers/Tierney94.pdf);
our fixed-mixture identity above supplies the specific conditional argument.

The refreshed 2026 alternatives remain distinct. [AGESS](https://arxiv.org/html/2605.21659v2)
learns an elliptical reference and uses value-only slice searches; its explicit
mixing-time theorem concerns Gaussian targets, and empirical multivariate ESS
per second does not pay our row objective automatically. [MESS](https://arxiv.org/html/2602.22358v1)
evaluates multiple angles in parallel and corrects their selection; it can
improve grouped work and ellipse exploration, but every angle is a paid row.
Neither theorem says that adding a 64-member discovery population to this
four-chain graph will save rows. The existing standard GESS helper assumes a
one-term site hierarchy, so directly calling it is not a generic crossed-graph
implementation. A held-group ensemble kernel on graph coefficient blocks is
possible, with exact conditional residual correction, but is a separate and
substantially costlier geometry-construction experiment. The one-endpoint
independence branch isolates the simpler displacement hypothesis first.

Before any paid comparison, check the independent candidate law against an
independent normalized Student density, verify the displayed correction and
cache updates on a nonlinear conditional target, and check mixed-branch RNG
checkpoint continuation and unchanged row accounting. A successful local
Gaussian stationarity check alone would not establish ridge-discovery quality.

## Independent chart jumps: the representation and displacement must both change

The single-reference counterfactual exposes two distinct obstacles. A local
pCN step may almost retain its current location, while an independent draw
from that same chart can be rejected because the current point has a very
large `pi/q` ratio. Fixing only persistence does not fix the second obstacle.
A frozen mixture which covers both the current and destination regions can
change the reverse-density penalty as well as the candidate's destination.

For the same held graph-block complement, construct four proper conditional
references `q_k=t5(m_k,Q_k^-1)` from the four discarded discovery endpoints.
Let `q_M=(q_0+q_1+q_2+q_3)/4`. An independent mixture candidate uses

\[
 k\sim\operatorname{Uniform}\{0,1,2,3\},\qquad
 \lambda\sim\operatorname{Gamma}(5/2,\text{rate}=5/2),\qquad
 y=m_k+\operatorname{chol}(Q_k)^{-\top}\xi/\sqrt\lambda.
\]

The component index is independent of the current block. The resulting
proposal density is exactly `q_M(y)`, and its log acceptance ratio is
`Delta log pi_b + log q_M(x)-log q_M(y)`. Evaluate the **whole normalized
mixture** at both points. In particular, the component precision determinants
must remain inside the log-sum-exp. Equal mixture weights do not imply equal
component normalizers or equal posterior mode probabilities. Choosing a
component uniformly but correcting only its own density is generally wrong.

This differs from the already tested four-chart local kernel. There the
component is selected with current responsibilities `q_k(x)/sum_l q_l(x)`,
and the selected Student-pCN step remains near the current point when its step
is small. With separated charts, the probability of selecting a remote chart
can be exponentially small. An independent draw instead selects each chart
with probability one quarter. That does not guarantee acceptance, but removes
the particular current-responsibility obstruction. The first-seed four-chart
failure therefore does not by itself test this mechanism. It also does not
establish that the responsibility obstruction caused that failure: its local
ridge case differs from the second-seed, post-diagonal discrepancy.

The exact change from single-chart to mixture independence can be inspected
without confusion about normalizers. For any already evaluated endpoints,

\[
 A_M(x,y)-A_0(x,y)
 =\log\left(1+\sum_{k=1}^3\frac{q_k(x)}{q_0(x)}\right)
 -\log\left(1+\sum_{k=1}^3\frac{q_k(y)}{q_0(y)}\right).
\]

Thus an added chart must raise the reference density **relatively more at the
stuck current point** than at the desired destination. Merely adding duplicate
good charts can make the reverse-density barrier worse. A chart near the bad
region can plausibly supply a large increase because its current single-chart
squared radii are about 3,889 (`rt2t`) and 1,597 (`kd9t`), but that is only a
conditional argument: its live center, curvature, determinant and coverage
must be checked. The requisite increase is the pointwise `-A_0`, not a
universal constant inferred by subtracting separately reported medians.
Bad and good retained states do not prove that both regions were represented
at the earlier discarded endpoint. The available single-chart checkpoint does
not retain the other three fitted Hessians; their absence must not be replaced
by pretending a hypothetical chart is measured.

In an ideal separated-mode calculation, suppose both target and proposal use
the same normalized within-mode shapes `f_j`, with target masses `p_j` and
proposal masses `w_j`. An independent attempt from mode `a` reaches mode `b`
with probability `w_b min(1,p_b*w_a/(p_a*w_b))`. Mode separation no longer
appears in this expression. This supplies the mathematical reason that an
independent mixture can succeed where local mixture steps fail. In the actual
model the chart shapes need not match either mode, and the unknown masses and
normalizers are handled by MH, not inferred from log-likelihood ordering.

The cheaper implementation hypothesis is to retain the known one-chart local
kernel `K_0` for 80% of updates and use the independent mixture kernel `K_M`
for 20%. Each is corrected to the same conditional target, so
`0.8 K_0 + 0.2 K_M` is invariant even though their reference densities differ.
The local branch must use its `q_0` correction and the independent branch its
`q_M` correction. One cannot pretend that the uncorrected combined proposal is
reversible for a single reference. The branch coin is state-independent and
each branch freezes its geometry through the endpoint evaluation. This keeps
the ordinary local geometry and uses the expensive mixture algebra only on
independent attempts. Expected conditional factorizations are then
`0.8*1+0.2*4=1.6` per block instead of four; dense-algebra wall savings still
need measurement. Using the former four-chart local kernel for the 80% branch
is also exact, but repeats its known algebra cost and changes the local
mechanism unnecessarily.

Construction still pays `2*4*p^2` rows per factor in one callback. Relative to
one chart, the additional costs are 19,266 LNR and 9,600 DDM25 rows. Every
retained local update still evaluates one endpoint per incident factor/chain,
with existing same-factor batching. Frozen covariance transport can continue
using chart zero. This is a normalized **mixture of complete conditional-block
references**, not a product of independently selected factor mixtures; the
latter has a different, generally much larger component representation.

The main remaining failures are missing endpoints, duplicate charts,
curvature-volume mismatch, conditional centers shifted by the live hierarchy,
and an unrepresented nonlinear ridge between or within the endpoint regions.
The proposal cannot repair a million-unit unfavorable conditional target.
It can also waste 20% of useful local updates on DDM. These are reasons for a
bounded, charged test of this specific combination, not a claim that four
charts solve generic multimodality. Before a paid comparison, an analytic
separated-mixture target should verify between-region stationary weights,
branch-specific MH ratios, determinant effects, and unchanged endpoint/cache
accounting. Fresh discovery and construction must be counted; existing paid
posterior points are diagnostic evidence, not free proposal training.

Current primary-source context supports separating local exploration from
independent jumps. [Nabergoj and Strumbelj (2025)](https://link.springer.com/article/10.1007/s10994-025-06900-3)
compare both value-only MH and gradient-based variants using fitted flow
proposals, including occasional exact independent jumps. They study sampling
quality under computational-time budgets; flow training and density/Jacobian
evaluation are part of their construction, and their results do not establish
our likelihood-row efficiency. [APES (2023)](https://academic.oup.com/mnras/article/525/1/73/7231837)
uses held-ensemble Gaussian or Student mixture approximations in an exact
Metropolis proposal, with one new target value per proposed walker and
subensemble parallelism. Its empirical autocorrelation and burn-in gains rely
on a much larger representative ensemble and fitted bandwidth/covariance;
four Hessian endpoints are not equivalent coverage. These sources motivate
the proposal jobs, while the identities above establish this particular
frozen conditional construction's exactness. Its efficiency remains untested.

### Known-basin curvature probe: correction repaired before a sampler test

The [two-site probe](../output/lmm-lnr-study/known-basin-curvature-probe/summary.json)
paid **2,704 new true likelihood rows**, all grouped into **two callbacks of
1,352 rows**, to fit four likelihood charts at the four already-paid terminal
states for each site. It then used cached likelihoods for the same 1,500
supplied endpoint comparisons per site, with the current chain's live hierarchy.
The parent run is already charged; these 2,704 construction rows are incremental
research expenditure, not another complete sampler run. No actual independent
proposal draws or retained transitions were evaluated.

| Site | Saved single-chart median log-MH | Newly fitted chart-zero median log-MH | New four-chart mixture median log-MH |
|---|---:|---:|---:|
| `rt2t` | -16.58 | -23.01 | +26.48 |
| `kd9t` | -33.44 | -26.59 | +9.04 |

The corresponding means of supplied-endpoint acceptance probabilities are
0.00136, 0.00000233 and 0.9361 at `rt2t`, and approximately
`3.61e-11`, `9.07e-9` and 0.8003 at `kd9t`. These are **not** estimates of a
sampler's acceptance rate: the destinations are cached other-chain states,
not samples from the proposed mixture. The chart-zero control shows that
refitting at a later high-likelihood endpoint alone does not explain the
repair. Adding the chart covering the current region changes the reverse
mixture density enough to make most of these specific jumps favorable.

The current points have almost unit responsibility for the fourth chart;
the other endpoints principally use the first three. Median overlaps of the
two responsibility vectors are `2.98e-17` and `3.28e-10`. This confirms the
current-responsibility separation **for these newly fitted known-basin charts**,
and supports testing independent chart selection as a different mechanism.
It does not retrospectively prove what caused the earlier first-seed K4 run.
The normalized mixture-density check agrees with independent SciPy densities
to `2.8e-13`; the cached target ratios, all three controls and actual row/callback
totals were independently audited without extra model evaluations.

The remaining empirical question is whether a fresh discarded discovery phase
provides comparable charts and whether independent mixture draws land in useful
parts of those regions often enough to improve mixing per row. The selected
next implementation replaces the old K>1 local-responsibility route with
80% component-zero Student-pCN and 20% independent mixture draws, using the
separate exact reference correction for each branch. K=1 remains unchanged.

## Cost ablation: omit the extra collective location move

Before the next paid comparison, the existing `interweave="scales"` option is
worth separating from `"both"`. In a unary hierarchy write theta_s=mu+b_s.
The zero-query centered association draws mu conditional on all theta and Sigma,
with V=(B_prior^-1+S*Sigma^-1)^-1, and counter-shifts b so theta never changes.
The additional fixed-block move instead holds b fixed and translates every theta
by the same change in mu. These address different coordinates. Omitting that
translation still leaves exact conditional mean, local coefficient, HW and scale
kernels; it preserves the target, but can slow collective drift when local data
are weak relative to the hierarchy. The conditional-mean lag probe does not
establish that this move is redundant in the joint chain.

Saved seed-20260905 t+scale+selection draws give minimum mu ESS 722, versus 42
for the local-cloud averages. The extra fixed move's accepted squared displacement
per coordinate is 4.63e-5, about 24% of the whole-sweep cloud-average squared
movement. Contributions are correlated, so this ratio is not an additive share
or an ESS prediction. Conditional mean variance accounts for 49--98% of observed
within-chain mu variance, but that does not detect between-chain discovery failure.
The complementary centered/noncentered roles agree with the parametrization
literature already cited above; this is a cost ablation, not a claim that one
parametrization is uniformly better.

For this entire from-scratch schedule, omitting the fixed pass saves 836,000 LNR
rows or 1,100,000 DDM25 rows, with the same four-row production callbacks. It also
changes warm-up discovery, so the test cannot isolate a production-only effect.
The fresh seed-one comparison keeps one Student guide, scalar transport and
warm-up-frozen selection, and caps retention at 5,000. A one-third row saving is
useful only if the remaining mixing and discovery loss do not outweigh it.
