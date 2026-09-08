# Crossed black-box mixed-model sampler: mathematical review

Primary-source search and source inspection: 2026-09-05. This is a design and
experiment note, not a claim that the proposed methods have met the development
thresholds. The baseline inspected was the term-wave prior-pCN sampler with
exact Huang–Wand Gibbs updates, certified centered/crossed shifts, and optional
prior-pCN graph communities described in `DESIGN.md`.
The ranked list below preceded the experiments. Their actual outcomes and the
remaining failures are recorded in [EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md).
The final section records a fresh 2026-09-06 source audit and literature search
specifically about absorbing fixed effects and sharing their likelihood passes.

## What the baseline does well, and what it cannot repair

Let all fixed and random coefficients be stacked as $x\in\mathbb R^D$,
write complete factor predictors as $\eta_f=A_fx$, and condition on the live
covariances $\Sigma=(\Sigma_1,\ldots,\Sigma_K)$. The coefficient prior is

\[
p(x\mid\Sigma)=N(x;m_0,P_0(\Sigma)^{-1}),\qquad
\pi(x,\Sigma\mid y)\propto p_{\rm HW}(\Sigma)
p(x\mid\Sigma)\prod_f L_f(A_fx).
\]

Here $P_0$ contains the fixed-effect prior precision and one

\[
I_{G_k}\otimes\Sigma_k^{-1}
\]

block for every random term. Each term retains its full covariance; no
diagonal approximation to the declared prior is intended.

The current implementation exploits conditional independence correctly: levels
within a term can move independently; crossed terms must see committed earlier
updates. Incidence caching saves reevaluation of unchanged factors. Exact
Huang–Wand covariance scans and certified predictor-preserving shifts use zero
likelihood rows. These are already meaningful algorithmic advantages.

The principal limitation is that prior-pCN learns only a step length. It does
not learn where the likelihood is concentrated, its orientation, or the
participant–item compensations that preserve most predictions. Shrinking a
scalar step to fit the narrowest direction slows every other direction.
Grouping graph nodes and drawing independent prior directions does not itself
follow their posterior dependence. Finally, perfect coefficient conditionals
would not eliminate a slow covariance–coefficient funnel.

These are distinct bottlenecks. Ascolani, Roberts and Zanella's January 2026
revision relates random-scan MwG conductance to ideal Gibbs conductance and
conditional conductance. Its examples also measure autocorrelation times
multiplied by likelihood evaluations. Its dimension-free results require stated
statistical assumptions and starts; they are not a theorem for systematic
crossed DDM sweeps. The useful implication here is to distinguish deficient
local proposals from dependence between otherwise well-sampled blocks.
[Scalability of Metropolis-within-Gibbs](https://arxiv.org/html/2403.09416v2)

## Ranked improvements and the experiment each earns

This order ranks informative implementation experiments, not a hidden priority
among batching, row count, and mixing.

| Rank | Change | Job and expected cost | Smallest discriminating experiment |
|---|---|---|---|
| 1 | Frozen factor-predictor quadratic reference with live-prior conditional pCN | Learn local orientation/concentration once; retain one true endpoint per incident factor per block attempt. | Compare against prior-pCN with the same graph, starts, warm-up budget, and retained row budget. Examine effect, predictor, fixed, scale, and correlation diagnostics separately. |
| 2 | The same reference on the joint crossed coefficient vector | Move participant/item compensations together and score each factor once. | Compare conditional and joint versions using the identical construction. This isolates blocking from surrogate quality. Monitor residual-correction rejection and linear-algebra time. |
| 3 | Centered/noncentered covariance interweaving, followed if needed by surrogate-data partial noncentering | Move covariance and all its deviations coherently. Adds a factor pass per proposed covariance endpoint; covariance Gibbs remains free. | Use weakly informed/near-zero variance and strongly informed variants. Require improvement in covariance families per total row, not just effects. |
| 4 | Exact nullspace and small-cut graph contrasts | Move exact or nearly unobserved graph directions, using zero or only cut-factor rows. | Sparse clusters joined by few edges versus a balanced dense crossing. The same low-dimensional contrast must help where the graph predicts a bottleneck. |
| 5 | Frozen nonlinear factor surrogate with several cheap reversible transitions and one exact correction | Reuse construction to follow curved local likelihood geometry. | Only after quadratic residual error, rather than hierarchy dependence, explains failures. Charge all training and endpoint rows; compare conditional endpoints at equal cost. |
| 6 | Batched fresh multiple proposals or block-ensemble proposals | More same-factor rows per callback; possible escape from poor local paths. | Compare at fixed rows, including proposals never selected. Improved batching alone is not a sampling-efficiency result. |

## Leading implementation: fit the likelihood once, condition it correctly

For factor $f$, choose a finite-likelihood anchor $a_f\in\mathbb R^p$ during
discarded construction. Fit

\[
\widetilde\ell_f(\eta)
=c_f+b_f^T(\eta-a_f)
-\tfrac12(\eta-a_f)^T W_f(\eta-a_f),\qquad W_f\succeq0.
\]

The proposed first construction uses centered value differences, including
off-diagonal curvature. One anchor, $2p$ axis perturbations, and four corners
for each unordered coordinate pair require

\[
1+2p+4\binom p2=2p^2+1
\]

factor rows per anchor. For $p=5$, that is 51 rows; for $p=20$, 801. An
already cached identical anchor saves its reevaluation. Multiple anchors,
retries at smaller displacements, and invalid-support points all add to this
cost. All points for the same factor can be batched. A global finite-difference
Hessian in $D$ coefficients would be vastly more expensive; the low-dimensional
predictor representation is the key reuse mechanism.

Spectral clipping of negative or excessive estimated curvature changes the
proposal reference. It does not change the posterior, because every production
move receives an exact correction. It can still ruin efficiency. Step sizes
must respect predictor units, and finite differences near support boundaries
must not silently treat `-inf` as a finite curvature observation. Keep the
gradient at the anchor consistent with the clipped quadratic. A single
expansion around a transient state is an explicit empirical limitation.

Write $t_f=b_f+W_fa_f$. Up to constants, the frozen surrogate is

\[
\widetilde\ell_f(\eta)=t_f^T\eta-\tfrac12\eta^TW_f\eta.
\]

The conditional reference for a coefficient block $x_g$, with all other
coefficients and covariances fixed, uses

\[
\eta_f=D_{fg}x_g+r_f,
\]

\[
Q_g=P_g+\sum_{f\in I_g}D_{fg}^TW_fD_{fg},\qquad
h_g=P_gm_g^0+\sum_{f\in I_g}D_{fg}^T(t_f-W_fr_f),
\]

\[
q_g=N(m_g,Q_g^{-1}),\qquad m_g=Q_g^{-1}h_g.
\]

The offsets $r_f$ must reflect the live neighbors after earlier accepted
waves. The prior precision must reflect the live full Huang–Wand covariance.
Freezing $W_f,t_f$ is legitimate; freezing neighbors is not. Proper Gaussian
priors make $Q_g$ positive definite even when $W_f$ is semidefinite.

For a frozen $\rho\in(0,1]$, propose

\[
x_g'=m_g+\sqrt{1-\rho^2}(x_g-m_g)+\rho Q_g^{-1/2}z,
\qquad z\sim N(0,I).
\]

If $Q_g=CC^T$, the required noise is $C^{-T}z$. Confusing the two
triangular solves produces the wrong covariance. Under $q_g$, the joint law
of $x_g,x_g'$ is exchangeable, so this proposal is reversible for $q_g$.
Consequently the exact acceptance probability is

\[
\alpha(x_g,x_g')=
1\wedge\exp\left\{
\sum_{f\in I_g}\left[
\ell_f(\eta_f')-\widetilde\ell_f(\eta_f')
-\ell_f(\eta_f)+\widetilde\ell_f(\eta_f)
\right]\right\}.
\]

This is a full MH correction: the live Gaussian prior and reference proposal
terms cancel algebraically. The incumbent true scores remain cached. Accepted
coefficients, predictors, and scores commit together. Conditional on the
frozen construction, every retained kernel preserves the declared target;
composing with exact covariance Gibbs and structural kernels preserves it too.
No claim of global ergodicity for every conceivable arbitrary likelihood follows
from this invariance statement.

In the exact quadratic likelihood case, correction is identically one.
At $\rho=1$, a block update is an exact coefficient conditional draw. This
gives a consequential correctness test with an analytic Gaussian posterior;
cache equality and exact construction/production counts should be checked in
the same probe. For nonquadratic likelihoods, acceptance depends on variation
of the *residual* $\ell-\widetilde\ell$, not raw likelihood curvature.

### The graph-wide version and its boundary

The same algebra with $g$ equal to all coefficients gives

\[
Q=P_0(\Sigma)+\sum_f A_f^TW_fA_f,\qquad
h=P_0(\Sigma)m_0+\sum_f A_f^Tt_f.
\]

The off-diagonal blocks $A_{f,g}^TW_fA_{f,h}$ encode the crossing. One joint
pCN endpoint scores every factor once. A term-wave sweep generally scores a
factor once for every incident random term, plus any likelihood-touching fixed
blocks. Joint updates therefore can reduce factor passes as well as improve
movement. They can also fail: the acceptance correction now sums residual
errors over the entire graph, so many locally modest errors can make a global
proposal unusable. Lower acceptance with growing factor count should be
measured before adding more machinery.

Dense factorization costs $O(D^3)$ and $O(D^2)$ memory, normally per chain
whenever live covariance changes. This is a small-model probe, not an asserted
scalable implementation. Pandolfi, Papaspiliopoulos and Zanella show that
crossed GLMM precision sparsity can yield dense Cholesky factors. Their CG
approach controls approximation error in Gaussian draws and optimizes
arithmetic scaling; it does not supply exact black-box DDM conditionals or a
likelihood-row guarantee. Replacing exact Gaussian noise by truncated CG would
require a new invariance/proposal-density argument.
[Conjugate gradient methods for high-dimensional GLMMs](https://arxiv.org/html/2411.04729v2)

The cheap inner kernel can later be enlarged without extra true rows. Repeating
one reversible surrogate kernel a fixed number of times is reversible.
Composing different kernels in a symmetric forward/reverse schedule is also
reversible. A general systematic forward-only surrogate sweep need only be
invariant; that is insufficient to justify the simple endpoint ratio above.

## Other mechanisms: mathematics, cost, and source limits

### Covariance interweaving

For one term, write $u_{kg}=L_kz_{kg}$, where $L_kL_k^T=\Sigma_k$. The
Jacobian $|L_k|^{G_k}$ cancels the Gaussian normalization, so in the
noncentered coordinates the target contains

\[
p_{\rm HW}(\theta_k)\prod_g\phi(z_{kg})
\prod_{f\in I_k}L_f(\eta_f(\theta_k,z_k)),
\]

where $p_{\rm HW}(\theta_k)$ must be the density in the *actual proposed*
packed covariance coordinates, including its coordinate Jacobian. Holding
$z_k$ fixed and proposing $\theta_k'$ costs one endpoint for each incident
factor and needs the full HW-prior/proposal ratio plus the likelihood change.
One joint covariance proposal avoids a factor pass per covariance coordinate.
Alternate this with the existing centered covariance Gibbs update. Weak data
can favor noncentering; strong data can make this all-level move reject.

Yu and Meng's ASIS develops interweaving between complementary
parameterizations; it does not make the noncentered conditional analytically
available. Its applicable oracle here is target values and known Gaussian
transforms, and its benefit is reduced autocorrelation, not a free likelihood
update.
[ASIS](https://statistics.fas.harvard.edu/sites/g/files/omnuum10116/files/statistics-2/files/1._xlm_jcompgraphstat_20_531-570_2011.pdf)

Murray and Adams' surrogate-data augmentation introduces $g=u+\epsilon$
with fixed Gaussian noise covariance. Conditional on $g$, whiten the
resulting Gaussian prior conditional and change covariance while holding that
residual fixed. The auxiliary density must remain in the acceptance ratio.
This interpolates between centered and noncentered moves and needs only
likelihood values. Every slice trial rescoring affected factors is paid; trials
are sequential within a chain, though chains can be batched. The paper reports
effective samples per likelihood evaluation, covariance construction, and
second on latent Gaussian examples.
[Covariance hyperparameter slice sampling](https://proceedings.neurips.cc/paper_files/paper/2010/file/4d5b995358e7798bc7e9d9db83c612a5-Paper.pdf)

### Nullspace and small-cut updates

Let $x=x_\perp+Na$, with a fixed full-column-rank basis $N$ satisfying
$AN=0$. Conditional on $x_\perp,\Sigma$, the exact posterior for $a$ is
Gaussian with precision $N^TP_0N$ and linear term
$N^TP_0(m_0-x_\perp)$. It is a zero-row Gibbs move. Existing global crossed
shifts are special cases. Disconnected crossed components can have more such
directions; exact compiler certification is required.

The first implemented experiment in `graph_nullspace.py` combines only the
already certified centered and invariant-shift columns and redraws their
entire joint Gaussian conditional. QR removes redundant columns and forms
a basis; it does not discover approximate null directions in the observation
design. This can remove dependence between existing scalar shifts induced by
full correlated HW covariances. It does not add disconnected-component or
small-cut directions. Runtime predictor reconstruction enforces the same
floating-point roundoff bound as the existing structural kernels.

A bounded mathematical probe used two two-dimensional A levels and two B
levels in a complete crossing, both covariances fixed to
`[[1, 0.995], [0.995, 1]]`, all predictors zero, and one scalar invariant
shift per response coordinate. The fiber law is exactly
`N(0, Sigma/4)`; systematic scalar Gibbs has coordinate lag-one correlation
`0.995² = 0.990025` and integrated autocorrelation `199.50`. Two chains used
seeds 90570/90571, 1000 discarded and 6000 recorded draws:

| Kernel | Observed coordinate lag-one correlations | Coordinate variances (truth 0.25) | Wall seconds |
|---|---|---|---|
| Sequential scalar shifts | 0.98899, 0.99250 | 0.23010, 0.33320 | 1.682 |
| Joint certified fiber | 0.02084, 0.00202 | 0.25347, 0.25200 | 1.110 |

Each arm used eight Gaussian factor/observation rows for initialization,
one physical callback, four logical same-factor callbacks, mean same-factor
batch size two and grouped-row fraction one. Discarded and recorded updates
used zero likelihood rows; maximum reconstructed predictor error was zero.
Total probe work was 16 Gaussian factor rows. Callback seconds were not kept
in the probe output. The configuration, source hashes, and results are in
`/private/tmp/lmm_nullspace_probe_20260905.json`. This establishes the narrow
correlated-fiber mechanism under fixed covariances, not convergence or
efficiency of a crossed DDM sampler with sampled HW covariances.

For nearly disconnected communities, choose a fixed contrast with $A_fN=0$
for interior factors but not cut factors. A Gaussian-prior conditional pCN
along $a$ then needs only cut-factor likelihood changes. This differs from
proposing every coordinate of a community independently. Dense crossings may
leave no useful small cut. The centered/collapsed crossed-model literature
motivates structural decomposition, but its Gaussian/conjugate derivations
are not generic DDM likelihood integration.
[Scalable crossed and nested computation](https://arxiv.org/abs/2103.10875)

### Nonlinear surrogate and transport methods

For an evaluable frozen surrogate posterior $\widetilde\pi$, any reversible
cheap kernel $K$ can generate a candidate followed by

\[
\alpha=1\wedge\frac{\pi(y)\widetilde\pi(x)}
{\pi(x)\widetilde\pi(y)}.
\]

This permits many cheap inner moves per true endpoint. Surrogates must be
functions of complete factor predictors, or include neighboring context
explicitly. A static fit of a term-level conditional with moving neighbors is
not a static likelihood approximation.

Kutri and Scheichl's DART (June 2026) is especially relevant: localized,
tempered surrogate proposals can exploit geometry without target-gradient
calls. Its theorem assumes strong log-concavity, adequate surrogate gradient
fidelity, and a warm start. The quadratic case has exact Gaussian proposals
and normalizers. Its practical nonquadratic normalizer approximations include
a cumulant approximation with nonvanishing bias; those cannot be advertised as
an exact generic replacement. The paper's experiments optimize mixing and
cost efficiency, not this repository's from-scratch factor-row objective.
[DART, especially Section 3.2](https://arxiv.org/html/2606.27564v1)

Li et al.'s NFR (2025) learns a normalized approximation directly from offline
log-density evaluations, without target gradients. Construction rows can be
batched and recycled. Its reported posterior/evidence accuracy concerns an
approximation. An exact LMM use would require MH or importance correction,
support coverage, and charging the original evaluations. A flow trained only
on one transient chain does not establish coverage of a ridge or another mode.
[Normalizing Flow Regression](https://proceedings.mlr.press/v289/li25a.html)

Sharp, van Bloemen Waanders and Marzouk (March 2026) combine value-only
transport fitting, annealing, multifidelity models, and recycled quadrature.
They produce posterior approximations and independent draws from those
approximations on low-dimensional nonlinear inverse problems. Their oracle
fits this project better than target-gradient-trained flows, but their
approximation-error/cost results do not establish exact retained MCMC or
scalability in a high-dimensional crossed graph.
[Sampling through iterated approximation](https://arxiv.org/abs/2603.12448)

Baptista and Zahm's GRiLS (July 2026) uses density values and a Gaussian
reference estimated from an ensemble; it changes the pCN contraction according
to the density ratio and requires the complete state-dependent proposal ratio.
Updating one ensemble subset using moments from its complement supports exact
product-target MH and batches endpoints. Their evidence concerns spectral
gaps, mixing, and multimodal examples up to ten dimensions. The required
representative ensemble, Gaussian tail coverage, and covariance rank are real
construction costs and assumptions; a few chains in hundreds of coefficients
are not enough for an unrestricted empirical covariance.
[Gradient-free Riemannian Langevin Sampler](https://arxiv.org/html/2607.07519v1)

### Particle and fusion alternatives require a separate architecture test

Value-only annealed SMC can target

\[
\pi_t(x,\Sigma)\propto p_{\rm HW}(\Sigma)p(x\mid\Sigma)
\prod_f L_f(A_fx)^{t},\quad 0\leq t\leq1.
\]

Temperature-weight updates reuse cached scores; particle mutations do not.
Particles give large same-factor batches. With $N$ particles, $T$ stages,
and $M_t$ mutation sweeps, account for construction plus every incident-factor
endpoint across $N\sum_t M_t$ sweeps. A low stage count or final weight ESS
does not establish independent posterior information. Repeated independent
SMC runs and posterior comparisons are needed; chain Rhat is not automatically
meaningful for resampled particles.

Kuntz, Crucinio and Johansen (Annals of Applied Probability, 2024) establish
consistency, CLTs, and unbiased unnormalized estimators for divide-and-conquer
SMC under explicit weight/integrability assumptions. Normalized estimates
have finite-particle bias. Its value oracle permits factor batches, but joins
can require $N^2$ candidate combinations unless a valid cheaper join is
used. It optimizes estimator variance and parallel computation. Large crossed
separators and shared covariance variables must be included once and handled
coherently; treating participant and item posteriors as independent is invalid.
[DaC-SMC theory](https://arxiv.org/html/2110.15782v2)

Crucinio and Johansen (Statistica Sinica, 2024) recursively merge spatial
filtering populations, with lightweight or full mixture resampling. This is
evidence that different joins are materially different methods, not evidence
for a cheap arbitrary mixed-model join. The oracle includes state-transition
and observation density values and proposals; the optimized metric is
filtering accuracy/cost. Shared global HW hierarchies and static DDM crossing
are outside the demonstrated setting.
[DaC high-dimensional filtering](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A34n2102.pdf)

Chan et al.'s divide-and-conquer fusion (2023) targets products of
subposteriors through corrected coalescing diffusion constructions. Its
assumptions explicitly include independent subposterior samples, log-density
gradients, Hessians, and bounds on derivative expressions. Its gain is fusion
scaling and approximation accuracy per computation. Finite differences do not
supply certified derivative bounds, and replacing the required derivatives
approximately does not inherit its exactness. It is not a value-only drop-in.
[Divide-and-Conquer Fusion, Section 2 and Appendix J](https://jmlr.org/papers/volume24/21-1274/21-1274.pdf)

## What the crossed DDM experiments must establish

The useful variants distinguish causal mechanisms: dense balanced crossing;
unequal information and partial crossing; weakly connected graph communities;
and weak or highly correlated covariance directions. Transfer a condition
drift slope to items to force meaningful item sharing. Include versions with
both terms entering the same response channel and versions with different
channels coupled by the DDM likelihood. More labels or more rows alone do not
test crossing.

Record every declared fixed/effect/predictor/covariance diagnostic family,
including native scales and correlations rather than only packed internal
coordinates. Require rank-normalized split Rhat below 1.05 and rank bulk ESS
above 100 for every family when making a development-threshold claim. Synthetic
truth recovery from one dataset is not posterior validation; an analytic
Gaussian test, posterior agreement with an independent long exact run, and
eventually repeated-data calibration address different errors.

Each comparison needs its exact source/configuration, seed, output artifact,
construction/warm-up/retained rows, underlying observation rows, same-factor
batch fraction, mean rows per same-factor callback, physical callbacks,
callback seconds, and wall time. Unary DDM25 and LNR must also be checked for a
generic framework change. Same-start probes can isolate a mechanism but do not
replace from-scratch comparisons. If neither method meets the declared
thresholds, report relative changes as pilot evidence only. A poor single
quadratic construction rules out that construction and schedule; it does not
rule out predictor-space surrogates, nonlinear transports, interweaving, or
particle architectures generally.

## Why a zero-cost centered mean update can still be the bottleneck

The original structural route replaces an associated fixed block's ordinary
likelihood-touching update with a centered conditional draw. This is exact,
but it is not uniformly efficient. In the scalar example
$\alpha_g=\beta+u_g$, $u_g\sim N(0,\tau^2)$ and
$\beta\sim N(m_0,V_0)$, its conditional variance is

\[
\operatorname{Var}(\beta\mid\alpha,\tau)
=\left(V_0^{-1}+G/\tau^2\right)^{-1}.
\]

As $\tau$ becomes small, a centered mean update moves only on the scale
$\tau/\sqrt G$, even when the observation likelihood barely informs $\beta$.
The marginal posterior of $\beta$ can remain wide. A perfect zero-cost draw
from this narrow conditional does not resolve that dependence.

The implemented location interweave also updates $\beta$ with deviations $u$
fixed, targeting

\[
p(\beta\mid u,\Sigma,y)\propto N(\beta;m_0,V_0)
\prod_{f\in I_\beta}L_f(X_f\beta+c_f).
\]

It uses the existing prior-pCN or frozen quadratic-reference correction. No
new density or Jacobian is introduced. One fixed block is due each sweep in a
deterministic cycle; an already unassociated block is not updated twice.
Each substep preserves the same joint target, so their periodic composition
does too. The cycle phase is restored from the sweep count on continuation.
This adds at most one fixed-block factor pass per sweep, not one pass for
every fixed coefficient. Its role differs from the noncentered scale move:
the former moves a population location; the latter rescales a whole deviation
column and its covariance scale.

The balanced DDM ablation tested scale-only and combined location/scale moves
separately. Their results support keeping these jobs distinct; they do not
prove that either parameterization is uniformly faster.

## Exact conditional-prior noncentered scale proposal

This additional move was derived here from the marginal Huang–Wand density
already implemented in `graph_density.py`; it is a concrete interweaving
proposal, not a claim from the cited papers about DDM performance. It addresses
scale/effect dependence left by the centered covariance Gibbs scan without
depending on a fitted likelihood reference.

For one term of dimension $d$ with $G$ levels, write
$\Sigma=D_\tau R D_\tau$, $r_j=(R^{-1})_{jj}$, and let $A_j$ be its
Huang–Wand prior scale. Integrating the inverse-gamma auxiliaries gives

\[
p_{\rm HW}(\Sigma)\ \propto\
|\Sigma|^{-(\nu+2d)/2}
\prod_j\left(\nu(\Sigma^{-1})_{jj}+A_j^{-2}\right)^{-(\nu+d)/2}.
\]

The transformation to ordinary marginal scales and correlations has scale
Jacobian proportional to $\prod_j\tau_j^d$. Consequently, conditional on $R$,
the scales are independent and

\[
p(\tau_j\mid R)\propto
\left(\nu r_j+\tau_j^2/A_j^2\right)^{-(\nu+d)/2},\quad \tau_j>0,
\qquad
\frac{\tau_j^2}{B_j}\sim
\operatorname{BetaPrime}\left(\frac12,\frac{\nu+d-1}{2}\right),
\quad B_j=\nu r_j A_j^2.
\]

For each chain, `graph_scale.noncentered_scale_update` chooses one coordinate
$j$ uniformly, independently of the state. It draws its proposed scale by a
ratio of independent gamma draws with those shapes, holds every other scale
and all correlation coordinates fixed, and rescales

\[
u'_{g,j}=u_{g,j}\,\frac{\tau'_j}{\tau_j},\qquad g=1,\ldots,G.
\]

Thus $z_g=D_\tau^{-1}u_g$ is held fixed and its $N(0,R)$ density is unchanged.
In centered coordinates, the Gaussian effect-density change is
$-G\log(\tau'_j/\tau_j)$ and the rescaling Jacobian contributes the opposite
amount. In packed log-scale coordinates, the exact conditional-prior proposal
density ratio cancels the remaining Huang–Wand prior change. The uniform
coordinate-selection probabilities also cancel. The acceptance probability is
therefore exactly

\[
\alpha=\min\!\left(1,
\exp\!\left\{\sum_{f\in\mathcal F_k}
[\log L_f(\eta'_f)-\log L_f(\eta_f)]\right\}\right).
\]

All levels participate in the selected scale move and share one decision per
chain. Different terms are updated sequentially. The proposal needs no
gradients or fitted geometry and has no step-size tuning. It can be composed
after the existing centered covariance scan: the auxiliary variables used
internally by that scan are marginalized out of the stored sampler state.

One term update pays exactly $C|\mathcal F_k|$ new factor endpoints for $C$
chains and $C\sum_{f\in\mathcal F_k}n_f$ charged observation rows. Incumbent
scores are reused; all chains' endpoints for a factor are grouped. Factors
outside the term's incidence retain their caches. Coefficients, covariance,
predictors, and scores commit or reject together. This is an additional paid
factor pass per term, so any gain must repay that cost through mixing. An
independence proposal from a conditional prior can be too broad for an
informative scale posterior; correctness does not imply efficiency.

`tests/test_lmm_scale.py` checks the full packed Huang–Wand/effect/Jacobian/
proposal cancellation with dense correlations, conditional beta-prime CDF
calibration over 4,096 draws, state-independent coordinate frequencies,
standardized-effect preservation, exact row/callback accounting, and
non-Gaussian likelihood-only acceptance with atomic rejection. These tests
validate the transition boundary, not posterior convergence on DDM or LNR.

## Fixed effects inside local updates: audit of 2026-09-06

This follow-up changes no runtime kernel and launches no benchmark. It separates
an implementation gap from a possible new proposal. All covariance arguments
below condition on the live full Huang–Wand covariance; they do not replace its
prior or set correlations to zero.

### Exact absorption is more general than the current declarations

For one random term, collect the predictors at level g as

\[
\eta_g=X_g\beta+Z_gu_g+c_g,\qquad u_g\sim N(0,\Sigma).
\]

If there are matrices H_g satisfying X_g=Z_g H_g, put
alpha_g=u_g+H_g beta. Holding alpha and the other terms fixed removes beta
from every likelihood. With beta ~ N(m,V), its exact conditional is Gaussian:

\[
K=V^{-1}+\sum_g H_g^T\Sigma^{-1}H_g,\qquad
h=V^{-1}m+\sum_g H_g^T\Sigma^{-1}\alpha_g,
\]
\[
\beta'\sim N(K^{-1}h,K^{-1}),\qquad
u'_g=\alpha_g-H_g\beta'.
\]

This costs zero true likelihood rows and preserves cached predictors. It is a
conditional draw, not setting beta equal to an empirical mean. For a covariate
x_g constant within a site and a random intercept in the same predictor channel,
H_g=x_g suffices; a random slope for x is unnecessary. A trial-varying covariate
can also be absorbed when its within-site pattern is in the random design span.

The current `CenteredAssociation.coefficient_map` is two-dimensional and uses
one common H at every level. `centered_association_update` implements the formula
above for that restricted case. Formula compilation recognizes matching columns
and separates fixed-only columns into a joint paid block. Neither the declared
crossed shifts nor `joint_nullspace` discovers the missing level-dependent H_g:
they combine only already certified common-map identities. Thus site-level
covariates can be needlessly classified as requiring paid fixed updates.

Absorption can also use several terms: X=Z_A H_A+Z_B H_B. The conditional then
uses the corresponding block Gaussian prior precision. A nearly zero design
residual is not permission to omit likelihood corrections; a structural identity
must be certified, with numerical reconstruction checked. Reparameterizing the
fixed coefficients can separate absorbable linear combinations from the rest.

In the reported crossed DDM models, every fixed channel already has a certified
association. Their paid population pass is the optional location interweave
explained above, not an unmatched fixed effect. Removing it is target-valid but
not known to preserve mixing. In particular, a centered conditional becomes
narrow when random-effect variance is small. Its zero row cost does not imply
that repeated draws efficiently explore the marginal fixed-effect posterior.

### A fixed block and one random term can share a pass exactly

There is no requirement that X lie in the random design span for a *joint
proposal*. Hold the other random terms and covariances fixed. Let
v=(beta,u_1,...,u_G), and use the existing frozen predictor likelihood guide:

\[
q(v)\propto p(\beta)\prod_g p(u_g\mid\Sigma)
\exp\!\left\{\sum_f\widetilde\ell_f(X_f\beta+Z_fu_{g(f)}+c_f)\right\}.
\]

For the quadratic guide, q is Gaussian. Its precision has an arrowhead form:

\[
Q=\begin{pmatrix}
Q_{\beta\beta}&B_1^T&\cdots&B_G^T\\
B_1&D_1&&0\\
\vdots&&\ddots&\\
B_G&0&&D_G
\end{pmatrix},\qquad
S=Q_{\beta\beta}-\sum_g B_g^T D_g^{-1}B_g.
\]

Here D_g=Sigma^{-1}+sum_{f in g} Z_f^T W_f Z_f and
B_g=sum_{f in g} Z_f^T W_f X_f. The fixed block also receives contributions
from fixed-only factors. With natural vector (h_beta,h_1,...,h_G),

\[
q(\beta)=N\!\left(S^{-1}
 [h_\beta-\sum_g B_g^TD_g^{-1}h_g],S^{-1}\right),
\qquad
q(u_g\mid\beta)=N(D_g^{-1}(h_g-B_g\beta),D_g^{-1}).
\]

Writing D_g=C_g C_g^T and
z_g=C_g^T[u_g-D_g^{-1}(h_g-B_g beta)] makes q factorize into its small beta
marginal and independent standard-normal z_g. Apply reversible Gaussian pCN to
beta and each z_g, with different frozen step sizes if useful. Recover u'_g and
evaluate each factor in I_beta union I_term once. The whole candidate accepts
with the exact residual correction

\[
1\wedge\exp\!\left\{\sum_{f\in I_\beta\cup I_{term}}
 [\ell_f(\eta'_f)-\widetilde\ell_f(\eta'_f)
  -\ell_f(\eta_f)+\widetilde\ell_f(\eta_f)]\right\}.
\]

Reversibility under q cancels the Gaussian priors and proposal terms. Frozen
guide coefficients may be reused while the conditional offsets and prior
covariances must be live. No true derivatives are needed. Existing guide
construction remains charged, but merely adding beta to this block requires
no new predictor-space probes. All C chains can supply C candidates in one
same-factor batch: mean C, grouped fraction one for C>1.

Relative to separate beta and term attempts, the saved work is exactly
C |I_beta intersection I_term| factor rows, weighted by trial count for
observation work. One term plus fixed effects has algebraic cost
O(G d^3+G b d^2+G b^2 d+b^3), for local dimension d and fixed dimension b;
there is no need for a dense (b+Gd)-dimensional factorization. This does not
imply a twofold saving for the entire sampler.

The important cost is a shared acceptance decision. If beta' is accepted but
u'_g is rejected, the retained factor would need L_f(beta',u_g), whereas the
single scored candidate supplied L_f(beta',u'_g). Independent local acceptance
would therefore use the wrong target/cache. Exact compensation works only on
certified invariant directions; otherwise a joint decision or additional valid
extended-state construction is required. The joint residual can reject good
local movement when a shared fixed proposal fits poorly.

The existing `quadratic_joint` is a broader all-fixed/all-random version, with
one step size and a single decision per chain. At four chains, 1,000 warm-up
and 3,000 retained sweeps, balanced sequential quadratic used 9,639,600 rows
with worst Rhat/minimum ESS 1.4187/8.48; whole-graph joint used 5,439,600 with
2.2296/5.05. Its acceptance was about 0.36, so near-zero acceptance is not an
adequate explanation of failure. These are historical one-seed experiments,
not tests of the smaller arrowhead block or genuinely outside-span fixed effects.
Their artifacts and complete grouping/timing records are in
[EXPERIMENTS_CROSSED.md](EXPERIMENTS_CROSSED.md).

### Sharing the scale pass may be an even smaller change

The existing scale/effect transport already commits globally within a term.
A beta proposal can be attached to that move without increasing the number of
new endpoints when I_beta is contained in I_term. A concrete exact construction
uses Gaussian-prior pCN for beta, independently of the existing reversible
conditional-prior scale move. In standardized coordinates the prior factors;
the product proposal therefore retains the likelihood-only joint correction.
The analogous construction for the current auxiliary scalar kernel holds its
fresh auxiliary observation and standardized coordinates fixed and uses the
factorized reference p(beta) rho_y(Sigma) phi(z).

This attachment is not implemented or benchmarked. A prior-based fixed proposal
may be inefficient for a concentrated posterior. A guide-based joint proposal
could improve it, but the current conditional beta proposal cannot simply be
reused unchanged while u also moves: its reverse density changes. This route
also moves the fixed effect only when the shared scale candidate accepts.

### What the fresh literature search supports

- [Papaspiliopoulos, Stumpf-Fetizon and Zanella (2023), Sections 2.1–2.2](https://arxiv.org/html/2103.10875v4): local centering gives a free Gaussian intercept update and conditionally independent local updates for generic likelihoods. Their particular local proposals use gradients, and in the scalar case curvature; our value-only guide is a different implementation. They explicitly leave general fixed covariates to an additional Gibbs/MwG step. Their scaling results do not prove a free update for an outside-span covariate.
- [Pandolfi, Papaspiliopoulos and Zanella (2024; revised 2025)](https://arxiv.org/html/2411.04729v2): joint Gaussian algebra includes fixed effects without a span restriction. Their main advance controls arithmetic for high-dimensional Gaussian/augmented GLMM systems, using approximate CG draws. It neither supplies generic DDM augmentation nor eliminates true correction rows. The small exact Schur construction above avoids importing that approximation.
- [Beresova et al. (June 2026), Sections 4.5–4.6](https://arxiv.org/html/2606.14743v1): a fixed surrogate supports several reversible HMC transitions followed by one true endpoint correction. The oracle is black-box forward values plus surrogate derivatives; training is confined to warm-up. Their metric is ESS/time in an inverse problem, not crossed-site row cost. Applied here, cheap joint beta/local substeps could share one factor pass. A forward-only composition of distinct Gibbs blocks is not generally reversible; use a reversible random scan, a symmetric composition, or the proper reverse-path correction.
- [Kutri and Scheichl (2026), Sections 3–3.2](https://arxiv.org/html/2606.27564v1): localized surrogate proposals offer another value-only joint mechanism. The Gaussian case admits exact proposal densities. The general finite-root-chain implementation explicitly introduces bias when it substitutes the ideal proposal ratio. Its strong-log-concavity and surrogate-fidelity assumptions are unestablished for DDM/LNR; it is not evidence that this problem is solved.
- [Banterle et al., delayed acceptance](https://arxiv.org/abs/1503.00996): factorized acceptance can stop evaluation early and remains exact, but product_f min(1,r_f) <= min(1,product_f r_f). It cannot improve the acceptance of a compensated joint move and can destroy favorable cancellation between factors. It reduces sequential work on early rejections, not the need for a coherent shared decision.
- [Neal, dragging fast variables](https://arxiv.org/abs/math/0502099): reversible intermediate conditional transitions permit exact joint moves without evaluating their transition densities. Here locals are expensive, so true-likelihood bridges add passes. Surrogate-only intermediate work with an exact reversible endpoint correction is the more relevant way to test the principle. The earlier LNR four-level dragging failure remains specific to that tested path and budget.

The smallest useful follow-up would first generalize certified absorption to
level-dependent maps, then test fixed proposals sharing an existing globally
accepted pass, and compare a beta-plus-one-term Schur block if the simple
attachment is too poorly conditioned. A synthetic test must include both a
site-constant covariate and a fixed pattern provably outside the *full* random
design span. A label of "fixed-only" from today's compiler is insufficient.
Exact Gaussian checks should precede nonquadratic residual/cache checks and any
paid DDM/LNR comparisons. No efficiency result is claimed for these untested
extensions; future fits should retain the user's 5,000-draw development horizon.
