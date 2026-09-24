# Fixed-effect coupling and optional-move allocation

Historical research record. The automatic allocator, local repair and experimental fixed/random coupling described here have been removed from the active sampler. Their source archives preserve the tested implementations; see [README.md](README.md) for the retained baseline.

Source and mathematical audit: 2026-09-08. This records the implemented changes,
not a recommendation based on the running study. The broader search and
earlier whole-graph proposal failures remain in [RESEARCH_CROSSED.md](RESEARCH_CROSSED.md).
The likelihood oracle remains deterministic, value-only and batched by factor;
all random terms retain their full Huang–Wand covariance prior.

## 1. Exact absorption with a different map at each level

Hold other coefficients fixed and write
\(\eta_f=c_f+X_f\beta+Z_fu_{g(f)}\),
\(\beta\sim N(\mu_0,V_0)\), \(u_g\sim N(0,\Sigma)\).
If the design identity \(X_f=Z_fH_{g(f)}\) holds at every factor, set
\(\alpha_g=u_g+H_g\beta\). Then \(\eta_f=c_f+Z_f\alpha_g\), and

\[
K=V_0^{-1}+\sum_gH_g^T\Sigma^{-1}H_g,\qquad
b=V_0^{-1}\mu_0+\sum_gH_g^T\Sigma^{-1}\alpha_g.
\]

Draw \(\beta'\sim N(K^{-1}b,K^{-1})\), then recover
\(u_g'=\alpha_g-H_g\beta'\). The change of coordinates has determinant one;
this is an exact Gaussian conditional requiring **zero likelihood rows**.
`factor_graph.py` tries a common map, then level-specific maps. Least squares
constructs candidates; column-scaled predictor-identity checks certify them at
floating-point roundoff. A small least-squares residual is not a license to
silently approximate the likelihood. `graph_structure.py` also checks the
reconstructed predictors and retains the existing likelihood cache.

Discovery currently tests one fixed block against one random-effect family.
A low-level block with a correlated Gaussian prior stays intact: finding only
some absorbable columns does not justify splitting its prior. Formula construction
can split independently priorized columns. The compiler does not discover every
identity in a combined span such as \(X=Z_AH_A+Z_BH_B\), or every absorbable
linear subspace of a correlated block. Failure to find a map therefore does not
establish that no predictor-preserving update exists.

The joint nullspace route combines only certified directions. Its QR rank
reduction must retain full joint fixed-coordinate coverage for every block whose
ordinary paid update is skipped. `prepare_nullspace` now checks this after row
scaling and fails before sampling if coverage is lost, directing the caller to
coherent model rescaling or disabling both structural routes and joint
nullspace updates. A smaller valid fiber alone is insufficient when
the scheduler has removed the other route for those fixed directions.

The ordinary Gaussian conditional also needs numerical protection. A shared
precision-draw helper now rejects a Cholesky factor when a squared diagonal
pivot, divided by its row sum of squares, is at most `256*eps*dimension`.
This check is invariant to positive coordinate rescaling and runs before
consuming randomness. It catches the tested case where forming a nearly
rank-deficient precision erased the prior on a fixed-effect contrast. It fails
instead of substituting a different covariance. Successful draw arithmetic is
unchanged. The [retained-state audit](../output/lmm-efficiency-study/precision-pivot-audit.json)
found no guard violations among 80,000 final unary conditional precisions;
unsaved warm-up states were not checked.

## 2. Scale attachment: tested and removed

With frozen \(H_g=N_gN_g^T\), draw \(y_g=N_g^Tu_g+\xi_g\),
\(\xi_g\sim N(0,I)\). This observation law remains nonsingular when \(H_g\)
is singular. Set \(Q_g=\Sigma^{-1}+H_g=C_gC_g^T\),
\(m_g=Q_g^{-1}N_gy_g\), and retain \(z_g=C_g^T(u_g-m_g)\).
At fixed correlation and other scales, \(\theta=\log\tau_j\) has reference

\[
\rho(\theta\mid y)\propto p_{\rm HW}(\theta\mid R,\tau_{-j})
\prod_g N\!\left(y_g;0,I+N_g^T\Sigma(\theta)N_g\right).
\]

The prior includes the log-scale Jacobian. The transformed augmented target is
\(p(\beta)\rho(\theta\mid y)\prod_g\phi(z_g)L(\eta)\).
An independent Gaussian-prior pCN move for beta and a \(\rho\)-reversible slice
move therefore need only the joint true-likelihood ratio after recovering
\(u_g'=m_g'+C_g'^{-T}z_g\). The auxiliary law is independent of beta; a live
likelihood-conditioned beta proposal would require another reverse correction.
The historical conditional-prior scale proposal also permits this attachment.
Its union pass costs \(C|I_\beta\cup I_u|\) factor rows for \(C\) chains, saving
\(C|I_\beta\cap I_u|\) versus separate passes; fixed-only factors remain included.
Both updates share one acceptance decision and an atomic cache commit.

That saving did not justify retaining this mechanism. Manual `both` scale
attachment used about 23% fewer observation rows on DDM25 and LNR but produced
substantially worse ESS. The Gaussian-funnel auto/scale arm attained only 31% of
the control's minimum ESS per row; this comparison also changes its schedule,
so it does not isolate attachment alone. The active API is now
`fixed_coupling="separate"|"term"`. The exact but unsuccessful scale attachment
is preserved in the [manual source archive](../output/lmm-efficiency-study/source-manual-scale.zip),
[DDM25 result](../output/lmm-efficiency-study/ddm25-both-scale/summary.json),
[LNR result](../output/lmm-efficiency-study/lnr-both-scale/summary.json), and
[Gaussian source/results](../output/lmm-efficiency-study/GAUSSIAN_V1.md).

## 3. Joint Gaussian-reference update for beta and one ordinary term

Let the frozen factor quadratic be
\(\widetilde\ell_f(\eta)=t_f^T\eta-\tfrac12\eta^TW_f\eta+\text{constant}\).
At a held complement \(c_f\), the joint Gaussian reference has blocks

\[
A=V_0^{-1}+\sum_fX_f^TW_fX_f,\quad
h_\beta=V_0^{-1}\mu_0+\sum_fX_f^T(t_f-W_fc_f),
\]
\[
G_g=\Sigma^{-1}+\sum_{f:g(f)=g}Z_f^TW_fZ_f,\quad
D_g=\sum_{f:g(f)=g}Z_f^TW_fX_f,\quad
h_g=\sum_{f:g(f)=g}Z_f^T(t_f-W_fc_f).
\]

The beta marginal precision and natural parameter are
\(S=A-\sum_gD_g^TG_g^{-1}D_g\) and
\(v=h_\beta-\sum_gD_g^TG_g^{-1}h_g\).
Its mean is \(S^{-1}v\); the conditional local mean is
\(a_g(\beta)=G_g^{-1}(h_g-D_g\beta)\).
Whiten beta with \(\operatorname{chol}(S)^T\) and each residual
\(u_g-a_g(\beta)\) with \(\operatorname{chol}(G_g)^T\).
These coordinates are independent standard Gaussians under the reference.
Separate pCN scales for beta and each level are consequently reference-reversible;
reconstructing the effects must use the **new** beta.

`quadratic_fixed_term` uses chart zero, including with Student local proposals.
The held complement excludes both updated blocks and includes all live neighbors;
thus forward and reverse geometry agree. One union-factor decision uses
\(1\wedge\exp\{\sum_f\Delta(\ell_f-\widetilde\ell_f)\}\).
No fixed-design span identity is required. The small Schur system avoids a dense
whole-graph factorization, but every term level still participates in the joint
decision. Surrogate error can make that decision poor. Guide construction remains
fully charged; this coupling needs no additional true gradients or Hessians.

Pairing is a deterministic greedy matching: prioritize unabsorbed fixed blocks,
then shared observation work, then block dimension, with stable index ties.
At most one fixed block is paired with each term, and vice versa. This keeps
replacement costs unambiguous; it is not an optimal matching or a dependence
estimate. Remaining fixed blocks use their ordinary route. Strict nested routes
and community updates are currently excluded from attachment.
With automatic scheduling, an unmatched beta/term joint move is an optional
substitution for **both** mandatory standalone updates. When it is not due, both
standalone updates run; associated beta already has its free structural route,
so that joint option replaces only the ordinary term wave.

## 4. Frozen allocation of optional moves

The first diagonal controller disabled all optional moves on LNR and worsened
mixing; its [source](../output/lmm-efficiency-study/source-diagonal-v1.zip) and
[result](../output/lmm-efficiency-study/lnr-auto-separate/summary.json) are retained.
Full outer products address a specific defect: a free
fiber move \(\Delta(\beta,\bar u)=(\delta,-\delta)\) gives positive diagonal
movement for both features but zero movement in their sum. Full outer products
retain that cancellation. However, v2 still maximized movement per observation
row and remained inadequate at the retained-draw cap: [DDM25](../output/lmm-efficiency-study/ddm25-spectral-separate/summary.json)
used 309,640,000 observation rows with maximum Rhat 1.0440/minimum ESS 98.66;
[LNR](../output/lmm-efficiency-study/lnr-spectral-separate/summary.json) used
796,404,664 with 1.3894/8.85. Its [source](../output/lmm-efficiency-study/source-spectral-v2.zip)
and [crossed/Gaussian ledger](../output/lmm-efficiency-study/spectral-summary.json)
remain separate. Frozen v3 uses the constrained objective below;
**no v3 performance result is claimed here.**

`graph_schedule.py` records already-paid, discarded warm-up transitions after
guide construction and covariance release. Features include fixed coefficients,
packed covariances, and empirical effect-cloud means, log standard deviations
and correlations. The pooled feature covariance \(C\) and event increments use
the **same last 256 completed eligible sweeps**. Standardize columns, retain
correlation eigenvalues above \(10^{-10}\) times the largest, and choose a
whitener \(B\) satisfying \(B^TCB=I\) on that retained span. For event \(k\),
estimate \(J_k=E[(B^T\Delta\phi)(B^T\Delta\phi)^T]\) over its window attempts
and chains; \(c_k\) is mean charged observation rows per attempt, including all
chains. Lifetime attempts/costs remain separate counters. No extra likelihood
query is made; covariance estimation and repeated eigenvalue/LP solves cost time.

Base events have nominal frequency one. For optional event \(k\), subtract the
outer-product matrix and cost of its explicitly replaced base events, obtaining
\(\Delta J_k,\Delta c_k\). Let \(M(r)=J_0+\sum_kr_k\Delta J_k\)
and \(c(r)=c_0+\sum_kr_k\Delta c_k\). For \(n_c\) chains and the originally
requested \(N_0\) retained draws per chain, the working threshold is
\(j_*=400/(n_cN_0+100)\). For independent stationary Gaussian AR(1) chains,
\(J=2(1-\rho)\) gives \(\mathrm{ESS}\approx n_cN_0J/(4-J)\); setting ESS to 100 gives \(j_*\).
This is a planning conversion, not a claim about actual rank bulk ESS. Solve

\[
\min_r c(r)\quad\text{subject to}\quad
\lambda_{\min}(M(r))\ge j_*,\qquad 0\le r_k\le\mathrm{cap}_k.
\]

Every location cap is one update per sweep; scale/HMC caps are also one when
enabled. Shared replacement rates sum to at most one. First maximize achievable
\(\lambda_{\min}(M(r))\) using LP Rayleigh cuts \(q\le a^TM(r)a\).
Actual eigenvalues give lower bounds; the relaxed LP gives upper bounds,
distinguishing feasible, numerically certified infeasible, and unresolved cases
within solver tolerances.
For an infeasible or unresolved threshold, minimize cost near the best observed
movement instead: working target \(\max(0,0.999j_{\rm best}-10^{-8})\).
Each of the maximum-movement and minimum-cost phases permits at most 64 cuts.

The discrete choices are off or intervals 1, 2, 4, 8, 16, 32. Evaluate lower and
upper rounded solutions, the previous cadence, and all caps, checking overlap
and **actual minimum eigenvalues**. Choose the cheapest qualifying candidate;
if none qualifies, choose greatest observed movement with cost breaking near-ties.
This does not globally optimize the discrete schedule. Unmeasured options stay
at pilot interval four until eight lifetime attempts and window replacement
baselines are available. During discarded warm-up only, actual rates are
clamped between \(\min(\mathrm{cap},1/32)\) and
\(\min(\mathrm{cap},31/32)\), preserving rare optional trials and opportunities
to observe their replaced bases. Every such trial is charged normally.

The schedule freezes before retention, including removal of the exploration
clamp. Schema-three checkpoints preserve the original threshold, raw increment
window, feature history, lifetime counters and absolute-sweep cadence. Extending
retention on resume does not recalibrate the original horizon's threshold.
Fixed compositions preserve the target; disabling substitution restores the
required standalone routes. The frozen implementation is [archived](../output/lmm-efficiency-study/source-budget-v3.zip).

With population stationary moments and a reversible kernel, the Dirichlet form
of \(f=a^TB^T\phi\) is
\(a^TJ_ka/2\). Minimization over this finite feature span gives a restricted
Rayleigh quotient, generally an **upper** bound on the unrestricted spectral gap.
Additivity holds for random-scan mixtures or their continuous-time generators;
it does not give the Dirichlet form of the implemented deterministic sweep.
Transient warm-up estimates, rank truncation, rare transitions and nonlinear
features outside the span remain limitations. This is **not stationary ESS or
an actual-sweep spectral-gap guarantee**. Observation work is the allocation
metric; factor rows, same-factor grouping and all diagnostic families still
require separate reporting.

## Primary-source scope

| Source | Oracle and target guarantee | Cost, batching and actual metric |
|---|---|---|
| [Chimisov, Łatuszyński and Roberts (2018), *Adapting the Gibbs Sampler*](https://arxiv.org/abs/1801.09299) | Conditional simulation for Gibbs, or MH within Gibbs; conditions establish adaptive ergodicity. Uses learned global covariance to optimize a Gaussian analogue's spectral gap. | Adaptation adds covariance/optimization algebra; conditional/MH likelihood work is inherited, with no general same-site batching result. This motivates accounting for dependence, but its Gaussian random-scan theorem does not validate our estimated finite-feature score or systematic cadence. |
| [Łatuszyński, Roberts and Rosenthal (2013), *Adaptive Gibbs samplers and related MCMC methods*](https://arxiv.org/abs/1101.5838) | Exact conditionals or valid conditional MH kernels; gives convergence conditions and a counterexample to apparently harmless ongoing adaptation. | Not a likelihood-row optimizer or batching method. It motivates separating valid fixed kernels from the additional assumptions needed for indefinite adaptation. Our finite warm-up freeze avoids ongoing adaptation, without proving generic ergodicity for every black-box likelihood. |
| [Wang et al. (2024), *Reinforcement Learning for Adaptive MCMC*](https://arxiv.org/html/2405.13574v1) | Value-only target MH with exact forward/reverse proposal densities; neural-policy derivatives are not target gradients. Controlled learning rates and regularity yield adaptive ergodicity. | Each target proposal needs its endpoint evaluation; the method supplies no within-site grouping mechanism. Optimizes log acceptance-weighted squared movement, evaluates ESJD and MMD, and disables adaptation for its final 5,000-pair assessment. This supports movement as a measurable objective, not its equivalence to worst-family ESS or our replacement-cost model. |
