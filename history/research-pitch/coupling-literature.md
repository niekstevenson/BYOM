# Covariance collapse before additional global exploration

Primary-source search refreshed **10 September 2026**. This is a mathematical research pitch: **zero new true likelihood evaluations, no sampler changes, no new benchmark results**.

**Recommendation:** first test a covariance-collapsed local sweep with the current frozen four-chart proposals. It removes one actual conditioning bottleneck analytically and can replace the ordinary local sweep at the same likelihood-row cost. A surrogate-force trajectory is a separate proposal-dynamics hypothesis; the two can be compared separately and together. Keep replica exchange as a distinct subsequent global-exploration hypothesis, rather than paying for replicas before testing this inexpensive collapse.

This is a change from the earlier ranking in [RESEARCH_LNR.md](../RESEARCH_LNR.md), around its “Collapsing one HW covariance” section. The earlier objection was loss of simultaneous **different-level** updates. That objection does not imply loss of **same-site** batching across the four chains, and does not increase the number of likelihood rows. Cross-site parallel wall time is not the user's current priority. Searching current implementation and experiment ledgers found this derivation, but no implemented or benchmarked covariance-collapsed local transition. This is scoped evidence from those records, not a claim about every historical file.

## The remaining problem is not identified by local movement alone

The [completed evidence](../../output/lmm-refinement-study/surrogate-integration/final-evidence/integration-evidence.md) includes individual nondecision-time bottlenecks and raw-cloud covariance/correlation bottlenecks. Better local surrogate fits and larger local accepted movement did not reliably improve limiting ESS. These facts are compatible with slow local/covariance coupling, difficult local likelihood geometry, and initialization-dependent joint exploration; they do not establish multimodality or identify one cause.

The recent [Ascolani, Roberts and Zanella analysis, 2024 preprint / January 2026 revision](https://arxiv.org/html/2403.09416v2), separates conditional-update conductance from the conductance of the ideal Gibbs sampler. Improving the former alone need not resolve the latter. Its quantitative theorems concern specified random-scan schemes and regularity/asymptotic conditions; they are not a convergence certificate for this systematic crossed-HW sampler. Here that distinction motivates testing **less conditioning**, separately from **better motion within the same conditional**.

## Exact collapsed target and minimal transition

The following is a direct derivation for the repository's target. For one random term, write its zero-mean deviations as rows of $U\in\mathbb R^{n\times d}$. Hold the fixed coefficients and other random terms, collectively $c$, unchanged. The likelihood depends on $U,c$, not directly on this term's covariance. Use the code's inverse-Wishart convention

\[
\Sigma\mid a\sim IW_d(\nu_0,\Psi_0(a)),\qquad
\nu_0=\nu+d-1,\quad
\Psi_0(a)=2\nu\operatorname{diag}(a_j^{-1}).
\]

The HW augmentation and its conjugate computations come from [Huang and Wand (2013)](https://www.matt-p-wand.net/publicns/Huang13.pdf). The current state stores $\Sigma$, **not** $a$. Therefore the minimal exact implementation uses $a$ transiently:

1. Draw $a\mid\Sigma_{\rm old}$ using the existing HW conditional.
2. Hold $a,c$ fixed. Update the levels of $U$ sequentially with a kernel invariant for the covariance-marginalized conditional.
3. Draw $\Sigma_{\rm new}\mid U_{\rm new},a\sim IW_d(\nu_0+n,\Psi_0+U_{\rm new}^{T}U_{\rm new})$, then discard $a$.
4. Only now apply any ordinary covariance-conditioned fiber, scalar, HMC, or auxiliary update.

For level $i$, define

\[
S_{-i}=\Psi_0+\sum_{j\ne i}u_ju_j^T,
\qquad \kappa=\nu_0+n-d=\nu+n-1.
\]

Integrating $\Sigma$ gives

\[
u_i\mid U_{-i},a\sim t_\kappa(0,S_{-i}/\kappa),\qquad
\log h_i(u)={\rm const}-\frac{\kappa+d}{2}
\log\{1+u^TS_{-i}^{-1}u\}.
\]

Thus the actual local target is

\[
\bar\pi_i(u\mid U_{-i},a,c)
\propto h_i(u)\prod_{f\in F_i}L_f(\eta_f(c,U_{-i},u)).
\]

The target's degrees of freedom are determined by HW and the number of levels. They are unrelated to the proposal's deliberately robust $t_5$ degrees of freedom. With a general proposal $q_i$, accept with log ratio

\[
\Delta\ell_{F_i}+\Delta\log h_i+
\log q_i(u\mid u')-\log q_i(u'\mid u).
\]

The smallest geometry-preserving proposal uses the existing four frozen likelihood charts and **held** deterministic reference precision $P_i=\kappa S_{-i}^{-1}$, mean zero. This is the inverse *t scale*, not its covariance inverse and not a substitute Gaussian target. Feed it into the current chart conditioning, preserve the 80% local / 20% independent mixture, and use the exact $h_i$ correction above in place of the Gaussian prior correction. Both mixture branches require their existing normalized Student proposal corrections. References must not depend on $u_i$, or on $\Sigma_{\rm old}$, after holding the complement fixed.

The alternative of drawing a proposal covariance from $IW(\nu_0+n-1,S_{-i})$ is possible: it depends only on the held complement and could be held through a reversible proposal. It adds a random reference without being needed for the first discriminator. The deterministic scale is simpler.

### Why the partial-collapse ordering is exact

Let $\bar\pi_a(U\mid c)=\int\pi(U,\Sigma\mid a,c)\,d\Sigma$, and let $K_{a,c}$ be any invariant kernel for this marginal. Conditional on $a,c$,

\[
\int \pi(dU,d\Sigma\mid a,c)K_{a,c}(U,dU')
\pi(d\Sigma'\mid U',a,c)
=\pi(dU',d\Sigma'\mid a,c).
\]

Drawing $a\mid\Sigma$ first creates the correct augmented joint; the displayed identity preserves it; discarding $a$ restores the original state representation. The local MH kernel does not need to produce an independent conditional draw. It does need to preserve the **marginal** conditional and ignore the integrated-out old covariance. Redraw $\Sigma$ even if every local proposal rejects.

This explicitly avoids the MH-within-partial-collapse ordering trap discussed by [van Dyk and Jiao (2015)](https://arxiv.org/abs/1309.3217), extending [van Dyk and Park (2008)](https://www.ma.imperial.ac.uk/~dvandyk/Research/08-jasa-pcg.pdf). Simply changing the acceptance prior to a t while retaining an old-$\Sigma$-dependent chart is not justified by that identity. Likewise, the existing routine that first samples $a\mid\Sigma_{\rm old}$ and then samples a covariance cannot replace step 3: step 3 must use the **already-held** $a$.

### Cost, crossed effects and numerical boundaries

For each level, score only its incident factors, with the $C$ independent chains together at each same-factor callback. Under the compiler's disjoint incident sets within a term, a complete sweep costs exactly $C\sum_i|F_i|$ candidate site rows before any exactly unchanged endpoint reuse, the same nominal local-row budget as the current wave. Weight each factor by its observation count for the observation bill. Sequential levels remove cross-level concurrency, not the C-row same-site batches. A crossed term uses the current other-term contribution; update A, then B, with accepted caches carried forward.

All covariance integration, HW draws, determinant/rank-one algebra, and guide conditioning are likelihood-free. Additional cheap inner transitions need not increase endpoint rows. Report actual callbacks, mean same-site batch, grouped-row fraction, and any no-move cache savings; do not replace those with nominal C.

Integrating the covariance makes different levels dependent even when their likelihoods are disjoint. Independent accepted updates based on one stale leave-one-out scatter are invalid. Rebuild/update the scatter after each accepted level, or derive a genuinely joint matrix-t proposal and acceptance. Factor $S_{-i}$ from the positive HW diagonal plus the *other* effect rows, with triangular solves. Subtracting a dominant $u_i u_i^T$ from a rounded total scatter can lose positive definiteness; an algebraic rebuild is preferable to silently changing the prior with jitter. Candidate predictors should use the demonstrated stable displacement $\eta'=\eta+Z_i(u'-u)$, with atomic accepted predictor/log-likelihood updates.

### What it may improve, and what it cannot promise

This averages over covariance uncertainty conditional on the other effects. An individual effect can move without the Gaussian penalty of one possibly restrictive current covariance draw, and the next covariance then follows the new effect cloud. This is a concrete route around one self-reinforcing local/covariance interaction. The collapsed t still shrinks through all other levels and HW auxiliaries, which remain informative. It does not flatten the true likelihood, repair all nonlinear local ridges, remove cross-term dependence, or discover disconnected likelihood support. With many levels the conditional t may be close to a Gaussian, so the practical change may be small. There is **no universal MH efficiency dominance**, especially when the reference also changes. It remains a testable hypothesis.

## Combining collapse with a cheap surrogate trajectory

This is a distinct factorial comparison, not an obligation to add both mechanisms. A differentiable frozen local surrogate supplies cheap forces even though true likelihood derivatives are unavailable. The exact collapsed-prior force is

\[
\nabla\log h_i(u)=-(\kappa+d)
\frac{S_{-i}^{-1}u}{1+u^TS_{-i}^{-1}u}.
\]

Use it together with the surrogate force in a fixed, reversible, volume-preserving momentum trajectory; correct against the **true collapsed posterior and kinetic energy** at its endpoint. Every true endpoint still costs one incident-factor panel. A surrogate-only MH subchain instead targets $h_i(u)\exp s_i(u)$; if reversible with held complement/reference and fixed inner length, its one exact endpoint correction is $\Delta\ell_{F_i}-\Delta s_i$. The existing Gaussian-prior correction must not be added again.

For a genuinely joint subset of levels $B$, the collapsed prior is proportional to

\[
|S_{-B}+U_B^TU_B|^{-(\nu_0+n)/2},\quad
\nabla_{U_B}\log h_B=-(\nu_0+n)U_B(S_{-B}+U_B^TU_B)^{-1}.
\]

This permits a cheap joint surrogate trajectory with one true union-of-factors endpoint. It also changes the acceptance granularity from individual levels to the entire block, exposing it to accumulated surrogate error. Sequential collapse should be separated from that additional joint-block hypothesis. The [transport/dynamics pitch](transport-literature.md) details the latter proposal boundary.

## Which retained-time budgeting choices are actually legal

For active block $x$, held complement $c$, and conditional-invariant kernels $K_{c,j}$,

\[
K_c=\sum_{j,n}\rho(j,n\mid c)K_{c,j}^{n}
\]

preserves $\pi(dx\mid c)$: integrate each summand against the same conditional and sum the weights. This permits live opt-in probabilities and cheap-step budgets selected from the held complement, with no warmup-freeze requirement. Select the budget before the path; keep it fixed throughout that update. Invariance alone does not establish irreducibility or efficient allocation.

For a **whole collapsed term sweep**, the augmented active block is $(U,\Sigma)$; legitimate held signals include $a$, fixed coefficients, other terms, and frozen factor geometry. Its own scatter, old covariance, current acceptance history, or a current-term diagnostic is not automatically held context. Choosing whether to collapse from those values needs an explicit correction or a separate adaptive-MCMC argument.

For **one level paired with a covariance redraw**, the active block is $(u_i,\Sigma)$; $U_{-i},a,c$ are held. Both a standard conditional MH-plus-covariance-redraw branch and a collapsed MH-plus-covariance-redraw branch preserve that pair conditional. Their mixture may therefore depend on $S_{-i}$, its spectrum, or mismatch between its implied scale and the frozen likelihood curvature. Repeating this pairing level by level adds analytic covariance draws, not true likelihood rows. Dependence on $u_i$ or old $\Sigma$ is excluded by this simple proof. No proposed signal is established to predict ESS gain.

The exact augmentation approach in [Liu et al., AutoStep, ICML 2025](https://proceedings.mlr.press/v267/liu25br.html) illustrates another route to active-state adaptation, but requires its selection/reversal correction. Value-only random-walk instances are possible; gradient-based instances use stronger oracles, and density searches consume real work. It does not license stopping a cheap subchain at its first acceptance or an uncorrected acceptance-triggered cadence. Frozen step choices are convenient, not a universal requirement.

## Other current and foundational candidates: actual boundaries

| Primary source / mechanism | Oracle and guarantee | Query/batching structure, optimized metric and relevance |
|---|---|---|
| [Papaspiliopoulos, Roberts & Sköld (2007), partial noncentering](https://arxiv.org/abs/0708.3797); [Yu & Meng (2011), ASIS](https://statistics.fas.harvard.edu/sites/g/files/omnuum10116/files/statistics-2/files/1._xlm_jcompgraphstat_20_531-570_2011.pdf); [Liu & Wu (1999), PX](https://doi.org/10.1080/01621459.1999.10473879) | Reparameterizations/augmentations with the required conditional laws and Jacobians preserve the target; no universal likelihood-gradient oracle is required. | Free conditionals stay free; a transformed endpoint can touch every affected factor. Results concern convergence/autocorrelation under specified structure. Current Gaussian fibers and covariance-dependent transports already implement much of this job. Simply calling them ASIS, partial NC or PX is not a new mechanism. Covariance collapse integrates a different variable. |
| [Syed et al. (2022), nonreversible PT](https://arxiv.org/abs/1905.02939); [Surjanovic et al. (2024), uniform ergodicity](https://arxiv.org/html/2405.11384v1) | Values suffice with a value-only local kernel. Product-target invariance is exact. The 2024 rate theory assumes independent reference draws and efficient local exploration of the energy, not established here. | Ordinary swaps use cached energies; every replica mutation still pays its candidate factors. Replicas can enlarge same-site batches. Papers optimize communication/restarts and mixing-time bounds; fast round trips alone do not establish all-family ESS per paid row. |
| [Zhang et al., Accelerated PT, ICLR 2026 version](https://arxiv.org/html/2502.10328v4) | Exact path/transport acceptance. Invertible flow endpoints require densities/Jacobians; diffusion accelerators use score fields and their stated path ratios. Their gradient-based neural training and local dynamics are not free value-only ingredients. | Transformed swaps require new likelihood endpoints rather than cached ordinary swaps; construction/path work counts. Main gains concern communication and compute-normalized exploration. Promising after demonstrating the need for global communication, not evidence to add neural accelerators now. |
| [Ding et al., Warp-U, 2024 / March 2025 revision](https://arxiv.org/html/2401.00667v2) | Mixture-based stochastic transformations and inverse label selection preserve the target under the derived law; location-scale implementations can use density values. | Candidate inverse components can be evaluated in same-site panels; evaluating a transformed mixture can require several density evaluations, not automatically one. Studies multimodal sampling and normalizing-constant estimation. Four local charts are not a discovered set of coherent joint modes; fitting global modes requires paid coverage. |
| [Cérou, Héas & Rousset, Adaptive Reduced Tempering, 2024 / August 2025 revision](https://arxiv.org/html/2410.18833v2) | SMC adapts surrogate and tempering with an error estimate and exact snapshots. Consistency/unbiasedness arguments are for an idealized construction; practical adaptive finite-particle sampling is not an exact retained MCMC kernel. | Particles enable same-site batches; snapshot/enrichment and correction rows all count. Evaluates estimation error versus solver cost, including reduced-basis PDE structure. Relevant construction alternative, but the plain reduced-score estimator can retain bias and does not supply our endpoint invariant transition. |
| [Andrieu, Doucet & Holenstein (2010), PMCMC](https://www.stats.ox.ac.uk/~doucet/andrieu_doucet_holenstein_PMCMC.pdf); [Gunawan et al. (2020), hierarchical LBA PMwG/SMC](https://arxiv.org/abs/1806.10089) | Extended-target particle Gibbs/PMwG is exact with the required retained particle and weights; pseudo-marginal variants require a nonnegative unbiased estimator. Density-tempered SMC supplies a particle approximation, not independent exact posterior draws. | A K-particle local refresh usually pays K−1 new site rows per chain, efficiently batched. Optimizes posterior sampling/normalizer estimation and computing efficiency. The old K64 static-bank weight collapse rules out that bank and refresh design, not hierarchy-conditioned particle proposals. Analytic HW collapse avoids this particle expense for the specific available integral. |
| [Neal (1996), tempered transitions](https://doi.org/10.1007/BF00143556); [Neal (2005), dragging](https://arxiv.org/abs/math/0502099) | Reversible bridge/path laws give exact outer acceptance without knowing intermediate normalizers. Values suffice. | Every true bridge proposal is paid, including rejected paths; one final acceptance does not mean one likelihood pass. The archived small dragging exercise tested one bridge/budget. A materially different bridge remains possible but is costlier than analytic covariance integration. |

## A distinct later hypothesis: temper hierarchy coupling

Prior tempering has primary precedent in [van Havre et al. (2015)](https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0131739), which tempers mixture-weight priors while leaving likelihoods unchanged. The following Gaussian/HW construction is our proposed extension, not a result established by that paper.

For fixed proper Gaussian references $q_{kg}(b)$, independent of live hierarchy parameters, let

\[
A(x)=\sum_{kg}\log N(b_{kg};0,\Sigma_k),\quad
B(x)=\sum_{kg}\log q_{kg}(b_{kg}),\quad D=A-B,
\]
\[
\pi_t(x)\propto p(\beta)\prod_k p_{\rm HW}(\Sigma_k,a_k)
\prod_f L_f(\eta_f)\exp\{tA(x)+(1-t)B(x)\}.
\]

The cold $t=1$ target is unchanged. At $t=0$, the likelihood remains full power but the random-effect reference no longer ties effects to the live covariance. For q with mean $m,V$, local analytic precision is $t\Sigma^{-1}+(1-t)V^{-1}$, and

\[
\Sigma_k\mid a_k,b,t\sim IW(\nu_{0k}+t n_k,
\Psi_{0k}+t\sum_g b_{kg}b_{kg}^T).
\]

Real-valued degrees of freedom are valid in the IW admissible range. Gaussian normalization terms depending on $\Sigma$ must be retained. Require both endpoint distributions to be proper; then Hölder gives propriety throughout. A proper original posterior alone does **not** prove that $Lq$ is integrable for an arbitrary black-box likelihood/reference.

With a fixed ladder, ordinary full-state replica swaps have log ratio

\[
(t_i-t_j)\{D(x_j)-D(x_i)\}.
\]

All expensive likelihood terms cancel: swap the complete state and its caches atomically for zero true rows. Local hot mutations still require true endpoints and must be charged, including initialization. Four independent ladders are needed for four independent cold-chain diagnostics; four interacting temperatures are not four independent target chains. At full likelihood power, intrinsic likelihood barriers remain; ordinary likelihood tempering is the alternative when that is the bottleneck.

Live hot-replica mutation budgets may depend on the **held cold replica**, by the conditional-kernel proof above. This provides a legitimate route to retention-time opt-in work. It does not justify changing ladder temperatures or fitted q from the active path. A swap's selection probability must be unchanged by its proposed exchange, or enter the Hastings ratio. No analytic “difficulty score” is proven to allocate the needed work efficiently.

This route targets global communication and costs additional rows. The proposed collapsed sweep directly removes the relevant covariance conditioning with no replica rows and no new reference endpoint propriety assumption. It should therefore be tested first; a negative collapsed-MH result would still leave genuinely global or likelihood-tempered exploration open.

## What would distinguish the next experiment

Use the same declared target, warmup lineage and 5,000 retained sweeps on both models; preserve the baseline fixed/global schedule. Compare covariance collapse, local surrogate-force dynamics, and their combination against the relevant unchanged controls so a result can be attributed to a job. Charge the complete prefix per method and shared prefixes only once in the research ledger. Do not extend until an arbitrary diagnostic threshold passes.

Before any paid run, verify the marginal t ratio against IW-normalizer algebra, a consequential known-target marginal transition, post-collapse covariance restoration, absence of old-covariance proposal dependence, and crossed cache/row accounting. These are prospective checks, not tests performed in this note. Then report all six diagnostic families, minimum ESS and maximum Rhat, total and production site/observation rows, same-site grouping, actual local/global movement and wall time. Neither a better fit score nor higher acceptance selects the winner. The requested outcome is improved joint exploration per true likelihood row, and no reviewed paper or algebraic identity establishes that outcome without the experiment.
