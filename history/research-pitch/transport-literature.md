# Conditional transport and surrogate-force proposals: research pitch

Primary-source search refreshed **10 September 2026**. Research only: no sampler edits, new likelihood evaluations or benchmark runs.

**Recommendation:** first discriminate the *proposal dynamics* using one surrogate-force trajectory under the existing factorwise fit, with a single exact endpoint correction. A small nonlinear conditional transport is the more ambitious second direction, but the repository already has substantial negative evidence against learning moving conditional geometry from pooled histories. Neither direction is established to fix LNR. Do not add delayed rejection or a full global flow before identifying which job earns its extra true rows.

## What the evidence actually leaves open

The [fresh N100 GP policy](../../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/candidate-replication-study/RESULTS.md) gave LNR minimum ESS 28.18 / 6.56; the [historical-warmup GP policy](../../output/lmm-refinement-study/surrogate-integration/population-surrogate-prototype/common-warmup-study/RESULTS.md) gave 18.36 / 22.44. Limiters include both individual shift coordinates and coherent raw cloud variance/correlation. The no-GP manual references reached 37.21 / 68.35. Those are complete-policy comparisons, not an isolated causal estimate of GP harm.

Three distinctions matter:

- Four cheap Student-pCN MH steps refresh random directions repeatedly. They can remain diffusive or remain at the incumbent; they are not a momentum trajectory or an invertible curved-coordinate proposal. Increasing GP capacity improved held-out LNR differences but worsened limiting retained ESS. Neither value fit nor accepted squared movement is a sufficient decision rule.
- Affine calibration B/C already learned a normalized Student reference in live conditional coordinates and failed to improve LNR. The covariance HMC metric experiment changed a constant metric, not local nonlinear dynamics; cheap integration acceptance was already about .993 while the true residual limited the proposal. See [refinement evidence](../EXPERIMENTS_REFINEMENT.md).
- A [previous synthetic stress](../../.agents/skills/black-box-hierarchical-sampler/references/evidence-ledger.md) tested a hierarchy-conditioned triangular map on a moving Gaussian ridge: 44-dimensional context compressed to eight coordinates, then context-by-coordinate interactions. Even its central held context had unusable corrected overlap. This is not a new “try any flow” opportunity. Conversely, retrospective quadratic refitting beat a 32-RBF residual at all 88 factor/seed fits; the existing evidence does not establish that nonlinear representation is necessary.

## Strongest relevant primary sources

Costs below distinguish the paper's actual oracle and optimized metric from an adaptation to our graph. One *endpoint* means one new likelihood row at each affected factor, not one observation or one entire dataset evaluation.

| Source | Actual oracle and target guarantee | Cost, batching and relevance |
|---|---|---|
| [Nabergoj & Štrumbelj, 2025 preprint: factorized flow preconditioning](https://arxiv.org/html/2511.02345v1) | Learns an affine part and conditional nonlinear part from MCMC states. Fixed invertible preconditioning preserves the target. Their experiments use HMC, hence true target gradients, with 20 leapfrog steps. | Studies tail fidelity, KSD and ESS on hierarchical funnels. Training reuses states, but all HMC construction/gradient calls remain. Their five 1,000-step warmup cycles are not free. Supports small conditional maps; does not establish our value-only efficiency. Marginal Gaussianity and their heuristic threshold do not certify a Gaussian joint or conditional. |
| [Magrini & Sambridge, 2026: transport-map MH](https://academic.oup.com/gji/article/245/1/ggag002/8414070) | Preliminary target samples train invertible coupling maps; mapped random-walk proposals need target values and map Jacobians, not true gradients. Fixed-map MH is exact. The authors explicitly leave general adaptive-bias analysis unresolved and describe train-then-freeze. | One target endpoint per proposal; data-driven algebra can be batched. Reports IACT reductions and training break-even on Rosenbrock, earthquake and 4–16D mixtures. These are not moving full-HW conditionals or a same-site row guarantee. Use the fixed-map law, not their unrestricted online adaptation claim. |
| [Modi, Barnett & Carpenter, Bayesian Analysis 2024: delayed-rejection HMC](https://arxiv.org/abs/2110.00610) | Exact delayed-rejection law for volume-preserving involutions; ordinary implementation needs target gradients. Rejected trajectories retry at smaller step sizes. | Optimizes ESS per gradient evaluation on multiscale targets. A second stage needs the reverse first-stage acceptance, hence a “ghost” endpoint density. With cheap forces this generally adds **two true endpoints after the first rejection**, not one free retry; those two can share a follow-up site batch. Their problem is integration stability; it does not resolve inaccurate surrogate potential differences. |
| [Cao, O'Leary-Roseberry & Ghattas, JMLR 2025: DINO geometric MCMC](https://www.jmlr.org/papers/v26/24-0745.html) | Exact delayed-acceptance correction around learned geometric proposals. Training uses forward-model values **and Jacobians**; surrogate gradients/Hessians are then cheap. | Reports effective samples per time and amortization of PDE training. A credible geometry approach, but not an available value-only oracle here. Replacing Jacobians by finite differences costs roughly O(d) true rows per training state; same-site probes can be grouped, but their row bill remains. |
| [Parno & Marzouk, 2018: transport-map MCMC](https://arxiv.org/abs/1412.5492) | Sample-fitted monotone triangular maps, analytic densities/Jacobians, and MH correction; target derivatives are unnecessary for the sample-fitting route. Establishes adaptive ergodicity under its conditions. | Fixed-map random-walk or independent proposals can use one endpoint. Convex map fitting still needs representative, already-paid states. Supports the exact construction below, not a guarantee that more map coefficients overcome bad conditional coverage. |
| [Cabezas & Nemeth, AISTATS 2023: TESS](https://proceedings.mlr.press/v206/cabezas23a.html) | Fixed-map transformed elliptical slice sampling is value-only and target-preserving. Warmup fits forward KL from parallel chain samples, then freezes. **Their proposed reverse-KL initialization also differentiates the transformed target**; that initialization cannot simply be imported as value-only. | Each rejected angle costs another true endpoint; chains can share a site callback but shrinkage becomes ragged. Reports autocorrelation, ESS/time and Stein diagnostics. A sample-only/identity initialization is a different valid implementation. TESS can follow curved geometry, but is not automatically cheaper than one endpoint. |
| [Strathmann et al., NeurIPS 2015: kernel HMC](https://arxiv.org/abs/1506.02564) and [Zhang, Shahbaba & Zhao, surrogate HMC](https://arxiv.org/abs/1506.05555) | Learned surrogate scores/potentials supply forces; exact target Hamiltonian acceptance removes proposal bias. KMC fits scores from samples; potential fitting can use paid values. No true gradient is needed during a fixed-surrogate trajectory. | Several cheap force evaluations, one true final endpoint per trajectory; fitting and originating samples must be charged. Studies mixing and computational efficiency. This is the direct foundation for the first discriminator, distinct from the repository's scalar/covariance-only HMC and Student inner steps. |

Two tempting imports have important boundaries. [NeuTra (2019)](https://arxiv.org/abs/1903.03704) uses variational flow training and true-gradient HMC in transformed coordinates: a learned map does not eliminate those gradients or the target work at every leapfrog point. [Neural Surrogate HMC (2024)](https://arxiv.org/html/2407.20432v1) deliberately uses its surrogate even in final acceptance after millions of solver evaluations; it samples a surrogate model, so its speed-up is not evidence for exact black-box correction here.

## First discriminator: carry momentum through the same cheap geometry

The following is our proposed graph specialization of surrogate-force HMC, not a new theorem claimed by these papers. For one fixed or random coefficient block x, hold hierarchy and graph neighbors h fixed. Write

\[
\eta_f=c_f+D_fx,\quad
\log\pi_h(x)=\ell_h(x)-\tfrac12(x-a)^TP(x-a)+\text{const},
\qquad \ell_h(x)=\sum_{f\in I(x)}\ell_f(\eta_f).
\]

Use the existing frozen factor surrogates s_f and powers b_f, with the **live** Gaussian prior. Let x=m+Bz use the existing live chart, BB^T=Q^{-1}, held constant during this block. Define

\[
\widetilde U_h(z)=\tfrac12(x-a)^TP(x-a)-\sum_f b_f s_f(c_f+D_fx),
\quad
\nabla_z\widetilde U_h=B^T\left[P(x-a)-\sum_fD_f^Tb_f\nabla s_f(\eta_f)\right].
\]

Only derivatives of the fitted Matérn function are required. Its value-trained force can be wrong; this affects efficiency, not the final target law. Draw one Gaussian momentum p, keep it through a fixed leapfrog trajectory, flip momentum and accept once using

\[
\log r=\Delta\ell_h-\tfrac12\Delta[(x-a)^TP(x-a)]-\Delta K(p).
\]

There is **no extra surrogate residual subtraction** in that full Hamiltonian ratio. Equivalently it is minus the cheap Hamiltonian error plus the difference of true-minus-surrogate log likelihood. Each kick and drift is an invertible volume-preserving shear; their symmetric composition with momentum flip is an involution. Thus deterministic cheap forces suffice for exact MH. Ordinary leapfrog does not need the true gradient to preserve the proposal law. Position-dependent trajectory stopping or error-triggered retries would need their own reversible construction.

This isolates one measured possibility: the fit may contain useful curvature that four independent Student steps fail to convert into directed travel. It does **not** repair a surrogate that points to the wrong basin. Longer trajectories can amplify residual error or encounter unseen thin ridges. Small cheap energy error is not evidence of good true endpoints; report cheap energy error and true residual separately.

At C chains, a local block costs at most C rows at each incident factor, in one same-site endpoint callback. With factor observation counts n_f, the full bill is C·|I(x)| site rows and C·sum_f n_f observation rows. Force depth adds cheap GP work, not true rows. Different factor-disjoint levels can share a wave; crossed neighbors must remain held during that wave. A fixed/global block still touches its full incidence set. This preserves the one-endpoint cost boundary but **does not improve batching beyond the existing chain batch by itself**. Speculative multiple endpoints would improve batch width only by paying their additional rows.

The smallest controlled comparison keeps the actual fit, warmup lineage, charts, fixed/global schedule and 20% independent branch fixed; it changes the local branch's dynamics. A shared-prefix comparison must charge its full prefix per method and count only new increments in the research ledger. A fit score or acceptance threshold must not replace the requested 5,000-draw all-family evaluation. Reversal, Gaussian invariance, crossed held-neighbor cache correction and exact row accounting are the required mathematical checks if this pitch is pursued.

## Preferred dynamics refinement: split around the existing Student reference

[Shahbaba, Lan, Johnson & Neal, *Split Hamiltonian Monte Carlo*](https://arxiv.org/abs/1106.5941) supplies the relevant foundation: integrate a Gaussian quadratic Hamiltonian analytically and handle the remainder through symmetric numerical steps. Its logistic-regression examples use actual gradients and optimize computational cost; they do not establish our value-only Student construction. The specialization below is our derivation, combined with the surrogate-force endpoint correction above.

Hold the block context, chart mean m and precision Q=CC^T fixed. Write z=C^T(x-m), q_h(x)=t_nu(m,Q^-1), nu=5. Draw the existing reference auxiliary

\[
\lambda\mid z\sim\operatorname{Gamma}((\nu+d)/2,(\nu+z^Tz)/2),
\qquad r=\sqrt\lambda\,z,
\]

where the second Gamma parameter is the rate. With pi_h(x) proportional to exp(ell_h(x)) g_h(x), the transformed augmented density is

\[
\pi_h(x)\,p_q(\lambda\mid z)\,dx\,d\lambda
=\operatorname{Gamma}(\lambda;\nu/2,\nu/2)\,\phi(r)
\frac{\pi_h(x)}{q_h(x)}\,dr\,d\lambda.
\]

This includes the lambda-dependent coordinate Jacobian. Holding lambda, introduce p~N(0,I), H_0=(r^Tr+p^Tp)/2 and W=ell_h+log g_h-log q_h. The true Hamiltonian is H_0-W. Use symmetric kicks p <- p+(epsilon/2) grad_r W_tilde and exact rotations

\[
(r,p)\longmapsto(r\cos\theta+p\sin\theta,
                 -r\sin\theta+p\cos\theta),
\]

with W_tilde replacing only the true likelihood by the same frozen powered GP. One momentum-flipped trajectory has exact final log acceptance **Delta W - Delta H_0**. The auxiliary Gamma term cancels because lambda stays fixed. This needs one true endpoint at each incident factor; all force evaluations remain cheap, with the same C-chain same-site batching described above. The argument also applies to a correctly derived covariance-collapsed g_h; it does not require g_h itself to be Gaussian.

Disabling the **entire residual kick** recovers the current Student-pCN proposal: a total rotation angle arcsin(s) gives z'=sqrt(1-s^2)z+s p/sqrt(lambda), and H_0 is conserved in exact arithmetic. Setting only the GP gradient to zero is different, since log g_h-log q_h still has a force. This exact special case provides a cleaner numerical control than replacing the robust reference by ordinary Gaussian kinetic dynamics.

Any deterministic kick force gives an invertible volume-preserving translation at fixed r. Thus clipped GP forces, including zero gradient in saturated regions, do not invalidate the endpoint correction. They can still make poor proposals. Small lambda multiplies the x-to-r force by 1/sqrt(lambda), so heavy-tail reference states may remain stiff despite exact harmonic rotation. Fixed or lambda/held-context-dependent substep counts are valid conditional choices; counts or stopping decisions based on the moving r,p need a separate reversibility argument. Stable small-angle arithmetic and reversal tests remain necessary in floating point. No efficiency or LNR improvement has been tested for this split construction.

## More ambitious: learn only a nonlinear conditional residual transport

For the same live chart, consider an invertible small triangular map F with

\[
x=m(h)+B(h)F(r;h),\qquad
q_h(x)=t_5(r)\,|\det B(h)|^{-1}|\det D_rF(r;h)|^{-1}.
\]

A t5-reversible latent step has exact acceptance
\(\Delta\log\pi_h(x)+\Delta\log|\det D_rF|-\Delta\log t_5(r)\);
the held B determinant cancels. Independent latent t draws instead use the full normalized q_h reverse/forward ratio. Both need one true endpoint. A triangular shear or small coupling map has an explicit inverse and determinant; a generic implicit conditional generator without evaluable density does not supply this correction.

The precise proposed difference from the failed synthetic map is **analytic live Gaussian conditioning before learning**, with no PCA compression asked to rediscover moving Gaussian mean/precision. The difference from B/C is state-dependent nonlinear geometry, not another covariance estimate. The identity/affine case must reduce to the existing reference. Fitting from paid *incumbent states* by normalized density loss requires no additional true values; treating rejected proposal pairs as posterior samples would fit the proposal mixture instead. Those pairs can train a likelihood model, but cannot silently become an unweighted target-sample training set.

This addresses a curved individual conditional, if that curvature and its coverage are actually present in learnable data. It does not guarantee coherent population correlation mixing. Even ideal draws from every local conditional can leave a hierarchical Gibbs chain slow. A joint hierarchy/map transport is mathematically possible but changes a different job, touches all incident factors, and reintroduces product residual rejection. Do not claim it follows from successful local mapping.

Likelihood-informed subspaces are useful *proposal coordinates*, not permission to drop the complement. [Cui, Law & Marzouk's exact likelihood-informed MCMC (2016)](https://doi.org/10.1016/j.jcp.2015.10.008) uses posterior-averaged derivative geometry and a Gaussian prior. Our frozen Hessian or surrogate-derived basis can reduce cheap work, but is not a certified LIS. A curved ridge may turn outside a fixed linear span; preserve complement updates and full true correction. Learning a nonlinear map only on a genuinely low-dimensional difficult part has a stronger cost rationale than fitting the complete full-HW joint density, but low-dimensionality remains an empirical hypothesis.

## What not to claim

Do not infer a near-ideal sampler from normalized fit, held-out RMSE, local ESS, low integration error or a Gaussian synthetic success. The desired claim remains all six families at 5,000 retained sweeps, total true site/observation rows including construction, and actual same-site grouping on both models. The immediate pitch is a single mechanism discriminator; it is not a new implementation, a promised convergence fix, or a reason to promote the unsuccessful GP composition.
