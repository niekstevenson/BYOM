# Improving LNR: remove covariance conditioning and change local dynamics

10 September 2026. Research and proposal, not a new sampler result. This investigation used existing code, saved draws, likelihood caches and current primary literature. It made **zero new black-box likelihood evaluations** and changed no sampler implementation.

## Recommendation

The most promising next direction is **a covariance-collapsed local update, paired with a surrogate-force trajectory that pays for one true endpoint**. Test the two changes separately and together. They address different limitations: conditioning on an uncertain covariance can impede movement of the local cloud; several short, randomly directed surrogate steps can fail to exploit curved local geometry.

This recommendation has a stronger likelihood-cost rationale than immediately adding replicas, particles, extra global passes or a larger neural map. Both proposed changes can replace the existing local proposal without adding true endpoints per sweep. Neither is established to improve LNR. Their value is that they target plausible, distinct bottlenecks with a clean experiment and an exact target law.

An earlier note already derived the collapsed conditional, but ranked it lower because it removes independence between levels of a random-effect term. That ranking gave too much weight to cross-site parallelism. Sequential levels still permit all chains' candidates for **one site** in the same callback. The distinction matters for this project's objectives. This is a reconsideration of an untested derivation, not a newly discovered theorem.

Keep the current independent chart jumps and the best common scalar/covariance transport schedule as controls. First improve what one local endpoint accomplishes. Only then test whether a stronger local update allows some paid global work to be removed. If the combination still leaves separate joint regimes, coupling tempering is the next targeted escalation; a generic larger flow is a less convincing first investment.

## What the experiments establish

The audited current LNR target has 19 sites, 13 unconstrained local coordinates, 15,818 trial observations and the full Huang–Wand prior. All results below use four chains and 5,000 retained sweeps, except the full-framework comparison, which saves 5,000 draws from 10,000 underlying transitions. ESS is the minimum rank bulk ESS across all declared diagnostic families; Rhat is the maximum rank-normalized split Rhat.

| LNR method | Seeds | Minimum ESS | Maximum Rhat | Total site likelihood rows |
|---|---|---:|---:|---:|
| Strong common baseline: auxiliary scalar slice each sweep, covariance HMC every second sweep | 20260905 / 20260906 | 37.21 / 68.35 | 1.0985 / 1.0564 | 2,609,764 / 2,609,764 |
| Same historical configuration, independent jumps reduced from 20% to 5% during retention | 20260905 / 20260906 | 15.77 / 19.16 | 1.1791 / 1.1598 | 2,609,764 / 2,609,764 |
| Local-only GP composition, original paired exploratory result | 20260905 | 71.21 | 1.0627 | 2,588,035 |
| Fresh local-only GP, population N100 plus 1,000 guided warmup sweeps | 20260905 / 20260906 | 28.18 / 6.56 | 1.1086 / 1.6483 | 2,584,721 / 2,650,843 |
| Fresh local-only GP, historical 6,000-sweep warmup policy | 20260905 / 20260906 | 18.36 / 22.44 | 1.1660 / 1.1372 | 2,567,326 / 2,566,743 |
| Full framework on the current target | Existing continuation | 22.61 | 1.1243 | 9,253,345 |

The baseline's LNR bill is 2,172,697,208 pointwise observation evaluations per seed. Of its 2,609,764 site rows, 1,330,000 are retained sampling and 1,279,764 are construction/warmup. Its 646,038 callbacks average 4.039645 rows, with 100% of rows in same-site batches larger than one. The corresponding DDM25 baseline reaches ESS 297.70 / 347.15 and Rhat 1.0293 / 1.0149, at 3,412,900 site rows and 682,580,000 observation evaluations per seed. LNR remains the limiting problem; the baseline itself does not meet the all-family development goals.

The 71.21 result is not a replicated improvement. Fresh implementations of that policy, including the longer common warmup, did not reproduce it. Conversely, historical no-GP baselines and fresh GP runs are not exact-source paired controls. Their differences cannot all be attributed causally to GP use. The stronger historical baseline remains the empirical reference, not proof of a particular isolated mechanism's superiority.

The full-framework run spent 6,936,026 of its 8,447,134 production site rows in global scale brackets: **82.1%**. Its mean same-site batch was 3.192 rows, with 91.25% of rows in batches larger than one. The recent common-warmup GP study averaged 3.964 rows per callback with 99.98% grouped. More framework machinery did not buy enough mixing to compensate for its larger row bill. That result identifies global work as a cost problem in that pipeline; it does not isolate a failure of every local GP kernel.

Detailed configurations, source hashes, stage costs, grouping and diagnostics are recorded in [the evidence audit](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/research-pitch/evidence-audit.md) and [machine-readable inventory](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/research-pitch/evidence-ledger.json). The inventory has overlapping checkpoint lineages and must not be summed as a unique research bill. The prior integration study's separately deduplicated scope is documented in [its final evidence report](/Users/nstevenson/Documents/2026/AmortizedHierarchical/output/lmm-refinement-study/surrogate-integration/final-evidence/integration-evidence.md).

### What has helped, and what has not

The 20% independent four-chart proposals perform a different job from local pCN. They can relocate within the represented likelihood geometry instead of taking another correlated local step. The 5% experiment worsened LNR on both tested seeds and also reduced DDM ESS. This does not prove that 20% is optimal; it argues against removing that escape route while introducing another local mechanism.

The auxiliary scalar transport plus alternate-sweep covariance HMC is the strongest replicated common configuration. More covariance scans, more automatic retained HMC work, and several adaptive allocation policies did not deliver a stronger LNR result. These are findings about their tested geometry and warmup, not a theorem that additional global movement cannot help.

Larger surrogate capacity was not the missing ingredient in the tested composition. Increasing training/centers from 512/64 to 2,048/256 improved held-out LNR prediction at every site, yet the corresponding paired full-GP run fell to ESS 18.82. In another paired comparison, GP composition increased aggregate local squared movement by about 32.5%, fixed-block movement by 74.1% and scalar movement by 112%, while limiting ESS deteriorated. Fit error, acceptance and aggregate displacement do not measure traversal of the slow posterior features.

The GP fixed-block route also harmed DDM: fixed-block displacement fell about 64%, with true-minus-surrogate difference error dominated by two factors. Product likelihood errors can make a coherent all-site proposal poor even when many individual fits are adequate. The proposed first change therefore targets local blocks; it does not assume that replacing every global proposal with a sum of surrogates will help.

Affine reference calibration and a hierarchy-conditioned triangular-map stress also have negative predecessors. Learning moving conditional geometry is difficult. Calling the next mechanism a flow or adding more components does not distinguish it from those experiments. [The transport literature audit](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/research-pitch/transport-literature.md) records those boundaries.

## Diagnosis: more than one form of slow mixing

### Local shape really is nonlinear

For illustration, a winning lognormal racer contributes, for positive elapsed time,

\[
t=RT-e^h,\quad \sigma=e^s,\quad z=(\log t-m)/\sigma,
\qquad a=-\log t-s-z^2/2-\log(2\pi)/2.
\]

Holding z fixed produces the curved compensation

\[
m=\log(RT-e^h)-z e^s,\qquad
\frac{\partial\log t}{\partial h}=-\frac{e^h}{t}.
\]

The full race likelihood also includes losing-racer survival factors. This calculation explains a source of curvature; it is not a complete likelihood reduction or a proposed hardcoded LNR transformation.

For a model/contaminant mixture with log likelihood \(\ell=\log[(1-\epsilon)e^a+\epsilon c]\), let w denote the model responsibility. Where derivatives exist,

\[
\nabla\ell=w\nabla a,\qquad
\nabla^2\ell=w\nabla^2a+w(1-w)\nabla a\nabla a^T.
\]

Mixture transitions change curvature, and contaminant-dominated regions can have weak derivatives. A single affine reference is therefore not automatically close to ideal. However, observed curvature does not prove that a learned nonlinear map will be better than a well-chosen local kernel.

### A distinct regime can affect the whole hierarchy

One corrected N100 run kept a chain in a separate observed nondecision-time region at one participant. Its site log likelihood was about 22 units lower, and its population scales inflated along related coordinates. The fresh GP seed06 has a similar last-1,000-draw site gap of 23.15. This is compatible with local state and covariance reinforcing one another. It does not establish the posterior mass of either region, a disconnected mode, or whether initialization or later warmup entered it.

The saved references covered the main observed region, and local aggregate movement was not generally microscopic. This explains why simply increasing pCN scale, counting accepted moves or fitting the main region more accurately might miss the problem. [The saved-regime diagnosis](/Users/nstevenson/Documents/2026/AmortizedHierarchical/output/lmm-refinement-study/surrogate-integration/population-numerical-fix-diagnosis/DIAGNOSIS.md) separates this from the repaired floating-point support issue.

### Escaping that regime would still not solve everything

This investigation additionally compared cached likelihoods and local-cloud statistics across six saved trajectories. Most have similar total likelihood levels and no gross contaminant-only state. The common-warmup GP seed05 nevertheless has substantial chain separation in a local-cloud variance; common-warmup seed06 has much more similar likelihood and that variance across chains, yet its minimum ESS is only 22.44. The limiting feature can change.

Thus a single bad initialization story is insufficient, and a single-coordinate repair is inappropriate. There is evidence consistent with both conditional motion and hierarchical coupling problems. Cached traces cannot tell whether an ideal draw from each local conditional would already solve the latter. [Cached measurements and scope](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/research-pitch/cached-features.json).

This distinction is reflected in current theory: Metropolis-within-Gibbs performance depends both on the corresponding ideal Gibbs sampler and on how well its component kernels traverse their conditionals. The dimension-free regimes in Ascolani, Roberts and Zanella require assumptions; they are not a convergence guarantee for this small, nonlinear LNR example. [2026 revision of the primary paper](https://arxiv.org/abs/2403.09416).

### Why the old standard MCMC success is not a direct control

The older successful LNR used a different likelihood: a very small density floor, including a lower shift restriction, rather than the current 1% uniform RT-and-choice contaminant with no such lower cutoff. The floor's log density was about -23.03; the current contaminant term is about -5.52. Older results also used longer retained horizons. That changes the posterior landscape and the question being answered. Returning to that likelihood would change the declared model; it would not demonstrate a sampler improvement. The full-framework current-target comparison above is the more relevant, though still structurally different, reference.

## Proposal 1: integrate out covariance during local movement

For one random-effect term with n zero-mean d-dimensional deviations \(b_1,\ldots,b_n\), the HW representation is

\[
a_j\sim IG(1/2,A_j^{-2}),\qquad
\Sigma\mid a\sim IW_d(\nu+d-1,\Psi_0),\qquad
\Psi_0=2\nu\,\mathrm{diag}(a_j^{-1}).
\]

These are the existing full-HW variables, not a diagonal or low-rank replacement. [Huang & Wand (2013)](https://www.matt-p-wand.net/publicns/Huang13.pdf).

Holding the other deviations, fixed coefficients, graph neighbors and a, define

\[
S_{-i}=\Psi_0+\sum_{j\ne i}b_jb_j^T,\qquad k=\nu+n-1.
\]

Direct Gaussian/inverse-Wishart integration gives

\[
b_i\mid b_{-i},a\sim t_k(0,S_{-i}/k),
\]

so the collapsed local posterior is

\[
\pi_i^{\mathrm{col}}(b_i)\propto
\prod_{f\in I(i)}L_f(c_f+D_fb_i)
\left(1+b_i^TS_{-i}^{-1}b_i\right)^{-(k+d)/2}.
\]

For n=19 and the configured \(\nu=2\), the prior-predictive degrees of freedom are **20**. This must not be confused with the proposal's deliberately robust t5 reference. The true prior factor is fixed by HW, not an efficiency tuning parameter.

The analytic part has gradient

\[
\nabla_{b_i}\log p(b_i\mid b_{-i},a)
=-\frac{k+d}{1+b_i^TS_{-i}^{-1}b_i}S_{-i}^{-1}b_i.
\]

It therefore supports either ordinary MH or cheap surrogate-force proposals without likelihood derivatives. For a normalized proposal q, the endpoint correction includes the exact collapsed prior ratio and the forward/reverse q ratio. A proposal reversible for this exact t prior would need only the likelihood ratio, but abandoning the fitted likelihood geometry is not necessary.

The potential benefit is specific: a local move integrates over covariance uncertainty instead of conditioning on one covariance draw shaped partly by its own current value. It also removes that covariance from the local proposal's changing environment. This can weaken a self-reinforcing local/covariance dependence. It does not integrate out the other local states, the fixed effects or HW auxiliaries, and it need not repair a curved or multimodal local likelihood. There is no general dominance claim for the resulting approximate-within-Gibbs MH kernel.

### The valid ordering is part of the algorithm

The current implementation treats HW auxiliaries as transient. A valid complete update can retain that design:

1. Draw a from its exact conditional given the current covariance.
2. Hold a and the other graph terms fixed; update this term's levels sequentially under their collapsed conditionals.
3. Draw \(\Sigma\mid B,a\sim IW_d(\nu+d-1+n,\Psi_0+\sum_i b_ib_i^T)\).
4. Resume covariance-dependent fixed/effect shifts and scalar/HMC transports. The auxiliary may be discarded.

The collapsed sweep preserves the covariance-marginal conditional distribution of B. The final exact covariance draw restores the joint distribution. It is required after the collapsed block even when proposals reject. Recording or using the stale covariance in intervening target-dependent operations would break this argument.

**The collapsed proposal/reference must also ignore the old covariance.** A Gaussian chart derived from \(S_{-i}\) and the frozen likelihood fit is legitimate. For the simplest reuse of the chart machinery, use mean zero and precision \(kS_{-i}^{-1}\), the inverse predictive-t scale, as proposal geometry only. Reusing a chart conditional on the retained old \(\Sigma\), then merely substituting a t density into acceptance, is not justified. Both the 80% local and 20% independent branches must use the collapsed-prior correction and held references. Step 3 must use the already-held a, not call an auxiliary-first routine that silently resamples it. Alternatively, a separate proposal covariance could be drawn using only the held leave-one-out state, but that adds algebra and is not the first implementation choice. These are precisely the types of ordering/dependence issues covered by [van Dyk & Park (2008)](https://www.ma.imperial.ac.uk/~dvandyk/Research/08-jasa-pcg.pdf) and [van Dyk & Jiao (2015)](https://arxiv.org/abs/1309.3217).

### Cost and crossed effects

Each level proposal scores only its incident factors, exactly as now. Collapsing couples all levels through the scatter matrix, so stale parallel level updates are invalid. Nevertheless, C chains can each propose at a level and send their C endpoints together to each incident factor. Same-site batching survives; cross-site concurrency is reduced. Algebraic scatter updates and covariance draws use zero true likelihood rows.

For ordinary crossed terms, update A's levels sequentially while B is held, then B's while A is held. This adds no incidence passes to the existing local A/B updates. It does require scatter/cache integrity and a redraw of the relevant covariance before any dependent move. Mathematical generality across the graph does not establish crossed-DDM performance; that remains a validation experiment.

## Proposal 2: use the surrogate for a sustained local trajectory

The tested GP composition makes four cheap Student-pCN MH moves before an exact endpoint correction. The proposed change carries **one momentum** through the cheap geometry instead. This can turn directional derivative information from the fitted function into longer, curved travel. It changes the dynamics, not the amount of true likelihood information available to the fit.

Surrogate-force HMC has established foundations: a surrogate can supply forces while the true Hamiltonian supplies the final MH correction. The paper demonstrations support the construction, not an LNR row-efficiency prediction. [Zhang, Shahbaba & Zhao](https://arxiv.org/abs/1506.05555), [Strathmann et al.](https://arxiv.org/abs/1506.02564).

For either the ordinary or collapsed local conditional, write \(\log\pi_c(x)=\ell_c(x)+\log g_c(x)+\mathrm{const}\), where c is the held complement. Use the same fitted factor functions \(s_f\) to define

\[
\widetilde U_c(x)=-\log g_c(x)-\sum_{f\in I(x)}\beta_f s_f(c_f+D_fx).
\]

Here \(g_c\) is the exact Gaussian prior in the ordinary arm and the exact predictive t prior in the collapsed arm. Use a constant affine chart/metric derived only from c for the entire trajectory. The Matérn model is differentiable before clipping; its clipped version admits a deterministic piecewise force. No true likelihood gradient or finite-difference stencil is required.

Draw Gaussian momentum, run a symmetric sequence of kick/drift steps, flip momentum and score one true endpoint. Accept using

\[
\log r=\ell_c(y)-\ell_c(x)+\log g_c(y)-\log g_c(x)-[K(p')-K(p)].
\]

There is **no second subtraction of the surrogate likelihood** in this full Hamiltonian ratio. A kick is a momentum shear and a drift is a position shear; both preserve volume. With a fixed force, metric, step count and symmetric schedule, momentum reversal gives an involution. Thus inaccurate surrogate forces change efficiency, not the invariant target. Force evaluation must remain deterministic during the proposal.

One trajectory needs at most C new rows at each incident factor for C chains. Increasing its number of cheap force evaluations adds no true rows. Same-site batch width remains approximately C; this method does not by itself create broader batches. The existing independent branch can remain, with its own exact proposal correction.

Important failure modes remain. A clipped fit can exert no likelihood force in its saturated region. An inaccurate fit can direct a trajectory into the wrong region; a long path can amplify true endpoint error. Stable integration on the cheap potential is insufficient. Position-dependent stopping, cheap NUTS selection or retrying until acceptance cannot simply be combined with this endpoint formula without their own reversible construction. First test predetermined path laws, then introduce mathematically valid adaptive choices.

### Preferred construction: extend the existing Student-pCN kernel

There is a more economical implementation than replacing the Student proposal with an unrelated Gaussian HMC proposal. Keep its existing auxiliary variable and integrate the simple reference motion exactly. This makes the present local kernel a precise special case of the new trajectory.

Let \(x=m+Bz\) use the held chart and \(q_x(x)\) be its normalized t5 reference. Write v=5 to distinguish the proposal degrees of freedom from HW's nu and the collapsed prior's k. Student-pCN already uses

\[
\lambda\mid z\sim\mathrm{Gamma}\left((v+d)/2,(v+z^Tz)/2\right),
\]

with the second argument a rate. Draw this auxiliary, then hold it and set \(r=\sqrt\lambda z\). The Gaussian scale-mixture identity gives, including the coordinate Jacobians,

\[
\pi_x(x)p_q(\lambda\mid z)\,dx\,d\lambda
\propto p_q(\lambda)\phi(r)\exp\{R(x)\}\,dr\,d\lambda,
\qquad R(x)=\ell_c(x)+\log g_c(x)-\log q_x(x).
\]

At fixed lambda, use the Hamiltonian \(H=H_0-R\), where \(H_0=(\|r\|^2+\|p\|^2)/2\). Replace R by its surrogate version only for the forces. Alternate symmetric residual kicks with exact harmonic rotations,

\[
p\leftarrow p+\tfrac{h}{2}\nabla_r\widetilde R(r),\qquad
(r,p)\leftarrow(\cos h\,r+\sin h\,p,-\sin h\,r+\cos h\,p),
\]

followed by the matching half kick. These are reversible, volume-preserving maps. The correct final log acceptance for this **augmented** construction is

\[
\log r_{\rm MH}=\Delta\ell_c+\Delta\log g_c-\Delta\log q_x-\Delta H_0.
\]

The reference term appears because of the Student augmentation; it must not be confused with the unaugmented Hamiltonian formula above. This is our specialization of exact quadratic splitting to the existing Student reference, using surrogate rather than true residual forces. The primary split-HMC work establishes the Gaussian-plus-residual construction, with true residual gradient evaluations in its examples; it does not itself establish this LNR improvement. [Shahbaba, Lan, Johnson & Neal, Split HMC](https://arxiv.org/abs/1106.5941).

**Disabling residual kicks recovers Student-pCN**, with its original nontrivial MH correction: over total angle T, \(z'=\cos T\,z+\sin T\,p/\sqrt\lambda\). Taking \(\sin T\) equal to the current pCN scale reproduces the proposal law. Only when the true residual R is constant is acceptance automatically one. Bitwise parity would require reusing the original coefficients and random-number ordering rather than recomputing them through trigonometric identities.

This is the preferred H/CH construction: preserve the robust reference, solve its motion exactly, and add cheap forces for the departure from it. It offers a coherent way for complexity to vanish, although an effective automatic rule for disabling it is still untested. Small lambda can amplify residual forces by \(1/\sqrt\lambda\); exact reference integration does not remove all stiffness. Avoid truncating lambda to hide that problem. Step-size/work choices must preserve the augmented law, and actual DDM performance still needs measurement. The same construction is valid when the **target** prior is collapsed t20, because q remains only a proposal reference.

## What the targeted literature search changes

The search included recent hierarchical, factor-graph, particle, surrogate, transport and tempering work. The useful question is which part can be transferred under a value-only oracle and exact correction.

| Direction and primary source | Oracle and target guarantee | True-query and batching boundary; priority here |
|---|---|---|
| Partial collapse: van Dyk–Park; van Dyk–Jiao, linked above | Analytic marginalization plus exact conditional or correctly ordered MH updates | Our HW marginalization is analytic; one incident endpoint per local proposal. Highest-priority coupling test. Literature does not promise improvement for any chosen MH kernel. |
| Surrogate-force HMC: Zhang et al.; Strathmann et al., linked above | Learned potential/score; fixed reversible proposal, exact true endpoint Hamiltonian correction | Paid construction samples remain charged. Many cheap forces, one true endpoint, C-chain same-site batching. Highest-priority dynamics test. |
| [Nabergoj & Štrumbelj, 2025](https://arxiv.org/html/2511.02345v1) | Affine plus conditional nonlinear flow; experiments use true-gradient HMC | Supports learning only the nonlinear remainder. Their gradient calls and repeated warmup cycles are not free here. Gaussianity heuristics are not a promotion criterion. |
| [Magrini & Sambridge, 2026](https://academic.oup.com/gji/article/245/1/ggag002/8414070), [Parno & Marzouk, 2018](https://arxiv.org/abs/1412.5492) | Invertible sample-fitted maps and Jacobians; fixed-map MH can use values only | One endpoint, but representative training states must be paid. Retained arbitrary refitting needs justification. A small residual map is a reserve option after negative earlier conditional-map tests. |
| [Cabezas & Nemeth, TESS, 2023](https://proceedings.mlr.press/v206/cabezas23a.html) | Fixed transformed slice kernel is value-only; proposed reverse-KL initialization differentiates the target | Each rejected slice angle costs another endpoint; across-chain batching becomes ragged. Useful geometry, not automatically fewer rows. |
| [Modi, Barnett & Carpenter, delayed-rejection HMC, 2024](https://arxiv.org/abs/2110.00610) | Exact delayed rejection; usual trajectories require gradients | A retry generally requires a reverse ghost endpoint as well as its candidate. With cheap forces those are still true queries, though follow-up endpoints can batch. Current evidence points beyond numerical integration error. |
| [Gunawan et al., PMwG/tempered SMC, 2020](https://arxiv.org/abs/1806.10089); [Kuhne et al., tutorial, published 2025](https://link.springer.com/article/10.3758/s13428-025-02866-1) | Value-based particle augmentation; correctly constructed PMwG preserves the selected-state posterior at finite particle count | M local candidates cost roughly C(M-1) new rows per incident factor when incumbents are cached, with excellent same-site grouping. Worth revisiting for missing-mode coverage, but extra candidates from a poor proposal do not fix that proposal. |
| [Kuntz, Crucinio & Johansen, DaC-SMC theory](https://arxiv.org/abs/2110.15782) | Factorized targets and importance/resampling operations; LLN/CLT and unnormalized-estimator results under assumptions | Recombination can reuse local likelihoods, but construction and mutation still cost rows. Finite normalized particles are not exact independent posterior draws. A promising broader architecture, not the smallest current coupling experiment. |

For nonlinear maps, the materially different version would apply exact live conditional Gaussian geometry first, then learn a small nonlinear residual. It must not ask a compressed context to relearn covariance/mean changes. Rejected proposal pairs are useful likelihood-regression data; they are not unweighted posterior samples for density-map fitting. A full learned joint map risks poor coverage and cumulative correction error. Neither a flow nor a low-rank covariance prior should replace full HW silently.

For tempering, the particularly relevant reserve is to temper **hierarchy coupling** while keeping expensive site likelihoods at full power. Whole-state replica swaps then cancel likelihood terms and use analytic prior/reference ratios. Hot-state mutation still costs real rows. Such a ladder targets hierarchy-induced barriers, not barriers intrinsic to an individual likelihood. Exact augmented targets, proper references, normalizers, conditional updates and replica identities must be specified; free swaps do not make replica sampling free. [Detailed coupling and tempering analysis](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/research-pitch/coupling-literature.md).

## Adaptive budget: what can change during retention

There is no need to freeze every scheduling choice. For a block x and held complement c, a mixture

\[
P_c=(1-p(c))K_{0,c}+p(c)K_{1,c}
\]

preserves the conditional target when both component kernels do. A path length or cheap-work budget drawn before the proposal from a distribution depending only on c can likewise vary each retained sweep, provided each resulting proposal has its valid correction. A fixed rule may respond continually; it need not become a constant after warmup.

The boundary depends on the update. Sigma is held for an ordinary local update but is integrated out and refreshed in the collapsed block: old Sigma is not an admissible held-complement scheduling input there. If one alternates ordinary and collapsed local updates, treat the entire collapsed-local-plus-covariance-refresh operation as a kernel on the joint block. An ordinary covariance-conditioned update can be the other component, but mixing weights must be held for that whole block, or additionally corrected.

The Student split provides another legitimate live input: its newly drawn lambda is an explicit augmented-target coordinate held during the trajectory. Substep size or count may depend on lambda and the other held geometry, with the same choice in reverse. Small lambda can therefore receive finer cheap integration without truncating the auxiliary or paying extra true endpoints. This is a concrete route to adaptive cheap work during retention; the efficient substep rule still requires testing. Recomputing the rule from the evolving trajectory is a different construction.

Current active-state likelihood, observed movement, recent acceptance and running ESS are not automatically valid scheduling inputs. Nor does an uncorrected rule that stops a trajectory when it seems unproductive inherit the fixed-length proof. The existing [conditional scheduling derivation](/Users/nstevenson/Documents/2026/AmortizedHierarchical/output/lmm-refinement-study/surrogate-integration/retained-complement-scheduling.md) gives explicit counterexamples and legal cases, including deterministic iteration clocks with complement-dependent opt-in.

For this first test, hold the paid global schedule fixed and let extra surrogate force depth spend cheap algebra rather than extra likelihood rows. This is experimental isolation, not a permanent warmup-freezing requirement. After evidence that the mechanism helps, compare live complement-based choices against fixed cadences. The rule must predict useful work across both models; legality alone does not make a difficulty proxy useful. Keep all retained iterations, including skipped and rejected moves, in the draw clock.

## The discriminating experiment

Use the same corrected source, the same paid warmup states and fits, the same four chains, and the same seeds across arms. Charge the complete warmup to every method's from-scratch bill. Count a physically shared prefix only once in the separate research-spend ledger. Do not reuse an old posterior fit as free construction.

| Arm | Local conditional | Proposal on the 80% local branch | Question |
|---|---|---|---|
| B | Gaussian, current Sigma held | Current Student-pCN | Fresh exact-source reference |
| C | Covariance integrated out | Student proposal built from held leave-one-out geometry, with exact t-prior correction | Does reducing covariance conditioning help? |
| H | Gaussian, current Sigma held | Surrogate-force trajectory | Does the same fit support better local dynamics? |
| CH | Covariance integrated out | Surrogate-force trajectory with exact analytic t-prior force | Do the two repairs complement one another? |
| G | Gaussian, current Sigma held | Existing four-step cheap GP composition | Same-fit control for the claimed change in dynamics |

All five retain the 20% independent branch and the same fixed/scalar/covariance transport schedule. A collapsed arm necessarily changes its proposal's covariance input as well as the conditional: reusing the old live covariance would be mathematically invalid. Interpret C as a complete collapsed-kernel intervention, not a perfectly isolated prior-ratio substitution.

Run the complete five-arm comparison on LNR and DDM25 with seeds 20260905/20260906 and **5,000 retained sweeps**. Start with the historical 6,000-sweep warmup policy for clean comparison to the strongest reference. The shorter construction policy can be a later separate factor, rather than being changed simultaneously with dynamics and conditioning. Archive selected starts and intermediate warmup states this time so discovery and retained trapping can be distinguished.

The baseline production bill is 3.5 complete unary likelihood passes per sweep: one local, one fixed, one scalar transport and half a covariance-HMC pass. The proposed replacements keep this nominal bill. For LNR that is 266 site rows and 221,452 observation evaluations per retained sweep across four chains; 1,330,000 and 1,107,260,000 respectively over 5,000 sweeps. Cheap trajectory depth does not multiply those figures. Exact identical-endpoint reuse may reduce them slightly and must be instrumented rather than assumed.

Before paid runs, verify only the consequential boundaries: collapsed predictive density and auxiliary ordering on an analytically tractable HW example; trajectory reversal and volume/acceptance accounting; crossed held-neighbor and cache correctness; exact stage row accounting and checkpoint continuation. A generic curved-ridge toy can distinguish the proposals' jobs, but cannot substitute for LNR/DDM results. Tests invoking a black-box callback belong in the query ledger too.

For the preferred split trajectory, include the exact no-kick Student-pCN reduction as the transition check. Keep the same actual fitted functions between G and H; this controls the comparison but does not declare the old 512/64 fit budget optimal. Archive all paid training pairs, and report saturation, cheap integration error and true residual error separately. These identify a failed implementation or fitting regime without becoming arbitrary gates that terminate a method before its declared evaluation.

Complete the declared horizon; do not eliminate an arm because of fitted RMSE, cheap energy error, ESJD, acceptance or a short-run diagnostic threshold. Report every diagnostic family, including native hierarchy, reporting covariance, raw local-cloud statistics, conditional population means, density and individual locals. Include total site/observation rows, warmup/production split, mean same-site batch, fraction grouped, callbacks and timing. The established Rhat <1.05 and ESS >100 goals are reporting criteria, not early rejection gates. Under serious chain separation, ESS per row is descriptive and must not be advertised as stationary efficiency.

Use paired results to select what deserves a fresh independent-seed replication, then validate the surviving generic mechanism on crossed DDM. A worthwhile LNR improvement can tolerate some loss in DDM's stronger ESS; display that tradeoff rather than imposing a hidden no-regression rule. Remove mechanisms that add no demonstrated value instead of retaining all five arms as permanent options.

### What would change the recommendation

- If C helps while H does not, keep collapse and avoid promoting the GP trajectory. The hierarchy conditional was the more productive intervention.
- If H helps while C does not, keep the one-endpoint trajectory and restore the simpler Gaussian-conditioned local sweep.
- If CH gives a repeatable gain beyond either alone, the combination earns its small extra algebra and implementation complexity.
- If local movement improves but population/cloud mixing does not, test a coherent coupling repair or coupling-tempered replica mechanism. Do not merely lengthen local paths.
- If persistent local regimes remain and independent proposals rarely connect them, investigate paid mode discovery or a normalized nonlinear proposal with demonstrated coverage. More covariance scans will not manufacture missing local support.
- If none helps at 5,000 sweeps, record the negative narrowly. It rejects these kernels and fits under the tested construction, not all surrogate HMC, all collapse or all transport methods.

The current evidence supports a targeted experiment, not a claim that LNR is nearly solved. The concrete opportunity is to remove one avoidable conditioning dependence and use the existing likelihood information for more purposeful motion, while keeping the expensive endpoint budget explicit.
