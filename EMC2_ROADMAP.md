# EMC2–BYOM–AccumulatR architecture roadmap

Date: 2026-09-28. This roadmap records the architecture investigation; its EMC2 and AccumulatR integration remains proposed. BYOM (bring your own model) is the chosen package name; its source directory remains LMM/. Subsequent BYOM-only work added the C++ sampler, native design compiler, staged mapping extension, direct prior draws and restricted population-parameter queries described in [README.md](README.md). EMC2 and AccumulatR implementations have not been changed. Source links below refer to the code inspected during the investigation, including the Python port reference.

## Recommended ownership

Keep three packages. EMC2 depends on BYOM and AccumulatR; neither dependency knows about EMC2, and BYOM does not depend on AccumulatR.

| Responsibility | Owner | Boundary |
|---|---|---|
| Generic model construction, formulas, contrasts, constants, parameter identities, group designs | BYOM | One public constructor for EMC2 and standalone custom models |
| Cognitive model declarations, trial/response conventions and defaults | EMC2 | Supply declarations and prepared row metadata to BYOM |
| Ordinary parameter designs, matrix mapping and generic mapping execution | BYOM | Compile once; preserve coefficient identities, links and operation dependencies |
| Trend specification, trend kernels and behavioral history semantics | EMC2 | Supply native operations and their order to the compiled mapping program |
| Generic numerical links used in both mapping and summaries | BYOM | Small identity/exponential/probit vocabulary, including declared shifts/scales |
| Gaussian mixed-model structure, full Huang–Wand hierarchy, sampling and adaptation | BYOM | Native factor graph plus batched likelihood callback |
| Centered/deviation/standardized posterior views and generic new-level draws | BYOM | Operate on joint draws and compiled Gaussian structure |
| Population parameter moments, variances, covariances and correlations | BYOM | Reuse supported affine/link views of the compiled model |
| Scientific estimands, reporting conditions and cognitive labels/defaults | EMC2/user | Explicit choices passed through BYOM's public query interface |
| Race structure, accumulator parameter sharing/expansion, race likelihood and simulation | AccumulatR | Public natural-parameter schema, prepared data, native evaluation |
| Two-boundary DDM and other non-race likelihoods | Existing EMC2 native providers initially | Same callback contract as the AccumulatR adapter |
| Posterior extraction for cognitive-model users, plotting and predictive orchestration | EMC2 | Consume one public result interface |
| Generic convergence diagnostics | BYOM/public posterior-draw interface | One definition of rank Rhat and ESS, reused by EMC2 |

BYOM owns generic construction and mapping at the package level; its sampling engine consumes the resulting numerical hierarchy and likelihood factors. EMC2 owns cognitive semantics and supplies extensions through the same public interface available to custom-model users. AccumulatR does not acquire hierarchical priors or MCMC state.

A fourth mapping package is unnecessary. BYOM provides ordinary map/link operations and their execution; EMC2 describes how its trend operations are interleaved with them. General likelihood mapping and the restricted analytic moment vocabulary remain distinct capabilities.

## BYOM design construction and EMC2 trends

There are two design layers. The population hierarchy constructs the Gaussian coefficient vector, initially alpha_s = M_s beta + b_s. The observation map then uses those coefficients in trial-specific designs and links. BYOM owns construction of both layers, with explicit covariance blocks across parameter families. EMC2 supplies cognitive parameter definitions, row/accumulator metadata and trend declarations.

Trend parameters are ordinary BYOM parameters. A baseline, trend weight, latent learning rate and initial-value coefficient can each have formulas, group predictors and random effects, including joint covariance. BYOM constructs their designs with the same machinery as other parameters. EMC2 supplies the deterministic operator that consumes their values and trial data.

Construction therefore has a simple order: EMC2 first expands the model and trend declarations into the complete parameter list; BYOM compiles their designs and hierarchy; EMC2 binds its trend operations to the resulting parameter identities; BYOM prepares the executable mapping/evaluator. Keep make_trend() as an EMC2-facing declaration. It must contribute parameters before compilation, rather than add hidden fitted state afterward.

For example, with lambda_s = Phi(alpha_lambda,s), a learning operator may compute Q_(t+1) = Q_t + lambda_s (r_t - Q_t), then v_t = v_0,s + w_s Q_t. Lambda belongs to the generic parameter hierarchy; the Q trajectory is recomputed inside the likelihood for each candidate. During likelihood evaluation the required history is observed; predictive simulation must advance any generated history in the appropriate order. Parameter-dependent trajectories must never be frozen into the sampler's fixed design matrices.

A data-only linear trend can sometimes be folded into ordinary design columns, where this preserves links, coding and interactions. A fitted exponential decay or learning trajectory cannot generally be compiled into a fixed matrix, even if the former has no sequential state.

The current EMC2 phases have materially different meanings:

| Stage | Operation | Example |
|---|---|---|
| premap | Modify coefficient values before ordinary design multiplication | eta_t = a + x_t [b + w exp(-lambda t)] |
| pretransform | Modify mapped predictors before the native link | eta_t = a + x_t b + w exp(-lambda t) |
| posttransform | Modify the linked native parameter | p_t = h(a + x_t b) + w exp(-lambda t) |

Trend parameters needed by an early operation must themselves be mapped/transformed before it runs. A kernel can consume another mapped parameter through par_input. Shared kernels currently execute once at their earliest phase, with later bases reusing that output. Consequently, neither a single final predictor vector nor a universal "map everything, then apply trends" hook preserves EMC2 semantics.

Use a small ordered operation plan: numerical matrix maps, links and provider-defined native operations with named inputs/outputs and declared data/row dependencies. EMC2 declares its phase ordering, trial sequence, accumulator coding and reset rules. Its compiled operator owns the kernel mathematics and evaluation scratch; BYOM executes the plan. Reset scratch per candidate and isolate it across concurrent evaluations. This needs no new symbolic expression language. For a standalone custom likelihood, the ordinary BYOM map/link plan is sufficient unless its provider supplies additional deterministic operations.

Keep the likelihood factor's input as the complete affine coefficient vector it consumes, including every trend coefficient and upstream dependency. If a sampler move preserves that complete vector, it also preserves any deterministic nonlinear mapping downstream, so existing likelihood-free structural moves remain valid. Preserving only an incomplete or parameter-dependent cached predictor does not justify skipping a likelihood evaluation.

Following the user's subsequent decision, BYOM constructs formulas and matrices in C++ as well as executing numerical plans there. Its restricted formula grammar uses declared terms, numerical contrasts and factor level ordering. Supplied matrices remain supported. R serializes declarations and data; arbitrary R expressions and contrast-function names are not evaluated by the native compiler. This is narrower than R's general [model.matrix machinery](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/model.matrix.html) and is documented explicitly.

Analytic population summaries can target ordinary and trend-parameter channels under supported links. As agreed, they do not execute or integrate trend trajectories. The compiled model provides one authoritative parameter/design dictionary for estimation and these restricted summaries.

Sources: [staged pipeline](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:320), [premap coefficient semantics](/Users/nstevenson/Documents/2025/EMC2/src/ParamTable.h:405), [trend-parameter formula example](/Users/nstevenson/Documents/2025/EMC2/tests/testthat/test-trend.R:69), [kernel parameter input](/Users/nstevenson/Documents/2025/EMC2/src/TrendEngine.cpp:501), [shared-kernel execution](/Users/nstevenson/Documents/2025/EMC2/src/TrendEngine.cpp:552), [earliest phase selection](/Users/nstevenson/Documents/2025/EMC2/R/trend.R:539), [delta learning](/Users/nstevenson/Documents/2025/EMC2/src/kernels.h:638).

## What the code already provides

The estimation path is:

1. EMC2 design() resolves formulas, contrasts, constants, defaults, links, bounds, trends and parameter_design.
2. make_emc() prepares data/model components and the group model, then constructs the current PMwG sampler.
3. design_model() expands model rows, builds parameter-specific designs, rounds RTs if requested and compresses observations.
4. Subject splitting produces per-site designs/data.
5. calc_ll_manager() sends a matrix of candidate coefficient vectors for a site to native calc_ll().
6. calc_ll() constructs a parameter pipeline, loops over candidates in C++, maps parameters and calls the model likelihood.

This means the full likelihood evaluation path is already native for supported compiled models. The architectural problem is its lifetime and coupling: setup is rebuilt once per proposal-batch call, and the fitted object also contains the PMwG working state.

Sources: [design specification](/Users/nstevenson/Documents/2025/EMC2/R/design.R:100), [data/design preparation](/Users/nstevenson/Documents/2025/EMC2/R/design.R:690), [model construction](/Users/nstevenson/Documents/2025/EMC2/R/fitting.R:712), [site dispatch](/Users/nstevenson/Documents/2025/EMC2/R/sampling.R:792), [native likelihood entry](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:714).

AccumulatR integration is also already present. EMC2 imports and links to it, has AccumulatR_model(), calls its native likelihood inside the C++ candidate loop, and calls its simulator. The work is to complete and simplify this integration, not build it from nothing.

Sources: [EMC2 adapter](/Users/nstevenson/Documents/2025/EMC2/R/AccumulatR.R:182), [native dispatch](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:742), [AccumulatR public native API](/Users/nstevenson/Documents/2025/AccumulatR/inst/include/AccumulatR/api.hpp:8).

## The initial statistical target

Translate the existing standard hierarchy directly:

\[
\alpha_s=M_s\beta+b_s,\qquad b_s\mid\Sigma\sim N(0,\Sigma),
\]
\[
\beta\sim N(m_0,V_0),\qquad
a_j\sim IG(1/2,A_j^{-2}),\qquad
\Sigma\mid a\sim IW(\nu+d-1,2\nu\,\mathrm{diag}(a^{-1})).
\]

EMC2's standard prior already uses this Huang–Wand auxiliary construction. Translate its actual prior values: EMC2's default A is 0.3, whereas BYOM's default is 1.0. Sharing a prior family is not sufficient to preserve the model.

Preserve the joint covariance across all relevant subject coefficients, including coefficients for different cognitive parameters. Do not independently rebuild one hierarchy per response parameter through BYOM's convenience formula interface. Use its lower-level graph declaration to retain the full covariance and correlated fixed-coefficient prior.

Initially, one site can be one participant, with the evaluator receiving that participant's entire coefficient vector. The evaluator performs the trial-specific mapping internally. Joint models can expose multiple factors sharing that participant block, with explicit coefficient index maps and separate cost attribution.

The current nested front end can remain unchanged. Existing fixed group-design predictors become M_s; scalar group random intercepts can become additional declared terms. There is one important limitation: EMC2's additional group intercept-plus-slopes component currently shares a single scalar variance across all its coefficients. BYOM's ordinary vector random term instead receives a full covariance. That translation would change the prior. Initially support fixed group covariates and scalar random intercepts; reject compound group slope components until an explicit shared-isotropic covariance option is available. A vector of intercept/slope effects per group fits the existing factor incidence; a broader incidence extension is not required for that representation. Do not infer covariance structure from a matching formula string.

Sources for this variance sharing: [component design](/Users/nstevenson/Documents/2025/EMC2/R/group_design.R:397), [one variance per component](/Users/nstevenson/Documents/2025/EMC2/R/variant_standard.R:654), [isotropic precision](/Users/nstevenson/Documents/2025/EMC2/R/variant_standard.R:691).

Do not claim support for all EMC2 variants merely because they fit a similar object interface. SEM, factor/infinite-factor models, alternative scale priors, arbitrary nuisance priors and arbitrary R callbacks are outside the initial target unless deliberately compiled into supported structures.

Sources: [standard prior](/Users/nstevenson/Documents/2025/EMC2/R/variant_standard.R:146), [Huang–Wand generation](/Users/nstevenson/Documents/2025/EMC2/R/variant_standard.R:256), [subject/group designs](/Users/nstevenson/Documents/2025/EMC2/R/group_design.R:78), [BYOM generic declaration](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/factor_graph.py:330).

## Four concrete interfaces

### 1. Compiled mixed model

This is an immutable numerical model, not an R formula object:

- Fixed blocks, their joint Gaussian priors and numerical loadings.
- Random terms, level identities, coefficient identities, loadings and HW priors.
- Factor incidence and the coefficient/predictor slices consumed by each evaluator.
- Stable ordering and names for coefficients, levels, factors and covariance axes.
- The declared support and likelihood configuration.

Keep the factorized representation. Do not build a dense covariance over all participant coefficients. For the first nested integration, a participant's whole trial history may be one factor. Later crossed designs should refine factors only where conditional independence permits it. Sequential trends must not be split into fictitiously independent trials.

BYOM's public constructor compiles directly to this contract. Extract generic formula/design machinery from EMC2 into BYOM and make EMC2 use that constructor. EMC2 supplies model declarations and trend operations; there should be one authoritative design compiler, not a second parser behind an adapter.

### 2. Prepared site evaluator

Extract the existing PipelineContext into three pieces:

- An immutable site program: designs, constants, transformation/trend plans, observations, compressed multiplicities and provider parameter bindings.
- Mutable evaluation scratch: parameter buffers, trend state, temporary likelihood vectors and provider workspaces.
- A batch operation: factor/site identity plus candidate coefficient rows in; one log likelihood per candidate out.

Compile the site program once and reuse it through construction, warm-up and production. Reset trend state between candidates. Allocate separate scratch for concurrent evaluations. Neither the callback nor its cache should inspect hidden mutable sampler state.

Use raw array views and opaque provider contexts at the native boundary. The sampler owns request/result ordering, accepted-state caches and all candidate-row accounting. The provider owns observation computation and can report actual trial/integration work. Optional pointwise likelihood output belongs here for later model checks; it should not force storage of all trial contributions at every MCMC iteration.

Sources: [PipelineContext](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:242), [ParamTable](/Users/nstevenson/Documents/2025/EMC2/src/ParamTable.h:29), [trend state](/Users/nstevenson/Documents/2025/EMC2/src/TrendEngine.h:115), [existing BYOM callback](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/factor_graph.py:127).

### 3. Posterior result, separate from continuation

Persist posterior output independently of algorithm internals:

- Joint chain/iteration IDs and warm-up/retained status.
- Fixed coefficients, random deviations and covariance draws.
- Factor log likelihoods, parameter/level dictionaries and compiled-model metadata.
- Adaptation mode, diagnostics and likelihood costs.

The continuation object additionally contains RNG states, guides, controller memories, caches and the current position. Plots and marginal summaries must not need it.

BYOM already separates many result fields, but its result is not yet a complete reusable reporting specification: it needs generic coefficient/level metadata and an association with the compiled model, not just array shapes and unary conveniences.

Sources: [current result](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/graph_result.py:78), [current unary reconstruction](/Users/nstevenson/Documents/2026/AmortizedHierarchical/LMM/graph_result.py:129), [EMC2 chain-object save/restore](/Users/nstevenson/Documents/2025/EMC2/R/fitting.R:1006).

### 4. Posterior query

BYOM's `draws()` interface selects individual parameters or population means, variances, covariances and correlations on coefficient, linear or natural scales. Links and affine offsets/multipliers are declared once in the model. Prior and posterior objects use the same interface. Population queries reuse distinct numerical design rows; individual queries retain fitted identities.

Reporting formulas retain selected design variables and average omitted condition combinations. Population means, such as `draws(fit, "mean", "natural", ~ A)`, integrate all random-effect populations before averaging; a grouping bar is rejected. Population variance, covariance and correlation are returned separately for every grouping structure and describe variation across a new focal unit's conditional mean after integrating all other random populations. For example, the participant result describes variation in item-marginal participant parameters, not the variation of a finite fitted-item average. An optional bar such as `~ A | participant` selects one grouping result. With nonlinear transformations, group covariances need not add up to the total covariance of a new participant–item pair. Individual formula queries retain fitted grouping identities unless a bar selects a focal key. No query constructs new design rows.

## Population marginal means should be the default

For scientific statements about the population, use population-marginal native-parameter summaries by default. Keep observed-participant summaries available under an explicit name.

The current mapped EMC2 path switches to fitted alpha draws, maps them and computes empirical moments across the observed subjects. It does not integrate the group Gaussian. Its unmapped mu instead averages the fixed mean over group-design rows.

Sources: [selection switches to alpha](/Users/nstevenson/Documents/2025/EMC2/R/objects.R:397), [empirical subject moments](/Users/nstevenson/Documents/2025/EMC2/R/new_map.R:410), [unmapped mean](/Users/nstevenson/Documents/2025/EMC2/R/get_type_objects.R:217).

For a condition x and posterior draw r, the proposed population mean is

\[
M_r(x)=E_b\{h[M(x)\beta_r+Z(x)b]\mid\beta_r,\Sigma_r\}.
\]

Then average M_r(x) using the condition weights implied by the reporting formula over original model rows. Transform and integrate at each condition before averaging on the requested natural scale. Applying the link after averaging predictors generally defines a different quantity.

Population is still relative to a specified covariate distribution. Integrating participant effects does not integrate age or other group predictors automatically; evaluating at mean age also differs from averaging over ages under a nonlinear link. Row weights therefore determine which covariate distribution the reported average represents. Do not inherit the current mapped-summary convention that bins continuous covariates into high/low groups.

This is analytic integration over new Gaussian effects, not analytic integration over the posterior. The retained posterior draws still provide uncertainty in M_r, covariance and correlation. Existing participants instead use their joint posterior effect draws; their data-conditioned distributions are not replaced with the population prior Gaussian.

The term “estimated marginal means” alone does not settle the choice. Conventional EMM workflows often average on the model scale and back-transform afterward; that is not automatically integration over participant heterogeneity. [The emmeans transformation documentation](https://rvlenth.github.io/emmeans/articles/transformations.html) explicitly distinguishes the order of these operations. Its generic bias adjustment is also not a substitute for exact formulas for this model.

### Analytic first and second moments

For each posterior draw, build the jointly Gaussian vector of requested linear predictors:

\[
\eta\mid\Theta_r\sim N(m_r,V_r).
\]

The following formulas are Gaussian identities, derived by exponential tilting or by introducing independent standard-normal variables for the probit links.

Let v_i=V_ii, c=V_ij, a_i=m_i/\sqrt{1+v_i}, and E_i=\exp(m_i+v_i/2).

| Link | Mean | Variance |
|---|---|---|
| Identity | $m_i$ | $v_i$ |
| Exponential | $E_i$ | $E_i^2\,\mathrm{expm1}(v_i)$ |
| Probit | $\Phi(a_i)$ | $\Phi_2(a_i,a_i;v_i/(1+v_i))-\Phi(a_i)^2$ |

Cross moments needed for full covariance are:

\[
\operatorname{Cov}(e^{\eta_i},e^{\eta_j})=E_iE_j\,\mathrm{expm1}(c),
\]

\[
E[\Phi(\eta_i)\Phi(\eta_j)]
=\Phi_2\left(a_i,a_j;\frac{c}{\sqrt{(1+v_i)(1+v_j)}}\right),
\]

\[
\operatorname{Cov}(\eta_i,e^{\eta_j})=cE_j,\qquad
\operatorname{Cov}(\eta_i,\Phi(\eta_j))
=\frac{c}{\sqrt{1+v_j}}\phi(a_j),
\]

\[
E[e^{\eta_i}\Phi(\eta_j)]
=E_i\Phi\left(\frac{m_j+c}{\sqrt{1+v_j}}\right).
\]

Identity/identity covariance is c. Subtract products of means from the raw cross moments; diagonal cases give second moments. Affine shifts/scales of these outputs follow immediately. Correlations follow from each draw's covariance matrix, with zero-variance constants reported as undefined rather than assigned an arbitrary correlation.

Normal CDF evaluation still needs accurate numerical special functions, especially the bivariate CDF. “Analytic” here means no inner simulation over participants; it does not mean every expression uses only elementary arithmetic.

These links match EMC2's current identity/exp/pnorm vocabulary, including exp lower offsets and bounded probit links. [Current transform definition](/Users/nstevenson/Documents/2025/EMC2/R/map.R:180).

### Condition covariance must retain shared effects

For grouping structure g, the reported covariance is

\[
C^{(g)}_{qt}=\operatorname{Cov}_{b_g}\left(
 E_{b_{-g}}[h_q(\eta_q)\mid b_g],
 E_{b_{-g}}[h_t(\eta_t)\mid b_g]\right).
\]

The pair-moment identities use total marginal Gaussian variances, with cross
covariance only from terms belonging to g. For linear parameters this is
\(\sum_{k:\mathrm{group}(k)=g}Z_{qk}\Sigma_kZ_{tk}^{T}\). For exponential
parameters it is \(M_q M_t\operatorname{expm1}(c^{(g)}_{qt})\), where M are the
fully integrated population means. Other random populations are analytically
integrated, not replaced with averages of fitted levels. Conditional-mean group
covariances are generally not additive after a nonlinear transformation.

A weighted condition average has mean w^T M and group variance w^T C^(g) w.
This differs from the variance of a randomly selected condition, which also
includes between-condition differences in means. Contrasts likewise need the
joint covariance, not independent marginal standard deviations.

Each C^(g) is conditional on a population draw. It does not describe posterior
uncertainty in the mean vector M. The posterior mean of a correlation is not
generally the correlation computed from the mean covariance.

### Boundaries of the analytic facility

The first supported class should be affine Gaussian predictors followed by identity, exp or probit, plus affine combinations of the resulting outputs.

These are moments of cognitive parameters. Means of RTs, choice probabilities or other behavioral outcomes additionally involve the DDM/race distribution and observation process; the Gaussian link formulas alone do not compute them.

Treat trend parameters as ordinary requested coordinates; do not run or marginalize over trend histories. This restriction affects summaries, not the likelihood.

A nonlinear coefficient pre_transform, arbitrary Ttransform, logistic/softmax link, or a trend-generated value is not automatically covered. Some derived quantities can be added by explicit formulas: sums of linked parameters are immediate, and exp–probit products have useful moments. But the full variance/covariance of a derived product may need higher cross moments. DDM's min-based start-point-range transformation is beyond the initial restricted recipe.

Reject an unsupported analytic query clearly; do not silently substitute a delta-method approximation or posterior simulation. A separately requested numerical integration method can be added when a concrete estimand needs it.

Bounds also matter. For example, EMC2's DDM uses exp(a) with a native upper bound of 10, narrower bounds on probit Z, and t0 > 0.05. Untruncated Gaussian-plus-link moments do not condition a new participant on these constraints. Whether bounds are genuine population restrictions or numerical safeguards must be settled explicitly. Replacing a bound with a shifted/bounded link changes the declared prior and must not happen silently.

[DDM links, bounds and derived parameters](/Users/nstevenson/Documents/2025/EMC2/R/model_DDM.R:139).

### Finite conditional moments do not guarantee finite posterior averages

Huang–Wand gives heavy-tailed marginal standard deviations. For an exponential link, M_r=\exp(m_r+v_r/2) is finite for a finite draw, but its posterior expectation need not be finite.

A simple scalar example makes the problem concrete. If the observed latent effects and mean are bounded, their Gaussian density decays only polynomially as the population scale tau grows. A half-t prior also has polynomial tails. Finite data can therefore leave a polynomial posterior tail in tau, while the new-participant lognormal mean grows as exp(tau^2/2). Its posterior expectation diverges in this setting. The same lower-bound argument applies broadly when the likelihood is positive on a bounded region of latent effects.

This is not an argument against per-draw analytic moments. It is a reason to return their posterior distribution and use medians/quantiles as the default summary, without promising a finite posterior mean of the population mean. Stable log-scale evaluation avoids overflow but does not cure a nonexistent moment. Changing to a lighter-tailed covariance prior would be a separate modelling choice, outside the initial HW scope.

The heavy-tailed prior property is from [Huang and Wand](https://www.matt-p-wand.net/publicns/Huang13.pdf); the predictive-moment consequence above is a derivation for the stated setting, not a numerical finding from these repositories.

## AccumulatR's required contract

AccumulatR already owns race semantics, parameter lookup/sharing, data preparation, compiled numerical plans and simulation. It supports lognormal, gamma, ex-Gaussian, LBA and RDM leaves; it currently does not replace the two-boundary DDM provider.

It should additionally expose a stable public natural-parameter schema and compiled expansion plan. EMC2 currently reconstructs runtime slots and distribution-specific parameter conventions in its adapter. AccumulatR should own names, domains, slot bindings and sharing; EMC2 chooses statistical links and formulas.

Its current native likelihood accepts one candidate's parameter matrix across trials. It batches trials/numerical lanes internally, while EMC2 loops over candidates. Add a candidate-batch operation against persistent prepared site data. Tile candidates and trials rather than allocate a candidate × trial × accumulator tensor.

Separate immutable model plans and immutable prepared observations from evaluation scratch. The current workspace caches the last data object's observation schedule; switching sites can rebuild it. Workspaces must not be the only place that prepared site data lives.

Sources: [parameter expansion](/Users/nstevenson/Documents/2025/AccumulatR/R/model_definition.R:1386), [data preparation](/Users/nstevenson/Documents/2025/AccumulatR/R/likelihood_param_interface.R:263), [observation schedule cache](/Users/nstevenson/Documents/2025/AccumulatR/src/eval/observation_trial_loop.hpp:566).

There are two immediate source-level integration issues:

- EMC2 asks for make_context(model)$cpp$native, while the inspected AccumulatR returns the external pointer directly in $cpp. Reconcile the supported contract rather than add permanent shape-detection compatibility branches.
- EMC2's choice-accumulator predicate excludes AccumulatR, although row expansion recognizes it. design() uses that predicate when handling accumulator-level trends.

These were found in source, not verified against installed package binaries.

Sources: [EMC2 context request](/Users/nstevenson/Documents/2025/EMC2/R/AccumulatR.R:190), [current context return](/Users/nstevenson/Documents/2025/AccumulatR/R/likelihood_param_interface.R:490), [model-type predicates](/Users/nstevenson/Documents/2025/EMC2/R/model_response.R:20), [trend handling](/Users/nstevenson/Documents/2025/EMC2/R/design.R:206).

## Native execution, numerical semantics and costs

A C++ implementation is not automatically independent of R's runtime. ParamTable contains Rcpp objects, and AccumulatR's public API takes SEXP and allocates protected workspace objects. Current native calls can be used sequentially on the R thread. Their mutexes do not authorize arbitrary background-thread calls. R's API is generally restricted to the main R thread. [Writing R Extensions](https://stat.ethz.ch/CRAN/doc/manuals/r-devel/R-exts.html#The-R-API).

Therefore:

- First establish a serial all-C++ sampling/evaluation path with no R-function calls per proposal.
- Keep the BYOM numerical core free of R objects; use thin Rcpp bindings for construction, interrupts and output.
- For native parallel evaluation, finish the separation into immutable native buffers, independent workspaces and native status returns before adding workers.
- Use explicit native RNG streams and checkpoint their state. Existing AccumulatR simulation uses R's RNG; it needs a separate decision before threaded predictive generation.
- Export narrow, versioned native entry points and array/context contracts; do not expose private sampler classes or rely on dynamic R callbacks.

Preserve the actual mapping order: coefficient pre-transform; constants; premap trends; ordinary design and parameter_design; pretransform trends; links; posttransform trends; bounds; provider conventions. Constants such as -Inf encoding exact zero after exp are not invalid sampled Gaussian coefficients. Compile this order once rather than reproduce it independently in several wrappers.

Sources: [pipeline construction/execution](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:253), [AccumulatR workspace ownership](/Users/nstevenson/Documents/2025/AccumulatR/src/eval/likelihood_context.hpp:38).

Four target/accounting decisions are essential:

1. EMC2 passes min_ll=log(1e-10), and providers can floor impossible or small likelihoods. A corrected sampler then targets that numerical likelihood. Numerical failure, true zero probability and a deliberately declared contamination model must not be conflated. Establish parity under declared current semantics before changing them.
2. RT rounding and lossless observation compression are distinct. Current default preparation can round RTs to 1/60; rounding changes data, compression should not. Preserve the chosen resolution explicitly.
3. Compression multiplicities have one owner. AccumulatR's native API returns compact trial contributions; EMC2 currently weights them. Do not also expand them and count twice.
4. Numerical integration limits/accuracy need provider status. AccumulatR's integrator has tolerances and a work cap but the public likelihood does not expose convergence status. BYOM should distinguish support rejection from numerical evaluation failure and retain the configured oracle accuracy.

Sources: [likelihood floor](/Users/nstevenson/Documents/2025/EMC2/R/sampling.R:810), [RT preparation](/Users/nstevenson/Documents/2025/EMC2/R/design.R:691), [multiplicity application](/Users/nstevenson/Documents/2025/EMC2/src/particle_ll.cpp:784), [integration controls](/Users/nstevenson/Documents/2025/AccumulatR/src/eval/exact_adaptive.hpp:12).

Count requested candidate/site rows, represented observation rows, physical native calls and same-site candidate grouping. Provider-specific work, such as quadrature lanes, is additional instrumentation; compiled plan-size metrics are not measured runtime cost.

For a C++ port, preserve ESS/Rhat per paid likelihood row as the comparison objective. C++ alone primarily changes wall time. Factorized conditional updates have meaningful scaling theory under assumptions on conditional mixing, not a guarantee that any port scales well. [Ascolani, Roberts and Zanella](https://arxiv.org/abs/2403.09416) provide relevant hierarchical Metropolis-within-Gibbs results.

## Posterior transformations and prediction

Provide three separate coordinate views, all preserving joint draw identity:

\[
\alpha_s=M_s\beta+b_s,\qquad
b_s=\alpha_s-M_s\beta,\qquad
z_s=L^{-1}b_s.
\]

The native parameter view additionally applies the declared mapping. Do not label a random offset as an EMC2 alpha coefficient. For multiple random terms, standardize each declared term separately; the likelihood predictor alone does not uniquely determine its components. Post-processing views are distinct from adding a new sampling parameterization or transition.

Transforming saved draws requires no Jacobian reweighting. The hierarchy remains defined on its declared Gaussian coefficients. A density evaluated in different coordinates, or a sampler that actually moves in those coordinates, must use the appropriate transformed density instead.

EMC2 plotting already largely funnels through get_pars(). Replace that extraction boundary once; do not teach every plot about BYOM arrays or make BYOM fabricate PMwG proposal objects.

Source: [posterior extraction](/Users/nstevenson/Documents/2025/EMC2/R/objects.R:397), [parameter plotting](/Users/nstevenson/Documents/2025/EMC2/R/plotting.R:277).

Posterior predictives should:

1. Select one joint chain/iteration per replicated dataset.
2. Reuse observed random effects or draw new levels, according to an explicit prediction request.
3. Reuse the same new effect wherever the same new level occurs.
4. Apply the compiled mapping and, where needed, sequential trend simulation.
5. Call AccumulatR or the relevant non-race simulator.
6. Apply the observation protocol exactly once.

The current conditional predictor independently selects an iteration for each subject. That preserves each subject's marginal posterior but discards joint posterior dependence. Its hyper-prediction path also uses design-averaged mu without passing the available group/mapping arguments. Correcting both belongs in the new posterior interface.

Sources: [current predictive draw selection](/Users/nstevenson/Documents/2025/EMC2/R/s3_funcs.R:205), [group-aware alpha generator](/Users/nstevenson/Documents/2025/EMC2/R/get_type_objects.R:642).

EMC2 owns the predictive request, behavioral histories and plots; BYOM builds the requested designs and supplies coherent joint draws/new levels. AccumulatR owns race generation. Because it already defines censoring/truncation likelihood semantics, matching observation generation should preferably live there too. Its present public simulation input covers components/onsets but not the complete truncation/censoring observation protocol. This is a gap to close, not a facility to assume exists.

## Delivery order

| Step | Concrete deliverable | Small acceptance condition |
|---|---|---|
| 1. Freeze the contracts and target | BYOM design constructor, compiled hierarchy, parameter dictionary, staged mapping/evaluator and result/query schema | One DDM and one AccumulatR race map identical coefficients to the intended parameters and likelihoods; HW prior values/order agree |
| 2. Extract persistent evaluation | BYOM generic map/link program with EMC2 trend operations and scratch; reconcile AccumulatR pointer/schema bindings | Candidate order, batch size and repeated evaluation do not change results; multiplicities, phase ordering and sequential trends are preserved |
| 3. Port the retained sampler | Native Gaussian/HW algebra, kernels, guide construction, controller, accounting and continuation; thin R entry points | A tiny target/cost/resume check plus one DDM and one race integration fit; compare statistical and numerical behavior, not Python/C++ bitwise RNG equality |
| 4. Install the posterior interface | Joint named draws; alpha/b/z views; generic prior/new-level generation; one get_pars adapter | Reconstruct predictors/coefficients correctly and consume results without sampler-working-state dependencies |
| 5. Add population moments | Restricted affine/link recipe, joint condition covariance, explicit estimands/weights, per-draw moments | Compare a few analytic cases to deterministic Gaussian integration; no additional model likelihood evaluations |
| 6. Reconnect plots and predictives | Existing plotting through extraction; coherent draw selection; observation-protocol agreement | One observed-level and one new-level replicated dataset use correct shared levels, group covariates and observation rules |
| 7. Retire replaced paths | BYOM estimation replaces PMwG for declared supported models; AccumulatR replaces duplicated race likelihood/expansion paths | Remove displaced implementations after parity; freeze research references rather than maintain two production samplers |

Steps 4 and 5 can be developed alongside the C++ port from saved draws. They should use the same future result/query contracts; there is no need to wait for native sampling to settle the estimands.

Do not simultaneously change the sampler's statistical algorithm, covariance prior, likelihood floor and parameter mapping. That would make discrepancies uninterpretable. Small integration checks are necessary, but a large seed-by-seed benchmark campaign is not the first job.

The C++ package can keep a compact layout: numerical core and internal headers; thin R bindings; a small installed native API; R model/result/query functions; focused tests. Retire the Python production implementation after the port is accepted, keeping a frozen reference for research. Do not add a second formula language or reproduce PMwG's four-stage fitting lifecycle.

## What BYOM still needs beyond translation and moment formulas

1. A native provider interface with persistent model/data ownership, batching, status and cost semantics.
2. A generic R-facing design/model compiler and EMC2 adapter that preserve the chosen full HW target and joint coefficient covariance; a staged native mapping extension for EMC2 trends and custom models.
3. Complete model/parameter/level metadata attached to reusable joint posterior results.
4. A small generic prior and new-level generation API; current internal prior initialization is not a public posterior-prediction interface.
5. Generic centered, random-deviation and standardized views for factor graphs, extending current unary conveniences.
6. A summary query contract with population/observed semantics and condition summaries.
7. R-facing lifecycle support: progress/interrupts, chunked continuation, bounded output storage and reconstruction of native contexts on resume. Persist recipes/data and tuning, not raw external pointers.
8. One consistent diagnostic interface, including tail ESS and the relevant effect/covariance/summary families. The current generic primitives provide bulk ESS and rank Rhat, while the richer diagnose() helper is unary.
9. Explicit supported-model and custom-native-extension boundaries. Arbitrary R likelihood/trend functions cannot remain unrestricted while promising a wholly native evaluation loop.
10. Declared numerical-oracle and support semantics. A port with correct MH algebra does not repair a floored or inadequately resolved likelihood.

If full coverage of the existing additional group slope models is required in the first release, a shared-isotropic covariance option is another necessary engine addition. Existing vector-valued random-effect blocks can retain the current factor incidence. This is a target-preservation requirement, not a request to redesign the crossed front end now.

The BYOM-only C++ port now establishes the native compiled-model and likelihood callback boundaries. The next EMC2 integration task remains extracting its prepared evaluator and translating model declarations through BYOM's constructor while preserving phase semantics. No EMC2 sampling or likelihood implementation has been replaced by this port.

BYOM now also returns individual parameters and population moments through
`draws()`, on coefficient, linear and natural scales. Identity/exp/probit
population means use distinct numerical design rows. Dispersion is returned per
random grouping structure as covariance of conditional means, integrating other
random populations. Reporting formulas average conditions; an optional bar
selects one grouping structure for dispersion.
Standardized-effect views, general derived quantities and trend integration
remain outside this interface.
