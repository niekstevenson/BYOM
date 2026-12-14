# BYOM — bring your own model

A standalone C++ sampler for additive Gaussian mixed models with expensive,
value-only likelihoods. Unary, crossed and nested models use one factorized
implementation with Huang–Wand or LKJ covariance priors. The R package is a thin
interface to native model construction, sampling and diagnostics.

All BYOM source stays in this repository's `LMM/` directory. It has no runtime
dependency on EMC2, AccumulatR, Python or the repository's other samplers.

## Install and run

From `LMM/`, with R, a C++17 compiler, Rcpp, RcppEigen, RcppParallel and BH installed:

```sh
R CMD INSTALL .
Rscript examples/crossed.R
```

The Gaussian likelihood below is supplied as example code.

```r
library(BYOM)
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp", package = "BYOM"), echo = FALSE)
data <- data.frame(participant = factor(c("a", "a", "b", "b")),
                   item = factor(c("x", "y", "x", "y")))
model <- byom_model(
  location ~ 1 + (1 | participant) + (1 | item), data,
  normal_likelihood(c(0.2, 0.6, -0.1, 0.4), sd = 0.3),
  fixed_prior_scale = 2,
  target_id = "my-crossed-model"
)
fit <- sample_mcmc(model, 3500, seed = 123)
print(fit)
diagnostics(fit)
```

One data row identifies one likelihood factor. A custom factor can represent a
participant's entire trial history; it need not be a single observation.
Pass `cores = 8` to `sample_mcmc()` for native parallel execution. With worker-capable
likelihoods, chains run independently with private state and RNGs; spare workers
parallelize candidate batches and global likelihood panels within a chain. Paid
proposals are pooled in deterministic order during discarded warmup and adaptation.
Retained chains share only frozen guides and maps. Construction
and guide fitting use the same total worker limit. Serial/R callbacks remain on the
calling thread. No separate parallelism options are needed.

Each Huang--Wand term learns an allocation between collapsed sweeps, which integrate
covariance out and update levels sequentially, and conditional sweeps, which hold
covariance fixed and can update levels in parallel. Both redraw covariance afterward.
The allocation freezes before sampling. LKJ terms always use conditional sweeps
and update covariance with a Metropolis-corrected Cholesky proposal.
Crossed terms update in sequence.
Additional hierarchy updates preserve predictors without evaluating the likelihood.

The main tuning arguments are:

| Argument | Default | Effect |
|---|---:|---|
| `warmup` | `500L` | Maximum discarded sweeps before fitting the local maps. |
| `adapt` | `4096L` | Maximum discarded sweeps with the fitted local maps, after warmup. |
| `transport_acceptance` | `0.65` | Surrogate Hamiltonian acceptance target during warmup and adaptation. |
| `coordinate_acceptance` | `0.75` | Joint coordinate acceptance target during warmup and adaptation. |

`adapt` may be zero. Acceptance targets must lie strictly between zero and one.
All guides, maps and tuning are frozen before retained sampling.

Surrogate Hamiltonian moves update covariance and carry individual effects
through their guide-conditioned Gaussian coordinates. Only the endpoint needs
the true likelihood, with the hierarchy density and carry Jacobian included in
the correction. Supplementary joint moves also update overlapping population
means. They visit a shuffled set of coordinates twice with Laplace momentum and true
likelihood differences, following
[Nishimura, Dunson and Lu (2020)](https://doi.org/10.1093/biomet/asz083).

During discarded windows, joint moves receive a likelihood budget by comparing
their movement per row with the other updates. The measured features are fitted
coefficient means and covariances, so likelihood-free recentering does not count
as exploration. A geometric-mean score balances movement across these features;
disagreement between chains adds exploration weight. Measured costs set the scan
frequency and can shorten scans that use most of the adaptation budget.
No likelihood derivatives or dense covariance across individuals are needed.
`transport_diagnostics` reports the frozen tuning
and per-stage movement, acceptance and likelihood costs.

## Native model and design construction

The C++ compiler supports `1`, `0`/`-1`, additive terms, `:`, `*`, correlated
`(1 + x | participant)` terms, independent `||` terms, and `/` nesting. Factors
use declared level ordering and numerical contrasts. In `byom_model()`, covariate
transformations must be supplied as data columns; the native mixed-model compiler
does not evaluate arbitrary R expressions.
`design_matrix()` uses R's standard formula and contrast machinery once during
setup and returns the numerical matrix and its column names. It supports transformed
covariates and interaction cell coding; sampling uses the compiled numerical designs.
Parameter and covariate identifiers may contain dots, including names for future
trend parameters such as `rate.alpha`.

For multiple likelihood parameters, pass named formulas. Separate response
formulas define separate random terms. To declare a
joint covariance across response parameters, use `byom_graph()` with an explicit
multichannel random-effect design. That API also accepts correlated fixed priors
and factors with different providers. Explicit `associations` and `shifts` use
one-based block indices and are checked against the complete predictor algebra.
It never infers a covariance model merely from matching parameter names.

## Participant coefficients and observation designs

`coefficient_model(designs, data, group, likelihood, ...)` compiles a Gaussian
hierarchy of complete group coefficient vectors and retains their observation
matrices. The likelihood provider receives coefficient candidates; BYOM's native
mapping API applies those same matrices and links to trial rows. `draws()` uses
the retained observation design for both prior and posterior parameters.

Omit `group` (or use `group = NULL`) to fit one individual. The supplied
`prior$mean` and `prior$covariance` then describe that individual's coefficients;
there is no population distribution to estimate.

```r
model <- coefficient_model(designs, data, likelihood = my_likelihood,
                           prior = list(mean = mu, covariance = Sigma))
fit <- sample_mcmc(model, iterations = 3000, cores = 8)
draws(fit, "individual", "coefficient")
draws(fit, "individual", "natural")
```

The same sampler learns a nonlinear transport during warmup/adaptation and uses
frozen generalized elliptical slice updates during retained sampling.

Named `mean_designs` add population regressions; omitted coefficients keep an
intercept. `prior` specifies the Gaussian mean and covariance for fixed effects.
Random effects default to Huang--Wand. Use `covariance = lkj(2, half_t(4, 0.5))`
for independent half-t scales and an LKJ correlation matrix, or supply a named
list of priors by grouping factor or covariance block.
`covariance_blocks` partitions coefficient names into independent covariance blocks. Named
`constants` contribute fixed linear offsets and are excluded from sampling;
constant-only log-zero parameters are represented exactly. `parameter_designs()`
flattens affine compositions of linear parameter designs before transformations.

For multiple tasks, pass `likelihood_blocks = list(task_a = list(coefficients =
c("a_v", "a_t0"), likelihood = provider_a), task_b = list(coefficients =
c("b_v", "b_t0"), likelihood = provider_b))` instead of `likelihood`.
The disjoint blocks partition the sampled coefficients; each provider receives
only its block, in the declared order. Local updates evaluate only the affected
likelihood and condition on the other task coefficients. Population covariance
remains joint unless explicitly partitioned with `covariance_blocks`.
Global hierarchy proposals can still affect multiple tasks.

Provider packages include `<byom/mapping_api.hpp>` and call the installed
`R_GetCCallable` interface. They share BYOM's compiled mapping implementation;
no source copying or R callback is needed. Mapping phases retain space for
premap, pretransform and posttransform operations.
Built-in designs and links evaluate each distinct condition value once, then
expand into the provider's trial layout. Custom operations receive full ordered
trial rows; equivalence is compiled once from the declared mapping.

`draws(fit, selection = "individual", regenerate = "participant")` generates new
participant effects while retaining fitted item effects. Omit `regenerate` to
retain fitted effects, or use `c("participant", "item")` to generate both.
All terms sharing a selected grouping are regenerated together at the existing
design profiles and sharing identities, conditional on each population draw.
Regeneration precedes mapping and condition averaging, preserves joint draw
alignment and evaluates no likelihood. It applies only to individual selections
and also works with prior draws. Provider packages use the same `regenerate` and
`seed` arguments in `coefficient_draws()` when generating responses.
`predict()` is reserved for response simulation.

## Bring a compiled likelihood

A native provider supplies `byom::Likelihood`: `evaluate` receives a zero-based
data index and a matrix of complete candidate predictor rows, returning one log
likelihood per row. Optional `prepare(workers)` runs once before scoring and allocates private
worker buffers. This is scratch capacity, not a thread count: native chain
execution reserves up to `cores` slots per concurrent chain so each can use
spare threads from the shared pool. The sampler caps that pool at `cores`. The provider owns its prepared data. Values must
be deterministic and unchanged by batching; negative infinity denotes zero likelihood.
Providers can use `<byom/parallel.hpp>` to distribute independent candidate rows,
with no R calls or shared mutable scratch inside workers. The complete same-factor
batch remains one callback, and ordinary serial providers need only `evaluate`.
An optional `evaluate_worker(data_index, rows, worker)` enables chain execution and
within-chain likelihood parallelism. It runs the batch serially using private
scratch for that worker (zero-based, less than the prepared capacity); it must
not call R or launch nested work while holding that scratch.
Each worker owns its buffers exclusively. Proposal observations are replayed in
kernel, level, bracket, factor and chain order, preserving the shared adaptation
stream. Every native chunk counts as a callback; smaller batches are the trade-off
for fewer synchronization barriers.
Native providers must be rebuilt when the likelihood interface version changes.

[examples/custom_likelihood.cpp](examples/custom_likelihood.cpp) is a complete
provider that can be compiled with `Rcpp::sourceCpp()` after installing BYOM:

```r
Rcpp::sourceCpp("examples/custom_likelihood.cpp")
provider <- native_likelihood(quartic_likelihood_pointer(c(-0.2, 0.3, 0.7)))
model <- byom_model(location ~ 1, data.frame(row = 1:3), provider)
```

The provider external pointer must carry `byom::likelihood_pointer_tag`, as shown
in the example, so BYOM can reject a pointer to another native type before using it.

Likelihood evaluation and transitions remain in C++. There is no R-function
callback inside the sampling loop. The hierarchy is on the declared Gaussian
coordinates; decoding those coordinates adds no Jacobian.

## Mapping stages

The native `MappingPlan` composes matrix operations, links and custom compiled
operations in explicit order. It supports `Premap`, `Pretransform` and
`Posttransform`, with ordinary `Map` and `Transform` stages between them.
Premap operations may change trial-specific coefficient values before matrix
multiplication. An early trend-parameter link can itself run during Premap.
Named input/output dependencies are bound at construction; per-candidate scratch
is reset before evaluation and can cache shared intermediate results.

The sampler sees every Gaussian input consumed by this program. Only certified
moves preserving those complete inputs may skip likelihood evaluation. Fitted
trend trajectories must not masquerade as fixed design columns. The extension
boundary is tested; EMC2 trend declarations and kernels are not integrated yet.

## Sampling, output and continuation

Sampling starts with population construction and discarded warmup. Warmup uses
four-chart Student proposals, subspace slice and a window-based mechanism
controller. It fits one triangular local map per random level and likelihood
block from up to 512 recent coefficient states per chain.

Warmup ends after two stable windows or at its cap. BYOM refits the maps
halfway to the first adaptation review and at each review. Each review tests
whether proposals fitted on more discarded draws score better on later draws.
BYOM freezes after two successive reviews without a measurable gain, or
at the `adapt` limit. The initial number of retained draws does not affect training.
`fit$learning$adapt$reviews` records the scores and refit decisions.
Retained sampling keeps these maps, guides and tuning fixed. Each map combines a
learned Student-t reference with five degrees of freedom and three guided references
with 30. The learned and one guided reference use Yeo–Johnson-transformed shear
coordinates. The other guided references use the shear coordinates and the
original affine coordinates, retaining a route around the nonlinear map.
Cross-validation sets their mixture weights during fitting. Each update first tries
an independent mixture draw. If it falls outside the slice, radial Gaussianization
of a component selected at the incumbent allows full-block elliptical slice at the
same height. The correction uses the true likelihood and prior divided by the full
mixture density, including the Jacobian in each powered component.
Recomputing a reference from the held hierarchy and other coefficients is part
of this fixed conditional kernel. Fixed-only models fit maps to their coefficient
blocks. Models with random effects require at least eight warmup sweeps.

For difficult fits, BYOM can learn a local Hamiltonian proposal from discarded
coefficient vectors and their cached log likelihoods. Each trajectory uses the
fitted force and scores its endpoint once per affected likelihood factor.
Discarded trials choose trajectory lengths for each random level and compare
the move with an ordinary sweep on population means, covariances and individual
coefficients. The pilot measures how many local Hamiltonian steps cost about one ordinary sweep.
`fit$local_hmc_steps` reports that count and `fit$local_hmc_frequency` reports the fraction of retained sweeps that use it.

`fit$posterior_mean` reports coefficient means (`fixed` and random deviations
`effects`) and mean covariance matrices by random term. Each sweep has equal
weight. Hierarchical sweeps average four intermediate Gibbs states and the
final draw. Grouped Hamiltonian sweeps average the corrected states, using
the final draw after any replica exchanges. Only the target temperature counts.
`intermediate_per_chain` counts these extra states. Draw arrays, Rhat and ESS
use one final draw per sweep.

Covariance-scale slices use the full frozen quadratic likelihood guide and move
the random coefficients through its Gaussian conditionals. The final acceptance
step corrects the true likelihood change by subtracting the guide change.

During discarded adaptation, BYOM looks for pairs of coefficients that move together
within chains and mix slowly across chains. For a common, invertible fixed-to-random
coefficient map, it can move the population mean along that direction and redraw the
conditional covariance together with the individual deviations. Actual likelihood
probes choose the direction and mean step size. Alternating adaptation windows
compare bulk ESS per likelihood row for means, covariance and individual effects.
The direction and both frequencies are frozen before retention and reported in
`fit$directional`.

`iterations` is the minimum number of retained draws per chain. By default,
sampling continues until every fixed coefficient, random deviation and
coefficient covariance entry has rank-normalized split Rhat below 1.1.
`ess` adds a minimum bulk ESS per parameter across all chains combined.

```r
fit <- sample_mcmc(model, iterations = 1000, rhat = 1.1, ess = 400, max_iterations = 5000)
fit$stopping
```

BYOM checks all retained draws at the minimum, then after each 25% increase
in length and at the optional cap. It returns all draws even if the cap is
reached first. Set `rhat = NULL` and leave `ess = NULL` for a fixed draw count.

Draw arrays use chain and iteration as their first two dimensions. `draws()`
returns named parameters and ordinary covariance matrices; the sampler keeps
unconstrained covariance coordinates internally. `store_predictors = TRUE`
retains factor predictors. `diagnostics()` reports rank-normalized split Rhat and bulk ESS.

Costs include every construction, rejected, warmup, adaptation, retained and resume-check
row. Results report same-factor batching, callbacks and cost breakdowns by
factor, stage and kernel, plus guide/controller and transport diagnostics.

Set `checkpoint = "run.byom"` and a stable model `target_id` to persist the
complete run, including fitted maps and unfinished adaptation. BYOM releases
the training history before retention. Subsequent saves append new draws and
the state needed to continue. Resume with the same model and settings and
`resume = TRUE`. The minimum and maximum include all previously saved draws.
Resume checks predictors and counts the likelihood evaluations used to verify
the current state. Recreate native providers after restarting R.

## Marginal likelihood

```r
evidence <- bridge_sampling(fit, cores = 8, repetitions = 2)
print(evidence)
```

BYOM fits the bridge on the first half of each chain and estimates log
evidence with the second half. The default `method = "auto"` uses cached
likelihoods to assess Warp-III overlap. When overlap looks poor, BYOM can
anneal the covariance parameters and correct the Gaussian approximation
with the original likelihood. Use `method = "warp"` or `method = "annealed"`
to choose directly. Both support crossed effects, separate covariance
blocks and observed covariates.

The result includes the selected representation, overlap, conditional MCSE
and added likelihood cost. Repetitions share the posterior evaluations and
vary the proposals. For saved fits, pass `model = model` with the original
model and recreated native providers.

## Prior and posterior draws

`draws()` uses the same interface for prior and posterior results. Declare
`links`, `offset` and `multiplier` once in the model constructor; the natural
parameter is `offset + multiplier * link(eta)`. These declarations must match
the likelihood provider's parameter interpretation.

```r
prior <- sample_prior(model, 1000, seed = 123)
draws(fit, "individual", "natural")  # complete fitted parameters
draws(fit, "individual", "linear")   # X beta + all present random effects
draws(fit, "mean", "coefficient")    # fixed coefficients beta
draws(fit, "covariance", "coefficient") # one ordinary Sigma per random term
draws(prior, "mean", "natural")      # population means, one result per draw
```

Selections are `individual`, `mean`, `variance`, `covariance` and `correlation`.
On the coefficient scale, individuals are random deviations, returned separately
for each term. Without random effects, this selection returns the fixed
coefficients directly. On linear/natural scales, individuals include fixed coefficients
and all present random terms. The other selections integrate Gaussian random
effects conditional on each population draw; they describe population
heterogeneity, not posterior uncertainty in an estimated mean.

Population means integrate all random-effect populations. For a 2×2 design in
`A` and `B`, this retains `A` and averages the existing `B` conditions:

```r
draws(fit, "mean", "natural", ~ A)
```

`~ A * B` retains both variables; `~ 1` averages all nongroup design conditions.
Distinct omitted condition combinations receive equal weight, divided among
their original rows. Missing cells are not created. Natural parameters are
transformed and integrated before averaging. A grouping bar is rejected for means.

Population variance, covariance and correlation are returned separately for each
random grouping structure:

```r
draws(fit, "variance", "natural", ~ A)  # participant and item results
# Optionally select one grouping structure:
draws(fit, "covariance", "natural", ~ A | participant)
```

The participant result describes variation **between new participants in their
item-marginal parameters**: integrate the item distribution for each participant,
then compute variance or covariance across the participant distribution. The
item result reverses those roles. Neither averages a finite set of fitted people
or items. With a nonlinear transformation these group covariances need not add up
to the total covariance of a new participant–item pair. Repeated random terms
using the same grouping tuple contribute to one result.

Condition averages use the full covariance across their cells; correlations are
recomputed afterward. For individuals, plain `~ A` keeps every fitted grouping
identity separate, while `~ A | participant` gives fitted summaries by participant.
Nested identifiers include their enclosing key when labels are reused, for
example `~ A | site + participant`.

Mapped arrays are ordered chain × iteration × row × parameter; covariance and
correlation append a second row × parameter pair. Without a formula, individual
queries retain original rows, while population queries retain only distinct
numerical design rows, independent of the number of fitted levels. With a formula,
rows become retained condition cells. Population dispersion always returns a
named list by grouping structure, including when there is only one. Means return
an array without a formula and a single-element list named `all` with a formula.
Individual formula queries return a named list by fitted grouping key.
Covariance storage is quadratic in the requested design rows and parameters.
Coefficient means are a coefficient array; other coefficient selections are
named lists by random term.

Formula queries do not apply to coefficient scale. Explicit graphs require
aligned reporting `data` for formula queries, plus `grouping` names when random
terms are present. Population dispersion also needs each term's
`grouping_variables` tuple when there are multiple grouping columns; a single
grouping column is inferred. Numerical-only graphs still support coefficient and
individual queries, and population means without a formula.

Identity, exp and probit support analytic population moments, with deterministic
Gaussian special-function evaluation for probit pairs. Logit supports individual
parameters only. Trend trajectories, arbitrary provider operations and likelihood
bounds are not integrated. Means-only requests avoid covariance computation;
all queries use zero likelihood evaluations.

[The runnable population-moment example](examples/population_moments.R) uses one
specified crossed-model draw and prints full-condition and marginal variances,
covariances and correlations on both linear and natural scales.

`sample_prior()` directly samples the declared prior without likelihood
support filtering. `effects = FALSE` saves level-effect storage when only
population moments are needed and preserves the same population draws for a
seed. Heavy-tailed HW scales can make exponential moments overflow and their
prior/posterior averages divergent. Use the returned per-draw distribution;
finite posterior averages are not guaranteed.

## Population-mean hypotheses

`hypothesis()` tests a scalar equality using the fitted posterior and its declared
prior, with no new likelihood evaluations:

```r
hypothesis(fit, parameter = "mean:drift", H0 = 0)
hypothesis(fit, fun = function(p) p["mean:drift_A"] - p["mean:drift_B"])
hypothesis(fit, parameter = "drift", H0 = 1, scale = "natural", formula = ~ 1)
```

Use your model's coefficient names; mapped names are `parameter[row]`, or just
`parameter` when one condition row remains. The same `draws()` mapping applies
to prior and posterior. `BF01` favors the equality; `BF10` favors the unrestricted
model. The null inherits the fitted joint prior conditioned on the tested scalar
value, including its nuisance parameters. It does not remove random effects.

Affine contrasts use analytic Gaussian prior densities and, where available,
conditional Gaussian posterior ordinates. Other functions use `logspline`.
The scalar must have a finite, positive prior density at the null. Obvious
discrete, singular and boundary tests are rejected; arbitrary functions still
require that assumption. See `?hypothesis` for the conditioning interpretation
and numerical limitations.

## Assessment and model averaging

```r
assess(fit, method = c("loo", "waic", "dic", "bpic_approx"))
comparison <- compare(list(a = fit_a, b = fit_b), holdout = ~ participant)
summary(comparison)
summary(comparison, by = ~ participant)
average <- model_average(comparison)  # predictive stacking
```

Observation holdouts predict additional observations from fitted levels. Group
holdouts integrate effects of levels absent from training. In crossed models,
`~ participant:item` leaves out cells; `~ participant + item` with
`method = "kfold"` predicts new levels on both axes. Sequential models use
`method = "lfo"` with an initial prefix and forecast horizon.

Assessment reuses saved likelihoods where possible and evaluates additional
scores in native worker batches. `reloo = TRUE` refits units with poor PSIS
diagnostics. Integration error and extra likelihood costs are returned separately.
`bpic_approx` is the doubled DIC-penalty approximation. See `?assess` for the
prediction targets and scoring details.

`assess(fit, method = "evidence")` reports `-2 * log_evidence` from the existing
bridge sampler, with its numerical error and diagnostics. This scores the whole
dataset jointly under the prior (`holdout = "all"`). Evidence evaluates the full
prior specification and can favor different models from LOO even when both
calculations are correct. See the [loo FAQ](https://mc-stan.org/loo/articles/online-only/faq.html).

```r
evidence <- compare(list(a = fit_a, b = fit_b), method = "evidence", cores = 8)
bma <- model_average(evidence, method = "bma")  # no additional likelihood calls
```

`model_average(..., method = "bma")` instead uses bridge evidence and prior model
weights. `predict(average)` selects one model per complete replicate; custom
BYOM likelihoods supply their simulation function through `fun`. Common-quantity
averaging requires a named extraction function for each model through `quantity`,
then `draws(average)` mixes complete draws of those aligned quantities.

## C++ build and focused checks

```sh
cmake -S . -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native -j 4
ctest --test-dir build/native --output-on-failure
./build/native/byom_native_example
Rscript tests/api.R
Rscript tests/parameters.R
Rscript tests/hypothesis.R
```

CMake discovers Eigen and Boost headers from RcppEigen and BH, and links TBB
from a system installation or RcppParallel. The core has no R runtime dependency. Explicit
`EIGEN_INCLUDE_DIR` and `BOOST_INCLUDE_DIR` also work. The compiled numerical
library and native example do not link R.

[DESIGN.md](DESIGN.md) describes the retained mathematics;
[CONTROLLER.md](CONTROLLER.md) describes adaptation assumptions;
[BENCHMARKS.md](BENCHMARKS.md) records native benchmark evidence. BYOM has one
implementation: the C++ core, exposed through R and native headers.
