\name{BYOM}
\alias{BYOM}
\alias{byom_model}
\alias{byom_graph}
\alias{design_matrix}
\alias{sample_mcmc}
\alias{diagnostics}
\alias{normal_likelihood}
\alias{native_likelihood}
\title{Native sampling for factorized Gaussian mixed models}
\description{BYOM constructs additive Gaussian hierarchies and samples using
native, batched, value-only likelihood callbacks with full Huang--Wand covariance priors.}
\usage{
byom_model(formulas, data, likelihood = NULL, fixed_prior_mean = 0,
  fixed_prior_scale = 10, huang_wand_df = 2, huang_wand_scale = 1,
  observation_count = 1L, target_id = "", contrasts = list(),
  links = character(), offset = 0, multiplier = 1)
byom_graph(response_names, factors, fixed = list(), random = list(),
  likelihoods = list(), target_id = "", associations = list(), shifts = list(),
  data = NULL, grouping = character(), links = character(),
  offset = 0, multiplier = 1)
design_matrix(formula, data, contrasts = list())
normal_likelihood(y, sd = 1)
native_likelihood(pointer, observations = NULL)
sample_mcmc(model, iterations, chains = 4L, warmup = 500L,
  seed = 20260812, population_sweeps = NULL,
  adapt = 1000L, refit_every = 125L, store_predictors = FALSE,
  checkpoint = NULL, checkpoint_every = 1000L, resume = FALSE,
  progress = interactive(), cores = 1L,
  collapsed_every = 1L, hierarchy_sweeps = 4L,
  transport_every = 2L, transport_acceptance = 0.75, early_stop = TRUE)
diagnostics(x)
}
\arguments{
\item{observations}{Optional original observation metadata for assessment. Columns \code{.factor} and \code{.observation} give the provider data index and unweighted pointwise column. Compressed duplicates repeat these indices. Additional columns retain grouping labels; \code{.response} columns identify observed outcomes. Set attribute \code{ordered = TRUE} for response-dependent histories contained within each factor.}

\item{collapsed_every}{Positive integer interval between collapsed random-effect
sweeps. Each replaces the conditional sweep when due; the default is every sweep.
Intervening conditional sweeps can update levels in parallel.}
\item{hierarchy_sweeps}{Nonnegative number of likelihood-free population/effect/
covariance Gibbs sweeps per iteration.}
\item{transport_every}{Positive integer interval between joint population and random-effect
coordinate Hamiltonian transports. Scalar transports still run every iteration.}
\item{transport_acceptance}{Target acceptance probability, strictly between zero
and one, for coordinate step-size adaptation. Higher targets generally lead to
smaller steps. Geometry and coordinate step sizes are learned from discarded
windows and frozen before retained sampling.}
\item{formulas, formula}{A formula, string, or named collection of parameter formulas.}
\item{data}{A data frame, one row per likelihood factor. For byom_graph this is
aligned reporting metadata required for formula queries, optional otherwise;
numerical designs remain explicit.}
\item{grouping}{Names of grouping columns in an explicit graph's reporting data.
Required for formula queries when the graph has random terms, and for mapped
population variance/covariance/correlation.}
\item{links}{Identity by default. Identity, exp, probit or logit, supplied as one
common value, one per parameter, or a named subset. Declared once for reporting;
these must match the native likelihood provider's parameter interpretation.}
\item{offset, multiplier}{Affine constants after linking, with the same naming
rule as links: natural parameter = offset + multiplier times link(eta).}
\item{likelihood, likelihoods}{One native provider or a list of providers. May be omitted for prior draws and parameter mapping; posterior sampling requires a provider for every factor.}
\item{associations, shifts}{Optional certified structural declarations for an explicit graph. Associations contain name, fixed and term indices, and a list of coefficient maps. Shifts contain name, positive and negative term indices, and their direction vectors. Indices are one-based.}
\item{fixed_prior_mean, fixed_prior_scale}{Mean and standard deviation for independent Gaussian coefficients in the formula constructor.}
\item{huang_wand_df, huang_wand_scale}{Huang--Wand degrees of freedom and scale.}
\item{observation_count}{Number of elementary observations represented by each factor.}
\item{target_id}{Stable target identifier, required for checkpointing.}
\item{contrasts}{Named list of factor contrast matrices. For \code{design_matrix},
contrast functions or their names are also accepted, as in \code{stats::model.matrix}.}
\item{response_names}{Names of the complete predictor vector consumed by each callback.}
\item{factors}{List of declarations with name, evaluator, data_index and observation_count. Optional columns selects predictor channels passed to the provider, in declaration order; omitted or empty passes all channels. R indices are one-based.}
\item{fixed}{List of blocks with name, coefficient_names, design, prior_mean and prior_covariance. Each design is a list of predictor-by-coefficient matrices, one per factor.}
\item{random}{List of terms with name, coefficient_names, level_names, membership,
design, df and scale. Membership is one-based, with NA for absent incidence.
When reporting data have multiple grouping columns, each term declares its
\code{grouping_variables} tuple for mapped population variance/covariance/correlation.
A single grouping column is inferred.}
\item{y, sd}{Observations and known standard deviations for a native normal location likelihood. The standard deviation must have length one or one value per observation.}
\item{pointer}{Owning external pointer to a compiled byom::Likelihood callback.}
\item{model}{A compiled byom_model object.}
\item{iterations}{Total retained horizon per chain, including existing draws on resume.}
\item{chains, warmup}{Chain count and upper bound on discarded warmup sweeps.
Models with random effects require at least eight warmup sweeps.}
\item{cores}{Maximum threads in the shared native pool, used across chains,
candidate batches, affected likelihood factors and guide fitting.
R preparation stays on the calling thread. The default is one.}
\item{seed}{Nonnegative integer seed.}
\item{population_sweeps}{Construction sweeps; NULL uses empirical geometry stability, zero skips population construction.}
\item{adapt}{Nonnegative upper bound on discarded adaptation sweeps after warmup.
These use full-block mapped slice and refine guides and tuning. Fixed-only models
skip this phase. All learning ends before retained sampling.}
\item{early_stop}{End warmup or adaptation early when two successive learning
windows meet the phase's readiness criterion. Checks reuse stored coefficient
states and spend no likelihood evaluations. FALSE uses the specified phase
lengths. Actual lengths and readiness history are returned in \code{learning}.}
\item{refit_every}{Nonnegative map-refit interval during adaptation. Zero keeps
the map fitted at the end of warmup. Refits occur before, but not at, the final
adaptation boundary.}
\item{store_predictors}{Retain factor predictor draws.}
\item{checkpoint, checkpoint_every, resume}{Native checkpoint path, save interval and continuation switch. Recreate providers before resuming in a new R session.}
\item{progress}{Print periodic progress, at window boundaries during sampling.}
\item{x}{A fit or numerical array with chain, iteration and feature dimensions.}
}
\details{\code{design_matrix} uses \code{stats::model.frame} and
\code{stats::model.matrix} once during setup, including transformed covariates
and ordinary R contrast and interaction semantics. The response is a parameter
label and need not occur in data. Missing or nonfinite design values are rejected.
It returns a list containing the numerical \code{matrix} and its column \code{names}.

The native \code{byom_model} formula grammar supports intercepts, additive terms, colon
interactions, star expansion, correlated random terms with a single bar,
independent terms with a double bar, and slash nesting. Transform covariates
before supplying data; arbitrary R expressions are not evaluated. Separate
response formulas declare separate random terms. Use explicit multichannel
random designs through byom_graph for covariance across response parameters.
Formula models retain the columns used by their formulas and grouping keys for
reporting on existing rows. Reporting formulas do not create new design rows.
The hierarchy is on the declared Gaussian coordinates; decoding in a likelihood
adds no Jacobian. Costs include construction, rejected proposals, warmup,
adaptation and retained evaluations. Local maps are fitted from at most 512
coefficient states per chain. Each map combines a learned Student-t reference with
five degrees of freedom and two guided references with 30. The learned and one
guided reference use Yeo--Johnson-transformed shear coordinates; the other uses
the shear coordinates directly. Cross-validation sets the mixture weights during
fitting. Each update tries an independent mixture draw, then uses a component
selected at the incumbent for radial Gaussian elliptical slice if the draw falls
outside the slice. Both steps use the same height and the true likelihood and
prior divided by the full mixture density, including the Jacobian in each powered
component. Reference conditioning uses the held hierarchy and other coefficients; fitted map
parameters remain fixed during retained sampling. Native chains then run
independently with shared read-only geometry. Checkpoints retain fitted maps,
unfinished adaptation history, tuning and RNG states.
C++ mapping extensions support ordered premap,
pretransform and posttransform operations; no EMC2 dependency is required.}
\value{Model constructors return a byom_model. design_matrix returns a list with
matrix and names. sample_mcmc returns a byom_fit with joint draw arrays,
costs and adaptation diagnostics. \code{fixed_frequency} gives the learned
fraction of scheduled opportunities used by each fixed population-mean proposal.
It is frozen after warmup and adaptation. Draw arrays place chain and iteration first.
Use \code{\link{draws}} for parameter selections and ordinary covariance matrices.
diagnostics returns rank-normalized split Rhat and bulk effective sample sizes.}
\examples{
d <- data.frame(subject = factor(c("a", "a", "b", "b")), x = c(0, 1, 0, 1))
design_matrix(~ 1 + x, d)$matrix
m <- byom_model(location ~ 1 + x + (1 | subject), d,
                normal_likelihood(c(0, 1, 0.5, 1.5)))
print(m)
}
