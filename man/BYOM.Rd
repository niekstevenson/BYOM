\name{BYOM}
\alias{BYOM}
\alias{byom_model}
\alias{byom_graph}
\alias{design_matrix}
\alias{sample_mcmc}
\alias{diagnostics}
\alias{native_likelihood}
\title{Native sampling for factorized Gaussian mixed models}
\description{BYOM constructs additive Gaussian hierarchies and samples using
native, batched, value-only likelihood callbacks with Huang--Wand or LKJ covariance priors.}
\usage{
byom_model(formulas, data, likelihood = NULL, fixed_prior_mean = 0,
  fixed_prior_scale = 10, huang_wand_df = 2, huang_wand_scale = 1,
  observation_count = 1L, target_id = "", contrasts = list(),
  links = character(), offset = 0, multiplier = 1, covariance = NULL)
byom_graph(response_names, factors, fixed = list(), random = list(),
  likelihoods = list(), target_id = "", associations = list(), shifts = list(),
  data = NULL, grouping = character(), links = character(),
  offset = 0, multiplier = 1, covariance = NULL)
design_matrix(formula, data, contrasts = list())
native_likelihood(pointer, observations = NULL)
sample_mcmc(model, iterations, chains = 4L, warmup = 500L,
  seed = 20260812,
  adapt = 4096L, store_predictors = FALSE,
  checkpoint = NULL, checkpoint_every = 1000L, resume = FALSE,
  progress = interactive(), cores = 1L,
  transport_acceptance = 0.65, coordinate_acceptance = 0.75,
  collapsed_batch = 1L, rhat = 1.1, ess = NULL, max_iterations = NULL)
diagnostics(x)
}
\arguments{
\item{observations}{Optional original observation metadata for assessment. Columns \code{.factor} and \code{.observation} give the provider data index and unweighted pointwise column. Compressed duplicates repeat these indices. Additional columns retain grouping labels; \code{.response} columns identify observed outcomes. Set attribute \code{ordered = TRUE} for response-dependent histories contained within each factor.}

\item{transport_acceptance, coordinate_acceptance}{Target acceptance probabilities,
strictly between zero and one, for surrogate Hamiltonian and joint coordinate
step sizes, respectively. Higher targets generally lead to smaller steps.
Geometry, step sizes, collapsed/conditional sweep allocation and coordinate
frequencies are learned during warmup and adaptation, then frozen before retained
sampling. Final values are returned in
\code{transport_diagnostics}.}
\item{collapsed_batch}{Number of random-effect levels proposed concurrently in a
collapsed sweep. One gives the sequential update. Larger batches receive an
exact joint acceptance correction using the collapsed prior, with no additional
likelihood evaluations. The shared thread pool remains capped by \code{cores}.}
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
\item{covariance}{A \code{\link{huang_wand}()} or \code{\link{lkj}()} prior,
or a named list by grouping factor or term.}
\item{huang_wand_df, huang_wand_scale}{Huang--Wand degrees of freedom and scale.}
\item{observation_count}{Number of elementary observations represented by each factor.}
\item{target_id}{Stable target identifier, required for checkpointing.}
\item{contrasts}{Named list of factor contrast matrices. For \code{design_matrix},
contrast functions or their names are also accepted, as in \code{stats::model.matrix}.}
\item{response_names}{Names of the complete predictor vector consumed by each callback.}
\item{factors}{List of declarations with name, evaluator, data_index and observation_count. Optional columns selects predictor channels passed to the provider, in declaration order; omitted or empty passes all channels. R indices are one-based.}
\item{fixed}{List of blocks with name, coefficient_names, design, prior_mean and prior_covariance. Each design is a list of predictor-by-coefficient matrices, one per factor.}
\item{random}{List of terms with name, coefficient_names, level_names, membership,
design and optional df and scale. Membership is one-based, with NA for absent incidence.
When reporting data have multiple grouping columns, each term declares its
\code{grouping_variables} tuple for mapped population variance/covariance/correlation.
A single grouping column is inferred.}
\item{pointer}{Owning external pointer to a compiled byom::Likelihood callback.}
\item{model}{A compiled byom_model object.}
\item{iterations}{Minimum retained draws per chain, including existing draws on resume.
With both diagnostic targets set to \code{NULL}, this is the exact count.}
\item{rhat}{Require the maximum rank-normalized split Rhat to be strictly below
this value. Requires at least two chains. Set to \code{NULL} to disable.}
\item{ess}{Optional minimum rank-normalized bulk ESS for every monitored
parameter, pooled across chains. For example, \code{ess = 400} requests
400 effective draws per parameter across all chains combined.}
\item{max_iterations}{Optional upper bound on retained draws per chain, at least
\code{iterations}. The default sets no user limit. All draws are returned if the
limit is reached before the targets are met.}
\item{chains, warmup}{Chain count and upper bound on discarded warmup sweeps.
Models with random effects require at least eight warmup sweeps.}
\item{cores}{Maximum threads in the shared native pool, used across chains,
candidate batches, affected likelihood factors and guide fitting.
R preparation stays on the calling thread. The default is one.}
\item{seed}{Nonnegative integer seed.}
\item{adapt}{Nonnegative upper bound on discarded adaptation sweeps after warmup.
BYOM compares proposals trained on different spans against later discarded
states. Two successive reviews without a measurable gain end adaptation.
The retained draw count does not affect the reviews or final calibration.
Actual lengths and refit decisions are returned in \code{learning}. All learning ends before retained sampling.}
\item{store_predictors}{Retain factor predictor draws.}
\item{checkpoint, checkpoint_every, resume}{Native checkpoint path, save interval and continuation switch. Recreate providers before resuming in a new R session and use the original phase limits.
For a checkpoint made with the previous default, supply \code{adapt = 1000L}.}
\item{progress}{Print periodic progress, at window boundaries during sampling.}
\item{x}{A fit or numerical array with chain, iteration and feature dimensions.}
}
\details{Sampling checks cover fixed coefficients, random deviations at every
level and the distinct entries of each coefficient covariance matrix. BYOM
checks all retained draws at the requested minimum (at least six draws per
chain), then after each 25\% increase in length, and at the cap. Every enabled
target must pass at the same check. Proposals stay frozen throughout.

\code{design_matrix} uses \code{stats::model.frame} and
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
adaptation and retained evaluations. Map fits at the end of warmup and halfway
to the first review use up to 512 recent coefficient states per chain.
Subsequent fits use the discarded adaptation history at each review. Each map combines a learned Student-t reference with
five degrees of freedom and three guided references with 30. The learned and one
guided reference use Yeo--Johnson-transformed shear coordinates. The other guides
use shear and affine coordinates. Cross-validation sets the mixture weights during
fitting. Each update tries an independent mixture draw, then uses a component
selected at the incumbent for radial Gaussian elliptical slice if the draw falls
outside the slice. Both steps use the same height and the true likelihood and
prior divided by the full mixture density, including the Jacobian in each powered
component. Reference conditioning uses the held hierarchy and other coefficients; fitted map
parameters remain fixed during retained sampling. For blocks with separated
peaks, discarded particle searches train proposals that jump between regions.
Each jump scores one alternative per affected factor and chain.
If maximum Rhat exceeds 1.1 at the last adaptation review, each chain also
exchanges states with heated replicas. Only draws at the original likelihood
power enter the result. Checkpoints retain the fitted proposals, replica states,
unfinished adaptation history, tuning and RNG states.
C++ mapping extensions support ordered premap,
pretransform and posttransform operations; no EMC2 dependency is required.}
\value{Model constructors return a byom_model. design_matrix returns a list with
matrix and names. sample_mcmc returns a byom_fit with joint draw arrays,
costs and adaptation diagnostics. \code{stopping} gives the retained count per
chain, the last enabled diagnostics and the reason sampling ended
(\code{targets}, \code{max_iterations} or \code{iterations}).
\code{fixed_frequency} gives the learned
fraction of scheduled opportunities used by each fixed population-mean proposal.
For hierarchical models, \code{local_hmc_frequency} gives the frozen share of
sweeps using a local Hamiltonian proposal fitted to discarded likelihood values.
The pilot groups these steps to match the likelihood cost of an ordinary sweep.
\code{posterior_mean} contains mean fixed coefficients, random deviations
(\code{effects}) and covariance matrices by random term. Each retained sweep
has equal weight. The means include intermediate Gibbs or corrected
Hamiltonian states at the target temperature (\code{intermediate_per_chain}
counts them). Draw arrays and stopping diagnostics use only sweep endpoints.
\code{population_axes} gives the frozen step sizes and
per-sweep frequencies of single-coefficient mean and scale proposals.
\code{stage_cost$axis_calibration} records their discarded likelihood evaluations.
\code{exploration} reports selected blocks, jump attempts and acceptances,
likelihood powers and adjacent swap counts. A single power of one indicates
that tempering was inactive. Draw arrays place chain and iteration first.
Use \code{\link{draws}} for parameter selections and ordinary covariance matrices.
diagnostics returns rank-normalized split Rhat and bulk effective sample sizes.}
\examples{
d <- data.frame(subject = factor(c("a", "a", "b", "b")), x = c(0, 1, 0, 1))
design_matrix(~ 1 + x, d)$matrix
m <- byom_model(location ~ 1 + x + (1 | subject), d)
print(m)
}
