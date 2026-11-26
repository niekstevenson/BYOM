\name{draws}
\alias{draws}
\alias{sample_prior}
\title{Extract parameters and population moments from joint draws}
\description{One interface for prior and posterior draws, on coefficient,
linear predictor or natural parameter scales. Every result retains joint
chain and iteration alignment.}
\usage{
draws(x, selection = c("individual", "mean", "variance", "covariance", "correlation"),
  scale = c("natural", "linear", "coefficient"), formula = NULL,
  regenerate = NULL, seed = 20260812)
sample_prior(model, iterations = 1000L, seed = 20260812, effects = TRUE)
}
\arguments{
\item{x}{Posterior draws from sample_mcmc or prior draws from sample_prior.}
\item{selection}{Individual parameters, or a population mean, variance, covariance
or correlation conditional on each joint population draw.}
\item{scale}{Natural applies the links, offsets and multipliers declared in the
model; linear returns parameters before the final link; coefficient returns the model's
fixed coefficients or separate random-term quantities.}
\item{formula}{Optional one-sided reporting formula on existing model rows.
For example, \code{~ A} retains A, \code{~ A * B} retains A and B, and \code{~ 1}
averages all nongroup design conditions. For means, integrate all random-effect
populations and average row means across grouping identities; a bar is rejected.
For individuals, a bar such as \code{~ A | participant} selects a focal grouping
key; without a bar all grouping identities remain separate. Population variance,
covariance and correlation return results for every random grouping structure;
a bar optionally selects one. Addition and colon also specify retained variables.
Not available on the coefficient scale. Explicit graphs need aligned reporting
data for formulas and declared grouping tuples for population dispersion.}
\item{regenerate}{Grouping names whose effects should be generated from each
joint population draw, such as \code{"participant"} or
\code{c("participant", "item")}. NULL or an empty character vector retains
existing effects. Composite names use colons, such as \code{"site:participant"}.
Explicit graphs without grouping metadata use random term names.
Available only for \code{selection = "individual"}.}
\item{model}{A BYOM model or fitted object declaring the prior. A likelihood
provider is unnecessary for prior draws.}
\item{iterations}{Number of independent prior draws, returned as one chain.}
\item{seed}{Nonnegative integer seed.}
\item{effects}{Generate random-level effects as well as population draws.
FALSE saves storage; the same seed gives identical fixed and covariance draws.
Individual selections require the level effects.}
}
\details{
On the coefficient scale, mean returns fixed coefficients beta, individual
returns random deviations by term and level, and variance/covariance/correlation
return each random term's population covariance quantities as ordinary Sigma,
not packed sampler coordinates. Without random effects, individual returns the
fixed coefficients directly and there are no population covariance matrices.
On linear and natural
scales, individual parameters include fixed and all present random effects.
When a native mapping factory is supplied, individual extraction executes its
operations on the original observation rows before formula averaging. Natural
outputs include posttransform operations; linear outputs stop before the link.
Population selections instead integrate all present Gaussian random terms;
they measure population heterogeneity, not posterior uncertainty in the means.

Regeneration replaces every level of the selected grouping structures before
mapping and condition averaging. All terms sharing a selected grouping are
regenerated together. Existing design rows determine which observations share
each effect; unselected effects, population coefficients and covariances retain
their joint draw alignment. A term's generated values for a given seed do not
depend on which other groups are selected. No MCMC or likelihood evaluation is
performed, and the original draws are unchanged. Prior draws without stored
effects require regenerating all groups for individual extraction.

Reporting formulas give distinct combinations of omitted nongroup design
variables equal weight; a combination's weight is divided across its present
rows. Missing cells are not created. Population means average the already
integrated row means into one profile, without conditioning on fitted effects.

Population variance, covariance and correlation are computed separately for each
random grouping structure. For grouping g, they describe variation across a new
unit's conditional mean after integrating all other random-effect populations:
\deqn{C_g = \mathrm{Cov}_g\{E_{-g}[h(\eta)\mid g]\}.}
For example, participant covariance describes covariance across new participants
in their item-marginal parameters. It does not average a finite set of fitted
items. On nonlinear scales the group covariances need not add up to the total
covariance of a new participant--item pair.

All grouping structures are returned automatically; \code{~ A | participant}
selects just the participant result. Repeated terms with the same grouping tuple
contribute to one result. A composite grouping tuple can be selected with
\code{~ A | site + participant}. For fitted individual summaries, such enclosing
keys are needed if participant labels are reused across sites.

For natural parameters, transformation and integration precede condition
averaging. If W contains condition weights, M the cell means and C_g a group's
covariance of conditional cell means, the results are W M and W C_g W-transpose.
Correlations are recomputed afterward. These are moments of condition averages,
not a mixture over a randomly selected cell.

Identity, exponential and probit links support Gaussian population moment
identities; probit covariance uses deterministic numerical special functions.
Logit supports individual parameters only. Population moments use no inner
participant simulation, model likelihood evaluations or delta-method approximations.
Trend trajectories, arbitrary provider operations and likelihood bounds are
not integrated. The model's links must match the provider's interpretation.

Means-only selections avoid joint covariance computation. Huang--Wand scales
have heavy tails: exponential moments may overflow, and their averages over
the prior or posterior need not exist. Retain the per-draw distribution rather
than assuming a finite posterior average. Correlation is undefined at zero variance.
}
\value{
Mapped arrays have dimensions chain, iteration, row, parameter. Covariance and
correlation append a second row and parameter dimension. Without a formula,
individual queries retain original rows, while population queries retain only
distinct numerical design rows (fixed designs, random designs and term presence),
independent of the number of fitted levels. With a formula, rows are retained
condition cells. Covariance storage is quadratic in the requested design rows
and parameters.

Population variance/covariance/correlation always return a named list by grouping
structure, even when there is only one. Means return an array without a formula
and a single-element list named \code{all} with a formula. Individual queries
return an array without a formula and a named list by fitted grouping key with
a formula.

Coefficient means return an array ordered chain, iteration, coefficient.
Other coefficient selections return a named list by random term: individual
arrays add level and coefficient dimensions; variance adds one coefficient
dimension; covariance/correlation add two coefficient dimensions.

sample_prior returns a byom_prior with model, joint draw arrays and zero
likelihood cost. The same draws interface accepts it and a posterior fit.
}
\examples{
d <- expand.grid(A = c("low", "high"), B = c("left", "right"),
                 participant = c("a", "b"))
m <- byom_model(rate ~ A * B + (1 | participant), d,
                fixed_prior_scale = .5, huang_wand_scale = .3, links = "exp")
p <- sample_prior(m, 20, seed = 7)
draws(p, "mean", "natural", ~ A)
draws(p, "covariance", "linear", ~ A)
draws(p, "individual", "coefficient")
draws(p, "individual", "natural", ~ A, regenerate = "participant", seed = 8)
}
