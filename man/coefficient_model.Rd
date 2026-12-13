\name{coefficient_model}
\alias{coefficient_model}
\title{Compile a hierarchy of observation-model coefficients}
\usage{
coefficient_model(designs, data, group = NULL, likelihood = NULL,
  mean_designs = NULL, prior = list(), covariance_blocks = NULL,
  likelihood_blocks = NULL,
  constants = numeric(), links = character(), offset = 0, multiplier = 1,
  target_id = "", observation_count = NULL, mapping = NULL, covariance = NULL)
}
\arguments{
\item{designs}{Named list of numerical observation matrices. List names identify
parameters; column names identify shared coefficients.}
\item{data}{Observation rows containing the grouping identifier and covariates
needed for reporting formulas. Do not include response or administrative columns.}
\item{group}{Name of one grouping column. Groups use first-observed order.
\code{NULL} fits one individual, with a Gaussian coefficient prior and no random effects.}
\item{likelihood}{Optional native BYOM provider. Each factor receives a group's
complete sampled coefficient vector, in first-occurrence column order.}
\item{mean_designs}{Optional named list of group-by-population-coefficient
matrices, named by sampled coefficient. Row names identify groups; column names
identify distinct population coefficients. Omitted coefficients use an intercept.}
\item{prior}{List with \code{mean} and full Gaussian \code{covariance} for
population coefficients (individual coefficients when \code{group = NULL}), Huang--Wand \code{df}, and \code{scale} for sampled
coefficients. Names align coordinates. Defaults are zero mean, covariance
\eqn{100I}, two degrees of freedom, and unit scale.}
\item{covariance}{A \code{\link{huang_wand}()} or \code{\link{lkj}()} prior,
or a named list by covariance block. Omit \code{df} and \code{scale} from
\code{prior} when using this argument. The fixed-effect prior is unchanged.}
\item{covariance_blocks}{Optional named partition of sampled coefficient names into
independent covariance blocks. The default is one full block.}
\item{likelihood_blocks}{Optional named list of disjoint likelihood blocks, each
with \code{coefficients} (sampled coefficient names) and \code{likelihood}
(a native BYOM provider). The blocks must partition the sampled coefficients.
Each provider receives only its declared coefficients, in declaration order,
and a zero-based group index. Blocks retain the full population covariance and
are updated conditionally in sequence within each group. Supply either
\code{likelihood} or \code{likelihood_blocks}.}
\item{constants}{Named coefficient values excluded from the sampling state.
Infinite values are allowed only for constant-only observation parameter rows.}
\item{links, offset, multiplier}{Parameter transformations, applied after the
observation design: \code{offset + multiplier * link(value)}.}
\item{mapping}{Optional factory accepting \code{population = FALSE} and returning
a native \code{ObservationMapping} pointer declared in \code{byom/mapping.hpp}.
Providers retain serializable preparation data in this factory. The native plans
map complete individual coefficient draws onto the original observation rows,
with linear outputs followed by natural outputs. With \code{population = TRUE},
the factory returns \code{NULL} if the declared reporting graph supports analytic
population moments, or raises an error for unsupported transformations. It runs
once per mapped query; coefficient-scale queries do not call it.}
\item{target_id}{Identifier for checkpoint target checks.}
\item{observation_count}{One positive integer or one per group, applied to each
likelihood block. A named list matching \code{likelihood_blocks} supplies separate
counts per block. Defaults to the number of observation rows belonging to each
group. These counts record likelihood cost; providers own their task data.}
}
\description{Compiles group coefficients as a Gaussian mixed model and retains a
second design graph for the same draws on observation parameters. Population
reporting uses the existing analytic Gaussian moment engine.}
\value{A \code{byom_model} accepted by \code{sample_mcmc} and \code{sample_prior}.}
\seealso{\code{\link{parameter_designs}}, \code{\link{draws}},
\code{\link{coefficient_draws}}}
\examples{
data <- data.frame(participant = c("p1", "p2"))
model <- coefficient_model(
  designs = list(a = matrix(1, 2, 1, dimnames = list(NULL, "a")),
                 b = matrix(1, 2, 1, dimnames = list(NULL, "b"))),
  data = data, group = "participant")
prior <- sample_prior(model, 10)
draws(prior, "covariance", "coefficient")
}
