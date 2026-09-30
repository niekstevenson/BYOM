\name{coefficient_model}
\alias{coefficient_model}
\title{Compile a hierarchy of observation-model coefficients}
\usage{
coefficient_model(designs, data, group, likelihood = NULL,
  mean_designs = NULL, prior = list(), blocks = NULL,
  constants = numeric(), links = character(), offset = 0, multiplier = 1,
  target_id = "", observation_count = NULL)
}
\arguments{
\item{designs}{Named list of numerical observation matrices. List names identify
parameters; column names identify shared coefficients.}
\item{data}{Observation rows containing the grouping identifier and covariates
needed for reporting formulas. Do not include response or administrative columns.}
\item{group}{Name of one grouping column. Groups use first-observed order.}
\item{likelihood}{Optional native BYOM provider. Each factor receives a group's
complete sampled coefficient vector, in first-occurrence column order.}
\item{mean_designs}{Optional named list of group-by-population-coefficient
matrices, named by sampled coefficient. Row names identify groups; column names
identify distinct population coefficients. Omitted coefficients use an intercept.}
\item{prior}{List with \code{mean} and full Gaussian \code{covariance} for
population coefficients, Huang--Wand \code{df}, and \code{scale} for sampled
coefficients. Names align coordinates. Defaults are zero mean, covariance
\eqn{100I}, two degrees of freedom, and unit scale.}
\item{blocks}{Optional named partition of sampled coefficient names into
independent Huang--Wand covariance blocks. The default is one full block.}
\item{constants}{Named coefficient values excluded from the sampling state.
Infinite values are allowed only for constant-only observation parameter rows.}
\item{links, offset, multiplier}{Parameter transformations, applied after the
observation design: \code{offset + multiplier * link(value)}.}
\item{target_id}{Identifier for checkpoint target checks.}
\item{observation_count}{One positive integer or one per group. Defaults to the
number of observation rows belonging to each group.}
}
\description{Compiles group coefficients as a Gaussian mixed model and retains a
second design graph for the same draws on observation parameters. Population
reporting uses the existing analytic Gaussian moment engine.}
\value{A \code{byom_model} accepted by \code{sample_mcmc} and \code{sample_prior}.}
\seealso{\code{\link{parameter_designs}}, \code{\link{draws}},
\code{\link{coefficient_draws}}}
