\name{hypothesis}
\alias{hypothesis}
\alias{print.byom_hypothesis}
\title{Savage--Dickey Tests of Population Means}
\usage{
hypothesis(x, parameter = NULL, H0 = 0, fun = NULL,
           scale = c("coefficient", "linear", "natural"), formula = NULL,
           prior_draws = 10000L, seed = 20261006)
\method{print}{byom_hypothesis}(x, ...)
}
\arguments{
  \item{x}{A \code{byom_fit}; for printing, a \code{byom_hypothesis}.}
  \item{parameter}{Name of one population mean. Supply this or \code{fun}.}
  \item{H0}{Scalar value under the equality hypothesis.}
  \item{fun}{Function taking one named vector of population means and returning
  one finite real number. It must define a continuous scalar statistic with a
  finite, positive prior density at \code{H0}.}
  \item{scale, formula}{Scale and optional condition-averaging formula, as in
  \code{draws(x, "mean", scale, formula)}. Formula queries require linear or
  natural scale. Natural means integrate over new individuals' population
  distributions before averaging conditions.}
  \item{prior_draws}{Number of independent draws from the fitted model's declared
  prior when an analytic prior density is unavailable.}
  \item{seed}{Seed for those prior draws. Does not change R's random state.}
  \item{...}{Unused print arguments.}
}
\description{
Tests one equality of population means using one posterior fit and its declared
prior. No second fitted model or additional likelihood evaluations are required.
}
\details{
Let \eqn{g} be the selected mean or function. The null model is defined by
conditioning the fitted model's joint prior on \eqn{g = H0}, with the same
likelihood. The reported \code{BF01} is the posterior density of \eqn{g} at
\code{H0} divided by its prior density; \code{BF10} is its reciprocal. Thus values
of \code{BF01} above one favor the equality over the fitted unrestricted model.
Other parameters need not be independent of \eqn{g} under the prior.

The null inherits the conditional prior of every nuisance parameter, including
random effects and covariance parameters. This is not a comparison with a model
that removes a random effect or assigns different nuisance priors. Separate
scalar Bayes factors must not be multiplied to obtain a joint equality test.

The function's coordinate is part of the null specification: different functions
with the same zero set can induce different conditional nuisance priors.
Smooth one-to-one scalar re-expressions with nonzero derivative at the null
preserve the ratio. For example, \code{exp(a - b) = 1} is equivalent to
\code{a - b = 0}; \code{exp(a) - exp(b) = 0} need not define the same null prior.

Affine contrasts use the exact Gaussian prior density. Where a centered Gaussian
conditional is available, C++ averages its exact posterior ordinates
(Rao--Blackwellization). This conditions on the participant coefficients that
determine the likelihood, and retains the fitted covariance uncertainty.
Other ordinates use the compiled \pkg{logspline} density estimator, with automatic
knot selection. Supported scalar exp/log and probit/logit re-expressions are
evaluated on their underlying coordinate, with matching Jacobians in both densities.

Coefficient names are the last dimnames of \code{draws(x, "mean", "coefficient")}.
Mapped names are \code{parameter[row]} when more than one design row remains,
or just \code{parameter} for a single row. Rows follow the names returned by
\code{draws()}. The same mapping and formula are applied to prior and posterior.

Checks reject nonscalar, nonfinite and constant statistics, discrete prior draws,
and recognizable singular or boundary nulls such as a squared contrast at zero.
Arbitrary user functions cannot be certified automatically: the stated density
condition remains necessary. A null outside the sampled range returns \code{NA}
with a warning instead of extrapolating a logspline density. This indicates
insufficient draws there, not proof that the hypothesis is invalid. Reliable
Bayes factors also require adequate posterior exploration near the null.
}
\value{
A \code{byom_hypothesis} list containing \code{BF01}, \code{BF10},
\code{log_BF01}, the prior and posterior densities, posterior \code{estimate}
and central 95\% \code{interval} for the statistic, and density estimation
\code{method}s. \code{mcse_log_BF01} is a batch-means Monte Carlo standard error
when conditional Gaussian ordinates are used, otherwise \code{NA}; it does not
measure posterior nonconvergence or density-fitting error. The requested
\code{H0}, \code{parameter}, \code{scale}, and \code{formula} are retained.
}
\references{
Heck, D. W. (2019). A caveat on the Savage--Dickey density ratio: The case of
computing Bayes factors for regression parameters.
\emph{British Journal of Mathematical and Statistical Psychology}, 72, 316--333.
\doi{10.1111/bmsp.12150}.

Oberauer, K., Musfeld, P. and Aust, F. (2026). Reliability, bias, and computational
cost of estimating the Bayes factor using bridge sampling and the Savage--Dickey
density ratio. \emph{Behavior Research Methods}.
\doi{10.3758/s13428-026-03087-w}.
}
\seealso{\code{\link{draws}}, \code{\link{sample_prior}}, \code{\link{bridge_sampling}}}
\examples{
\dontrun{
hypothesis(fit, parameter = "mean:drift", H0 = 0)
hypothesis(fit, fun = function(p) p["mean:drift_A"] - p["mean:drift_B"])
hypothesis(fit, parameter = "drift", H0 = 1, scale = "natural", formula = ~ 1)
}
}
