\name{hypothesis}
\alias{hypothesis}
\alias{print.byom_hypothesis}
\title{Test a population mean or a contrast with a Bayes factor}
\usage{
hypothesis(x, parameter = NULL, H0 = 0, fun = NULL,
           scale = c("coefficient", "linear", "natural"), formula = NULL,
           prior_draws = 10000L, seed = 20261006)
\method{print}{byom_hypothesis}(x, ...)
}
\arguments{
  \item{x}{A posterior fit, or a hypothesis result for printing.}
  \item{parameter}{Name of one population mean. Supply this or \code{fun}.}
  \item{H0}{Scalar value under the equality hypothesis.}
  \item{fun}{Function taking one named vector of population means and returning
  one finite real number. It must define a continuous scalar statistic with a
  finite, positive prior density at \code{H0}.}
  \item{scale, formula}{Scale and optional condition-averaging formula, as in
  \code{draws(x, "mean", scale, formula)}. Formula queries require linear or
  natural scale. On the natural scale, BYOM first averages over new levels of all
  grouping factors and then over conditions.}
  \item{prior_draws}{Number of independent draws from the fitted model's declared
  prior when an analytic prior density is unavailable.}
  \item{seed}{Seed for those prior draws.}
  \item{...}{Unused print arguments.}
}
\description{
Do two conditions have the same population mean? Use \code{hypothesis()}
to compare a specified equality with the unrestricted model using one
posterior fit. Choose \code{parameter} to test one mean or \code{fun}
to test a contrast, such as the difference between two means.
}
\details{
\code{BF01} measures support for the equality relative to the unrestricted
model. For example, \code{BF01 = 3} means that the data are three times
as probable under the equality. \code{BF10} gives the reciprocal comparison.

The Savage--Dickey ratio divides the posterior density at \code{H0} by
the prior density there. Under the equality, the other parameters keep
the fitted joint prior conditional on that equality. For example, testing
a zero population slope allows participants to differ in their slopes.
Testing several equalities jointly requires their joint density.
}
\section{Choosing a parameter or contrast}{
On the coefficient scale, inspect the names with
\code{dimnames(draws(fit, "mean", "coefficient"))[[3]]}.
On the linear or natural scale, a single row uses the parameter name.
Multiple rows use \code{parameter[row]}, for example
\code{"location[condition=1]"}. The row labels come from \code{\link{draws}}.

Use a continuous scalar with a finite, positive prior density at the
value you test. For a difference, test \code{a - b} at zero directly.
Squaring the difference puts zero on the boundary and can make its
density infinite.

The choice of function helps define the conditional prior. A smooth
one-to-one transformation of the contrast with a nonzero derivative at
the null preserves the ratio. For example, \code{exp(a - b) = 1} gives
the same test as \code{a - b = 0}. The contrast \code{exp(a) - exp(b)}
can induce a different conditional prior at zero.
}
\section{How the densities are estimated}{
BYOM evaluates the Gaussian prior density analytically for linear
contrasts with a constant offset. When a Gaussian conditional distribution
is available, BYOM averages its posterior density at \code{H0} across
draws. This method is called Rao--Blackwellization. For other densities
BYOM uses \pkg{logspline}. For supported one-to-one transformations,
BYOM accounts for the change of scale in both densities.

Estimation needs sufficient prior and posterior draws near \code{H0}.
If the requested value lies outside the draws used to fit a density,
BYOM returns \code{NA} with a warning. The density condition above also
applies to custom functions.
}
\value{
A \code{byom_hypothesis} object containing \code{BF01}, \code{BF10},
\code{log_BF01}, the prior and posterior densities, the posterior
\code{estimate} and the central 95\% \code{interval}. The result records
the test settings and the density estimation \code{method}.

For the conditional Gaussian estimate, \code{mcse_log_BF01} reports
the Monte Carlo standard error of the log Bayes factor, estimated
using batch means. For other estimates this field is \code{NA}.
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
# Is the condition difference half a point? Use the fit from ?BYOM.
contrast <- function(p) p["location[condition=1]"] - p["location[condition=0]"]
hypothesis(fit, fun = contrast, H0 = 0.5, scale = "natural", formula = ~ condition)

# Test the population mean averaged across the two conditions.
hypothesis(fit, parameter = "location", H0 = 0, scale = "natural", formula = ~ 1)
}
}
