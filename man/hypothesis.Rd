\name{hypothesis}
\alias{hypothesis}
\alias{print.byom_hypothesis}
\title{Test an effect, population mean or random-effect distribution with a Bayes factor}
\usage{
hypothesis(x, parameter = NULL, H0 = 0, fun = NULL,
           scale = NULL, formula = NULL,
           prior_draws = 10000L, seed = 20261006, from = NULL, to = NULL,
           selection = c("fixed", "mean", "variance", "covariance",
                         "correlation", "sd_ratio"), block = NULL)
\method{print}{byom_hypothesis}(x, ...)
}
\arguments{
  \item{x}{A posterior fit, or a hypothesis result for printing.}
  \item{parameter}{A two-sided formula such as \code{time ~ condition},
  a name from \code{\link{draws}}, or a pair of random coefficient names.}
  \item{H0}{Value under the equality hypothesis. The default is 1 for an SD
  ratio and 0 otherwise. Supply a positive variance or a nonzero covariance
  when testing those quantities.}
  \item{fun}{Function taking one named vector of fixed effects or population
  means and returning one finite real number. It must define a continuous
  scalar statistic with a finite, positive prior density at \code{H0}.}
  \item{formula}{A two-sided formula can also be supplied here. For a named
  quantity or \code{fun}, a one-sided formula groups rows as in \code{\link{draws}}.}
  \item{scale}{With a one-sided or two-sided formula, the default is
  \code{"linear"}. Without a formula, the default is \code{"coefficient"}.
  Choose \code{"natural"} to compare transformed values.}
  \item{selection}{The default, \code{"fixed"}, sets random deviations
  to zero. Choose \code{"mean"} to average over new levels of the
  grouping factors. Use \code{"variance"}, \code{"covariance"},
  \code{"correlation"} or \code{"sd_ratio"} to test how random coefficients
  vary across levels of a grouping factor.}
  \item{block}{Name of a covariance block or grouping factor, such as
  \code{"participant"}. Required only when the coefficient names match
  more than one block.}
  \item{from, to}{Compare two observed levels by subtracting \code{from}
  from \code{to}. For interactions supply one level per predictor in formula order.}
  \item{prior_draws}{Number of independent prior draws for fixed effects or
  population means when the prior density is estimated by logspline.}
  \item{seed}{Seed for prior draws and Huang--Wand auxiliary draws.}
  \item{...}{Unused print arguments.}
}
\description{
Use a single fit to assess evidence for an equality. For example,
\code{hypothesis(fit, time ~ condition)} tests whether the fixed
condition difference on the linear scale is zero.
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
\section{Testing a design effect}{
Choose one quantity per test. BYOM uses the design and level order,
so you can test a difference even if each condition has its own coefficient.
\describe{
\item{\code{cbind(pos, neg) ~ contrast(valence)}}{Compare \code{neg - pos}
averaged over conditions. For three or more parameters, choose the pair
with \code{from} and \code{to}.}
\item{\code{cbind(pos, neg) ~ contrast(valence):condition}}{Test how the
difference between the two parameters changes across conditions.}
\item{\code{time ~ condition}}{Second level minus first, averaged over
the other predictors. With more than two levels, specify \code{from} and
\code{to}. Factor levels follow their declared order. Text labels follow
their order of first appearance. Numeric values run from smallest to largest.}
\item{\code{time ~ condition:difficulty}}{The condition difference at the
second difficulty level minus the condition difference at the first.}
\item{\code{time ~ 1}}{The average over observed conditions.}
}
With a log link, the linear contrast compares log times. Use
\code{scale = "natural"} to compare times in seconds. The choice of
test is independent of how you entered the prior in \code{\link{prior}}.
}
\section{Testing a named quantity or function}{
On the coefficient scale, inspect the names with
\code{dimnames(draws(fit, "fixed", "coefficient"))[[3]]}.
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
\section{Testing variation across participants or items}{
For \code{(1 + condition | participant)}, the correlation describes whether
participants with higher intercepts tend to have larger condition effects.
It is a population correlation between random coefficients. To list the
coefficient names in each block, use
\preformatted{v <- draws(fit, "variance", "coefficient")
lapply(v, function(a) dimnames(a)[[3]])}

Choose names from one Huang--Wand or LKJ block on the coefficient scale.
\describe{
\item{\code{"correlation"}}{Two names. Choose a value strictly between
-1 and 1. The default tests zero correlation.}
\item{\code{"covariance"}}{Two names and a nonzero value. The prior density
of a covariance is infinite at zero. To test the absence of a linear
association, test zero correlation.}
\item{\code{"variance"}}{One name and a positive value. Zero is a boundary.
To test whether to include a random effect, compare the two models using
\code{\link{bridge_sampling}}.}
\item{\code{"sd_ratio"}}{Two names. The first coefficient's standard deviation
is divided by the second's within each draw. The default tests equal standard
deviations. Use a positive \code{H0} for another ratio.}
}

With \code{\link{huang_wand}()}, fixing a correlation also changes the prior
on the standard deviations. BYOM warns because a zero-correlation test can
give a different Bayes factor from fitting a separate model with independent
random effects and the original marginal standard deviation priors.
With \code{\link{lkj}()}, the standard deviations are independent of the
correlation matrix.
}
\section{How the densities are estimated}{
BYOM evaluates the Gaussian prior density analytically for linear
contrasts with a constant offset. When a Gaussian conditional distribution
is available, BYOM averages its posterior density at \code{H0} across
draws. This method is called Rao--Blackwellization.

For random coefficients, BYOM uses analytic prior densities for correlations
and variances, and numerical integration for covariances and SD ratios.
The ratio of two independent half-normal SDs has an analytic density.
Under Huang--Wand, BYOM draws auxiliary scales conditional on each sampled
covariance matrix, then averages densities from the conditional inverse-Wishart
distribution. Under LKJ, BYOM fits a logspline after applying Fisher's
transformation to correlations or taking the logarithm of variances,
SD ratios or absolute covariances. For a
covariance, it uses draws with the requested sign and weights the density
by the posterior probability of that sign. BYOM converts densities back to
the scale of \code{H0}.

Density estimation with \pkg{logspline} needs draws near \code{H0}.
Repeated values at \code{H0} in independent prior draws prevent a continuous
density test. When values repeat elsewhere, BYOM fits each density in
the interval around \code{H0} bounded by the nearest repeats or sample
extremes, then weights it by the probability of that interval.
If the requested value lies outside the draws used to fit a density,
BYOM returns \code{NA} with a warning. The density condition above also
applies to custom functions.
}
\value{
A \code{byom_hypothesis} object containing \code{BF01}, \code{BF10},
\code{log_BF01}, the prior and posterior densities, the posterior
\code{estimate} and the central 95\% \code{interval}. The estimate is the
posterior mean except for SD ratios. BYOM reports their median because the
mean can be infinite when the denominator approaches zero. The result
records the test settings and the density estimation \code{method}.

For conditional Gaussian and inverse-Wishart estimates, \code{mcse_log_BF01} reports
the Monte Carlo standard error of the log Bayes factor, estimated
using batch means. For other estimates this field is \code{NA}.
}
\references{
Heck, D. W. (2019). A caveat on the Savage--Dickey density ratio: The case of
computing Bayes factors for regression parameters.
\emph{British Journal of Mathematical and Statistical Psychology}, 72, 316--333.
\doi{10.1111/bmsp.12150}.

Huang, A. and Wand, M. P. (2013). Simple marginally noninformative prior
distributions for covariance matrices. \emph{Bayesian Analysis}, 8, 439--452.
\doi{10.1214/13-BA815}.

Oberauer, K., Musfeld, P. and Aust, F. (2026). Reliability, bias, and computational
cost of estimating the Bayes factor using bridge sampling and the Savage--Dickey
density ratio. \emph{Behavior Research Methods}.
\doi{10.3758/s13428-026-03087-w}.
}
\seealso{\code{\link{draws}}, \code{\link{sample_prior}}, \code{\link{bridge_sampling}}}
\examples{
\dontrun{
# Use the fit from ?BYOM.
hypothesis(fit, location ~ condition)
hypothesis(fit, location ~ condition, from = 0, to = 1, H0 = .5)

# Test the same fixed difference using a function.
contrast <- function(p) p["location[condition=1]"] - p["location[condition=0]"]
hypothesis(fit, fun = contrast, H0 = 0.5, formula = ~ condition)

# Test the population mean averaged across the two conditions.
hypothesis(fit, parameter = "location", selection = "mean",
           scale = "natural", formula = ~ 1)

# Is the SD of participant intercepts 0.5?
hypothesis(fit, "(Intercept)", selection = "variance",
           block = "participant", H0 = 0.5^2)

# For a model fitted with (1 + condition | participant).
pair <- c("(Intercept)", "condition")
hypothesis(slope_fit, pair, selection = "correlation")
hypothesis(slope_fit, pair, selection = "covariance", H0 = 0.1)
hypothesis(slope_fit, pair, selection = "sd_ratio")
}
}
