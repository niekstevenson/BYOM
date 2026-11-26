\name{coefficient_draws}
\alias{coefficient_draws}
\title{Complete group coefficients before observation mapping}
\usage{coefficient_draws(x, regenerate = NULL, seed = 20260812)}
\arguments{
\item{x}{Posterior or prior draws from \code{coefficient_model()}.}
\item{regenerate}{Grouping names to regenerate conditional on each population
draw, as in \code{draws()}. NULL retains existing effects.}
\item{seed}{Nonnegative integer seed for regeneration.}
}
\description{Returns the complete coefficient vectors supplied to group
likelihood factors: the population contribution plus the random deviation,
before applying the observation design or links. Fixed constants are excluded.
This is intended for provider packages that simulate observations from these
coefficient vectors.}
\value{An array with dimensions chain, iteration, group and coefficient.}
\details{Unlike \code{draws(x, "individual", "coefficient")}, which returns
random deviations, this function includes the population contribution.
\code{draws(x, "individual", "linear")} also applies the observation design.}
\seealso{\code{\link{coefficient_model}}, \code{\link{draws}}}
