\name{new_individuals}
\alias{new_individuals}
\title{Draw new individuals conditional on population draws}
\usage{new_individuals(x, seed = 20260812)}
\arguments{
\item{x}{A BYOM posterior, prior, or new-individual draw container.}
\item{seed}{A nonnegative integer random seed.}
}
\description{Retains each joint fixed-effect and covariance draw and replaces
fitted random effects with new Gaussian draws. Existing design rows and grouping
identities determine which observations share each newly generated individual.}
\value{A \code{byom_predictive} container accepted by \code{draws}. Its
coefficients remain aligned by chain and iteration. No likelihood is evaluated
and no fitted likelihood cache is copied.}
\seealso{\code{\link{draws}}, \code{\link{sample_prior}}}
