\name{lkj}
\alias{lkj}
\alias{huang_wand}
\alias{half_normal}
\alias{half_t}
\title{Priors for random-effect covariance matrices}
\description{
Specify the population covariance of a Gaussian random-effects term.
The default is Huang--Wand. Use \code{lkj()} to specify the correlation
and standard deviation priors independently.
}
\usage{
huang_wand(df = 2, scale = 1)
lkj(eta = 1, sd = half_normal())
half_normal(scale = 1)
half_t(df, scale = 1)
}
\arguments{
\item{df}{Positive degrees of freedom.}
\item{scale}{Positive scale, shared or one per random coefficient. A named
vector is matched to the coefficient names within the term.}
\item{eta}{Positive LKJ shape. A value of one gives a uniform density over
correlation matrices. Larger values concentrate correlations closer to zero.}
\item{sd}{Independent priors on the random-effect standard deviations.}
}
\details{
Pass one prior to \code{covariance} for all terms, or a named list by grouping
factor or covariance block. Join nested grouping names with \code{:}.
A term name takes precedence over its grouping factor. Unspecified terms
keep their original prior.

Under Huang--Wand, each standard deviation has a marginal half-Student
distribution with the specified degrees of freedom and scale. The standard
deviations and correlations are dependent. Under LKJ the correlation
matrix has density proportional to \eqn{|R|^{\eta-1}} and is independent
of the standard deviations. With one coefficient only the scale prior matters.

BYOM uses the conjugate covariance updates for Huang--Wand terms.
For LKJ it updates levels conditionally and makes a Metropolis-corrected
Hamiltonian update of their covariance using only the random effects.
}
\value{
\code{huang_wand()} and \code{lkj()} return a covariance specification.
\code{half_normal()} and \code{half_t()} return a scale specification for \code{lkj()}.
}
\examples{
d <- expand.grid(subject = letters[1:4], item = LETTERS[1:3], x = c(-1, 1))
m <- byom_model(location ~ 1 + x + (1 + x | subject) + (1 | item), d,
  covariance = list(subject = lkj(2, half_t(4, c(1, 0.5))),
                    item = huang_wand(scale = 0.3)))
draws(sample_prior(m, 4), "covariance", "coefficient")
}
\seealso{\code{\link{byom_model}}, \code{\link{coefficient_model}}, \code{\link{byom_graph}}}
