\name{coefficient_draws}
\alias{coefficient_draws}
\title{Extract combined coefficients for each level of a coefficient model}
\usage{coefficient_draws(x, regenerate = NULL, seed = 20260812)}
\arguments{
\item{x}{Prior or posterior draws from \code{\link{coefficient_model}}.}
\item{regenerate}{Grouping factor whose random effects should be generated
anew for each draw. The default keeps the original effects.}
\item{seed}{Nonnegative integer seed for regeneration.}
}
\description{
Returns the combined coefficients used by the likelihood before BYOM applies
the observation design or parameter transformations. Each vector includes
the fixed contribution for that level and its random effects. Constants are
excluded. Simulation code can use these coefficients directly.
}
\value{An array ordered by chain, iteration, level and coefficient.
For a model with \code{group = "participant"}, this is the
\code{participant} element of \code{draws(x, "combined", "coefficient")}.
With \code{\link{mixed}}, the level dimension indexes observed combinations
in \code{\link{likelihood_groups}} order. For example, each participant and
item pair includes both deviations. Use \code{draws(x, "combined", "coefficient")}
for separate participant and item arrays. With fixed effects alone and
\code{group = NULL}, the level dimension has length one.}
\seealso{\code{\link{draws}} for random effects alone, observation-specific
parameters and population summaries.}
\examples{
dat <- expand.grid(condition = 0:1, participant = c("P12", "P13"))
X <- design_matrix(~ condition, dat)$matrix
cm <- coefficient_model(list(location = X), dat,
                        group = "participant")
cp <- sample_prior(cm, 100)
coefficient_draws(cp)[1, 1, , ]
}
