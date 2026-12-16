\name{lkj}
\alias{lkj}
\alias{huang_wand}
\alias{half_normal}
\alias{half_t}
\alias{normal}
\alias{covariance_model}
\alias{covariance_parameters}
\title{Priors for random-effect covariance matrices}
\description{
How much do participants differ in their baseline scores? Do those with
higher baselines also show larger condition effects? In a model with
random intercepts and slopes, the covariance matrix describes the
variation in each and their association across participants.

Use \code{covariance} in \code{\link{byom_model}} or \code{\link{coefficient_model}}
to set a prior on this matrix.
The default is Huang--Wand. Use \code{lkj()} to specify the correlation
and standard deviation priors independently. Use \code{covariance_model()}
to build the matrix from named parameters.
}
\usage{
huang_wand(df = 2, scale = 1)
lkj(eta = 1, sd = half_normal())
half_normal(scale = 1, dim = NULL)
half_t(df, scale = 1, dim = NULL)
normal(mean = 0, sd = 1, dim = NULL)
covariance_model(parameters, covariance)
covariance_parameters(x)
}
\arguments{
\item{df}{Positive degrees of freedom.}
\item{scale}{Positive scale, shared or one per random coefficient. For Huang--Wand and
LKJ, named scales are matched to coefficient names within the term.}
\item{eta}{Positive LKJ shape. A value of one gives a uniform density over
correlation matrices. Larger values concentrate correlations closer to zero.}
\item{sd}{For \code{lkj}, the prior on the standard deviations. For
\code{normal}, the standard deviation of each entry.}
\item{mean}{Normal prior mean.}
\item{dim}{For custom parameters, a vector length or a pair of matrix dimensions.
The default gives one value per coefficient of the term. Use \code{dim = 1}
for a scalar shared across coefficients.}
\item{parameters}{Named list of independent \code{normal}, \code{half_normal}
or \code{half_t} priors. Supply scalar values or one per entry in column order.}
\item{covariance}{Function of the named parameters returning a symmetric
positive-definite matrix in coefficient order.}
\item{x}{Posterior fit or prior draws.}
}
\details{
Pass one prior to \code{covariance} for all terms, or a named list by grouping
factor or covariance block. Join nested grouping names with \code{:}.
A term name takes precedence over its grouping factor. Other terms use
the prior from the model specification.

Under Huang--Wand, each standard deviation has a marginal half-Student
distribution with the specified degrees of freedom and scale. The standard
deviations and correlations are dependent. Under LKJ the correlation
matrix has density proportional to \eqn{|R|^{\eta-1}}{det(R)^(eta - 1)} and is independent
of the standard deviations. With one coefficient only the scale prior matters.

Use \code{\link{sample_prior}} and \code{\link{draws}} to see how much
variation a prior allows. For example, \code{draws(p, "variance",
"coefficient")} gives a variance for each random coefficient and each
draw in \code{p}. Use \code{\link{hypothesis}} to test a correlation,
covariance, variance or ratio of standard deviations within one block.
}
\section{Custom covariance matrices}{
\code{covariance_model()} compiles the expression once. The sampler evaluates
and differentiates it in C++. Use local assignments, numeric constants, captured
numeric matrices, \code{+}, \code{-}, \code{*}, \code{\%*\%}, \code{^2},
\code{t}, \code{diag}, \code{rbind}, \code{cbind}, \code{exp}, \code{tanh}
and one-argument \code{solve}. Vectors are columns. \code{diag} puts the
entries of a column on the diagonal. Elementwise operations accept conformable
arrays or a scalar. Specify any identifying constraints in the expression.

Read or assign entries with \code{L[i, j]}, rows with \code{L[i, ]}, columns
with \code{L[, j]} or single entries in column order with \code{L[i]}.
Indices must be fixed positive integers. Rows and columns retain their
orientation. Assign a scalar or one value per selected entry.

Priors apply before assignment. For a normal entry, \code{L[1, 1] <- exp(L[1, 1])}
gives a lognormal loading. For a half-normal loading, declare a separate
\code{a = half_normal(dim = 1)} and use \code{L[1, 1] <- a}. BYOM samples only the
entries that contribute to the covariance matrix.
}
\value{
\code{huang_wand()}, \code{lkj()} and \code{covariance_model()} return a
covariance specification. The other constructors return parameter priors.

\code{covariance_parameters()} returns draws of the named parameters in
\code{covariance_model()}, grouped by term and then by parameter.
Arrays have chain and iteration dimensions followed by rows and, for multiple
columns, columns. Values include indexed assignments to the named parameters.
Unused entries without an assigned value are \code{NA}. Use
\code{\link{draws}(x, "covariance", "coefficient")} for the implied matrices
under any covariance prior. For example, if the model uses a shared
standard deviation \code{s}, \code{covariance_parameters()} gives
\code{s} and the matrix diagonal contains \code{s^2}.
}
\examples{
d <- expand.grid(subject = letters[1:4], item = LETTERS[1:3], x = c(-1, 1))
m <- byom_model(location ~ 1 + x + (1 + x | subject) + (1 | item), d,
  covariance = list(subject = lkj(2, half_t(4, c(1, 0.5))),
                    item = huang_wand(scale = 0.3)))
draws(sample_prior(m, 4), "covariance", "coefficient")

# A common scale and a fixed correlation matrix.
R <- matrix(c(1, .3, .3, 1), 2)
prior <- covariance_model(list(s = half_normal(1, dim = 1)),
                          function(s) s^2 * R)
m <- byom_model(y ~ 1 + x + (1 + x | subject), d, covariance = prior)
p <- sample_prior(m, 4)
covariance_parameters(p)[[1]]$s
draws(p, "covariance", "coefficient")[[1]]

# Two factors with positive leading loadings and one fixed zero.
prior <- covariance_model(
  list(Lambda = normal(dim = c(5, 2)), psi = half_normal()),
  function(Lambda, psi) {
    Lambda[1, 2] <- 0
    Lambda[1, 1] <- exp(Lambda[1, 1])
    Lambda[2, 2] <- exp(Lambda[2, 2])
    Lambda \%*\% t(Lambda) + diag(psi^2)
  }
)
d <- expand.grid(subject = letters[1:4], x = factor(1:5))
m <- byom_model(y ~ 1 + (0 + x | subject), d, covariance = prior)
covariance_parameters(sample_prior(m, 4))[[1]]$Lambda[1, 1, , ]
}
\seealso{\code{\link{byom_model}}, \code{\link{coefficient_model}}, \code{\link{byom_graph}}}
