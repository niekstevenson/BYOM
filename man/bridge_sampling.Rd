\name{bridge_sampling}
\alias{bridge_sampling}
\alias{bridge_sampling.byom_fit}
\alias{print.byom_bridge}
\title{Warp-III Marginal Likelihood Estimation}
\usage{
bridge_sampling(x, ...)
\method{bridge_sampling}{byom_fit}(x, cores = 1L, repetitions = 1L, seed = 20261006,
                model = NULL)
\method{print}{byom_bridge}(x, ...)
}
\arguments{
  \item{x}{A complete posterior \code{byom_fit} returned by
  \code{sample_mcmc()}; for printing, a \code{byom_bridge}.}
  \item{cores}{Maximum number of native worker threads. Providers without a
  native worker entry point are evaluated on the calling thread.}
  \item{repetitions}{Number of independent Gaussian proposal repetitions.
  The fitted warp and posterior evaluations are reused.}
  \item{seed}{Nonnegative integer seed for auxiliary and proposal generation.}
  \item{model}{The original \code{byom_model}, needed when \code{x} does not
  retain live likelihood providers, including older fits or fits restored from
  disk. Reconstruct its native providers after restarting R. The model and its
  likelihood must describe exactly the fitted target.}
  \item{...}{Unused print arguments.}
}
\description{
Estimates the marginal likelihood using complete joint posterior draws,
the declared priors, and the original likelihood.
Target evaluation, warping and bridge solving run in C++.
}
\details{
\code{assess(x, method = "evidence")} uses this estimator and reports
\eqn{-2\log p(y\mid M)} alongside the log evidence and bridge diagnostics.
Evidence assessments passed through \code{compare()} to
\code{model_average(..., method = "bma")} reuse the stored estimates.
An existing result can also be supplied as \code{assess(x, method = "evidence", bridge = result)}
or in the named \code{bridge} list of \code{model_average()}.
Model evidence evaluates the full prior specification. It can favor different
models from LOO even when both calculations are correct; see the
\href{https://mc-stan.org/loo/articles/online-only/faq.html}{loo cross-validation FAQ}.

Models with any \code{\link{lkj}()} term use the conditional representation.
When all terms use Huang--Wand priors, the first quarter of each chain fits
two representations and the second
quarter selects the one with lower mean log-target minus normalized Gaussian
log-proposal density. Both targets have the same evidence, so this compares
posterior-to-proposal Kullback--Leibler divergence. The selected representation
is refitted on the entire first half; the remaining half estimates the bridge.
This is a density-fit criterion, not a guarantee of optimal bridge variance.

The conditional representation fits likelihood quadratics to cached factor
values and combines them with the Gaussian coefficient priors. Sparse Cholesky
coordinates standardize fixed and random coefficients conditional on covariance.

In the collapsed representation, conditional Huang--Wand auxiliary scales are drawn for each saved covariance
matrix, then the covariance matrices are integrated out analytically. This
reduces the bridge dimension without changing the evidence or likelihood cache.

A sparse change of basis exposes independent likelihood predictors and retains
all remaining coefficient directions. Those remaining directions are whitened
conditionally using the fixed Gaussian prior and the expected covariance
precision at a reference determined by the predictors and fitting draws.
Triangular polynomial shifts
straighten predictor relationships within factors. Polynomial degree and order
are selected by blocked cross-validation within the fitting half of each chain.
Both representations use coordinatewise Yeo--Johnson powers to reduce skewness. Their powers are
restricted to [0, 2], preserving a bijection of the real line. All transformation
Jacobians and prior normalization constants are included. Fitting these maps
requires no additional likelihood evaluations.

The final affine covariance is regularized using oracle-approximating shrinkage
on standardized coordinates. Warp-III symmetrizes the transformed target and
bridges it against a standard normal distribution. The optimal bridge equation
is solved in log space.

Cached posterior likelihoods are reused. New likelihood evaluations score
reflected posterior draws and both signs of each Gaussian proposal. Native
providers share a thread pool capped by \code{cores}; candidates are batched
within likelihood factors.

The likelihood must include every normalization constant required for model
evidence. Constants that can be omitted for MCMC cannot be omitted here.
The original likelihood, data, priors and cached draws must remain consistent;
passing \code{model} does not permit changing the fitted target.

The reported MCSE is conditional on the fitted warp and assumes adequate
posterior sampling and overlap. It uses the autocorrelation of the actual
posterior bridge contributions. Bridge-equation convergence does not establish
posterior convergence or reliable evidence. Repetitions vary only the Gaussian
proposals, sharing the auxiliary draws and fitted map: their spread does not
measure all posterior Monte Carlo uncertainty.
The dense affine fit requires quadratic storage in the joint parameter
dimension; shrinkage does not guarantee adequate overlap in large models.
}
\value{
A \code{byom_bridge} list containing:
\itemize{
  \item \code{logml}, \code{mcse}: per-repetition log marginal likelihood
  estimates and conditional log-scale Monte Carlo standard errors.
  \item \code{posterior_ess}: effective draws for the posterior bridge
  contributions; \code{proposal_ess}: effective draws from the concentration
  of the independent proposal contributions.
  \item \code{overlap}: estimated bridge overlap, with one representing
  perfectly matched distributions and small values indicating poor overlap.
  \item \code{converged}, \code{iterations}: bridge-equation convergence and
  solver iteration counts for each repetition.
  \item \code{dimension}, \code{shrinkage}, \code{fitting_draws},
  \code{evaluation_draws}: warp dimension, fitted shrinkage, and draw counts.
  \item \code{representation}: the selected \code{"conditional"} or
  \code{"collapsed"} representation; \code{selection_scores}: their validation
  mean log-target minus log-proposal densities (lower is better).
  \item \code{cost}: added likelihood rows, callbacks, observations and batching.
  \item \code{seconds}, \code{wall_seconds}: component and total elapsed times.
  \item \code{model}, \code{observations}: the model specification and likelihood
  metadata used to match cached results to subsequent assessments.
}
}
\references{
Meng, X.-L. and Schilling, S. (2002). Warp bridge sampling.
\emph{Journal of Computational and Graphical Statistics}, 11, 552--586.
\doi{10.1198/106186002457}.

Micaletto, G. and Vehtari, A. (2026). Bridge Sampling Diagnostics.
\url{https://arxiv.org/html/2508.14487v3}.

Yeo, I.-K. and Johnson, R. A. (2000). A new family of power transformations
to improve normality or symmetry. \emph{Biometrika}, 87, 954--959.
\doi{10.1093/biomet/87.4.954}.
}
\seealso{\code{\link{sample_mcmc}}, \code{\link{diagnostics}}}
\examples{
\dontrun{
evidence <- bridge_sampling(fit, cores = 8, repetitions = 2)
print(evidence)
# With a reconstructed model supplying live native likelihoods:
evidence <- bridge_sampling(saved_fit, model = model, cores = 8)
}
}
