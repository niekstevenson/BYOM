\name{bridge_sampling}
\alias{bridge_sampling}
\alias{bridge_sampling.byom_fit}
\alias{print.byom_bridge}
\title{Estimate model evidence with bridge sampling}
\usage{
bridge_sampling(x, ...)
\method{bridge_sampling}{byom_fit}(x, cores = 1L, repetitions = 1L, seed = 20261006,
                model = NULL, method = c("auto", "warp", "annealed"), ...)
\method{print}{byom_bridge}(x, ...)
}
\arguments{
\item{x}{A posterior fit from \code{\link{sample_mcmc}}, or a bridge
result for printing.}
\item{cores}{Maximum number of threads. Parallel likelihood evaluation
requires a provider that supports it.}
\item{repetitions}{Number of independent sets of proposals.
All repetitions share the posterior draws and fitted transformation.}
\item{seed}{Nonnegative integer seed for the auxiliary draws and proposals.}
\item{model}{Supply the original model if a saved fit cannot rebuild its
likelihood automatically. BYOM checks a supplied model at the first and last
saved draws of each chain. Fits returned by \code{\link{read_replication}}
use the simulated observations automatically.}
\item{method}{Use automatic selection (\code{"auto"}), Warp-III
(\code{"warp"}) or the annealed bridge (\code{"annealed"}).
Annealing requires at least one free covariance parameter.}
\item{...}{Additional arguments passed to the fitting method.}
}
\description{
Model evidence, also called the marginal likelihood, is the probability
or density of the data under a model, averaged over its prior.
\code{bridge_sampling()} estimates its logarithm from posterior draws.
Higher log evidence favors the model. For two models fitted to the same
data, subtracting the second log evidence from the first gives the log
Bayes factor in favor of the first model.
}
\details{
Model evidence depends on the full prior specification. It can favor
a different model from leave-one-out cross-validation even when both
calculations are correct. Use a likelihood that includes all normalizing
constants. If you supplied \code{observed}, the evidence covers both the
task outcomes and those measurements.

Use \code{\link{compare}} with \code{method = "evidence"} to compare
models on the \code{-2 * log_evidence} scale, where lower values are
better. Pass that comparison to \code{\link{model_average}} with
\code{method = "bma"} to reuse the estimates for Bayesian model averaging.
}
\section{Interpreting the diagnostics}{
Check that the posterior chains have mixed well with
\code{\link{diagnostics}}. Then check whether the bridge equation
converged, how well the proposal overlaps the posterior and how many
effective draws contributed to the estimate. Small overlap or low
effective sample sizes indicate that a few draws may dominate the result.

The Monte Carlo standard error (MCSE) measures uncertainty in log evidence
conditional on the fitted transformation. It accounts for autocorrelation
in the posterior contributions and assumes adequate overlap. Repeating
the calculation varies the proposals. The spread across
repetitions captures only that part of the uncertainty.
}
\section{How the estimate is calculated}{
BYOM fits a transformation to the first half of each chain. It estimates
the evidence with the second half. Warp-III reflects the transformed
posterior around zero and solves the bridge equation against a standard
normal distribution on the log scale.

For models with Huang--Wand priors throughout, BYOM fits two representations
on the first quarter of each chain. The conditional representation
standardizes the fixed and random effects given the covariance matrices.
The collapsed representation introduces auxiliary scales and integrates
out the covariance matrices analytically. BYOM selects the representation
with greater estimated overlap on the second quarter and refits it on
the full first half. Models with LKJ or custom covariance priors use
the conditional representation for Warp-III.

With \code{method = "auto"}, BYOM switches to annealing when the
held-out log density ratios predict fewer than one overlapping draw for
every available Warp-III representation and the model has free covariance
parameters. Choosing \code{"annealed"} skips the Warp-III fits.

The annealed bridge integrates the coefficients under a Gaussian
approximation and moves the covariance parameters along a sequence of
intermediate distributions. It corrects the approximation with the
original likelihood. Effects with the same likelihood factors form one
local block. In a crossed design, BYOM draws shared effects once per path
and averages the corrections for each local block conditional on those
effects. Measured covariates enter the joint density once per level.
Reverse paths include the saved draw in each block and are spaced evenly
through the second half of each chain.

BYOM uses stored likelihoods to fit the transformation. For a fit opened
with \code{\link{read_replication}}, BYOM recomputes the likelihood for
each posterior draw and includes this work in the reported cost.
Warp-III evaluates
the likelihood for reflected posterior draws and for both signs of each
Gaussian proposal. Its covariance fit needs memory proportional
to the square of the number of joint parameters.
}
\value{
A \code{byom_bridge} object with the following components.
\describe{
\item{\code{logml}, \code{mcse}}{Log evidence and its conditional
Monte Carlo standard error for each repetition.}
\item{\code{converged}, \code{iterations}}{Whether the bridge equation
converged and how many iterations the solver took.}
\item{\code{overlap}}{Estimated overlap between the transformed posterior
and the proposal. A value of one means the distributions match.}
\item{\code{posterior_ess}, \code{proposal_ess}}{Effective sample sizes
for the posterior and proposal contributions to the bridge.}
\item{\code{dimension}, \code{shrinkage}, \code{fitting_draws},
\code{evaluation_draws}}{Dimension, covariance shrinkage and draw counts
for fitting and estimation. For the annealed bridge, the evaluation
count is the number of paths in each direction and shrinkage applies
to the covariance coordinates.}
\item{\code{representation}, \code{selection_scores}}{The selected
representation and its comparison scores. Lower scores indicate greater
overlap. Missing scores indicate representations that were not evaluated.}
\item{\code{cost}, \code{seconds}, \code{wall_seconds}}{Additional
likelihood evaluations, time by component and total elapsed time.}
\item{\code{model}, \code{observations}}{Model and observation information
used to match the result to a fit.}
}
}
\references{
Neal, R. M. (2001). Annealed importance sampling.
\emph{Statistics and Computing}, 11, 125--139. \doi{10.1023/A:1008923215028}.

Meng, X.-L. and Schilling, S. (2002). Warp bridge sampling.
\emph{Journal of Computational and Graphical Statistics}, 11, 552--586.
\doi{10.1198/106186002457}.

Micaletto, G. and Vehtari, A. (2026). Bridge Sampling Diagnostics.
\url{https://arxiv.org/html/2508.14487v3}.

Yeo, I.-K. and Johnson, R. A. (2000). A new family of power transformations
to improve normality or symmetry. \emph{Biometrika}, 87, 954--959.
\doi{10.1093/biomet/87.4.954}.
}
\seealso{\code{\link{assess}} for scoring a model and
\code{\link{hypothesis}} for testing a single equality within a model.}
\examples{
\dontrun{
# Use the fit from the worked example in ?BYOM.
evidence <- bridge_sampling(fit, cores = 8, repetitions = 2)
print(evidence)
# Reuse the estimate to report evidence on the information criterion scale.
assess(fit, method = "evidence", bridge = evidence)
}
}
