\name{sample_mcmc}
\alias{sample_mcmc}
\alias{diagnostics}
\title{Fit a model and check the posterior draws}
\description{
\code{sample_mcmc()} runs Markov chain Monte Carlo (MCMC) to draw values
from the posterior distribution of your model parameters. BYOM runs four
chains by default. Check \code{fit$stopping} to see why sampling ended.
Use \code{diagnostics(fit)} to inspect individual parameters.
}
\usage{
sample_mcmc(model, iterations, chains = 4L, warmup = 500L,
  seed = 20260812,
  adapt = 4096L, store_predictors = FALSE,
  checkpoint = NULL, checkpoint_every = 1000L, resume = FALSE,
  progress = interactive(), cores = 1L,
  transport_acceptance = 0.65, coordinate_acceptance = 0.75,
  collapsed_batch = 1L, rhat = 1.1, ess = NULL, max_iterations = NULL,
  joint_hmc = TRUE, gradients = TRUE)
diagnostics(x)
}
\arguments{
\item{model}{A BYOM model with a likelihood for the observed data.
See \code{\link{byom_model}} or \code{\link{coefficient_model}}.}
\item{iterations}{Minimum number of posterior draws to keep per chain.
On resuming a fit, this includes the draws in the checkpoint.}
\item{chains}{Number of chains. Checking Rhat requires at least two.}
\item{warmup}{Maximum number of preliminary iterations per chain for
learning how to explore the posterior. Allow at least eight for models
with random effects.}
\item{seed}{Nonnegative integer controlling the random draws.}
\item{adapt}{Maximum number of additional iterations for refining
proposals after warmup. Set to zero to skip this phase.}
\item{store_predictors}{Save the linear predictors for each likelihood
factor at each retained draw.}
\item{checkpoint}{Path to a file where BYOM saves the state of the fit.
Give the model a unique \code{target_id} when you create it.}
\item{checkpoint_every}{Number of iterations between saves.}
\item{resume}{Continue a fit from \code{checkpoint}. See
\emph{Continuing a fit} below.}
\item{progress}{Print periodic progress reports.}
\item{cores}{Maximum number of threads shared across chains and within
each chain. Parallel likelihood evaluation requires a provider that
supports it.}
\item{transport_acceptance, coordinate_acceptance}{Target acceptance
probabilities for two kinds of joint proposal, each strictly between
zero and one. The first uses an approximation to the likelihood. The
second moves one coordinate at a time using the likelihood directly.
Higher targets generally lead to smaller steps.}
\item{collapsed_batch}{Number of levels proposed together when BYOM
integrates out a random-effects covariance matrix during an update.
The default updates one level at a time. Larger batches use a joint
acceptance decision.}
\item{gradients}{Use native likelihood derivatives, when available, to
initialize direct coefficient models and train proposals for random effects.
Set to \code{FALSE} to use likelihood values alone.}
\item{joint_hmc}{Allow a joint Hamiltonian proposal when chains still
disagree during adaptation. It uses a native likelihood gradient if available
and enabled. Otherwise BYOM estimates slopes from batched likelihood values.}
\item{rhat}{Upper limit for rank-normalized split Rhat. Every monitored
value must be strictly below this limit. Use \code{NULL} to skip this check.}
\item{ess}{Optional minimum bulk effective sample size for each monitored
quantity, pooled across chains. For example, \code{ess = 400} requests
at least 400 effective draws per quantity in total.}
\item{max_iterations}{Maximum retained draws per chain, at least
\code{iterations}. The default (\code{NULL}) sets the limit to
\code{20 * iterations}. Sampling stops earlier when all targets are met.}
\item{x}{A fitted model or a numeric array with chain and iteration as
the first two dimensions and one or more dimensions for the quantities
of interest.}
}
\details{
With \code{iterations = 1000} and four chains, BYOM collects at least
4,000 posterior draws. Warmup and adaptation are separate. BYOM
discards those draws and fixes the proposal settings before sampling.

Rhat measures agreement across chains. Values close to 1 indicate that
the chains explore similar distributions. Bulk ESS measures how much
information the draws provide about the central part of a distribution,
accounting for dependence between draws. You can check a quantity of
interest directly, for example the difference between two condition means.
}
\section{When sampling stops}{
BYOM checks each fixed effect, each random effect and each distinct
entry of each random-effects covariance matrix under Huang--Wand or LKJ.
For a custom covariance model, some matrix entries may be fixed by design.
BYOM checks the free sampler coordinates for that term.

The first check uses all retained draws at the requested minimum, with
at least six per chain. BYOM checks again after each 25\% increase in
chain length and at \code{max_iterations}. All requested targets must
pass at the same check. Sampling returns every retained draw even if
it reaches the limit first. For an exact draw count set both
\code{rhat = NULL} and \code{ess = NULL}.
}
\section{Continuing a fit}{
For a long analysis, set \code{target_id} when building the model and
\code{checkpoint} when fitting it. To continue, use the same model, seed,
chain count, warmup and adaptation settings, and checkpoint path.
Set \code{resume = TRUE} and give the desired total draw count per chain.
For example, resuming 1,000 draws with \code{iterations = 1500} requests
at least 500 additional draws per chain. In a new R session, recreate the
model and its likelihood from the same data first.
}
\section{How BYOM adapts}{
During warmup the chains share information about which proposals work
well. Warmup can end early when the sampler stabilizes. During adaptation,
BYOM checks whether a longer history improves predictions of likelihood
changes and population summaries on later draws.

If chains still disagree when those gains level off, BYOM can begin using
the sampling moves during adaptation. It compares new and existing
proposals on the same held-out states, accounting for the probability of
acceptance. It keeps a replacement only when it improves movement.
Refinement ends when the chains agree, two successive reviews show no
further gain, or the \code{adapt} limit is reached.

BYOM freezes the proposals before retaining any draws. The requested
\code{iterations} and sampling diagnostics apply only to retained draws.

For posteriors with separated peaks, BYOM can learn proposals that jump
between regions. It can also run extra chains with a flatter likelihood
and exchange states with them. Only draws from the target posterior
contribute to the results.

With \code{gradients = TRUE}, BYOM can train proposals from derivatives
of the log likelihood. A term needs derivatives from every likelihood
factor it affects. For terms updated in one block per level, BYOM
compares a local proposal trained on values with one trained on derivatives.
A separate proposal moves fixed effects, deviations
and their covariance together. It requires a Huang--Wand term with a
common invertible map from the fixed coefficients. Both proposals use
ordinary likelihood evaluations during retained sampling.

When the chains still disagree, \code{joint_hmc = TRUE} allows BYOM to
select one eligible Huang--Wand term. It moves the means, covariance and
deviations together along weakly identified combinations of coefficients.
BYOM reuses the native scores from training. Without native gradients,
one panel of numerical slopes trains both population proposals. BYOM
freezes the directions and step sizes before sampling. Each attempt
uses one midpoint gradient or a batch of likelihoods at the midpoint
and one perturbation per direction.
The endpoint uses the ordinary likelihood in both cases. If a local
Hamiltonian proposal already uses the term's likelihood gradients, the
joint Hamiltonian update runs on the first ordinary sweep and once
after each run of those local sweeps.
}
\value{
\code{sample_mcmc()} returns a \code{byom_fit}. Use \code{\link{draws}}
to extract coefficients, model parameters or population summaries.
\describe{
\item{\code{stopping}}{Draw count per chain, final diagnostic values and
reason for stopping. \code{"targets"} means all requested checks passed.
\code{"max_iterations"} means the limit was reached first.
\code{"iterations"} means sampling used a fixed draw count.}
\item{\code{centering}}{Fixed coefficients updated together for each
random-effects block. The matching change in the deviations keeps the
observation parameters fixed, so the update needs no likelihood evaluation.}
\item{\code{draws}}{Retained draws by chain and iteration.
\code{fit$draws$covariance_coordinates} contains the sampler's internal
coordinates. Use \code{draws(fit, "covariance", "coefficient")} for
covariance matrices or \code{\link{covariance_parameters}(fit)} for the
named parameters of a custom covariance model.}
\item{\code{posterior_mean}}{Means of fixed effects, random effects and
covariance matrices. These estimates also use intermediate states from
the target posterior, giving each iteration equal weight. The draw
arrays and diagnostics use one draw per iteration.}
\item{\code{cost}, \code{stage_cost}}{Likelihood evaluations for the full
fit and by phase, including training and rejected proposals.}
\item{\code{learning}, \code{transport_diagnostics}, \code{exploration}}{
Training lengths, proposal settings and use of jumps or exchanges
between chains at different likelihood powers. See
\code{learning$warmup$history} for warmup readiness checks and
\code{learning$adapt$reviews} for Rhat, proposal gains and refitting decisions.
\code{learning$adapt$activated} gives the sweep when BYOM began using
the sampling moves during adaptation, or zero if it waited until sampling.
\code{exploration$score_guides} names terms using derivative-trained local
proposals. For each active joint proposal, \code{exploration$gradient_transport}
gives its term, main attempt probability, expected additional attempts per
sweep and counts of attempted and accepted moves across chains.
When a joint Hamiltonian update is active, \code{exploration$joint_hmc}
reports the term and coefficients considered, the number of directions
moved (\code{rank}), whether the slopes were calculated numerically
(\code{numerical}), step size, rotation and acceptance counts.}
\item{\code{fixed_frequency}, \code{population_axes}}{How often BYOM
proposes changes to fixed effects and which step sizes and frequencies
it uses for individual population means and scales.}
\item{\code{local_hmc_frequency}, \code{local_hmc_steps}}{Fraction of
iterations allocated to local Hamiltonian proposals and the number of
updates in each of those iterations.}
}
\code{diagnostics(fit)} reports the same quantities BYOM checks when
deciding whether to stop. Each group of quantities present in the model
(\code{fixed}, \code{effects}, \code{covariance}) has named \code{rhat}
and \code{bulk_ess} values.
To check another quantity, pass its draw array directly, for example
\code{diagnostics(fit$draws$log_likelihood)}.

Diagnostics require at least six draws per chain. With a single chain,
BYOM reports bulk ESS and returns \code{NA} for Rhat. If a quantity
stays constant in any half-chain, BYOM reports zero ESS and, for
multiple chains, \code{Inf} for Rhat.
}
\seealso{The \link[=BYOM-package]{worked example},
\code{\link{plot_chains}} for trace plots and
\code{\link{sample_prior}} for draws from the prior.}
\examples{
\dontrun{
# Use the model in the worked example in ?BYOM.
fit <- sample_mcmc(model, iterations = 1000, ess = 400, max_iterations = 5000)
fit$stopping
diagnostics(fit)$fixed

# Check the difference between conditions, keeping chains separate.
mu <- draws(fit, "mean", formula = ~ condition)$all
difference <- mu[, , 2, , drop = FALSE] - mu[, , 1, , drop = FALSE]
diagnostics(difference)
}
}
