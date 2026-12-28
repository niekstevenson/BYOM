\name{assess}
\alias{assess}
\alias{assess.byom_fit}
\alias{compare}
\alias{model_average}
\alias{predict.byom_average}
\alias{print.byom_assessment}
\alias{summary.byom_assessment}
\alias{plot.byom_assessment}
\alias{print.byom_comparison}
\alias{summary.byom_comparison}
\alias{plot.byom_comparison}
\alias{print.byom_average}
\title{Assess, compare and average models}
\description{
Use \code{assess()} to evaluate one model and \code{compare()} to
compare models fitted to the same observations. For prediction, choose
what the model should predict. A new trial for a familiar participant
and a new participant are different prediction tasks.

Use \code{model_average()} to combine predictions or estimates of a
quantity shared by the models. Choose predictive stacking to weight
models by their performance on held-out data, or Bayesian model averaging
to weight them by their posterior model probabilities.
}
\usage{
assess(x, ...)
\method{assess}{byom_fit}(x, holdout = NULL, method = "loo", folds = 5L,
  score = c("joint", "observation"), integration_draws = 2048L,
  cores = 1L, seed = 20261018, refit = list(), reloo = FALSE, horizon = 1L,
  initial = NULL, model = NULL, bridge = NULL, repetitions = 1L, ...)
compare(models, holdout = NULL, method = "loo", weights = NULL, ...)
model_average(x, method = c("stacking", "bma"), prior = NULL,
  quantity = NULL, cores = 1L, seed = 20261018, bridge = NULL, repetitions = 1L)
\method{predict}{byom_average}(object, n_post = 50L, seed = NULL, fun = NULL, ...)
}
\arguments{
\item{x}{For \code{assess()}, a posterior fit. For \code{model_average()},
a comparison, or a named list of fitted models for Bayesian model averaging.}
\item{models}{Named list of at least two fits or assessment results for
the same observations in the same order.}
\item{holdout}{What to leave out when scoring predictions. The default is
one observation, or the whole dataset for model evidence. A formula such
as \code{~ participant} selects a grouping factor. See the examples below.}
\item{method}{For assessment or comparison, choose \code{"loo"},
\code{"waic"}, \code{"dic"}, \code{"bpic_approx"}, \code{"kfold"},
\code{"lfo"} or \code{"evidence"}. You can request the first four together.
For averaging, choose \code{"stacking"} or \code{"bma"}.}
\item{folds}{Number of folds for K-fold cross-validation, or one fold
label per observation. Keep each held-out unit in a single fold.
For crossed holdouts, supply one number of folds to use for both
  grouping factors.}
\item{score}{Use \code{"joint"} for one score per held-out unit.
Use \code{"observation"} to score observations separately within a
held-out unit in K-fold or leave-future-out cross-validation.}
\item{integration_draws}{Number of draws used to average over random effects
for new levels. Increase this if the numerical error in the scores is large.}
\item{cores}{Total thread budget for scoring and refitting. BYOM runs
independent refits in parallel as memory allows and divides spare
threads among them.}
\item{seed}{Random seed for integration, fold assignments, evidence
estimation or prediction.}
\item{refit}{Named list of \code{\link{sample_mcmc}} settings for the
training fits. By default these fits use the sampling settings of the
full model and start fresh for each split.}
\item{reloo}{For leave-one-out cross-validation, refit the model for
units whose Pareto diagnostic exceeds the threshold used by \pkg{loo}.}
\item{horizon}{Number of future observations to predict at each step
of leave-future-out cross-validation.}
\item{initial}{Number of observations per sequence in the first training
set. Defaults to half the shortest sequence, rounded down, with a minimum
of one.}
\item{model}{Supply the original model if a saved fit cannot rebuild its
likelihood automatically. BYOM checks a supplied model at the first and last
saved draws of each chain. Fits returned by \code{\link{read_replication}}
use the simulated observations automatically.}
\item{bridge}{A matching \code{\link{bridge_sampling}} result for evidence
assessment. For Bayesian model averaging, supply a named list of results.
BYOM estimates the evidence for any remaining models.}
\item{repetitions}{Number of bridge sampling repetitions when estimating
evidence. Omit when supplying a saved bridge result to \code{assess()}.}
\item{weights}{Nonnegative weights for predictive comparisons, one per
scored unit. The default gives each unit weight one.}
\item{prior}{Positive prior model weights for \code{method = "bma"} only.
The default gives each model equal prior probability.}
\item{quantity}{For \code{\link{draws}} on a model average, supply a named
list of functions, one per model. Each returns an array with chain and
iteration first. Match the interpretation, units and order of the quantities
across models.}
\item{object}{A model average returned by \code{model_average()}.}
\item{n_post}{Number of complete datasets to simulate.}
\item{fun}{Simulation function taking \code{model, n_post, ...} and returning
a list of replicates or a data frame with a \code{postn} column identifying
replicates. By default BYOM calls each model's \code{predict()} method.}
\item{...}{Additional arguments for assessment or simulation.}
}
\details{
For a first comparison, use \code{compare(fits, method = "loo")} with a
named list of fitted models. Read \code{summary()} within each criterion.
A lower information criterion (\code{ic}) is better. The best model has
\code{ic_difference = 0}. A larger expected log predictive density
(\code{elpd}) indicates better prediction.

Compare models on the same held-out units. The standard error of an ELPD
difference reflects variation in paired scores across units. For crossed
cells BYOM accounts for clustering along each grouping factor and reports
\code{NA} if the variance estimate is negative or cannot be identified.
}
\section{What do you want to predict?}{
Suppose each participant responds to several items.
\describe{
\item{\code{holdout = "observation"}}{Predict one more trial using
the remaining data, including other trials for that participant and item.}
\item{\code{holdout = ~ participant}}{Predict all trials for a new
participant. Average over the participant population and use the available
information about each item. Use \code{~ item} for new items.}
\item{\code{holdout = ~ participant:item}}{Predict a particular pairing.
Both the participant and the item may occur in other training trials.}
\item{\code{holdout = ~ participant + item}}{Predict new participants
responding to new items. Use \code{method = "kfold"}. BYOM excludes all
training trials involving either held-out set and scores their intersection.}
}

Predictive scores condition on measurements supplied in \code{observed},
including those of held-out participants. Model evidence scores the
measurements and task outcomes jointly.

To see which participants account for a difference in scores, use
\code{summary(comparison, by = ~ participant)} when the scoring units
identify participants. This groups the scores from the chosen holdout.
}
\section{Choosing a criterion}{
\describe{
\item{\code{"loo"}}{Leave out one unit at a time. Pareto-smoothed
importance sampling (PSIS) approximates each prediction from the full fit.
Inspect the Pareto diagnostics in \code{results$loo} or use \code{reloo = TRUE}
to refit for influential units.}
\item{\code{"waic"}}{Estimate predictive accuracy from the log predictive
density and the variation in log likelihood across posterior draws.}
\item{\code{"dic"}, \code{"bpic_approx"}}{DIC adds a complexity penalty to
the mean deviance. The penalty is the mean deviance minus the deviance
at the posterior mean. BYOM computes means of fixed effects, random
effects and internal covariance coordinates. \code{"bpic_approx"} uses
twice this penalty, a simplified approximation to BPIC.}
\item{\code{"kfold"}}{Divide the units into folds. Fit the model to the
training folds and score the remaining fold. With two crossed grouping
factors and five folds each, BYOM evaluates up to 25 combinations of folds.}
\item{\code{"lfo"}}{Leave future observations out of each sequence.
Fit to the first \code{initial} trials, predict the next \code{horizon}
trials, then extend the training data and repeat. Use one grouping
column, such as \code{holdout = ~ participant}, to identify sequences.}
\item{\code{"evidence"}}{Estimate how much probability or density the
model assigns to the entire dataset, averaged over its prior. See
\emph{Model evidence} below.}
}

When earlier outcomes influence later trials, keep each history in
one holdout unit. For example, if a participant learns across items,
\code{holdout = ~ participant} keeps their history intact. Holding out
an item would leave its feedback in later training trials. BYOM checks
the histories declared by each \code{\link{native_likelihood}} provider
before scoring or refitting.

To predict later trials, use \code{method = "lfo"} with a grouping
column identifying complete histories. Trial order follows the
observation data. The final forecast block may
be shorter than \code{horizon}. Joint scores evaluate the whole block.
Observation scores condition each prediction on the preceding outcomes
in that block.
}
\section{Model evidence}{
Request \code{method = "evidence"} separately. BYOM uses
\code{holdout = "all"} and \code{score = "joint"} and reports
\code{ic = -2 * log_evidence}. Each model contributes one score for the
entire dataset. Model evidence depends on the full prior specification.
It can favor a different model from LOO even when both calculations are
correct. See the \href{https://mc-stan.org/loo/articles/online-only/faq.html}{loo FAQ}.

The full \code{\link{bridge_sampling}} result is in \code{results$bridge}.
Across repetitions, BYOM averages log evidence estimates. The Monte Carlo
standard error \code{mcse_ic} is twice the mean of the log-scale standard
errors because the repetitions share posterior draws.
}
\section{Averaging models}{
Stacking chooses weights to maximize the log predictive score of the
mixture. It uses LOO, K-fold or leave-future-out scores. To estimate how
well the weighting procedure predicts fresh data, evaluate it on separate
held-out data.

Bayesian model averaging combines model evidence with prior model weights.
\code{model_average(comparison, method = "bma")} reuses evidence from the
comparison where available.

\code{\link[=predict.byom_fit]{predict()}} selects one model for each complete
simulated dataset. With several providers, it returns a list of data frames.
The model choice is shared across frames for each replicate.
\code{draws()} selects complete draws of the common quantity defined by
\code{quantity}. For example, two models with different predictors can
both estimate the mean score for the same set of conditions.
}
\section{Checking an assessment}{
\code{results$loo} and \code{results$waic} contain the corresponding
\pkg{loo} results. \code{results$refits} reports maximum Rhat and
minimum bulk ESS by parameter family for training fits, including
leave-one-out refits.

For new levels, BYOM averages predictions over their population distribution
by importance sampling. \code{integration} reports the numerical error and
effective sample size of this calculation. Check these separately from
the PSIS diagnostics. If the numerical error is large relative to
differences between models, increase \code{integration_draws}.

To reuse assessments, pass them directly to \code{compare()}. BYOM takes
the criteria and holdout from the saved results when omitted. Use matching
criteria, holdouts and folds. Additional evaluation settings apply only
to models that require scoring.
}
\value{
\code{assess()} returns a \code{byom_assessment} with estimates, scores for
each unit, diagnostics, likelihood costs and the fit. \code{compare()}
returns a \code{byom_comparison} with aligned scores. \code{model_average()}
returns a \code{byom_average} with fitted models and weights.
}
\seealso{See the \link[=BYOM-package]{worked example} for model comparison and simulation.}
\references{
Vehtari et al. (2024), Pareto Smoothed Importance Sampling. JMLR 25(72).
Yao et al. (2018), Using stacking to average Bayesian predictive distributions. Bayesian Analysis 13(3).
Riha et al. (2026), Approximating Bayesian leave-one-group-out cross-validation. arXiv:2609.05713.
}
\examples{
\dontrun{
# Use the two fits from ?BYOM.
fits <- list(full = fit, reduced = fit_b)
trials <- compare(fits, method = "loo")
summary(trials, by = ~ participant)
# Predict scores for new participants. Keep each person's trials together.
participants <- compare(fits, method = "kfold", holdout = ~ participant,
                        folds = 4, cores = 4)
summary(participants)
model_average(participants)$weights

evidence <- compare(fits, method = "evidence")
summary(evidence)
model_average(evidence, method = "bma")$weights
}
}
