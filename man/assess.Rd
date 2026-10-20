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
\title{Model assessment, comparison and averaging}
\description{Computes predictive criteria or model evidence using native likelihood evaluations. Predictive assessment integrates random effects absent from the training observations over their population distribution. Evidence integrates the likelihood over the full joint prior.}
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
\item{x}{A posterior fit, comparison, or named model list as appropriate.}
\item{models}{Named fits or cached assessment objects, using the same observed outcomes.}
\item{holdout}{\code{"observation"}, a grouping formula such as \code{~ participant}, an interaction such as \code{~ participant:item}, or \code{~ participant + item} for new levels on both axes. Evidence requires \code{"all"}. NULL selects \code{"all"} for evidence and \code{"observation"} otherwise. Comparisons of cached assessments inherit their holdout when omitted.}
\item{method}{Assessment methods \code{loo}, \code{waic}, \code{dic}, \code{bpic_approx}, \code{kfold}, \code{lfo} or \code{evidence}. LOO, WAIC, DIC and BPIC may be requested together; evidence is requested separately. Comparisons of cached assessments inherit their criteria when omitted. Averaging uses \code{stacking} or evidence-based \code{bma}.}
\item{folds}{Number of folds, or a vector assigning each observation to a fold. Crossed holdouts use an integer and the Cartesian product of axis folds.}
\item{score}{Joint density of each held-out unit, or individual-observation densities under a refitted training posterior.}
\item{integration_draws}{Number of importance proposals per shared integration bank. Units with the same factors and integrated random levels share a bank. The returned integration MCSE and ESS describe this numerical integration separately from PSIS diagnostics.}
\item{cores}{Maximum native worker count shared by likelihood scoring, criterion calculations and refits. Native workers share data without creating R worker processes.}
\item{seed}{Seed for integration, folds, evidence or predictive replication.}
\item{refit}{Sampling arguments overriding the original fit's settings. Checkpoints are not reused.}
\item{reloo}{Refit LOO units exceeding the standard loo Pareto-k threshold. Default false. Refit costs are included and repaired units are recorded.}
\item{horizon,initial}{Forecast block length and initial training length per sequence for leave-future-out assessment. Sequence order is the observation metadata order.}
\item{model}{The original BYOM model, supplying live likelihood providers after restoring a serialized fit.}
\item{bridge}{An existing \code{bridge_sampling()} result for evidence assessment. For BMA, a named list of bridge results; missing models are evaluated. Cached results must match the fitted model and observations.}
\item{repetitions}{Number of bridge proposal repetitions when computing evidence. Does not apply to a cached bridge in \code{assess()}.}
\item{weights}{Nonnegative utility weights, one per scored unit. Default one. Not available for evidence.}
\item{prior}{Positive prior model weights for BMA; default equal.}
\item{quantity}{Named functions, one per model, returning aligned chain by iteration by quantity arrays. Required for \code{draws()} on a model average. Quantities must have the same scientific interpretation and units.}
\item{object}{A model average.}
\item{n_post}{Number of complete predictive replicates.}
\item{fun}{For a custom BYOM model, a function taking \code{model, n_post, ...} and returning a list of replicates or data frame with \code{postn}. Otherwise each model's predict method is used.}
\item{...}{Assessment or predictive method arguments.}
}
\details{
\code{method = "evidence"} reports \code{ic = -2 * log_evidence}. Lower values favor the model. It scores the entire dataset jointly under the prior, corresponding to an empty training set and \code{holdout = "all"}. Observation/group holdouts, observation scoring, utility weights, grouped summaries, refits and forecast settings do not apply. Evidence cannot be combined with other criteria in one assessment.

Evidence uses \code{bridge_sampling()} and retains its full result in \code{results$bridge}, including convergence, overlap, effective draws and numerical error. With repetitions, the estimate averages log evidence and conservatively averages the individual MCSEs because the repetitions share posterior draws. \code{mcse_ic} is twice this log-evidence MCSE; it is not the empirical predictive-score standard error. There is one scoring unit for the complete dataset, with no participant decomposition. Reusing a bridge adds no likelihood evaluations; its original cost remains in \code{results$bridge$cost}.

Model evidence evaluates the full prior specification. It can favor different models from LOO even when both calculations are correct. See the \href{https://mc-stan.org/loo/articles/online-only/faq.html}{loo cross-validation FAQ}.

PSIS-LOO uses a parallel C++ implementation of the \pkg{loo} algorithm, including split-chain relative efficiency, Pareto smoothing and Monte Carlo error estimates. WAIC, DIC and BPIC share a native calculation of the required likelihood moments. LOO and WAIC return the standard \pkg{loo} result structures and diagnostics. Existing retained factor likelihoods are reused whenever a scoring unit is a union of complete factors and requires no random-effect integration. Identical compressed observations share computations; scores and standard errors retain every original observation. \code{summary(comparison, by = ~ participant)} aggregates existing scores without changing the holdout task.

For group assessment, importance integration uses the Gaussian population density and the actual likelihood. An equal mixture of Student-t proposals covers both the posterior coefficient draws and the population distribution, using the full mixture density in the weights. Gaussian directions absent from the likelihood are integrated analytically. Observation scores with the same factors and integrated levels share pointwise likelihood evaluations. Where the design permits exact absorption of the remaining predictor contributions, the bank is also reused across population draws. Otherwise likelihoods are evaluated for each population draw. Only coefficients entering the scored factors are mapped. Proposal fitting does not replace the Gaussian integration density. Numerical integration error is returned separately; increasing \code{integration_draws} improves precision. Monte Carlo error in integrated log likelihoods can affect WAIC and PSIS and should be resolved before interpreting differences.

DIC uses mean deviance plus its difference from deviance at the posterior mean. The point estimate is on BYOM's fixed-coefficient, random-deviation and packed covariance coordinate scale. \code{bpic_approx} uses mean deviance plus twice that difference. It is the simplified doubled-penalty BPIC, not Ando's full score/Hessian correction. Neither criterion uses a best-fitting draw or a joint prior-and-likelihood deviance.

Crossed \code{+} holdouts remove every training observation involving either held-out axis level and score the held-out cells. Grouped and crossed K-fold fits retain the original parameterization and prior, masking only training likelihood contributions. Held-out effects are integrated when scoring. K-fold and LFO run at most two native refits concurrently within the shared core budget. Each has private likelihood scratch buffers and an independent seed. Completed fits are scored and released before the next pair, so live refit memory does not grow with the number of folds. Providers without a native worker callback run refits successively. \code{results$refits} retains their maximum Rhat and minimum bulk ESS by parameter family, including reloo refits.

Ordered likelihoods require complete-sequence holdouts or leave-future-out evaluation. The LFO grouping must keep each response-dependent likelihood sequence intact. LFO fits prefixes and evaluates contiguous future blocks until the longest sequence ends, including partial final blocks. Shorter sequences remain in training once exhausted. Observation-level LFO scores are differences of joint prefix log predictive densities, updating both parameter uncertainty and response history with preceding held-out responses. Joint scores describe the future block.

Comparison differences are paired by scored unit. Reported standard errors are empirical score-difference estimates, not Monte Carlo errors. Crossed-cell comparisons use multiway cluster inclusion-exclusion; an unidentifiable or negative variance estimate is reported as NA. Stacking optimizes the held-out log score. Its weights are not posterior model probabilities. BMA uses bridge evidence and prior model weights. Ensemble weight fitting and evaluation require separate outer validation for an unbiased assessment of the averaging procedure.

\code{model_average(comparison, method = "bma")} reuses bridge results stored by evidence assessments without new likelihood evaluations. Comparisons of predictive assessments or raw fits compute the missing bridge estimates. Cached assessments can also be passed to \code{compare()} without reevaluation; their requested criteria and holdout must match, and evaluation options cannot be applied to a fully cached comparison. Evidence scores cannot be used for stacking.

Prediction selects one model for each complete replicate and aligns its parameter, draw-index and trialwise attributes with that replicate. Model-specific parameter structures remain separate list entries. Parameter averaging mixes complete draws of the declared common quantity, preserving within-model covariance and between-model variation.
}
\value{\code{assess} returns estimates, unit scores and labels, integration diagnostics, standard loo results, likelihood cost and the fitted model. \code{compare} retains aligned assessments and supports grouped summaries. \code{model_average} retains models and weights for prediction or common-quantity draws.}
\references{
Vehtari et al. (2024), Pareto Smoothed Importance Sampling. JMLR 25(72).
Yao et al. (2018), Using stacking to average Bayesian predictive distributions. Bayesian Analysis 13(3).
Riha et al. (2026), Approximating Bayesian leave-one-group-out cross-validation. arXiv:2609.05713.
}
\examples{
\dontrun{
a <- assess(fit, holdout = ~ participant, method = c("loo", "waic"))
comparison <- compare(list(a = fit_a, b = fit_b), holdout = ~ participant)
summary(comparison, by = ~ participant)
average <- model_average(comparison)
evidence <- compare(list(a = fit_a, b = fit_b), method = "evidence", cores = 8)
summary(evidence)
bma <- model_average(evidence, method = "bma")  # reuses the bridge estimates
bridge <- bridge_sampling(fit_a, repetitions = 2, cores = 8)
a <- assess(fit_a, method = "evidence", bridge = bridge)
bma <- model_average(list(a = fit_a, b = fit_b), method = "bma",
                     bridge = list(a = bridge))
}
}
