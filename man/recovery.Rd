\name{recovery}
\encoding{UTF-8}
\alias{recovery}
\alias{sbc}
\alias{read_replication}
\alias{summary.byom_recovery}
\alias{print.byom_recovery}
\alias{plot.byom_recovery}
\title{Parameter recovery and simulation-based calibration}
\description{
\code{recovery()} asks how well an experiment recovers known values.
For example, if the true condition effect is 0.4, how close are the
estimates and how wide are their intervals?

\code{sbc()} checks whether posterior draws are calibrated when the
generating values come from the model's joint prior. Both functions
simulate and refit a new dataset in each replication.
}
\usage{
recovery(model, truth = NULL, simulations = NULL, iterations = 1000L,
  selection = "fixed", scale = NULL, formula = NULL, parameters = NULL,
  level = .95, cores = 1L, seed = 20261018,
  samples_folder = NULL, save_fits = TRUE, ...)

sbc(model, simulations, iterations = 1000L, selection = "fixed",
  scale = NULL, formula = NULL, parameters = NULL,
  level = .95, cores = 1L, seed = 20261018,
  samples_folder = NULL, save_fits = TRUE, ...)

read_replication(model, samples_folder, simulation)

\method{summary}{byom_recovery}(object, ...)
\method{print}{byom_recovery}(x, ...)
\method{plot}{byom_recovery}(x,
  type = if (inherits(x, "byom_sbc")) "ecdf" else "recovery",
  parameters = NULL, page = 1L, ...)
}
\arguments{
\item{model}{A BYOM model with a \code{\link[=predict.byom_fit]{simulator}}
and a \code{rebuild} function in each \code{\link{native_likelihood}}.
BYOM reuses the design and priors and replaces the observations.
For learning models, keep any unscored responses that drive later learning
fixed during simulation. See the \code{refit} option for
\code{\link[=predict.byom_fit]{simulator factories}}.}
\item{truth}{Generating values for recovery. The default draws from the
prior. Supply a vector of fixed coefficients, a list of generating values
(see below), draws from \code{\link{sample_prior}}, or a fit from
\code{\link{sample_mcmc}} for the same model.}
\item{simulations}{Number of datasets to simulate and fit. Recovery
defaults to one, or to all supplied prior draws. Specify the number
when using a posterior fit or calling \code{sbc()}.}
\item{iterations}{Minimum retained draws per chain in each fit. Sampling
continues until all targets are met or the chain reaches \code{max_iterations}.
The default (\code{NULL}) sets the limit to \code{20 * iterations}.}
\item{selection, scale, formula}{Quantities to check, as in
\code{\link{draws}}. Defaults to fixed coefficients, or fixed linear
predictors with a formula. Use several selections, such as
\code{c("fixed", "variance")}, to check them with the same fits.}
\item{parameters}{Names or positions within one selection, as in
\code{\link{plot_chains}}. When plotting, choose among the quantities in
the result.}
\item{level}{Probability for equal-tailed posterior intervals and the
confidence level for the calibration plot.}
\item{cores}{Total thread budget. BYOM fits independent datasets in parallel
and divides spare threads among the fits. The number of concurrent fits
depends on available memory and the estimated size of each fit.}
\item{seed}{Seed for generating values, simulating observations, fitting
and computing ranks.}
\item{samples_folder}{Directory for one study. Use the same path to resume
or extend it. The default, \code{NULL}, keeps results in memory only.}
\item{save_fits}{With a folder, save the generating draw, simulated data
and posterior draws for each replication by default. Set to \code{FALSE}
to save only the estimates, diagnostics, seeds and sampling costs.}
\item{simulation}{Number of the completed replication to open, starting at 1.}
\item{x, object}{A result from \code{recovery()} or \code{sbc()}.}
\item{type}{\code{"recovery"} plots posterior means and intervals against
generating values, or by replication for a constant truth. For SBC,
\code{"ecdf"} plots the difference between the empirical and uniform
cumulative distributions of rank percentiles. \code{"histogram"} shows
their counts.}
\item{page}{Page of up to six panels.}
\item{...}{Named \code{\link{sample_mcmc}} settings for independent fits,
such as \code{chains}, \code{warmup}, \code{adapt}, \code{rhat}, \code{ess}
and \code{max_iterations}. Set \code{progress = TRUE} to display a
progress bar (the interactive default). For printing or plotting, additional arguments
to the underlying print or graphics function.}
}
\section{Choosing generating values}{
To hold some quantities constant across replications, supply a list with
one or more of \code{fixed}, \code{covariance} and \code{random}.
\code{fixed} and \code{random} are complete vectors of fixed coefficients
and random deviations in the order or with the names of the last dimension
of \code{sample_prior(model, 1)$draws$fixed} and \code{$effects}.
\code{covariance} is a positive definite covariance matrix for one random
term, or a list of matrices named by grouping factor or random term.
For example, \code{list(participant = matrix(.09), item = matrix(.04))}
sets the two random intercept variances in a crossed model. Use joint draws for
custom covariance models. BYOM draws unspecified quantities from the
model. For example, fixing the covariance and leaving out \code{random}
generates new participants in each replication.

With supplied draws, each dataset uses a single joint draw, keeping all
coefficients and random effects together. BYOM takes supplied prior draws
in order and posterior draws in random order without replacement. Once
all supplied draws have been used, BYOM samples with replacement.
}
\section{Resuming a study}{
Choose a new or empty folder for each study. BYOM saves each successful
replication as it finishes. Repeat the call to retry missing, failed or
interrupted fits. Completed fits count toward \code{simulations}, including
those that reached the draw limit. For example, increasing the total from
20 to 100 adds 80 fits if the first 20 finished.

You can change \code{cores} and \code{progress}. Keep the model, generating
values, seed, sampling settings, reported quantities and \code{save_fits}
the same. For custom models, use the model's \code{target_id} to identify
settings held inside the likelihood or simulator, such as a known noise SD.

To inspect a replication in a new R session, recreate the original model
and call \code{read_replication()}. BYOM uses the saved observations to
rebuild the likelihood. If you save the returned fit separately, it retains
the simulated observations for later analyses. Resuming a study reads only
its summaries.
}
\section{Reading a calibration plot}{
If posterior draws are independent and calibrated, the generating value's
rank among them is uniform over repeated experiments. BYOM also checks
the total log likelihood of the simulated observations across likelihood
providers. This can reveal a fit that ignores the observations even when
the coefficient ranks look uniform.

For each quantity, BYOM spaces draws across each chain to approximate its
bulk effective sample size. It randomizes ties and positions within rank
bins so that ranks based on different numbers of draws are comparable.
All retained draws contribute to estimates and intervals.

The shaded band shows how much the curve can vary when ranks are uniform.
BYOM adjusts the binomial limits so the requested confidence level applies
to all plotted percentiles together, separately for each quantity.
The plot uses up to 1,000 equally spaced intervals. The band narrows
near the ends because the fraction of ranks below a given
percentile varies less there. A curve above zero indicates more low ranks
than expected. Check convergence and failed fits alongside the plot.
}
\value{
A \code{byom_recovery} object, also of class \code{byom_sbc} for SBC.
\code{estimates} contains the truth, posterior mean, standard deviation,
interval, Rhat and bulk ESS for each quantity and replication. SBC adds
the zero-based rank, number of draws used for the rank and rank percentile,
including a row for \code{log_likelihood}.

\code{runs} records draw indices, seeds, sampling time, stopping diagnostics,
likelihood costs and errors. \code{cost} totals likelihood work.
The summary reports bias (estimate minus truth), root mean squared error,
correlation across replications, mean posterior standard deviation and
interval coverage. SBC adds the mean rank percentile and the largest
absolute gap between the empirical and uniform cumulative distributions
(\code{max_ecdf_error}). Fits reaching the
draw limit remain in the summaries. Failed replications are listed in
\code{runs} and excluded from summaries. BYOM releases each fit
after summarizing it. Results follow simulation order, regardless of
which fits finish first.

\code{read_replication()} returns \code{run} and \code{estimates} for
one replication. With \code{save_fits = TRUE} it also returns \code{truth}
(one generating draw), \code{data} (the simulator output) and \code{fit}
(a BYOM posterior fit). Use \code{\link{draws}} on either \code{truth}
or \code{fit}.
}
\references{
S\enc{ä}{a}ilynoja, B\enc{ü}{u}rkner and Vehtari (2022).
Graphical test for discrete uniformity and its applications in
goodness-of-fit evaluation and multiple sample comparison.
\doi{10.1007/s11222-022-10090-6}.

Modr\enc{á}{a}k et al. (2025). Simulation-Based Calibration Checking for Bayesian
Computation: The Choice of Test Quantities Shapes Sensitivity.
\doi{10.1214/23-BA1404}.
}
\examples{
\dontrun{
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp",
                            package = "BYOM"), echo = FALSE)
d <- expand.grid(participant = 1:6, condition = 0:1)
model <- byom_model(score ~ condition + (1 | participant), d,
  normal_likelihood(numeric(nrow(d)), .5), simulator = normal_simulator(.5),
  fixed_prior_scale = .5, covariance = lkj(sd = half_normal(.3)))

# Repeat the experiment with a condition effect of 0.4 and participant SD of 0.3.
check <- recovery(model, truth = list(fixed = c(.1, .4), covariance = matrix(.09)),
                  simulations = 20, parameters = 2, cores = 2)
summary(check)
plot(check)

folder <- "score-sbc"
cal <- sbc(model, simulations = 20, samples_folder = folder, cores = 2)
# Continue to 100 replications, keeping the first 20.
cal <- sbc(model, simulations = 100, samples_folder = folder, cores = 2)
plot(cal)
plot(cal, type = "histogram")

one <- read_replication(model, folder, 1)
one$estimates
plot_chains(one$fit)
}
}
