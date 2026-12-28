\name{BYOM-package}
\encoding{UTF-8}
\alias{BYOM-package}
\alias{BYOM}
\docType{package}
\title{Bring Your Own Model (BYOM)}
\description{
Does a change in condition affect the average drift rate? How much does
that effect vary across participants? BYOM fits Bayesian mixed models
that let you ask both questions about the same parameter.

Use \code{\link{byom_model}} to describe your design. A formula for each
model parameter specifies its predictors and which effects vary across
participants, items or other grouping factors. Use \code{\link{mixed}}
to specify a different regression for each grouping factor.
For a conditional likelihood that scores one observation at a time,
\code{\link{observation_model}} can integrate a noisy predictor from
\code{\link{GaussianNoise}} or a hidden state from \code{\link{hmm}}.
Use \code{\link{sample_prior}}
to see what your priors imply. To fit the model, supply a likelihood and
call \code{\link{sample_mcmc}}. Use \code{\link{draws}} to explore the
results on the coefficient, linear or natural scale. With a simulator,
\code{\link[=predict.byom_fit]{predict()}} generates new observations.
Use \code{\link{recovery}} to see how well the design recovers known
values and \code{\link{sbc}} to check calibration under the model's prior.
}
\section{Glossary}{
Consider \code{drift ~ condition + (1 + condition | participant) + (1 | item)}.
Each participant sees several items, and each item is seen by several
participants. These two grouping factors are crossed.
\describe{
\item{Model parameter}{A quantity used by the likelihood, such as drift rate.
The name on the left of the formula identifies this parameter.}
\item{Predictor}{A variable used to explain a model parameter. Here the
predictor is \code{condition}.}
\item{Design matrix}{A table of weights with one row per observation and
one column per coefficient. Here is the fixed-effects design matrix for
one trial in each condition.

\tabular{lcc}{
  \tab \strong{Intercept} \tab \strong{Condition}\cr
  Trial in condition 0 \tab 1 \tab 0\cr
  Trial in condition 1 \tab 1 \tab 1
}

The 1 in the intercept column is a weight. It tells BYOM to include the
intercept in both conditions. The condition column adds the slope only
in condition 1.}
\item{Coefficient}{A number that multiplies a design column. Suppose the
fixed intercept is 2.0 and the condition slope is 0.5. Reading across each
row gives the fixed contribution to drift on the linear scale.

\itemize{
  \item Condition 0 gives 1 × 2.0 + 0 × 0.5 = 2.0.
  \item Condition 1 gives 1 × 2.0 + 1 × 0.5 = 2.5.
}
}
\item{Intercept and average}{With this coding and an identity link,
the intercept is the value in condition 0 (2.0). The average gives both
conditions equal weight (2.25). See \code{\link{prior}} for how to set
a prior on either quantity.}
\item{Grouping factor and level}{A grouping factor identifies which
observations share random effects. \code{participant} is a grouping factor.
Participant 12 is one level of that factor.}
\item{Random-effects term}{The part of the formula that says which
coefficients vary across levels. Here \code{(1 + condition | participant)}
allows participants to differ in both their intercepts and slopes.}
\item{Fixed effect}{A coefficient shared across levels. Its value can vary
across posterior draws.}
\item{Random effect}{A deviation for one level. Deviations have a population
mean of zero. A participant's random intercept of 0.3 adds 0.3 to the
fixed intercept.}
\item{Combined coefficient}{The fixed contribution plus the deviation for
one level. If the fixed intercept is 2.0, that participant's intercept is 2.3.
BYOM reports combined coefficients separately for each grouping factor.}
\item{Linear predictor}{The sum of all contributions for a design row before
the final transformation. This includes both participant and item effects.}
\item{Natural scale}{The scale on which the likelihood uses the parameter.
For example, exponentiating a log rate gives a rate.}
\item{Likelihood}{A function that tells you how well different parameter
values account for the observed data under your model. A likelihood provider
is the compiled code that evaluates this function for BYOM.}
\item{Simulator}{A function that generates observations for given parameter
values. For example, it can generate a choice and response time for each trial.}
\item{Observation and likelihood factor}{An observation is one recorded
unit of data, such as a trial. A likelihood factor is a contribution that
BYOM can evaluate separately. It may cover one trial or an entire sequence.}
\item{Draw}{One joint set of values for the unknowns in the model. A prior
draw comes from the model before observing data. A posterior draw takes the
observed data into account.}
\item{Chain}{A sequence of draws from the sampler. BYOM runs several
chains to check whether they give similar answers.}
\item{Rhat and effective sample size}{Rhat compares variation within and
between chains. Values close to 1 indicate similar distributions across
chains. Effective sample size (ESS) estimates how much information the
draws provide in terms of independent draws.}
\item{Population}{The distribution from which new levels are drawn.
A crossed model can have a participant population and an item population.}
\item{Population mean and posterior mean}{A population mean averages over
new levels, such as new participants and items, within one draw. A posterior
mean averages the chosen quantity across posterior draws.}
\item{Population variance, covariance and correlation}{Variance describes
how much levels differ. Covariance describes how two quantities vary together
across levels. Correlation standardizes covariance to a scale from -1 to 1.}
}
}
\seealso{
\code{\link{byom_model}} for model formulas,
\code{\link{prior_template}} and \code{\link{prior}} for specifying priors,
\code{\link{sample_mcmc}} for fitting and diagnostics,
\code{\link{plot_chains}} and \code{\link{plot_posterior}} for plots,
\code{\link{coefficient_model}} for likelihoods that take coefficients,
\code{\link{draws}} for the selection and scale table,
\code{\link{hypothesis}} for tests of effects, population means and variation across levels,
and \code{\link{assess}} for model comparison.
}
\examples{
\dontrun{
# Do average scores differ between conditions 0 and 1?
# Each participant sees every item in both conditions.
library(BYOM)
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp",
                            package = "BYOM"), echo = FALSE)

set.seed(42)
dat <- expand.grid(participant = factor(1:8), item = factor(1:6),
                   condition = 0:1)
y <- 0.4 * dat$condition +
  rnorm(8, sd = 0.6)[dat$participant] +
  rnorm(6, sd = 0.3)[dat$item] + rnorm(nrow(dat), sd = 0.5)
lik <- normal_likelihood(y, sd = 0.5)
sim <- normal_simulator(sd = 0.5)

model <- byom_model(
  location ~ condition + (1 | participant) + (1 | item),
  dat, likelihood = lik, simulator = sim, fixed_prior_scale = 2,
  covariance = huang_wand(scale = 0.5), target_id = "crossed-condition"
)
fit <- sample_mcmc(model, iterations = 1000, cores = 4,
                   max_iterations = 5000)
fit$stopping
diagnostics(fit)$fixed

# Simulate scores for new participants seeing the same items.
scores <- predict(fit, n_post = 10, regenerate = "participant", seed = 42)
head(scores)

# Subtract the two population means within each posterior draw.
mu <- draws(fit, "mean", formula = ~ condition)$all
difference <- mu[, , "condition=1", "location"] - mu[, , "condition=0", "location"]
quantile(difference, c(0.025, 0.5, 0.975))

# Compare the two-condition model with a common mean for both conditions.
reduced <- byom_model(
  location ~ 1 + (1 | participant) + (1 | item),
  dat, likelihood = lik, simulator = sim, fixed_prior_scale = 2,
  covariance = huang_wand(scale = 0.5)
)
fit_b <- sample_mcmc(reduced, iterations = 1000, cores = 4,
                     max_iterations = 5000)
fits <- list(full = fit, reduced = fit_b)
cmp <- compare(fits, method = "loo")
summary(cmp)
avg <- model_average(cmp)
avg$weights

# Average the predicted population mean across models.
location <- function(m) draws(m, "mean", "natural", ~ 1)$all
mix <- model_average(cmp, quantity = list(full = location, reduced = location))
quantile(draws(mix), c(0.025, 0.5, 0.975))

# Each replicated dataset comes from one model and one joint draw.
replicates <- predict(avg, n_post = 10, seed = 42)
head(replicates)
}
}
