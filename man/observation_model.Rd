\name{observation_model}
\alias{observation_model}
\title{Fit a model from a conditional observation likelihood}
\description{
Use this constructor when your C++ function scores each observation at
its mapped parameter values. BYOM builds the designs, applies the links
and integrates any hidden states and measurement error.
}
\usage{
observation_model(formulas, data, likelihood, observation = NULL, group = NULL,
  measurements = NULL, hmm = NULL, contrasts = list(), links = character(),
  offset = 0, multiplier = 1, constants = numeric(), prior = list(),
  covariance = NULL, covariance_blocks = NULL, target_id = "", post_transform = NULL)
}
\arguments{
\item{formulas}{A formula, list of formulas, or \code{\link{mixed}} specification.
Use bar terms or \code{mixed()} to specify random effects.}
\item{data}{One row per set of parameter values, in observation order.}
\item{likelihood}{Function receiving a data frame with one row per observation
and returning a native \code{byom::Observations} pointer.}
\item{observation}{Optional vector of observation IDs. Give all parameter rows
of an observation the same unique ID and keep them adjacent. The first row
supplies the outcome. By default each row is a separate observation.}
\item{group}{Optional column name or names identifying independent likelihood
groups, such as \code{"participant"}. Grouping alone adds no random effects.
With a single grouping factor in the model its levels already define groups.}
\item{measurements}{One named latent predictor, for example
\code{list(signal = GaussianNoise("EEG", .25))}.}
\item{hmm}{A hidden process from \code{\link{hmm}}.}
\item{contrasts}{Contrast functions or matrices, as in \code{\link{design_matrices}}.}
\item{links, offset, multiplier}{Parameter links and affine scaling as in
\code{\link{coefficient_model}}. Unnamed settings apply to the observation
parameters. Use names to change a specific signal or transition parameter.}
\item{constants}{Named coefficients fixed on their linear scale.}
\item{prior, covariance, covariance_blocks}{Fixed and random effect priors
and covariance structure as in \code{\link{coefficient_model}}. Unnamed settings apply to the observation
parameters. Use names to change a specific signal or transition parameter.}
\item{target_id}{Identifier for likelihood settings outside the design.}
\item{post_transform}{Optional named square matrix combining linked parameters.}
}
\section{Writing the conditional likelihood}{
Include \code{<byom/observation.hpp>}. Declare the parameter names in the
column order required by your provider. The callback receives zero-based
observation indices into the original observation table, row offsets and
a matrix of parameter values. Observation \code{t} owns rows
\code{offsets[t]} through \code{offsets[t+1] - 1}. Write one log density
for the whole observation. For example, a two-choice race contributes the
joint density of response and time from both accumulators.

If \code{differentiable} is true, fill the supplied derivative matrix
whenever its pointer is non-null. Each entry is the derivative of that
observation's log density with respect to the corresponding mapped parameter.
For simulation supply outcome names and a callback using the supplied random
generator. Capture immutable data by value. Callbacks run on worker threads
and must use thread-safe C++ code. The complete example below also supports
\code{predict()}, \code{recovery()} and \code{sbc()}.
}
\value{A BYOM model ready for \code{\link{sample_mcmc}}.}
\examples{
\dontrun{
Rcpp::sourceCpp(system.file("examples", "observations.cpp", package = "BYOM"))
trials <- data.frame(participant = rep(1:4, each = 20), block = rep(1:2, each = 10),
                     EEG = rnorm(80), y = rnorm(80))
model <- observation_model(
  mu ~ state * signal + (1 | participant), data = trials,
  likelihood = function(d) gaussian_observations(d),
  measurements = list(signal = GaussianNoise("EEG", .25)),
  hmm = hmm(c("engaged", "distracted"), sequence = ~ block),
  prior = list(covariance = diag(.25, 8), scale = .3)
)
fit <- sample_mcmc(model, iterations = 1000)
state_probabilities(fit)
}
}
\seealso{\code{\link{native_likelihood}} for providers that compute a whole factor score.}
