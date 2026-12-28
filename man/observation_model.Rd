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
\item{post_transform}{Optional named square matrix combining linked parameters.
Rows name the outputs and columns name the inputs. BYOM matches both by name.}
}
\section{Writing the conditional likelihood}{
Include \code{<byom/observation.hpp>} and declare the parameter names in
column order. BYOM calls \code{evaluate(batch, parameters, loglik, derivatives)}
with a \code{byom::ObservationBatch}. For observation \code{t},
\code{batch.index[t]} identifies its original data row and
\code{batch.offsets[t]} through \code{batch.offsets[t+1] - 1} identify
its parameter rows. All indices start at zero. Write one unweighted log
density to \code{loglik[t]}. For example, a two-choice race contributes the
joint density of response and time from both accumulators.

Set \code{differentiable} to true if you can supply derivatives. When
\code{derivatives} is non-null, fill each entry with the derivative of
the observation's log density with respect to the corresponding entry of
\code{parameters}. BYOM applies the likelihood floor and observation counts.
During integration you can skip an observation when
\code{batch.finished && batch.finished[t]} is true.

Callbacks run on worker threads. Capture immutable data by value. If you need
scratch space, allocate it in \code{prepare(n)} on the calling thread and
use slot \code{batch.worker} when evaluating factor \code{batch.factor}.

For prediction, recovery and SBC, set \code{outcomes} and provide either
\code{simulate} for a complete batch or \code{sequence} for one observation
at a time. Use the supplied random stream throughout.

A \code{sequence} factory takes a factor index and returns a private
\code{std::unique_ptr<byom::ObservationSequence>}. BYOM calls \code{reset}
at each draw, then \code{start} and \code{simulate} in observation order.
For example, a Gaussian process with lag coefficient 0.5 could use
\preformatted{
struct Process : byom::ObservationSequence {
    double last;
    void reset(byom::Mat&) override { last = 0; }
    void simulate(const byom::ObservationStep& s, const byom::Mat& p) override {
        s[0] = last = p(0,0) + 0.5 * last + byom::normal(s.rng);
    }
};
provider.sequence = [](int) { return std::make_unique<Process>(); };
}
Here \code{p} contains all parameter rows for this observation.
\code{s.t} is the position in the sequence and \code{s.index} the original
observation index. Write each output to \code{s[column]} in declared order.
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
