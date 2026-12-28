\name{native_likelihood}
\alias{native_likelihood}
\alias{likelihood_rows}
\title{Connect a compiled likelihood to BYOM}
\description{
A likelihood provider evaluates the log likelihood of your observations
for proposed parameter values. When a model package supplies a provider,
pass it directly to \code{\link{byom_model}} or \code{\link{coefficient_model}}.
Use \code{native_likelihood()} to wrap a provider you write in C++.
If your function takes mapped parameters and returns one conditional score
per observation, see \code{\link{observation_model}}.
}
\usage{
native_likelihood(pointer, observations = NULL, rebuild = NULL)
likelihood_rows(data, likelihood_trials = NULL, group = NULL,
  expand = NULL, block = 1L)
}
\arguments{
\item{pointer}{An owning external pointer to a compiled
\code{byom::Likelihood} with the tag \code{byom::likelihood_pointer_tag}.}
\item{observations}{Optional data frame with one row per observation
for model comparison. Use \code{.factor} for the provider's data index
and \code{.observation} for the column in the unweighted pointwise log
likelihood. Both start at one. For compressed data, repeat these indices
for each observation represented by a row. Include grouping labels and
use \code{.response} columns for observed outcomes. If earlier outcomes
affect later observations, identify the sequences as described below.}
\item{rebuild}{For \code{\link{recovery}} and \code{\link{sbc}}, a function
of one data frame that returns a fresh \code{byom_likelihood} for the
simulated observations. See below.}
\item{data}{Trial data in design order, one row per trial.}
\item{likelihood_trials}{A logical vector or a one-sided formula evaluated
in \code{data}, for example \code{~ !practice}. By default all trials count.}
\item{group}{Vector identifying the likelihood factor for each trial.
For example, use \code{data$participant} for one factor per participant.
BYOM numbers groups in order of first appearance, as in \code{coefficient_model()}.
Omit for a single sequence.}
\item{expand}{Optional vector identifying repeated trials within each
group. Equal indices share one likelihood evaluation. Supply the compact
rows in order of first appearance, including excluded trials.}
\item{block}{Design rows per trial. For example, use two if a trial has
one row per response option in a two-choice model.}
}
\details{
One likelihood factor can represent one trial or a complete sequence
of trials. For example, a learning model may need all the trials of a
participant to evaluate one parameter vector. To score individual
observations with \code{\link{assess}}, supply observation metadata and
a pointwise likelihood function.
}
\section{Shared histories}{
Keep observations in time order within each history. Set
\code{attr(observations, "sequence")} to one nonmissing label per row
before calling \code{native_likelihood()}. For example, a learner may
carry feedback across stimuli even when each stimulus has its own
likelihood factor.
\preformatted{
attr(observations, "sequence") <- observations$learner
}
Labels are local to the provider. When each factor has its own history,
\code{attr(observations, "ordered") <- TRUE} uses the factor as the
sequence label. Omit both attributes for independent observations.
}
\section{Selecting likelihood trials}{
Use \code{likelihood_rows()} when preparing a provider. A participant may
learn during practice even though only test responses enter the likelihood.
Run the learning rule on the full sequence. Use \code{rows} to select the
parameter rows for the density and \code{counts} to weight the resulting
log densities. For a C++ \code{MappingPlan}, set \code{output_rows} to
the selected zero-based row indices before compiling. A group with no
selected trials contributes zero log likelihood.

Pass \code{observations} to \code{native_likelihood()} and
\code{lengths(counts)} as \code{observation_count} to
\code{\link{coefficient_model}}. Pointwise values are unweighted.
Keep the original trial selection when refitting simulated data and
recompute the layout if compression changes.
}
\section{Refitting simulated observations}{
BYOM calls \code{rebuild(data)} once per provider and simulated dataset,
before sampling. The columns include the outcomes named by the
\code{\link[=predict.byom_fit]{simulator}}. Rows follow the provider's
factor order, then trial order within each factor.

\code{.factor} numbers the new factors from one within this provider.
\code{.observation} numbers trials within a factor.
\code{.data_index} identifies the original data index, so the provider
can look up trial conditions or other design information. Factors that
shared an original index receive separate simulated observations.

For example, a Gaussian provider with known standard deviation 0.5
can use \code{rebuild = function(data) normal_likelihood(data$score, 0.5)}.
For a sequence, rebuild any history that depends on the simulated outcomes.
With a single provider, a rebuild function accepting \code{mapped = FALSE}
receives \code{mapped = TRUE} for recovery on the linear or natural scale.
It can supply the updated reporting factory as \code{provider$mapping}.
BYOM uses it for both generating values and fitted draws.
}
\section{Writing the provider}{
The C++ function \code{evaluate} takes a zero-based data index and a
matrix with one proposed vector per row. Return one log likelihood per
row, using negative infinity for zero likelihood. Each row must give
the same result whether evaluated alone or in a batch.

The provider owns its data. The optional \code{prepare(workers)} allocates
private buffers for worker slots. To support parallel sampling, supply
\code{evaluate_worker(data_index, rows, worker)}. Evaluate the batch
serially in that slot, using only thread-safe C++ code and the slot's
own buffers. The sampler schedules parallel work across slots subject
to \code{cores}.

The optional native callback \code{gradient(data_index, rows, worker, derivatives)}
returns the same vector of log likelihoods as \code{evaluate}. Fill
\code{derivatives}, a preallocated matrix the size of \code{rows}, with the
derivative of each row's log likelihood with respect to each input in that row.
Include any multiplicities, transformations and likelihood floors applied
inside the provider. BYOM applies the design and prior derivatives separately.
The same worker isolation rules apply. Supplying this callback enables
gradient training automatically for eligible random effects in
\code{\link{sample_mcmc}}. Each returned value and its derivatives count
as one likelihood row.

The prior is on the Gaussian coefficients. When transforming those
coefficients inside the likelihood, evaluate the density of the observed
data at the resulting parameters. For model evidence, include all
normalizing constants in that density.
}
\value{
\code{native_likelihood()} returns a \code{byom_likelihood} containing
the provider pointer, observation metadata and optional rebuild function.

\code{likelihood_rows()} returns the logical vector \code{trials}, the
selected \code{observations} with provider indices and \code{.id}
(the original row number unless supplied),
and two lists by group. \code{rows} gives one-based positions in the
compact design. \code{counts} gives the number of selected observations
represented by each likelihood evaluation.
}
\seealso{\code{\link[=predict.byom_fit]{predict()}} for the matching C++ simulator.}
\examples{
trials <- data.frame(practice = c(TRUE, FALSE, FALSE, FALSE))
plan <- likelihood_rows(trials, ~ !practice, expand = c(1, 1, 2, 2))
plan$observations$.id  # Trials 2, 3 and 4
plan$counts[[1]]       # The first row counts once, the second twice.


\dontrun{
# Compile the Gaussian example included with BYOM.
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp",
                            package = "BYOM"), echo = FALSE)
y <- c(0.5, 0.7, 0.4, 0.9)
ptr <- normal_likelihood_pointer(y, rep(0.5, length(y)))
obs <- data.frame(.factor = seq_along(y), .observation = 1L, .response = y)
lik <- native_likelihood(ptr, observations = obs)
model <- byom_model(location ~ condition, data.frame(condition = c(0, 1, 0, 1)),
                    likelihood = lik)
}
}
