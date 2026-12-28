\name{hmm}
\alias{hmm}
\alias{transition}
\alias{state_probabilities}
\title{Let model parameters switch between hidden states}
\description{
Use \code{hmm()} to name the possible states. Write \code{state} in the
formula for each parameter that changes with the state. For example,
\code{mu ~ state * condition} lets both the baseline mean and the
effect of condition differ between states.
}
\usage{
hmm(states, sequence = NULL, initial = NULL, transition = NULL)
state_probabilities(x)
}
\arguments{
\item{states}{Two or more unique names that are valid R identifiers.
The first state is the reference for treatment-coded observation formulas.}
\item{sequence}{Optional one-sided formula naming columns, such as
\code{~ participant + block}. A change of labels starts a new sequence
in the supplied observation order within a group.}
\item{initial}{Fixed probabilities at the start of each sequence, in state
order or named. Defaults to equal probabilities.}
\item{transition}{Optional fixed probability matrix. Rows are origins and
columns are destinations. Each row sums to one. Named dimensions are aligned
with \code{states}. Omit this argument to estimate transitions.}
\item{x}{A fit from a model with a hidden state process.}
}
\section{Transition formulas}{
Every origin has a separate multinomial regression. Staying has logit zero.
For two states, \code{transition(engaged, distracted) ~ fatigue} estimates
the log odds of moving from engaged to distracted relative to staying
engaged. The fatigue value on trial 10 predicts the transition from
trial 9 to trial 10. The first trial uses \code{initial}.

For three states, six intercepts are estimated by default.
An explicit formula replaces the intercept-only regression for that
transition. \code{transition() ~ fatigue} gives every possible switch
its own intercept and slope. To share the fatigue slope for two switches,
use this joint formula.
\preformatted{
cbind(transition(engaged, distracted),
      transition(engaged, guessing)) ~ contrast(destination) + fatigue
}
Use \code{~ fatigue} on this joint formula to share the intercept too.
\code{transition()} is formula syntax. Use \code{transition.engaged.distracted}
as the parameter name in output. Mapped transition parameters are logits.
For a row with two switches, convert to probabilities in stay, switch 1,
switch 2 order using \code{p <- c(0, eta1, eta2)}, then
\code{w <- exp(p - max(p))} and \code{w / sum(w)}.
}
\section{Fitting and interpreting states}{
All parameter rows of one observation share the same state. BYOM sums
over all possible paths with the forward algorithm. When a noisy predictor
is present, BYOM integrates it separately within each state first.
Each conditional score must depend on the current state and observed
history only. A complete sequence must belong to one likelihood factor.

\code{draws(fit, "combined", formula = ~ state)} summarizes parameters
conditional on each state. \code{state_probabilities(fit)} runs a
backward pass for every posterior draw and averages the probabilities.
This uses earlier and later observations in the same sequence.
\code{predict()} generates a fresh state path for each replicate.
To interpret names such as engaged, use identifiable parameter differences
or informative priors. Exchangeable states can switch labels between draws.
For predictive assessment, hold out whole sequences or use
\code{assess()} with \code{method = "lfo"}.
}
\value{
\code{hmm()} returns a specification for \code{\link{observation_model}}
or a provider package. \code{state_probabilities()} returns a named list
of matrices, one per scored likelihood group. Rows follow observation order,
including unscored positions within that group. Columns follow \code{states}.
}
\examples{
attention <- hmm(c("engaged", "distracted"), sequence = ~ block)
known <- hmm(c("engaged", "distracted"), initial = c(1, 0),
             transition = rbind(c(.95, .05), c(.30, .70)))
}
\seealso{\code{\link{observation_model}}, \code{\link{GaussianNoise}}}
