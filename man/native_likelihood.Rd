\name{native_likelihood}
\alias{native_likelihood}
\title{Connect a compiled likelihood to BYOM}
\description{
A likelihood provider evaluates the log likelihood of your observations
for proposed parameter values. When a model package supplies a provider,
pass it directly to \code{\link{byom_model}} or \code{\link{coefficient_model}}.
Use \code{native_likelihood()} to wrap a provider you write in C++.
}
\usage{
native_likelihood(pointer, observations = NULL)
}
\arguments{
\item{pointer}{An owning external pointer to a compiled
\code{byom::Likelihood} with the tag \code{byom::likelihood_pointer_tag}.}
\item{observations}{Optional data frame with one row per observation
for model comparison. Use \code{.factor} for the provider's data index
and \code{.observation} for the column in the unweighted pointwise log
likelihood. Both start at one. For compressed data, repeat these indices
for each observation represented by a row. Include grouping labels and
use \code{.response} columns for observed outcomes. For a sequence in
which earlier outcomes influence later trials, keep trials in order
within a factor and set \code{attr(observations, "ordered") <- TRUE}.}
}
\details{
One likelihood factor can represent one trial or a complete sequence
of trials. For example, a learning model may need all the trials of a
participant to evaluate one parameter vector. To score individual
observations with \code{\link{assess}}, supply observation metadata and
a pointwise likelihood function.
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

The prior is on the Gaussian coefficients. When transforming those
coefficients inside the likelihood, evaluate the density of the observed
data at the resulting parameters. For model evidence, include all
normalizing constants in that density.
}
\value{
A \code{byom_likelihood} containing the provider pointer and observation
metadata. Recreate the provider from the same data when starting a new R
session.
}
\examples{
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
