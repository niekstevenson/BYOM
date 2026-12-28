\name{latent_providers}
\alias{measurement_spec}
\alias{check_measurement}
\alias{hmm_formulas}
\alias{hmm_sequence}
\alias{check_latent}
\title{Prepare latent predictors in a model package}
\description{
Use these helpers to integrate a model package with the same C++ marginal
likelihood as \code{\link{observation_model}}. They run during construction.
}
\usage{
measurement_spec(measurements, columns = character())
check_measurement(m, data, observed = TRUE)
hmm_formulas(formulas, hmm)
hmm_sequence(hmm, data, group = NULL)
check_latent(plan, m = NULL, hmm = NULL)
}
\arguments{
\item{measurements}{One named \code{\link{GaussianNoise}} specification.}
\item{columns}{Existing data column names.}
\item{m}{The result of \code{measurement_spec()}.}
\item{data}{Observation data in sequence order.}
\item{observed}{Whether a recording is required. Set to false when generating it.}
\item{formulas}{Observation and transition formulas.}
\item{hmm}{A \code{\link{hmm}} specification.}
\item{group}{Optional vector identifying independent sequences, typically participants.}
\item{plan}{The result of \code{\link{design_formulas}}.}
}
\value{
\code{measurement_spec()} supplies measurement channels, defaults and links.
\code{hmm_formulas()} expands transition terms before formula compilation.
\code{hmm_sequence()} gives the sequence ID of each observation.
The two checks signal invalid data or dependencies and otherwise return invisibly.
}
\details{
Native packages can supply a \code{byom::ObservationModel} using
\code{<byom/latent.hpp>} and \code{<byom/mapping_api.hpp>}. Set \code{obs}
to the conditional \code{byom::Observations} provider and initialize
\code{coefficients} with room for the sampled coefficients followed by any
fixed constants. For measurement error, supply the quadrature grid once.

For each factor, call \code{latent.attach(plan, spec, data)} before compiling
the mapping and \code{latent.bind(plan)} afterwards. Call
\code{observations(offsets, counts)} with one count per scored observation
and a final offset equal to the number of mapped rows. Set \code{index}
first if the provider reads a shared observation table. Otherwise indices
start at zero within each factor.

Pass the model to \code{byom::mapping_api().likelihood(std::move(model))}.
BYOM evaluates the mapping, integrates over latent variables and propagates
derivatives to the coefficients. See \code{\link{observation_model}} for
the conditional likelihood interface.
}
