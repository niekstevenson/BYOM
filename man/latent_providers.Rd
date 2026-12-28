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
Supply the resulting metadata and the design multipliers to
\code{byom::Marginal} in \code{byom/latent.hpp}. A provider can use
its own conditional density, gradients, simulator and likelihood floor.
Specify row offsets for variable observation sizes or a constant block size.
}
