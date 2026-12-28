\name{GaussianNoise}
\alias{GaussianNoise}
\title{Gaussian measurement of a latent trial predictor}
\usage{
GaussianNoise(column, error_sd = NULL, nodes = NULL)
}
\arguments{
\item{column}{Name of the numeric measurement column.}

\item{error_sd}{Known positive measurement SD, either a number or a column name.
Omit to model the error SD with the other parameters.}

\item{nodes}{Optional fixed number of quadrature nodes. The default compares
9 and 19 nodes centred on the conditional signal mean. It reuses the
existing nodes and refines each trial until successive log integrals agree
within \code{1e-4} above the likelihood floor and the first two moments of
the standardized signal agree within \code{3e-4}. At 639 nodes, only peaks with
over a quarter of their mass on one node are refined further, up to 5119 nodes.
Both grids extend into the Gaussian tails as resolution increases.
Use a finer fixed grid to check sharp peaks.}
}
\value{
A measurement specification for \code{\link{observation_model}} or a provider package.
}
\description{
With \code{measurements = list(signal = GaussianNoise("EEG"))},
use \code{signal} in a regression such as \code{v ~ condition * signal}. All parameters
and parameter rows of an observation share one latent value.
}
\details{
The signal is normally distributed with parameters \code{signal.mean} and
\code{signal.sd}. The recording has mean \code{signal.intercept + signal.loading * signal}
and residual SD \code{signal.error}. Both SDs use log links. The mean and SDs
have intercept formulas by default. The recording intercept and loading
default to 0 and 1. Give them formulas to estimate them. Choose constraints
that identify the latent scale and location. For example, fix the signal
mean to 0 and SD to 1 to estimate the intercept and a positive loading.
With a single recording, separating signal and error variance also
requires information from the response model, constraints or a prior.

BYOM evaluates the joint density of recording and response. It integrates the
response likelihood over the conditional signal distribution given the recording.
Mapped fixed and combined draws evaluate the parameter at the expected
signal given the recording and the coefficients. This is a reference value
on the latent scale. For nonlinear links it differs from averaging the
transformed parameter over possible signals.

Use \code{prior_template()} to see the coefficient names for regressions involving
the signal. Other parameters accept priors in their usual units.
The signal can affect several trial parameters and interact with fixed
predictors. Each trial has its own signal. Learning that carries that
signal into subsequent trials would require joint integration across trials.

When you also specify an HMM, the observation regression can include
an interaction such as \code{mu ~ state * signal}. The distribution of
the signal and its recording is common to all states.
}
\examples{
measurements <- list(signal = GaussianNoise("EEG", error_sd = .25))
by_trial <- list(signal = GaussianNoise("EEG", error_sd = "SE"))
# With unit loading and 70\% reliability, specify the recording error
# in terms of the signal SD on the natural scale.
regressions <- list(mu ~ signal, signal.sd ~ 1,
  derive(signal.error ~ signal.sd * sqrt(.3/.7), scale = "natural"))
}
\seealso{\code{\link{observation_model}}, \code{\link{hmm}}}
