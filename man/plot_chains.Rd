\name{plot_chains}
\alias{plot_chains}
\alias{plot_chains.byom_fit}
\title{Inspect the chains of a fitted model}
\description{
A trace plot shows how the sampled value changes from one iteration to
the next. Each color represents one chain. Look for chains that stay in
different ranges, drift over time or spend long periods at the same value.
Use \code{\link{diagnostics}} to check Rhat and effective sample size.
}
\usage{
plot_chains(x, ...)
\method{plot_chains}{byom_fit}(x, selection = "fixed", scale = NULL,
  formula = NULL, parameters = NULL, page = 1L, ...)
}
\arguments{
\item{x}{A fitted model from \code{\link{sample_mcmc}}.}
\item{selection}{The default, \code{"fixed"}, sets random deviations to
zero. See \code{\link{draws}} for other quantities.}
\item{scale}{The default is \code{"coefficient"} without a formula and
\code{"linear"} with a formula. Use \code{"natural"} for transformed values.}
\item{formula}{Optional averaging formula. For example, \code{~ condition}
shows one value per condition for each draw.}
\item{parameters}{Panel names or positions to display, in the requested order.
For a formula model with an intercept and a condition effect, use
\code{parameters = 2} to inspect the condition effect alone.}
\item{page}{Page to display. Each page shows up to six panels.}
\item{...}{Additional arguments to \code{\link[graphics]{matplot}}, such
as \code{xlim = c(500, 1000)} to inspect part of a chain.}
}
\details{
The horizontal axis counts retained iterations within each chain.
The vertical axis shows the selected quantity. For example, to check how
well the sampler explores differences between participants, select
\code{"variance"} on the coefficient scale.

For covariances and correlations, each pair appears once. Covariance
plots also include the variance of each quantity. A correlation is
undefined when either quantity has zero variance.
}
\value{Draws the requested page and invisibly returns the panel names
for all pages. Use these names in \code{parameters} to select panels.}
\seealso{\code{\link{plot_posterior}} to view the distribution across chains.}
\examples{
\dontrun{
# Use the fit from the worked example in ?BYOM.
plot_chains(fit)
plot_chains(fit, parameters = 2)
plot_chains(fit, formula = ~ condition)
plot_chains(fit, "variance", "natural", ~ condition | participant)
}
}
