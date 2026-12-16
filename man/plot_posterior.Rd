\name{plot_posterior}
\alias{plot_posterior}
\alias{plot_posterior.byom_fit}
\title{Plot posterior densities with an optional prior overlay}
\description{
The solid curve shows the posterior distribution of each selected
quantity, pooling the retained draws across chains. Set \code{prior = TRUE}
to add a dashed curve showing the distribution implied by the prior.
For example, a narrower posterior indicates that the data have reduced
uncertainty about that quantity.
}
\usage{
plot_posterior(x, ...)
\method{plot_posterior}{byom_fit}(x, selection = "fixed", scale = NULL,
  formula = NULL, parameters = NULL, prior = FALSE, xlim = NULL,
  page = 1L, ...)
}
\arguments{
\item{x}{A fitted model from \code{\link{sample_mcmc}}.}
\item{selection}{The default, \code{"fixed"}, sets random deviations to
zero. See \code{\link{draws}} for other quantities. Both curves show
the same quantity on the same scale.}
\item{scale}{The default is \code{"coefficient"} without a formula and
\code{"linear"} with a formula. Use \code{"natural"} for transformed values.}
\item{formula}{Optional averaging formula. For example, \code{~ condition}
shows one distribution per condition.}
\item{parameters}{Panel names or positions to display, in the requested order.}
\item{prior}{Use \code{TRUE} to generate 1,000 draws from the fitted
model's prior, or supply draws from \code{\link{sample_prior}} for the
same model. The default shows the posterior alone.}
\item{xlim}{Optional pair of horizontal axis limits for all panels.
For example, use \code{c(-1, 1)} to show the full range of correlations.}
\item{page}{Page to display. Each page shows up to six panels.}
\item{...}{Additional graphical arguments for the plot axes.}
}
\details{
Each panel starts with the central 99\% of the posterior, with extra
space for the prior when requested. For long tails the display extends
at most three interquartile ranges beyond each quartile. Use \code{xlim}
to inspect the tails. Both curves use the same density units and retain
their probability mass outside the visible range.

BYOM uses Gaussian kernel density estimates. At known limits it reflects
the kernels to keep the density within the allowed range. This includes
nonnegative variances, correlations between -1 and 1 and natural-scale
parameters with bounds set by their transformation. A vertical line marks
a constant value. Correlations require positive variance in both quantities.
}
\value{Draws the requested page and invisibly returns the panel names
for all pages. Use these names in \code{parameters} to select panels.}
\seealso{\code{\link{plot_chains}} to inspect each chain separately.}
\examples{
\dontrun{
# Use the fit from the worked example in ?BYOM.
plot_posterior(fit, prior = TRUE)

# Inspect the average specified in prior() in the original units.
plot_posterior(fit, formula = ~ 1, scale = "natural", prior = TRUE)

# Compare the prior and posterior for the average score in each condition.
p <- sample_prior(fit, 4000, effects = FALSE)
plot_posterior(fit, "mean", "natural", ~ condition, prior = p)
}
}
