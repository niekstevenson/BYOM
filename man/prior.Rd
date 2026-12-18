\name{prior}
\alias{prior}
\alias{prior_template}
\alias{print.byom_prior_template}
\alias{coefficient}
\title{Set priors on averages, condition differences and coefficients}
\description{
Start with \code{prior_template(model)} to see the effects in your design.
Use \code{prior()} to describe plausible values before observing the data.
The result is a model ready for \code{\link{sample_prior}} or
\code{\link{sample_mcmc}}.
}
\usage{
prior_template(model)
prior(model, ...)
coefficient(mean, sd)
\method{print}{byom_prior_template}(x, ...)
}
\arguments{
\item{model}{A BYOM model with its design and links.}
\item{...}{For \code{prior()}, named specifications for the model parameters
or one edited template. For the print method, unused.}
\item{mean, sd}{Prior mean and standard deviation of one fixed coefficient.}
\item{x}{An editable prior template.}
}
\section{Reading the template}{
For \code{\link{coefficient_model}} and \code{\link{byom_graph}}, supply
\code{formulas} when constructing the model to name the condition
differences and interactions you want to use in \code{prior()}.

For \code{cbind(pos, neg) ~ contrast(valence) * condition}, the template
groups the effects under \code{valence}. The average covers both rates and
conditions. The valence effect compares \code{neg} with \code{pos}. If
the two links differ, specify coefficient priors. Set priors on the inputs
to \code{\link{derive}}.

For parameters combined by \code{post_transform}, the template asks
for the underlying coefficients. For example, when the second threshold
is the first plus an exponential gap, its intercept controls the log gap.

Suppose an experiment compares control and treatment. With a time parameter
in seconds, \code{average = c(mean = .30, sd = .05)} puts the prior average
at 300 ms with an uncertainty of 50 ms. The entry
\code{condition = c(mean = 0, sd = .03)} centers the treatment difference
at zero with an uncertainty of 30 ms. Both standard deviations describe
uncertainty about fixed effects. For variation between participants, see
\code{\link{huang_wand}}.

\describe{
\item{Average}{Set random effects to zero, transform each condition to
the parameter's units, then average across the observed conditions.
For a constant parameter, supply the two numbers directly.}
\item{Intercept}{If the design has an intercept, you can replace
\code{average} with \code{intercept = coefficient(mean, sd)}.
This sets the fixed intercept on the coefficient scale, before applying
the link. Choose one of these two entries for each parameter.}
\item{Difference}{For two levels, subtract the first from the second.
BYOM follows factor level order, uses the order of first appearance for
text labels and sorts numeric values. With three or
more factor levels, the template names each comparison with the first.}
\item{Interaction}{For two binary predictors, \code{A:B}
is the difference in the effect of A between the second and first levels of B.}
\item{Coefficient}{Use \code{coefficient()} for a slope on the fitted
coefficient scale. For example, a log-scale SD of 0.1 describes uncertainty
about a multiplicative effect. The contrast must identify a single
coefficient. The template uses coefficient entries for continuous slopes.}
}

For example, suppose condition is coded 0 and 1, the link is identity
and the prior mean of the difference is 0.10. An average of 0.30 gives
condition means of 0.25 and 0.35. An intercept of 0.30 gives 0.30 and 0.40.

With \code{time ~ 0 + condition} and the same numeric coding and identity
link, the two values are zero and the slope. The average is half the
difference. The template suggests \code{condition}. You can use
\code{average} instead. Either choice determines the prior for both.
If \code{condition} is a two-level factor, each level has its own
coefficient and you can specify both the average and the difference.

For quantities in parameter units, supply a mean and SD or two percentiles, such as
\code{c(q05 = .2, q95 = .45)}. These percentiles put 90 percent of the
prior probability between 0.2 and 0.45. Use \code{q2.5} for the 2.5th
percentile. Both numbers must be on the same scale.

Omit parameters that should keep their current prior. Leaving both entries
blank (\code{NA}) has the same effect. The template shows values already set
with \code{prior()}. Switching between \code{average} and \code{intercept}
replaces that target and keeps the differences you specified.

When you edit coefficient priors, BYOM preserves coefficient correlations
and the means and SDs of the other coefficients. For example, changing
the slope SD leaves the intercept prior unchanged. The same rule applies
to an identity-link difference that is a multiple of one coefficient.

BYOM keeps targets you set earlier. If you already specified an average,
changing the slope can also change the intercept to maintain that average.
}
\section{How BYOM constructs the prior}{
BYOM evaluates the fixed design with random deviations set to zero,
applies the declared link, offset and multiplier, then averages as in
\code{\link{draws}(x, "fixed", "natural", ~ 1)}. Each distinct observed
combination of predictors receives equal weight. A difference averages
over the omitted predictors separately in each condition.

When you set an average and a difference together, BYOM gives their
linear contrasts independent Gaussian priors. Editing one contrast
preserves its correlations with the others on the linear scale.
BYOM solves for the coefficient means and covariance that give the
requested summaries after transformation. With a nonlinear link, the
natural-scale quantities can be skewed and dependent, and summaries you
left unspecified can change.

The calculation uses Gaussian and lognormal moment identities, bivariate
normal probabilities for probit links and inverse links for single-cell
quantiles. Nonlinear contrast quantiles, logit moments and large designs
use deterministic Sobol points for numerical calibration. Inspect the
implied distribution with \code{\link{sample_prior}}.

Use the model's coefficient prior directly for a specific joint covariance
or a custom mapping beyond the declared links.
}
\value{
\code{prior_template()} returns a named list and prints an editable R call.
\code{coefficient()} marks a mean and SD as a coefficient prior.
\code{prior()} returns the updated model. Print it to inspect the quantities,
directions and scales you specified.
}
\seealso{\code{\link{byom_model}}, \code{\link{coefficient_model}},
\code{\link{hypothesis}}}
\examples{
d <- expand.grid(condition = factor(c("control", "treatment")),
                 participant = 1:8)
model <- byom_model(list(time ~ condition + (1 | participant), bias ~ 1),
                    d, links = c(time = "exp", bias = "probit"))
prior_template(model)
model <- prior(model,
  time = list(average = c(mean = .30, sd = .05),
              condition = c(mean = 0, sd = .03)),
  bias = c(q05 = .40, q95 = .60)
)
model
p <- sample_prior(model, 4000, effects = FALSE)
times <- draws(p, "fixed", formula = ~ condition)$all[1, , , "time"]
sd(times[, 2] - times[, 1])

# Edit the template to use a coefficient prior for the slope.
spec <- prior_template(model)
spec$time$condition <- coefficient(mean = 0, sd = .10)
prior(model, spec)

# Set the control intercept on the log scale, keeping the time difference.
prior(model, time = list(intercept = coefficient(mean = log(.30), sd = .15)))
}
