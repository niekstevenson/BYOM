\name{draws}
\alias{draws}
\alias{draws.default}
\alias{draws.byom_average}
\alias{sample_prior}
\alias{sample_prior.default}
\title{Extract coefficients, model parameters and population summaries}
\description{
Use \code{draws()} with a posterior fit or with draws from \code{sample_prior()}.
Choose what to extract with \code{selection} and how to express it with
\code{scale}. By default, \code{draws(fit)} returns the model parameters for
each original design row, including all fixed and random effects.

BYOM computes each quantity separately for each draw. Population summaries
average over new levels of the grouping factors. Averaging a quantity across
posterior draws gives its posterior mean.

\tabular{llll}{
\strong{Selection} \tab \strong{Coefficient} \tab \strong{Linear} \tab \strong{Natural}\cr
\code{fixed} \tab Fixed coefficients \tab Fixed contribution \tab Parameter at zero deviations\cr
\code{random} \tab Deviations \tab Random contribution \tab Use the linear scale\cr
\code{combined} \tab Coefficients by level \tab Full linear predictor \tab Full model parameter\cr
\code{mean} \tab Fixed coefficients \tab Population mean \tab Population mean\cr
\code{variance} \tab Random-effect variances \tab Predictor variances \tab Parameter variances\cr
\code{covariance} \tab Random-effect covariances \tab Predictor covariances \tab Parameter covariances\cr
\code{correlation} \tab Random-effect correlations \tab Predictor correlations \tab Parameter correlations
}
}
\usage{
draws(x, ...)
\method{draws}{default}(x, selection = c("combined", "fixed", "random", "mean",
  "variance", "covariance", "correlation"),
  scale = c("natural", "linear", "coefficient"), formula = NULL,
  regenerate = NULL, seed = 20260812, ...)
\method{draws}{byom_average}(x, ...)
sample_prior(model, ...)
\method{sample_prior}{default}(model, iterations = 1000L, seed = 20260812, effects = TRUE, ...)
}
\arguments{
\item{...}{Arguments passed to the method for the supplied object.}
\item{x}{A posterior fit from \code{\link{sample_mcmc}}, prior draws from
\code{sample_prior}, or a \code{\link{model_average}} with quantity functions.
For a model average, specify extraction options inside those functions.}
\item{selection}{Choose fixed effects, random effects, their combination or a
population summary. See the table above.}
\item{scale}{\code{"coefficient"} returns the numbers that multiply the design columns.
\code{"linear"} applies the design. \code{"natural"} also applies the
parameter transformation specified in the model. The default is
\code{"natural"} except for \code{selection = "random"}, which defaults
to \code{"coefficient"} without a formula and \code{"linear"} with one.}
\item{formula}{Optional one-sided formula for averaging existing design rows.
For example, \code{~ condition} keeps one result per condition. Available on
the linear and natural scales.}
\item{regenerate}{Grouping factors for which to generate new random effects,
such as \code{"participant"} or \code{c("participant", "item")}. The default
keeps the original draws. Available for \code{"combined"} and \code{"random"}.}
\item{model}{A BYOM model or fit specifying the prior. A likelihood is optional.}
\item{iterations}{Number of independent prior draws, returned as one chain.}
\item{seed}{Nonnegative integer seed for prior draws or regeneration.}
\item{effects}{Include random effects in prior draws. Use \code{FALSE} to save
memory when only fixed effects or population summaries are needed. For a given
seed, both settings give the same fixed effects and covariance matrices.}
}
\details{
For a model with linear predictor \eqn{X\beta + Zb}, the fixed contribution
is \eqn{X\beta} and the random contribution is \eqn{Zb}. Known linear offsets
belong to the fixed contribution. Use \code{"random"} for the deviations
or their contribution on the linear scale. To get a natural-scale parameter,
use \code{"combined"} so BYOM adds the fixed and random contributions
before applying the transformation.

\strong{Fixed or mean?} On the linear scale, the random effects average to
zero. On the natural scale, the order of operations matters. If a log rate has
mean 1 and variance 0.25, \code{"fixed"} gives \code{exp(1)}, about 2.72.
\code{"mean"} averages rates across the population and gives
\code{exp(1 + 0.25/2)}, about 3.08.

With \code{post_transform = A}, BYOM combines the linked means as
\eqn{A\mu} and their covariance matrix as \eqn{A\Sigma A^T}. Variances
and correlations use this combined covariance matrix. For example, the
variance of a sum includes twice the covariance of its two terms.
}
\section{Crossed random effects}{
Consider \code{drift ~ condition + (1 + condition | participant) + (1 | item)}
with condition coded 0 or 1. Suppose the fixed intercept is 2.0 and the fixed
slope is 0.5. Participant 12 has deviations of +0.3 and -0.1. Item 5 has an
intercept deviation of -0.2.

\code{draws(fit, "combined", "coefficient")} gives one array per grouping
factor. Each includes the fixed coefficients and only that factor's deviations.

\tabular{lrr}{
\strong{Level} \tab \strong{Intercept} \tab \strong{Slope}\cr
Participant 12 \tab 2.3 \tab 0.4\cr
Item 5 \tab 1.8 \tab 0.5
}

The item keeps the fixed slope because only participants have random slopes.
On the linear scale both random effects enter the same row. For participant
12 with item 5 in condition 0, the predictor is \eqn{2.0 + 0.3 - 0.2 = 2.1}.
In condition 1 it is \eqn{2.1 + 0.4 = 2.5}.

On the linear and natural scales, \code{"variance"}, \code{"covariance"} and
\code{"correlation"} give separate population summaries for each grouping
factor. The participant variance describes how much new participants differ
after averaging over the item population. The item variance reverses those
roles. These quantities describe variation across levels. The posterior
variance of a mean describes uncertainty about that mean.
}
\section{Averaging conditions}{
\describe{
\item{\code{~ condition}}{Keep conditions separate. For \code{"combined"} and
\code{"random"}, also keep each observed participant and item pair separate.}
\item{\code{~ condition | participant}}{For \code{"combined"} and \code{"random"},
average over the items observed for each participant in each condition.
For population variances, covariances or correlations, select only the
participant result. Omit the bar for \code{"fixed"} and \code{"mean"}.}
\item{\code{~ 1}}{Average over all conditions. The same rules for grouping
factors apply.}
}
Use \code{~ A * B} to retain both A and B. Addition and colon also retain
the named variables. When participant identifiers repeat across sites, use
\code{~ condition | site + participant} to identify a participant within a site.

Distinct combinations of omitted predictors receive equal weight. Rows within
a combination share its weight equally. Only observed combinations contribute.
BYOM applies the transformation and any population integration before averaging
conditions. For a condition average, BYOM uses the covariances between its
components to compute its variance and then recomputes correlations.
}
\section{New levels}{
\code{draws(fit, regenerate = "participant")} generates new participant
effects at every draw and keeps the original item effects. Each new participant
keeps the same effect across their rows. Terms sharing a grouping factor are
regenerated together. Nested factors use names such as \code{"site:participant"}.
For a numerical graph without grouping labels, use the random-effects term names.

Regeneration uses the covariance matrix from each draw. It leaves the original
draws unchanged and requires no likelihood evaluations. With \code{effects = FALSE},
regenerate all grouping factors to obtain draws that need random effects.
}
\section{Designs and transformations}{
A joint formula returns one mapped column per parameter. Linear combinations
such as \code{derive(gap ~ late - early)} support population moments.
For nonlinear or natural-scale definitions, use \code{"fixed"} or
\code{"combined"} for mapped draws. In hierarchical models the Gaussian
moment formulas apply to the underlying coefficients only.

BYOM matches coefficients by model parameter and design column. A fixed
coefficient with no matching deviation is repeated unchanged. A random
coefficient with no matching fixed effect has baseline zero. Terms for the
same grouping factor contribute to one combined array. In a
\code{\link{coefficient_model}}, BYOM first applies any \code{mean_designs}
to obtain the fixed contribution for each level.

For \code{\link{byom_graph}}, use aligned reporting data for formulas.
Combined coefficients require grouping labels and matching names for
corresponding fixed and random coefficients. Include the parameter in the
name if several parameters have an intercept. For population variation on
the linear or natural scale, specify each term's \code{grouping_variables}
when there are multiple grouping factors.

Identity, exponential, probit and logit transformations support population
moments, including covariances between parameters with different links.
BYOM uses deterministic numerical integration for logit moments and
probit pairs. With a custom observation mapping,
fixed and combined draws follow its operations on the original rows. Linear
outputs stop before the final transformation. For a custom mapping,
extract random effects on the coefficient scale.

Population moments use the declared Gaussian design and links. They
describe the parameters before any trend trajectories, custom likelihood
operations or bounds are applied. With a nonlinear transformation, the
sum of the separate variances for each grouping factor can differ from
the total variance.

Correlation is undefined at zero variance.
Heavy-tailed Huang--Wand scales can produce overflowing exponential moments
or a distribution with no finite mean across draws.
}
\value{
\code{sample_prior()} returns a \code{byom_prior}. For prior and posterior
draws, the first two array dimensions are chain and iteration.
\describe{
\item{Coefficient scale}{Fixed effects and means add a coefficient dimension.
Combined coefficients return a list by grouping factor, with level and
coefficient dimensions. Without random effects, combined returns the fixed
array. Random effects and population variation return lists by random-effects
term. Random effects add level and coefficient dimensions, variances add one
coefficient dimension, and covariance and correlation add two.}
\item{Linear and natural scales}{With no formula, combined and random draws
keep the original rows. Fixed effects and population summaries keep each
distinct design for each parameter once. A custom observation mapping
keeps original rows for fixed and combined draws. With a formula, rows
are the retained conditions.

Parameters that share the same rows have separate row and parameter
dimensions. When their rows differ, or likelihood blocks supply their own
designs, a single dimension names each quantity. Covariance and correlation
repeat the dimensions for both quantities in a pair. For example, a drift
rate in two conditions and a single threshold give a 3 by 3 matrix per
draw. With \code{formula = ~ 1}, the average drift and the threshold give
a 2 by 2 matrix.}
\item{Lists on the linear and natural scales}{Variance, covariance and correlation
always return a list by grouping factor. Other selections return arrays without
a formula. With a formula, combined and random results are lists by retained
levels, and fixed effects and means have one list element named \code{all}.}
}
}
\seealso{\code{\link{BYOM}} for the glossary,
\code{\link{plot_posterior}} to compare prior and posterior densities,
\code{\link{coefficient_draws}} for complete coefficient vectors from a
coefficient model and \code{\link{covariance_parameters}} for the named
parameters of a custom covariance model.}
\examples{
d <- expand.grid(condition = 0:1, participant = c("P12", "P13"),
                 item = c("I5", "I6"))
m <- byom_model(drift ~ condition + (1 + condition | participant) +
                  (1 | item), d, fixed_prior_scale = 0.5, huang_wand_scale = 0.3)
p <- sample_prior(m, 4, seed = 7)
coefs <- draws(p, "combined", "coefficient")
coefs$participant[1, 1, "P12", ]
coefs$item[1, 1, "I5", ]
draws(p, "random")[[1]][1, 1, , ]
draws(p, "random", formula = ~ condition | participant)[[1]][1, 1, , "drift"]
draws(p, formula = ~ condition | participant)[[1]][1, 1, , "drift"]
draws(p, "mean", formula = ~ condition)$all[1, 1, , "drift"]
draws(p, "covariance", formula = ~ condition)$participant[1, 1, , 1, , 1]
}
