\name{design_matrices}
\alias{design_matrices}
\alias{design_formulas}
\alias{derive}
\alias{contrast}
\title{Share coefficients across parameters or calculate one parameter from others}
\description{
Use \code{cbind()} on the left of a model formula to give several parameters
a common regression. Use \code{contrast()} on the right to let them differ.
Use \code{derive()} for an exact relationship between parameters.
}
\usage{
derive(formula, scale = c("linear", "natural"))
design_formulas(formulas)
design_matrices(formulas, data, contrasts = list(), dynamic = character(), states = NULL)
}
\arguments{
\item{formula}{A definition such as \code{gap ~ late - early}.}
\item{scale}{On the linear scale, calculate the expression before applying
the target's link. On the natural scale, use the linked inputs and take
the result as the final value, applying no further link.}
\item{formulas}{One formula, a list of formulas, or the result of
\code{design_formulas()}. With \code{\link{mixed}} or bar terms, the
matrices include each coefficient column once. Pass the complete result to
\code{\link{coefficient_model}} to retain the fixed and random effects.}
\item{data}{One row per observation, with the predictors named on the right.}
\item{states}{For provider authors, the ordered labels from \code{\link{hmm}}.
The design stores the state contrasts as multipliers so each observation
can be evaluated under every state without duplicating its outcome.}
\item{dynamic}{Numeric predictors supplied by a native mapping during fitting or simulation. The returned
matrices contain the weights with these predictors set to one. The
\code{multipliers} attribute lists the predictors to multiply into each
affected coefficient column. Omit this argument for ordinary design matrices.}
\item{contrasts}{Named list of contrast functions or numeric matrices.
Name each entry after the factor or the comparison in \code{contrast(name)}.
Rows with names are matched by label. Supply unnamed rows in level order.}
}
\section{What is shared?}{
Suppose \code{pos} and \code{neg} are learning rates after positive and
negative feedback. In \code{cbind(pos, neg) ~ contrast(valence) * condition},
\code{valence} names the comparison between the two rates. Its levels are
\code{pos} and \code{neg}, in that order. Only \code{condition} comes
from the data. With the default treatment coding, the intercept is the
linear predictor for \code{pos} in the first condition.

For the same left side, choose the right side according to your question.
\describe{
\item{\code{~ 1}}{One common intercept.}
\item{\code{~ condition}}{One common intercept and a shared condition effect.}
\item{\code{~ contrast(valence)}}{An intercept and the difference
\code{neg - pos}.}
\item{\code{~ 0 + contrast(valence)}}{One coefficient per rate.}
\item{\code{~ contrast(valence) + condition}}{Different baselines with the
same condition effect.}
\item{\code{~ contrast(valence) * condition}}{Different baselines and
condition effects. The interaction measures how the difference changes.}
}
\code{contrast()} is a formula term. With no name, BYOM joins the
parameter names with dots, here \code{pos.neg}. Sharing is on the linear
scale. Identical links give identical natural values for a shared predictor.

A joint random intercept, \code{(1 | participant)}, shifts both rates by
the same amount. Use \code{(1 + contrast(valence) | participant)} to let
their difference vary across participants too.
}
\section{Calculated parameters}{
Names on the right of \code{derive()} refer to other parameters in the
same list. You can write the definitions in any order. Each parameter
needs one definition and dependencies must be acyclic. Use numeric constants,
parentheses, \code{+}, \code{-}, \code{*}, \code{/}, \code{^},
\code{abs}, \code{sqrt}, \code{exp}, \code{log}, \code{log1p},
\code{expm1}, \code{pnorm}, \code{plogis} and \code{tanh}.
The functions take one argument.

For example, \code{derive(neg ~ centre + gap / 2)} adds half the gap
on the linear scale. BYOM incorporates linear combinations directly
into the fixed and random designs. A nonlinear expression such as
\code{derive(late ~ early + exp(log_gap))} runs in C++ for each proposal.
The inputs carry the priors. A calculated parameter adds no coefficient.
See \code{\link{draws}} for the available summaries.
}
\value{
\code{derive()} returns a marked formula. \code{design_formulas()} prepares
the regressions and resolves dependencies for reuse across data frames.
\code{design_matrices()} returns one matrix per parameter with shared
coefficient names. Pass this list directly to \code{\link{coefficient_model}}.
The formulas attribute records how to evaluate calculated parameters.
An expression evaluated at run time has a zero-column matrix.
}
\examples{
d <- data.frame(condition = factor(c("control", "training")))
rates <- cbind(pos, neg) ~ contrast(valence) * condition
design_matrices(rates, d)

# The intercept is the midpoint and the difference is neg minus pos.
coding <- matrix(c(-.5, .5), dimnames = list(c("pos", "neg"), "gap"))
model <- byom_model(rates, d, contrasts = list(valence = coding))
prior_template(model)

# Three parameters, with two differences from the first.
design_matrices(cbind(early, middle, late) ~ contrast(period), d)

# A common condition effect and a constant gap.
model <- byom_model(list(centre ~ condition, gap ~ 1,
  derive(pos ~ centre - gap / 2), derive(neg ~ centre + gap / 2)), d)
draws(sample_prior(model, 2), "fixed", "linear")
}
