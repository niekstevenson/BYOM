\name{mixed}
\alias{mixed}
\alias{intercept}
\alias{effect}
\alias{summary.byom_model}
\alias{likelihood_groups}
\title{Specify fixed and random effects separately}
\description{
Use \code{mixed()} when different coefficients vary across participants,
items or other grouping factors. Each named section describes the random
effects for one grouping factor. The optional \code{fixed} section describes
systematic differences.
}
\usage{
mixed(...)
\method{summary}{byom_model}(object, ...)
likelihood_groups(formulas, data, unit = NULL)
}
\arguments{
\item{...}{For \code{mixed()}, name each formula or list of formulas
\code{fixed} or use a grouping column in the data. Section order is arbitrary.
For \code{summary()}, additional arguments are unused.}
\item{object}{A model from \code{\link{byom_model}} or \code{\link{coefficient_model}}.}
\item{formulas}{A \code{mixed()} specification, ordinary formulas or a
\code{\link{design_formulas}} result.}
\item{data}{One row per observation.}
\item{unit}{Optional additional grouping column, for example the participant
identifier when only items have random effects.}
}
\details{
Suppose participants differ in their response to condition and items
differ in baseline difficulty. Use \code{participant = v ~ condition}
and \code{item = v ~ 1}. BYOM includes a fixed intercept and a fixed
condition effect. Each participant has deviations from both. Each item
has a deviation from the intercept.

If you omit \code{fixed}, BYOM combines the terms from all random sections.
An explicit \code{fixed} section specifies the full fixed model.
Use \code{~ .} to inherit every formula, then override individual formulas
or extend one with \code{v ~ . + length}. Alternatively, write the fixed
formulas first and inherit them in random sections. Inherit in one direction.

In \code{fixed}, use \code{intercept(v) ~ age} to let age predict the
intercept of \code{v}. Use \code{effect(v, condition) ~ age} to let age
predict the condition effect. This multiplies each original condition
contrast by age while retaining the original contrast. Use \code{0 + age}
to omit that contrast's intercept. For a single contrast, use its column
suffix, for example \code{effect(v, conditionB)}. These selectors are
part of the formula syntax.

Use the section name \code{lab:participant} for participant identifiers
local to a lab. The shorthand \code{lab/participant} adds the same random
terms at both levels. Quote either section name with backticks in R.
}
\section{Correlations}{
BYOM estimates correlations among all coefficients in a section, including
coefficients of different model parameters. To separate them, supply
\code{covariance_blocks = list(participant = list(c("v", "v_conditionB"), "a"))}
to the model constructor. Use \code{summary(model)} to inspect the names.

In ordinary formulas each bar term defines a separate block.
Use \code{(1 + condition || participant)} for independent random coefficients.
Using \code{(1 + condition | p | participant)} in the formula for \code{v}
and \code{(1 | p | participant)} in the formula for \code{a} puts all three
coefficients in the same block. The letter \code{p} names that block.
}
\value{
\code{mixed()} returns a formula specification. \code{summary()} returns
one row per coefficient block. \code{likelihood_groups()} returns a factor
identifying the observed combinations in order of first appearance.
}
\examples{
d <- expand.grid(participant = 1:4, item = 1:3, condition = c("A", "B"))
d$age <- c(-1, 0, 1, 2)[d$participant]
d$length <- c(3, 5, 7)[d$item]

spec <- mixed(
  participant = list(v ~ condition, a ~ 1),
  item = v ~ length,
  fixed = list(~ ., effect(v, condition) ~ age)
)
model <- byom_model(spec, d)
summary(model)
draws(sample_prior(model, 2), "correlation", "coefficient")

# Start from the fixed model and let participants vary on every coefficient.
spec <- mixed(fixed = list(v ~ condition, a ~ 1), participant = ~ ., item = v ~ 1)
summary(coefficient_model(formulas = spec, data = d))
}
