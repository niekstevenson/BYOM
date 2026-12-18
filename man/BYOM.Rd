\name{byom_model}
\alias{byom_model}
\alias{byom_graph}
\alias{design_matrix}
\title{Specify a mixed model}
\description{
Use \code{byom_model()} to describe how model parameters vary across observations.
For example, \code{drift ~ condition + (1 + condition | participant)}
lets both the baseline drift rate and the effect of condition vary
across participants.

Use \code{\link{sample_prior}} to explore what the model predicts about
its parameters before seeing the data. To estimate the parameters from
data, supply a likelihood and call \code{\link{sample_mcmc}}.
}
\usage{
byom_model(formulas, data, likelihood = NULL, fixed_prior_mean = 0,
  fixed_prior_scale = 10, huang_wand_df = 2, huang_wand_scale = 1,
  observation_count = 1L, target_id = "", contrasts = list(),
  links = character(), offset = 0, multiplier = 1, covariance = NULL,
  observed = NULL, simulator = NULL, post_transform = NULL, covariance_blocks = NULL)
byom_graph(response_names, factors, fixed = list(), random = list(),
  likelihoods = list(), target_id = "", associations = list(), shifts = list(),
  data = NULL, grouping = character(), links = character(),
  offset = 0, multiplier = 1, covariance = NULL, observed = NULL,
  simulator = NULL, formulas = NULL, post_transform = NULL)
design_matrix(formula, data, contrasts = list())
}
\arguments{
\item{formulas, formula}{Supply a formula or string to
\code{design_matrix()}. For \code{byom_model()}, supply one formula
or a list of formulas, or use \code{\link{mixed}} to specify a regression for each grouping factor. Use \code{cbind()} to share coefficients and
\code{\link{derive}} to calculate parameters from others. For \code{byom_graph()},
optionally describe the fixed effects of each parameter, for example
\code{list(drift ~ condition, threshold ~ 1)}. Specify random effects
in \code{random} and grouping columns in \code{grouping}.}
\item{data}{A data frame with one row per likelihood factor, often
one trial. For \code{byom_graph()}, supply the corresponding predictor
and grouping columns to use formulas in \code{\link{draws}}.}
\item{grouping}{Names of grouping factors in the reporting data for an explicit graph.
Required for formula queries when the graph has random-effects terms, and for mapped
population variance/covariance/correlation.}
\item{links}{Transformation for reporting each parameter. Choose
\code{"identity"} (default), \code{"exp"}, \code{"probit"} or
\code{"logit"}. Supply one value for all parameters, one per parameter
or a named subset.}
\item{offset, multiplier}{Constants in
\code{offset + multiplier * link(value)}. Specify them as for \code{links}.}
\item{post_transform}{Optional named square matrix of weights. Each row
defines a natural-scale parameter as a sum of the linked parameters in
the columns. Use the same parameter names on both axes. Omitted parameters
keep their linked values.}
\item{likelihood, likelihoods}{A compiled likelihood for \code{byom_model()}
or a list of likelihoods for \code{byom_graph()}. For prior draws you
can omit the likelihood. For fitting, supply one for every factor.}
\item{simulator}{Optional compiled simulator for \code{\link[=predict.byom_fit]{predict()}}.
For a graph with several providers, supply a list in the same order as
\code{likelihoods}.}
\item{associations, shifts}{Optional definitions of joint changes that
preserve the linear predictors in an explicit graph. Associations specify
a name, fixed and random term indices and coefficient maps. Shifts specify
a name, positive and negative term indices and direction vectors.
Use one-based indices.}
\item{fixed_prior_mean, fixed_prior_scale}{Mean and standard deviation of
the independent Gaussian priors for fixed effects in the formula model.}
\item{covariance_blocks}{Optional partition of the coefficients in each
\code{\link{mixed}} section into independent covariance matrices.}
\item{covariance}{Prior for variation across levels. Use
\code{\link{huang_wand}()} (default), \code{\link{lkj}()} or
\code{\link{covariance_model}()}. Supply a named list to set different
priors by grouping factor or random-effects term.}
\item{observed}{Continuous measurements jointly modelled with the random
coefficients. Supply a named matrix or data frame with one row per level,
as in \code{\link{coefficient_model}}. With multiple random terms, use a
list named by term or unambiguous grouping factor, for example
\code{list(participant = scores)}. Measurements follow the random
coefficients in each covariance matrix. Their means have the formula
model's fixed-effect prior or a Gaussian prior with mean zero and
standard deviation 10 in \code{byom_graph()}.}
\item{huang_wand_df, huang_wand_scale}{Degrees of freedom and scale of the
default Huang--Wand prior. Omit both arguments when you supply
\code{covariance}.}
\item{observation_count}{Number of elementary observations represented by each factor.}
\item{target_id}{A unique name for this model, data and priors. Set it to save checkpoints.}
\item{contrasts}{Named list of contrast matrices or functions for factors
and named parameter comparisons. For \code{design_matrix},
contrast functions or their names are also accepted, as in \code{stats::model.matrix}.}
\item{response_names}{Names of the linear predictors supplied to the likelihood,
one per model parameter.}
\item{factors}{One list per likelihood factor with \code{name},
\code{evaluator}, \code{data_index} and \code{observation_count}.
Optional \code{columns} selects predictors in the order the likelihood
expects them. The default passes all predictors. Use one-based indices.}
\item{fixed}{List of fixed-effects blocks with \code{name},
\code{coefficient_names}, \code{design}, \code{prior_mean} and
\code{prior_covariance}. Supply one design matrix per likelihood factor
with one row per linear predictor and one column per coefficient.}
\item{random}{List of random-effects terms with \code{name},
\code{coefficient_names}, \code{level_names}, \code{membership},
\code{design} and optional \code{df} and \code{scale}. For each factor,
\code{membership} gives the level number starting at one, or \code{NA}
when the term does not contribute.
With several grouping factors, identify the grouping columns for each term
in \code{grouping_variables}. BYOM infers a single grouping factor.
Use the same coefficient names for terms that contribute to the same
combined coefficient. The optional \code{parameter} field in fixed and
random blocks distinguishes identically named coefficients of different
parameters.}
}
\details{
With condition coded 0 and 1, the intercept is the value in condition 0
and the slope is the change from 0 to 1 on the linear scale.
In \code{drift ~ condition + (1 + condition | participant) + (1 | item)},
each participant has their own intercept and slope. Each item has its
own intercept. The two grouping factors are crossed when participants
see multiple items and items appear for multiple participants.

Use \code{\link{coefficient_model}} when the likelihood takes the
combined coefficients of one participant and uses them across trials.
Use \code{\link{mixed}} to estimate correlations across parameters or
\code{byom_graph()} to supply design matrices directly.

With explicit matrices, \code{formulas} tells \code{\link{prior_template}}
which comparisons to offer for each parameter. BYOM keeps the predictors
named in the formulas and the grouping columns for reporting. A trial ID
outside the formulas therefore has no effect on condition averages.
The matrices supply the numerical weights and coding.

If you omit \code{formulas}, supply only predictors and grouping columns
in \code{data}. All non-grouping columns then define conditions.
The prior template uses averages and direct coefficients.
}
\section{Writing a formula}{
\describe{
\item{\code{1}, \code{0}, \code{-1}}{Include an intercept with \code{1}.
Use \code{0} or \code{-1} to omit it.}
\item{\code{A + B}}{Include both predictors.}
\item{\code{A:B}}{Include their interaction.}
\item{\code{A * B}}{Include both predictors and their interaction.}
\item{\code{cbind(pos, neg) ~ contrast(valence) + x}}{Give two parameters
different intercepts and a common slope. See \code{\link{design_matrices}}
for examples with two or more parameters.}
\item{\code{(1 + x | participant)}}{Estimate the correlation between
the participant intercept and slope. With \code{(1 + x || participant)}
the two deviations are independent.}
\item{\code{(1 | site/participant)}}{Nest participants within sites.}
}
For \code{byom_model()}, create transformed predictors as columns in
\code{data}. Separate bar terms are independent. Give terms a
shared name, as in \code{(1 | p | participant)}, to estimate their correlations
across parameters. See \code{\link{mixed}}.
BYOM keeps the predictor and grouping columns so that \code{\link{draws}}
can average over observed conditions.

Use \code{design_matrix()} to inspect the columns and contrasts of a
fixed-effects formula or to create a matrix for \code{\link{coefficient_model}}.
It uses R's \code{stats::model.frame} and \code{stats::model.matrix} and
accepts transformations in the formula. Supply complete, finite predictor
values. With \code{cbind()} on the left, \code{design_matrix()} stacks
the rows for each parameter in the order given. \code{design_matrices()}
returns the same rows in separate matrices.

In \code{byom_model()}, the likelihood and simulator receive one column
per parameter in formula order, including inputs to \code{derive()}.
The columns contain linear predictors except for definitions declared on
the natural scale. The number of likelihood factors stays the same.

Both \code{design_matrix()} and \code{byom_model()} order text labels by
first appearance. To choose a different order, supply a
factor with the desired levels. Logical predictors use \code{FALSE} first,
then \code{TRUE}.
}
\section{Priors and transformations}{
Use \code{\link{prior_template}(model)} to see the available effects.
Use \code{\link{prior}} to set priors in familiar units before fitting.
The prior describes the coefficients on the linear scale. The likelihood
can transform the linear predictor, for example by exponentiating a log
rate. Specify the same transformation in \code{links} so that
\code{\link{draws}} reports the rate on its natural scale.

For example, suppose \code{lower} is a threshold and the predictor for
\code{upper} is the log distance to the next threshold. Use
\code{links = c(upper = "exp")} and
\code{post_transform = rbind(lower = c(lower = 1, upper = 0), upper = c(lower = 1, upper = 1))}.
The reported upper threshold is the lower threshold plus the distance.
Native providers receive the original predictors and can use
\code{byom::post_transform_operation} in their mapping plans.
}
\value{
\code{byom_model()} and \code{byom_graph()} return a \code{byom_model}
for prior simulation or fitting. \code{design_matrix()} returns a list
with the numeric \code{matrix} and its column \code{names}.
}
\seealso{\code{\link{BYOM}} for the glossary,
\code{\link{huang_wand}} for covariance priors and
\code{\link{native_likelihood}} for writing a likelihood.}
\examples{
d <- expand.grid(condition = 0:1, participant = c("P12", "P13"),
                 item = c("I5", "I6"))
design_matrix(~ condition, d)$matrix
m <- byom_model(drift ~ condition + (1 + condition | participant) +
                  (1 | item), d)
print(m)

# Specify the design directly for two parameters.
graph <- byom_graph(c("a", "b"),
  formulas = list(a ~ 1, b ~ 1),
  factors = list(list(name = "joint", evaluator = 1L,
    data_index = 1L, observation_count = 1L)),
  fixed = list(list(name = "mean",
    coefficient_names = c("a", "b"), design = list(diag(2)),
    prior_mean = c(0, 0), prior_covariance = diag(2)))
)
sample_prior(graph, 100)
}
