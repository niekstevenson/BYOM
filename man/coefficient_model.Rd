\name{coefficient_model}
\alias{coefficient_model}
\title{Build a model whose likelihood takes complete coefficient vectors}
\description{
Use \code{coefficient_model()} when one likelihood factor uses the same
coefficients for many observations. For example, a likelihood may take a
participant's intercept and slope and use them for all their trials.
BYOM retains the observation design so \code{\link{draws}} can recover the
model parameters for each trial.
}
\usage{
coefficient_model(designs = NULL, data, group = NULL, likelihood = NULL,
  mean_designs = NULL, prior = list(), covariance_blocks = NULL,
  likelihood_blocks = NULL,
  constants = numeric(), links = character(), offset = 0, multiplier = 1,
  target_id = "", observation_count = NULL, mapping = NULL, covariance = NULL,
  observed = NULL, simulator = NULL, formulas = NULL, post_transform = NULL)
}
\arguments{
\item{designs}{One design matrix per model parameter, named by parameter.
Each row represents an observation. Columns with the same name share a coefficient.
\code{\link{design_matrices}} supplies both the matrices and the formulas.
The likelihood still receives the coefficient vector. A provider that maps
coefficients to trials must apply the same designs and definitions.
Omit this argument when each likelihood block supplies its own model
or when \code{formulas} supplies the designs.}
\item{data}{One row per observation in design matrix order. Include the
grouping factor and predictors used for reporting. When each block has a
model, supply one row per level of the shared grouping factor.}
\item{formulas}{With \code{designs = NULL}, supply formulas or a
\code{\link{mixed}} specification to build the matrices from \code{data}.
With explicit matrices, supply an optional fixed-effects formula for each parameter in
\code{designs}, for example \code{list(drift ~ condition, threshold ~ 1)}.
BYOM uses the formulas to identify prior comparisons and retains only
their predictors and \code{group} for reporting. The matrices in
\code{designs} supply the numerical weights. If you omit \code{formulas},
every column except \code{group} defines conditions and the prior template
uses averages and direct coefficients.}
\item{group}{Name of one grouping factor, for example \code{"participant"}.
Levels follow their first appearance in \code{data}. With ordinary
matrices and \code{NULL}, all observations share the fixed coefficients.
With \code{\link{mixed}} or bar terms, each observed combination of grouping
levels gets a likelihood factor. Set \code{group} to an additional column
to retain finer units. Use \code{\link{likelihood_groups}} to prepare the
provider's data in the same order.}
\item{likelihood}{Optional native likelihood provider. Each likelihood factor
receives the combined coefficients of one level in the order the coefficient
names first appear.}
\item{simulator}{Optional compiled simulator for \code{\link[=predict.byom_fit]{predict()}}.
It receives the same combined coefficients as the likelihood. For separate
providers, supply a list named to match \code{likelihood_blocks}.}
\item{mean_designs}{Optional design matrices for the fixed contribution to
each coefficient. Each matrix has one row per level and one column per fixed
effect. Name the matrices by coefficient and the rows by level. For example,
participant age can predict the participant's intercept. Omitted coefficients
use just a fixed intercept.}
\item{prior}{To specify averages and differences, apply \code{\link{prior}}
to the resulting model. For direct coefficient priors, supply a list with
Gaussian \code{mean} and \code{covariance} for the fixed effects,
and Huang--Wand \code{df} and \code{scale} for the random effects. BYOM matches
named values by coefficient. Defaults are zero mean, covariance \eqn{100I},
two degrees of freedom and unit scale.}
\item{covariance}{Use \code{\link{huang_wand}()}, \code{\link{lkj}()}, \code{\link{covariance_model}()}
or a named list by covariance block. Omit \code{df} and \code{scale} from
\code{prior} when using this argument. Set fixed-effect priors in \code{prior}.}
\item{observed}{Numeric matrix or data frame of continuous measurements,
one row per group level. Include a column named by \code{group} or use
row names to identify levels. Otherwise rows follow first appearance in
\code{data}. BYOM estimates a joint Gaussian distribution for the
coefficients and measurements. Each measurement enters once per level.
BYOM passes the task coefficients to the likelihood provider.}
\item{covariance_blocks}{Optional named partition of coefficients and
observed variables into independent covariance blocks. Put measurements
after the latent coefficients in each block. The default is one full block
with measurements in column order. With \code{\link{mixed}}, name the
partitions by grouping factor.}
\item{likelihood_blocks}{Optional named list of disjoint likelihood blocks, each
with \code{coefficients} (sampled coefficient names) and \code{likelihood}
(a native BYOM provider). The blocks must partition the sampled coefficients.
Each provider receives only its declared coefficients, in declaration order,
and a zero-based level index. Blocks retain the full population covariance and
are updated conditionally in sequence within each level. Supply either
\code{likelihood} or \code{likelihood_blocks}.

For blocks with different observation designs, supply a \code{model}
created by \code{coefficient_model()} in place of \code{coefficients} in
every block. For example, \code{speed = list(model = m, likelihood = L)}
uses the designs and transformations from \code{m}. A coefficient named
\code{v} becomes \code{speed.v}. Specify the shared prior, population
regressions and covariance structure on the enclosing model. Each provider
receives level indices in the order of the shared \code{data}. Use zero
in \code{observation_count} for a level with no observations in a block.}
\item{constants}{Named coefficient values excluded from the sampling state.
Infinite values are allowed only for constant-only observation parameter rows.}
\item{links, offset, multiplier}{Parameter transformations, applied after the
observation design using \code{offset + multiplier * link(value)}.}
\item{post_transform}{Optional named square matrix combining parameters
after their links, as in \code{\link{byom_model}}. Use the same weights
in the likelihood, simulator and any custom observation mapping.}
\item{mapping}{Optional factory accepting \code{population = FALSE} and returning
a native \code{ObservationMapping} pointer declared in \code{byom/mapping.hpp}.
Providers retain serializable preparation data in this factory. The native plans
map combined coefficients onto observation rows and return linear predictors
followed by natural-scale parameters. For \code{selection = "fixed"}, all
random effects are set to zero before mapping. With \code{population = TRUE},
the factory checks whether the declared design and transformations allow
analytic population moments. Return \code{NULL} on success and raise an
error otherwise. BYOM calls the factory once per mapped query.
For dynamic predictors in \code{\link{design_matrices}}, the mapping supplies
their values. Specify priors on the affected regression coefficients.
Use \code{fixed} or \code{combined} for mapped draws and the coefficient
scale for population moments.}
\item{target_id}{Identifier for checkpoint target checks.}
\item{observation_count}{One nonnegative integer or one per level, applied to each
likelihood block. A named list matching \code{likelihood_blocks} supplies separate
counts per block. Defaults to the number of observation rows at each level.
A zero denotes a level with no scored trials. Its provider returns zero log
likelihood. See \code{\link{likelihood_rows}} for trial selection and compression.}
}
\details{
Use \code{\link{mixed}} for regressions on individual coefficients, including
models with several grouping factors. Supply one provider for the combined
coefficients. Separate likelihood blocks, observed measurements and
\code{mean_designs} use the single-group matrix interface.

Suppose each participant also completes a questionnaire. Use
\code{mean_designs} to estimate how their expected intercept changes
with their score. Use \code{observed} to estimate the population
correlation between the score and the intercept.

For custom covariance models the matrix includes the measured dimensions.
Supply priors for their means after the other fixed effects in
\code{prior$mean} and \code{prior$covariance}. The mean priors for each
observed block are independent of the other blocks' means.

Coefficient-scale correlations, covariances, variances and means include
the measurements. \code{coefficient_draws()} and mapped parameters retain
the task design. Prior simulation and regeneration draw new levels from
the joint population distribution.
}
\value{A \code{byom_model} accepted by \code{sample_mcmc} and \code{sample_prior}.}
\seealso{\code{\link{design_matrices}}, \code{\link{draws}},
\code{\link{coefficient_draws}}}
\examples{
trials <- data.frame(condition = c(0, 1, 1), trial_id = 1:3)
X <- cbind(baseline = 1, slope = trials$condition)
model <- coefficient_model(list(drift = X), trials, formulas = drift ~ condition)
prior_template(model)
# The two conditions have equal weight even though condition 1 occurs twice.
draws(sample_prior(model, 3), "fixed", formula = ~ 1)

data <- data.frame(participant = c("p1", "p2"))
model <- coefficient_model(
  designs = list(a = matrix(1, 2, 1, dimnames = list(NULL, "a")),
                 b = matrix(1, 2, 1, dimnames = list(NULL, "b"))),
  data = data, group = "participant",
  observed = data.frame(participant = c("p2", "p1"), score = c(-0.4, 0.7)),
  covariance = lkj(2))
prior <- sample_prior(model, 10)
draws(prior, "combined", "coefficient")$participant[1, 1, , ]
draws(prior, "correlation", "coefficient")$participant[, , "a", "score"]
}
