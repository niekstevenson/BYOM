\name{parameter_designs}
\alias{parameter_designs}
\title{Compose linear parameter designs}
\usage{parameter_designs(designs, outputs = names(designs))}
\arguments{
\item{designs}{Named list of numerical matrices with named columns. Ordinary
matrices map coefficients to linear predictors. A matrix with attribute
\code{parameter_design = TRUE} combines other linear predictors and additional coefficients.}
\item{outputs}{Names of the output parameters to retain.}
}
\description{
Use one linear predictor to define another. For example, the second
predictor might be twice the first. Each step can use the results
of earlier steps.
BYOM combines them into one design matrix for each requested parameter
before applying transformations.
}
\value{Named list of ordinary coefficient design matrices, with composition
attributes removed. The same matrices can be used for likelihood and reporting.}
\examples{
dat <- data.frame(condition = 0:1)
X <- design_matrix(~ condition, dat)$matrix
twice <- matrix(2, nrow(dat), 1,
                dimnames = list(NULL, "location"))
attr(twice, "parameter_design") <- TRUE
designs <- parameter_designs(
  list(location = X, scaled = twice), outputs = "scaled"
)
head(designs$scaled)
}
