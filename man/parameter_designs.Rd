\name{parameter_designs}
\alias{parameter_designs}
\title{Compose linear parameter designs}
\usage{parameter_designs(designs, outputs = names(designs))}
\arguments{
\item{designs}{Named list of numerical matrices with named columns. Ordinary
matrices map coefficients to parameters. A matrix with attribute
\code{parameter_design = TRUE} maps already-declared linear parameters or
otherwise undeclared coefficient names to its output.}
\item{outputs}{Names of the output parameters to retain.}
}
\description{Composes row-wise linear mappings in C++ before any nonlinear
transformation. Cyclic dependencies are rejected.}
\value{Named list of ordinary coefficient design matrices, with composition
attributes removed. The same matrices can be used for likelihood and reporting.}
