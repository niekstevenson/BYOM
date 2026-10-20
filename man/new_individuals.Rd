\name{new_individuals}
\alias{new_individuals}
\title{Draw new individuals conditional on population draws}
\usage{new_individuals(x, seed = 20260812, groups = NULL)}
\arguments{
\item{x}{A BYOM posterior, prior, or new-individual draw container.}
\item{seed}{A nonnegative integer random seed.}
\item{groups}{Grouping names to regenerate, such as \code{"participant"} or
\code{c("participant", "item")}. NULL regenerates all groups; an empty character
vector retains all effects. Composite names use colons, such as
\code{"site:participant"}. Explicit graphs without grouping metadata use random
term names. All terms sharing the selected grouping are regenerated.}
}
\description{Retains each joint fixed-effect and covariance draw and replaces
selected fitted random effects with new Gaussian draws. Unselected effects are
retained from the same joint draw. Existing design rows and grouping identities
determine which observations share each newly generated individual.}
\details{For crossed participants and items, \code{groups = "participant"}
generates new participants conditional on each population draw while retaining
the fitted item effects. Correlated coefficients within a random term are drawn
together. A term's generated values for a given seed are unchanged by selecting
additional groups. Prior draws without stored effects support regenerating all
groups, but cannot retain missing effects.}
\value{A \code{byom_predictive} container accepted by \code{draws}. Its
coefficients remain aligned by chain and iteration. No likelihood is evaluated
and no fitted likelihood cache is copied.}
\seealso{\code{\link{draws}}, \code{\link{sample_prior}}}
