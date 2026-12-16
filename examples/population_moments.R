library(BYOM)

# One known population draw, so every printed number has an analytic reference.
# eta = .3 + .4*A - .2*B + b0 + bA*A + c0
# Cov(b0, bA) = matrix(c(.25, .03, .03, .04), 2); Var(c0) = .16.
# The natural parameter is exp(eta). No likelihood or MCMC run is needed.
data <- expand.grid(B = 0:1, A = 0:1, participant = c("p1", "p2"),
                    item = c("i1", "i2"))
model <- byom_model(rate ~ A + B + (1 + A | participant) + (1 | item),
                    data, links = "exp")
toy <- sample_prior(model, 1, seed = 7, effects = FALSE)
beta <- c("(Intercept)" = .3, A = .4, B = -.2)
toy$draws$fixed[1, 1, ] <- unlist(lapply(model$graph$fixed, function(block)
  unname(beta[block$coefficient_names])))
# Stored covariance coordinates are log SDs followed by unconstrained correlation.
toy$draws$covariance_coordinates[1, 1, ] <- c(log(.5), log(.2), atanh(.3), log(.4))

# Remove the single chain/draw and single parameter-channel axes for display.
show_covariance <- function(result) {
  lapply(result, function(x) round(x[1, 1, , 1, , 1], 6))
}
show_variance <- function(result) {
  lapply(result, function(x) round(x[1, 1, , 1], 6))
}

cat("Full linear covariance: four A/B conditions, separately by population\n")
print(show_covariance(draws(toy, "covariance", "linear")))

cat("\nLinear covariance after averaging B, retaining A\n")
print(show_covariance(draws(toy, "covariance", "linear", ~ A)))

cat("\nLinear variance for each A level after averaging B\n")
print(show_variance(draws(toy, "variance", "linear", ~ A)))

cat("\nLinear variance after averaging both A and B\n")
print(show_variance(draws(toy, "variance", "linear", ~ 1)))

cat("\nNatural covariance after integrating other populations and averaging B\n")
print(show_covariance(draws(toy, "covariance", "natural", ~ A)))

cat("\nNatural variance for each A level after averaging B\n")
print(show_variance(draws(toy, "variance", "natural", ~ A)))

cat("\nNatural correlation between A levels\n")
print(show_covariance(draws(toy, "correlation", "natural", ~ A)))

cat("\nSelect the participant result only\n")
print(show_covariance(draws(toy, "covariance", "linear", ~ A | participant)))
