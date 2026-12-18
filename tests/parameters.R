library(BYOM)
near <- function(actual, expected, tolerance = 2e-11) {
  stopifnot(length(expected) == 1L || length(actual) == length(expected),
            all(is.finite(actual)), max(abs(actual - expected)) < tolerance)
}
d <- data.frame(participant = rep(c("a", "b"), each = 4),
                 item = rep(c("one", "two"), 4),
                 A = rep(c(0, 0, 1, 1), 2), B = rep(c(0, 1), 4))
m <- byom_model(location ~ A + B + (1 + A | participant) + (1 | item), d,
                fixed_prior_scale = .5, huang_wand_scale = .3,
                links = c(location = "exp"), offset = .1, multiplier = 2)
p <- sample_prior(m, 3, seed = 7921)
population_only <- sample_prior(m, 3, seed = 7921, effects = FALSE)
stopifnot(identical(p$draws$fixed, population_only$draws$fixed),
          identical(p$draws$covariance_coordinates, population_only$draws$covariance_coordinates),
          p$cost$factor_rows == 0, p$cost$physical_callbacks == 0,
          !length(m$likelihoods))
# Deterministic joint draws make every expected moment independently checkable.
beta <- unlist(lapply(m$graph$fixed, function(block)
  c("(Intercept)" = .3, A = .4, B = -.2)[block$coefficient_names]), use.names = FALSE)
packed <- c(log(.5), log(.2), atanh(.3), log(.4))
for (j in seq_along(beta)) p$draws$fixed[, , j] <- beta[j]
for (j in seq_along(packed)) p$draws$covariance_coordinates[, , j] <- packed[j]
p$draws$effects[] <- 0
mu <- .3 + .4 * d$A - .2 * d$B
v <- .25 + .06 * d$A + .04 * d$A^2 + .16
linear <- draws(p, "mean", "linear")
natural <- draws(p, "mean")
stopifnot(identical(dim(linear), c(1L, 3L, 4L, 1L)))
near(linear, array(rep(mu[1:4], each = 3), dim(linear)))
near(natural, array(rep(.1 + 2 * exp(mu[1:4] + v[1:4] / 2), each = 3), dim(natural)))
combined <- draws(p, "combined", "linear")
stopifnot(identical(dim(combined), c(1L, 3L, 8L, 1L)))
near(combined, array(rep(mu, each = 3), dim(combined)))
near(draws(p), .1 + 2 * exp(combined))
full_covariance <- draws(p, "covariance", "linear")
stopifnot(identical(names(full_covariance), c("participant", "item")),
          identical(dim(full_covariance$participant), c(1L, 3L, 4L, 1L, 4L, 1L)))
near(full_covariance$participant[1, , 1, 1, 2, 1], .25)
near(full_covariance$item, .16)

mean_A <- draws(p, "mean", "linear", ~ A)
variance_A <- draws(p, "variance", "linear", ~ A | participant)
covariance_A <- draws(p, "covariance", "linear", ~ A | participant)
stopifnot(length(mean_A) == 1L,
          identical(dim(mean_A[[1]]), c(1L, 3L, 2L, 1L)),
          identical(dim(covariance_A[[1]]), c(1L, 3L, 2L, 1L, 2L, 1L)),
          length(draws(p, "combined", "linear", ~ A | participant)) == 2L,
          length(draws(p, "combined", "linear", ~ A)) == 4L)
near(mean_A[[1]][1, , 1, 1], .2)
near(mean_A[[1]][1, , 2, 1], .6)
near(variance_A[[1]][1, , 1, 1], .25)
near(variance_A[[1]][1, , 2, 1], .35)
near(covariance_A[[1]][1, , 1, 1, 2, 1], .28)
near(draws(p, "correlation", "linear", ~ A | participant)[[1]][1, , 1, 1, 2, 1],
     .28 / sqrt(.25 * .35))
stopifnot(inherits(try(draws(p, "mean", formula = ~ A | participant), silent = TRUE), "try-error"))
renamed_data <- d
names(renamed_data)[1:2] <- c("observer", "stimulus")
renamed <- p
renamed$model <- byom_model(location ~ A + B + (1 + A | observer) + (1 | stimulus),
                             renamed_data)$graph
for (object in list(p, renamed))
  for (selection in c("variance", "covariance", "correlation")) {
    all_groups <- draws(object, selection, "linear", ~ A)
    stopifnot(identical(names(all_groups), object$model$grouping_variables))
  }
all_A <- draws(p, "covariance", "linear", ~ A)
stopifnot(identical(all_A$participant, covariance_A$participant),
          identical(all_A$item, draws(p, "covariance", "linear", ~ A | item)$item))
near(all_A$item, .16)
# Native tests derive the full four-cell moments; here verify R's group and
# condition axes against those independent analytic values.
natural_A <- draws(p, "mean", formula = ~ A)[[1]]
natural_covariance_A <- draws(p, "covariance", formula = ~ A)
near(natural_A[1, 1, , 1], c(3.113610523467075, 4.826282106274819))
near(natural_covariance_A$participant[1, 1, 1, 1, 2, 1], 4.60239397767065)
near(natural_covariance_A$item[1, 1, 1, 1, 2, 1], 2.4713454383440583)
changed_effects <- p
changed_effects$draws$effects[] <- 100
stopifnot(identical(draws(p, "mean"), draws(changed_effects, "mean")))

coefficient_mean <- draws(p, "mean", "coefficient")
coefficient_random <- draws(p, "random")
coefficient_variance <- draws(p, "variance", "coefficient")
coefficient_covariance <- draws(p, "covariance", "coefficient")
coefficient_correlation <- draws(p, "correlation", "coefficient")
stopifnot(identical(dim(coefficient_mean), dim(p$draws$fixed)),
          identical(dim(coefficient_random[[1]]), c(1L, 3L, 2L, 2L)),
          identical(dim(coefficient_variance[[1]]), c(1L, 3L, 2L)),
          identical(dim(coefficient_covariance[[1]]), c(1L, 3L, 2L, 2L)))
near(coefficient_mean, p$draws$fixed)
near(coefficient_random[[1]], 0)
near(coefficient_variance[[1]][1, , 1], .25)
near(coefficient_variance[[1]][1, , 2], .04)
near(coefficient_covariance[[1]][1, , 1, 2], .03)
near(coefficient_covariance[[2]], .16)
near(coefficient_correlation[[1]][1, , 1, 2], .3)
stopifnot(inherits(try(draws(p, "mean", "coefficient", ~ A), silent = TRUE), "try-error"),
          inherits(try(draws(population_only, "combined"), silent = TRUE), "try-error"))

# Cell and parameter axes stay distinct, including mixed-link covariance.
two <- byom_model(list(first ~ A + (1 | participant), second ~ 1 + (1 | participant)),
                   data.frame(A = 0:1, participant = "a"), links = c(second = "exp"))
stopifnot(length(draws(sample_prior(two, 1, seed = 5), "covariance", "linear", ~ A)) == 1L)
shared <- two$graph$random[[1]]
shared$coefficient_names <- c("first", "second")
shared$design <- list(diag(2), diag(2))
shared$scale <- c(1, 1)
two <- byom_graph(two$graph$response_names, two$graph$factors, two$graph$fixed,
                   random = list(shared), data = two$graph$design_data,
                   grouping = "participant", links = c(second = "exp"))
joint <- sample_prior(two, 1, seed = 5)
joint$draws$fixed[] <- c(.2, .1, .3)
joint$draws$covariance_coordinates[] <- c(log(.5), log(.4), atanh(.3))
joint_cov <- draws(joint, "covariance", "linear", ~ A)[[1]]
stopifnot(identical(dim(joint_cov), c(1L, 1L, 2L, 2L, 2L, 2L)))
near(joint_cov[1, 1, , 1, , 1], .25)
near(joint_cov[1, 1, , 2, , 2], .16)
near(joint_cov[1, 1, , 1, , 2], .06)
near(draws(joint, "covariance", "natural", ~ A)[[1]][1, 1, , 1, , 2],
     .06 * exp(.3 + .16 / 2))

# A signed combination of correlated Gaussian and lognormal parameters.
# The same random intercepts enter both conditions.
W <- rbind(first = c(1, 0), second = c(-2, 1))
colnames(W) <- rownames(W)
mixed <- byom_graph(two$graph$response_names, two$graph$factors, two$graph$fixed,
                    random = list(shared), data = two$graph$design_data,
                    grouping = "participant", links = c(second = "exp"),
                    post_transform = W[, 2:1])
x <- sample_prior(mixed, 1)
x$draws <- joint$draws
m <- exp(.3 + .16 / 2)
V <- matrix(c(.25, .06 * m, .06 * m, m^2 * expm1(.16)), 2)
expected <- kronecker(W %*% V %*% t(W), matrix(1, 2, 2))
near(drop(draws(x, "mean", formula = ~ A)$all), cbind(c(.2, .3), m - 2 * c(.2, .3)))
near(drop(draws(x, "variance", formula = ~ A)[[1]]), matrix(diag(expected), 2))
near(matrix(draws(x, "covariance", formula = ~ A)[[1]], 4), expected)
near(matrix(draws(x, "correlation", formula = ~ A)[[1]], 4), cov2cor(expected))
near(draws(x, "covariance", "linear", ~ A)[[1]], joint_cov)

bounded <- sample_prior(byom_model(rate ~ 1 + (1 | participant),
                                    data.frame(participant = "a"), links = "logit"), 1)
near(draws(bounded), plogis(draws(bounded, "combined", "linear")))
bounded$draws$fixed[] <- 0
bounded$draws$covariance_coordinates[] <- 0
near(draws(bounded, "variance")[[1]],
     integrate(function(z) (plogis(z) - .5)^2 * dnorm(z), -Inf, Inf, rel.tol = 1e-12)$value)

cat("R draw selection, transformations and zero-likelihood prior reporting passed\n")
