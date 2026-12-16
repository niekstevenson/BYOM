library(BYOM)
d <- data.frame(participant = c("b", "a", "b", "a"), condition = c(0, 0, 1, 1))
D <- cbind(intercept = 1, slope = d$condition)
zero <- matrix(1, 4, 1, dimnames = list(NULL, "log_zero"))
model <- coefficient_model(list(location = D, zero = zero), d, "participant",
                           constants = c(log_zero = -Inf), links = "exp")
stopifnot(identical(model$graph$response_names, c("intercept", "slope")),
          identical(model$observation_groups, c(1L, 2L, 1L, 2L)),
          identical(model$graph$random[[1]]$level_names, c("b", "a")))
p <- sample_prior(model, 2, seed = 31)
p$draws$fixed[] <- c(.2, .2, -.1, -.1)
p$draws$effects[] <- 0
p$draws$covariance_coordinates[] <- c(log(.5), log(.5), log(.2), log(.2), atanh(.3), atanh(.3))
combined <- draws(p)
stopifnot(identical(dim(combined), c(1L, 2L, 4L, 2L)), all(combined[, , , 2] == 0),
          max(abs(combined[1, 1, , 1] - exp(.2 - .1 * d$condition))) < 1e-13)
mean <- draws(p, "mean")
variance <- draws(p, "variance")$participant
stopifnot(identical(dim(mean), c(1L, 2L, 2L, 2L)), all(mean[, , , 2] == 0),
          all(variance[, , , 2] == 0),
          max(abs(mean[1, 1, , 1] - exp(c(.2, .1) + c(.25, .35) / 2))) < 1e-13)
M <- matrix(c(1, 1, 1, 0), 2, byrow = TRUE,
             dimnames = list(c("a", "b"), c("intercept", "intercept_group")))
grouped <- coefficient_model(list(location = D), d, "participant", mean_designs = list(intercept = M))
stopifnot(identical(grouped$graph$fixed[[1]]$coefficient_names,
                    c("intercept", "intercept_group", "slope")),
          identical(unname(grouped$graph$fixed[[1]]$design[[1]][1, ]), c(1, 0, 0)),
          identical(unname(grouped$graph$fixed[[1]]$design[[2]][1, ]), c(1, 1, 0)))
composite <- cbind(location = c(1, 2, 1, 2), adjustment = 1)
attr(composite, "parameter_design") <- TRUE
flat <- parameter_designs(list(location = D, composite = composite), outputs = "composite")
stopifnot(identical(names(flat), "composite"),
          identical(colnames(flat[[1]]), c("intercept", "slope", "adjustment")),
          max(abs(flat[[1]] - cbind(D * composite[, 1], adjustment = 1))) == 0,
          is.null(attr(flat[[1]], "parameter_design")))
stopifnot(identical(unname(design_matrix(~ 1, d[FALSE])$matrix), matrix(1, nrow(d), 1)))
single <- coefficient_model(list(location = D, zero = zero), d,
                            constants = c(log_zero = -Inf), links = "exp")
p <- sample_prior(single, 2, seed = 31)
p$draws$fixed[] <- c(.2, .2, -.1, -.1)
stopifnot(length(single$graph$random) == 0L, length(single$graph$factors) == 1L,
          identical(draws(p, "combined", "coefficient"), draws(p, "mean", "coefficient")),
          max(abs(draws(p)[1, 1, , 1] - exp(.2 - .1 * d$condition))) < 1e-13,
          all(draws(p)[, , , 2] == 0),
          max(abs(as.numeric(coefficient_draws(p)) - as.numeric(p$draws$fixed))) < 1e-13)
cat("coefficient-model construction, mapped reporting and linear design composition passed\n")
