library(BYOM)

# Exact posterior fixtures separate density estimation from sampler convergence.
posterior_fixture <- function(model, values) {
  values <- as.matrix(values)
  x <- sample_prior(model, nrow(values), effects = FALSE)
  x$draws$fixed[1, , ] <- values
  class(x) <- "byom_fit"
  x
}

# The interaction is a difference of differences, independent of the coding.
joint <- byom_model(cbind(pos, neg) ~ contrast(valence) * condition,
                    data.frame(condition = 0:1), fixed_prior_scale = .5)
stopifnot(identical(names(prior_template(joint)$valence),
                    c("average", "valence", "condition", "valence:condition")))
gap <- qnorm((seq_len(2000) - .5) / 2000, .15, .25)
example <- posterior_fixture(joint, cbind(1, -.5, .75, gap))
interaction <- hypothesis(example, cbind(pos, neg) ~ contrast(valence):condition)
stopifnot(abs(interaction$estimate - .15) < 1e-12,
          abs(interaction$prior_density - dnorm(0, sd = .5)) < 1e-12)

n <- 20000L
model <- byom_model(location ~ 1, data.frame(row = 1),
                    fixed_prior_mean = .4, fixed_prior_scale = 1.2)
variance <- 1 / (1 / 1.2^2 + 1 / .7^2)
mean <- variance * (.4 / 1.2^2 + .6 / .7^2)
fit <- posterior_fixture(model, qnorm((seq_len(n) - .5) / n, mean, sqrt(variance)))
name <- dimnames(fit$draws$fixed)[[3]]
exact <- dnorm(0, mean, sqrt(variance)) / dnorm(0, .4, 1.2)
original <- fit$draws
set.seed(43)
rng <- .Random.seed
point <- hypothesis(fit, parameter = name)
stopifnot(abs(log(point$BF01 / exact)) < .08,
          abs(point$BF01 * point$BF10 - 1) < 1e-12,
          identical(fit$draws, original), identical(.Random.seed, rng),
          fit$cost$factor_rows == 0)

# Regular changes of coordinate have the same Jacobian in both densities.
exponential <- hypothesis(fit, fun = function(p) exp(p[[1]]), H0 = 1,
                          prior_draws = n)
smooth <- hypothesis(fit, fun = function(p) p[[1]] + p[[1]]^3,
                     prior_draws = n)
stopifnot(abs(log(exponential$BF01 / exact)) < .12,
          abs(log(smooth$BF01 / exact)) < .12)
linear <- hypothesis(fit, parameter = "location", scale = "linear")
tiny <- hypothesis(fit, fun = function(p) 1e-20 * p[[1]])
stopifnot(abs(log(linear$BF01 / point$BF01)) < .02,
          abs(log(tiny$BF01 / point$BF01)) < .02)

# A contrast keeps correlated nuisance parameters and uses its full prior covariance.
prior_covariance <- matrix(c(1, .35, .35, .8), 2)
joint <- byom_graph(c("a", "b"),
  list(list(name = "joint", evaluator = 1L, data_index = 1L, observation_count = 1L)),
  fixed = list(list(name = "mean", coefficient_names = c("a", "b"),
                    design = list(diag(2)), prior_mean = c(.2, -.1),
                    prior_covariance = prior_covariance)))
posterior_covariance <- solve(solve(prior_covariance) + diag(c(4, 2)))
posterior_mean <- drop(posterior_covariance %*%
                        (solve(prior_covariance, c(.2, -.1)) + c(4 * .5, 2 * .2)))
set.seed(44)
values <- sweep(matrix(rnorm(2 * n), n, 2) %*% chol(posterior_covariance),
                2, posterior_mean, "+")
joint_fit <- posterior_fixture(joint, values)
contrast <- c(1, -1)
expected <- dnorm(0, sum(contrast * posterior_mean),
                   sqrt(drop(t(contrast) %*% posterior_covariance %*% contrast))) /
  dnorm(0, .3, sqrt(drop(t(contrast) %*% prior_covariance %*% contrast)))
result <- hypothesis(joint_fit, fun = function(p) p["mean:a"] - p["mean:b"])
stopifnot(abs(log(result$BF01 / expected)) < .1)

# Natural-scale reporting and condition marginalization use the stored designs.
natural_model <- byom_model(location ~ 1, data.frame(row = 1),
                            fixed_prior_mean = .4, fixed_prior_scale = 1.2,
                            links = c(location = "exp"))
natural_fit <- posterior_fixture(natural_model, fit$draws$fixed[1, , 1])
natural <- hypothesis(natural_fit, parameter = "location", H0 = 1,
                       scale = "natural", prior_draws = n)
stopifnot(abs(log(natural$BF01 / exact)) < .12)
conditions <- expand.grid(A = factor(c("a", "b")), B = factor(c("low", "high")))
condition_model <- byom_model(location ~ A * B, conditions, fixed_prior_scale = 1.2)
condition_mean <- c(.2, .4, .5, .8)
condition_sd <- c(.4, .5, .4, .3)
set.seed(46)
condition_values <- sweep(sweep(matrix(rnorm(4 * n), n, 4), 2, condition_sd, "*"),
                           2, condition_mean, "+")
condition_fit <- posterior_fixture(condition_model, condition_values)
condition_result <- hypothesis(condition_fit, scale = "linear", formula = ~ A,
  fun = function(p) p['location[A="a"]'] - p['location[A="b"]'])
design <- do.call(rbind, condition_model$graph$fixed[[1]]$design)
weights <- colMeans(design[conditions$A == "a", ]) - colMeans(design[conditions$A == "b", ])
condition_exact <- dnorm(0, sum(weights * condition_mean), sqrt(sum((weights * condition_sd)^2))) /
  dnorm(0, 0, 1.2 * sqrt(sum(weights^2)))
stopifnot(abs(log(condition_result$BF01 / condition_exact)) < .1)

fails <- function(expr) stopifnot(inherits(try(expr, silent = TRUE), "try-error"))
fails(hypothesis(fit, fun = function(p) p[[1]]^2))
fails(hypothesis(fit, fun = function(p) p[[1]]^3))
fails(hypothesis(fit, fun = function(p) p[[1]]^(-1)))
fails(hypothesis(fit, fun = function(p) 1 / p[[1]]))
fails(hypothesis(natural_fit, parameter = "location", scale = "natural", H0 = 0))
fails(hypothesis(joint_fit, fun = function(p) p[[1]] * p[[2]]))
fails(hypothesis(fit, fun = function(p) p[[1]] > 0))
fails(hypothesis(fit, fun = function(p) c(p, p)))
fails(hypothesis(fit, fun = function(p) 1))
fails(hypothesis(fit, fun = function(p) Inf))
fails(hypothesis(fit, parameter = "missing"))
fails(hypothesis(fit, parameter = name, scale = "coefficient", formula = ~ 1))

cat(sprintf("Hypothesis: Gaussian BF01 %.5f (exact %.5f); exp %.5f; smooth %.5f; correlated contrast %.5f (exact %.5f)\n",
            point$BF01, exact, exponential$BF01, smooth$BF01, result$BF01, expected))
cat(sprintf("Mapped means: natural BF01 %.5f (exact %.5f); marginal contrast %.5f (exact %.5f)\n",
            natural$BF01, exact, condition_result$BF01, condition_exact))

# Conditional ordinates agree with direct Gaussian conditioning for both layouts.
maps <- list(diag(2), matrix(c(1, .2, -.4, .8), 2), matrix(c(.7, -.1, .3, 1.4), 2))
prior_mean <- c(.2, -.3)
prior_covariance <- matrix(c(1.3, .4, .4, .9), 2)
Sigma <- outer(c(.7, 1.1), c(.7, 1.1)) * matrix(c(1, .4, .4, 1), 2)
contrast <- c(.8, -1.2)
offset <- .3
null <- .15
maximum_error <- 0
for (varying in c(FALSE, TRUE)) {
  H <- if (varying) maps else rep(maps[1], 3)
  hierarchy <- byom_graph(c("a", "b"),
    lapply(1:3, function(g) list(name = paste0("p", g), data_index = g)),
    fixed = list(list(name = "mean", coefficient_names = c("a", "b"), design = H,
                      prior_mean = prior_mean, prior_covariance = prior_covariance)),
    random = list(list(name = "person", coefficient_names = c("a", "b"),
                       level_names = paste0("p", 1:3), membership = 1:3,
                       design = rep(list(diag(2)), 3), scale = 1)))
  fixture <- list(fixed = array(seq(-.5, .8, length.out = 12), c(2, 3, 2)),
                  effects = array(seq(-.9, .7, length.out = 36), c(2, 3, 6)),
                  covariance_coordinates = array(rep(c(log(.7), log(1.1), atanh(.4)), each = 6), c(2, 3, 3)))
  result <- BYOM:::cpp_hypothesis_normal(hierarchy$graph, fixture, contrast, offset, null)
  Q <- solve(prior_covariance) + Reduce(`+`, lapply(H, function(h) t(h) %*% solve(Sigma, h)))
  expected_logs <- matrix(0, 2, 3)
  for (iteration in 1:3) for (chain in 1:2) {
    beta <- fixture$fixed[chain, iteration, ]
    alpha <- lapply(1:3, function(g)
      fixture$effects[chain, iteration, (2 * g - 1):(2 * g)] + H[[g]] %*% beta)
    natural <- solve(prior_covariance, prior_mean) + Reduce(`+`,
      lapply(1:3, function(g) t(H[[g]]) %*% solve(Sigma, alpha[[g]])))
    expected_logs[chain, iteration] <- dnorm(null,
      offset + sum(contrast * solve(Q, natural)), sqrt(sum(contrast * solve(Q, contrast))), log = TRUE)
  }
  maximum_error <- max(maximum_error, abs(result$conditional_log_density - expected_logs))
  stopifnot(maximum_error < 1e-11, identical(result$method, "conditional Gaussian"),
    abs(result$prior_log_density - dnorm(null, offset + sum(contrast * prior_mean),
      sqrt(drop(t(contrast) %*% prior_covariance %*% contrast)), log = TRUE)) < 1e-12)
}

# With no data, integrating conditional ordinates must recover the prior ordinate.
prior <- sample_prior(hierarchy, 10000, seed = 45)
result <- BYOM:::cpp_hypothesis_normal(hierarchy$graph, prior$draws, contrast, offset, null)
ratios <- exp(result$conditional_log_density - result$prior_log_density)
error <- sd(c(ratios)) / sqrt(length(ratios))
stopifnot(abs(mean(ratios) - 1) < 5 * error)
cat(sprintf("Conditional Gaussian: max algebra error %.2g; no-data BF01 %.5f, MCSE %.5f\n",
            maximum_error, mean(ratios), error))

# Affine certification follows R's control flow and names, including recycling.
certify <- BYOM:::.hypothesis_affine
mu <- c(a = .2, b = -.4)
functions <- list(function(p) return(p["a"] - 2 * p["b"]),
                  local({shift <- c(b = 1); function(p) (shift + p)["b"]}),
                  function(p) mean(p[c("b", "a")]),
                  function(p) sum(c(2, -3) * p))
for (fun in functions) {
  affine <- certify(fun, names(mu))
  stopifnot(!is.null(affine), abs(fun(mu) - sum(affine * c(1, mu))) < 1e-12)
}
early_return <- function(p) return(p["a"]) + p["b"]
masked_return <- local({`return` <- function(x) exp(x); function(p) return(p["a"])})
masked_sum <- local({sum <- function(x) base::sum(x^2); function(p) sum(p)})
stopifnot(is.null(certify(early_return, names(mu))),
          is.null(certify(masked_return, names(mu))),
          is.null(certify(masked_sum, names(mu))))
coordinate <- BYOM:::.hypothesis_coordinate
unit_design <- cbind(0, 1)
regular_product <- coordinate(function(p) (1e-20 * (p[[1]] - 1)) * (1e-20 * (p[[1]] + 1)),
                              "a", 0, unit_design)
stopifnot(regular_product$point == 0,
          is.null(coordinate(masked_return, names(mu), 1, cbind(0, diag(2)))$affine))
hyperbolic <- hypothesis(fit, fun = function(p) tanh(p[[1]]))
reciprocal <- hypothesis(fit, fun = function(p) 1 / p[[1]], H0 = 2)
reference <- hypothesis(fit, parameter = name, H0 = .5)
stopifnot(abs(hyperbolic$log_BF01 - point$log_BF01) < 1e-12,
          abs(reciprocal$log_BF01 - reference$log_BF01) < 1e-12,
          abs(reciprocal$prior_density - reference$prior_density / 4) < 1e-12)

# Large offsets neither erase slopes nor merge cells distinguished by offsets.
offset_model <- byom_model(location ~ 1, data.frame(row = 1:2))
offset_model$graph$linear_offset <- matrix(c(1e16, 2e16), 2, 1)
offset_model$graph$grids <- BYOM:::cpp_parameter_grids(offset_model$graph, list(character()))
offset_prior <- sample_prior(offset_model, 1)
offset_design <- BYOM:::.hypothesis_mean_design(offset_prior, "linear", NULL)
stopifnot(nrow(offset_design) == 2L, all(offset_design[, 2L] == 1),
          identical(unname(offset_design[, 1L]), c(1e16, 2e16)))
