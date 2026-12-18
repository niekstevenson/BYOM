library(BYOM)
# sourceCpp launches R from its build directory.
if (nzchar(Sys.getenv("R_TESTS"))) Sys.setenv(R_TESTS = normalizePath(Sys.getenv("R_TESTS")))
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp", package = "BYOM"), echo = FALSE)
d <- data.frame(group = factor(c("b", "a", "b", "a"), levels = c("a", "b")), x = c(-1, 0, 1, 2))
plan <- design_matrix(~ 1 + group * x, d, contrasts = list(group = matrix(c(-1, 1), 2, 1)))
stopifnot(identical(unname(plan$matrix[, 2]), c(1, -1, 1, -1)))
logical_data <- data.frame(flag = c(TRUE, FALSE, TRUE))
logical_design <- design_matrix(~ 0 + flag, logical_data)
stopifnot(ncol(logical_design$matrix) == 2L,
          identical(unname(logical_design$matrix[, 1]), c(0, 1, 0)),
          identical(unname(logical_design$matrix[, 2]), c(1, 0, 1)))
cells <- expand.grid(A = factor(c("a", "b")), B = factor(c("low", "high")))
cells$x <- seq_len(nrow(cells))
shift <- 2
for (formula in list(parameter ~ 0 + A:B, parameter ~ I((x + shift)^2) + log(x),
                     parameter ~ A * B)) {
  coding <- list(A = contr.sum(2))
  if (!"A" %in% all.vars(formula)) coding <- NULL
  expected <- stats::model.matrix(stats::delete.response(stats::terms(formula)),
                                  cells, contrasts.arg = coding)
  actual <- design_matrix(formula, cells, coding)
  stopifnot(identical(actual$names, colnames(expected)),
            identical(as.numeric(actual$matrix), as.numeric(expected)))
}
zero_model <- byom_model(location ~ 0 + (1 | group),
                         data.frame(group = c(-0, 0, -0)), normal_likelihood(1:3))
stopifnot(length(zero_model$graph$random[[1]]$level_names) == 1L)
stopifnot(inherits(try(normal_likelihood(1:3, c(1, 2)), silent = TRUE), "try-error"))
cross_data <- transform(d, item = factor(c("first", "first", "second", "second")))
cross <- byom_model(location ~ 1 + (1 | group) + (1 | item), cross_data, normal_likelihood(1:4))
sampling <- cross$graph
sampling$grids <- sampling$fixed_terms <- NULL
stopifnot(length(cross$graph$associations) == 2L, length(cross$graph$shifts) == 1L,
          identical(BYOM:::cpp_compile_graph(sampling), sampling))
explicit <- byom_graph(cross$graph$response_names, cross$graph$factors,
                       cross$graph$fixed, cross$graph$random, cross$likelihoods,
                       associations = cross$graph$associations, shifts = cross$graph$shifts,
                       data = cross$graph$design_data, grouping = cross$graph$grouping_variables)
stopifnot(identical(explicit$graph[names(sampling)], sampling))
invalid <- cross$graph
invalid$shifts[[1]]$negative_direction <- 2 * invalid$shifts[[1]]$negative_direction
stopifnot(inherits(try(BYOM:::cpp_compile_graph(invalid), silent = TRUE), "try-error"))
# A non-null pointer to another native type must fail before reinterpretation.
wrong_type <- getDLLRegisteredRoutines("BYOM")$.Call[["_BYOM_cpp_sample"]]$address
wrong <- byom_model(location ~ 1, data.frame(row = 1:2), native_likelihood(wrong_type))
error <- try(sample_mcmc(wrong, 1, warmup = 0, progress = FALSE), silent = TRUE)
stopifnot(inherits(error, "try-error"), grepl("BYOM::Likelihood type tag", error, fixed = TRUE))
y <- c(-0.3, 0.2, 0.5, 0.8)
m <- byom_model(location ~ 1 + x + (1 | group) + (1 | item), cross_data,
                normal_likelihood(y, .5), target_id = "R-api-test")
checkpoint <- tempfile(fileext = ".byom")
run <- function(n, ...) sample_mcmc(m, n, chains = 4, warmup = 8, adapt = 24, seed = 201,
  store_predictors = TRUE, progress = FALSE, transport_acceptance = .8, collapsed_batch = 2L, ...)
a <- run(20, checkpoint = checkpoint, rhat = NULL)
b <- run(20, checkpoint = checkpoint, resume = TRUE, ess = 200, max_iterations = 30)
full <- run(30, rhat = NULL)
stopifnot(full$sampling$collapsed_batch == 2L,
          all(vapply(full$transport_diagnostics, function(x)
            x$batch_attempted == 4 * x$collapsed_sweeps, logical(1))))
stopifnot(identical(b$draws, full$draws), b$cost$factor_rows - full$cost$factor_rows == 16)
start <- full$learning$warmup$iterations + full$learning$adapt$iterations
stopifnot(all(vapply(full$transport_diagnostics, function(x) {
  p <- x$coordinate_frequency
  expected <- floor((start + 30) * p) - floor(start * p)
  isTRUE(all.equal(sum(x$counts[["production_coordinate_updates"]]), expected))
}, logical(1))))
for (term in names(full$transport_diagnostics)) {
  attempted <- full$term_acceptance[[term]]$attempted
  stopifnot(length(attempted) > 0, all(attempted == 120))
}
for (f in seq_along(y)) {
  expected <- dnorm(y[f], mean = b$draws$predictors[, , f, 1], sd = .5, log = TRUE)
  stopifnot(max(abs(b$draws$log_likelihood[, , f] - expected)) < 1e-12)
}
stopifnot(length(diagnostics(b)$fixed$rhat) == dim(b$draws$fixed)[3])
# Reporting uses the same engine for prior and posterior containers, and its
# combined linear output agrees with the sampler's retained predictor cache.
stopifnot(max(abs(draws(b, "combined", "linear") - b$draws$predictors)) < 1e-12)
as_prior <- structure(list(model = b$model, draws = b$draws), class = "byom_prior")
for (selection in c("combined", "mean", "variance", "covariance", "correlation")) {
  query <- if (selection == "mean") ~ x else ~ x | group
  stopifnot(identical(draws(b, selection, formula = query),
                      draws(as_prior, selection, formula = query)))
}
# One row per observation, with participant and item contributions shared
# across the two parameters. A nonlinear definition feeds the native provider.
joint_data <- data.frame(participant = rep(1:2, each = 2), item = c("q", "r", "r", "q"),
                         x = c(0, 1, 0, 1))
y <- c(.1, .3, .6, -.2)
joint <- byom_model(list(derive(score ~ exp(left) - pnorm(right)),
    cbind(left, right) ~ contrast(side) * x + (1 + contrast(side) | participant) + (1 | item)),
  joint_data, normal_likelihood(y), fixed_prior_scale = .25, huang_wand_scale = .05,
  simulator = normal_simulator(1e-14))
p <- sample_prior(joint, 1)
p$draws$fixed[] <- c(.1, .2, .3, .4)
p$draws$effects[] <- c(.1, -.1, .2, -.2, .3, .4)
z <- draws(p)[1, 1, , ]
stopifnot(length(joint$graph$factors) == 4,
          max(abs(z[, "left"] - c(.5, .9, .7, .9))) < 1e-12,
          max(abs(z[, "right"] - c(.6, 1.4, .7, 1.3))) < 1e-12,
          max(abs(predict(p)$score - z[, "score"])) < 1e-12)
joint_fit <- sample_mcmc(joint, 16, chains = 2, warmup = 8, adapt = 8,
                         rhat = NULL, cores = 2, store_predictors = TRUE)
z <- draws(joint_fit, scale = "linear")
stopifnot(max(abs(joint_fit$draws$predictors - z)) < 1e-12,
          max(abs(z[, , , 1] - exp(z[, , , 2]) + pnorm(z[, , , 3]))) < 1e-12)
for (i in seq_along(y))
  stopifnot(max(abs(joint_fit$draws$log_likelihood[, , i] - dnorm(y[i], z[, , i, 1], log = TRUE))) < 1e-12)

# Evidence keeps native providers alive and can restore them after serialization.
bridge <- bridge_sampling(b, cores = 2)
restored <- unserialize(serialize(b, NULL))
again <- bridge_sampling(restored, model = m, cores = 2)
stopifnot(identical(bridge$logml, again$logml),
          bridge$cost$factor_rows == 3 * 4 * 15 * nrow(cross_data))
unlink(checkpoint)

# A simulated dataset must replace the original observations in the refit.
experiment <- byom_model(score ~ 1, d, normal_likelihood(rep(50, nrow(d))),
                         fixed_prior_scale = 1, simulator = normal_simulator())
cal <- sbc(experiment, 2, iterations = 32, warmup = 8, adapt = 16, cores = 2, rhat = NULL)
truth <- sample_prior(experiment, 1, cal$runs$truth_seed[1])
scores <- predict(truth, seed = cal$runs$simulation_seed[1])$score
refit <- sample_mcmc(byom_model(score ~ 1, d, normal_likelihood(scores), fixed_prior_scale = 1),
                     32, warmup = 8, adapt = 16, cores = 2, rhat = NULL, seed = cal$runs$fit_seed[1])
recovered <- recovery(experiment, truth, iterations = 32, warmup = 8, adapt = 16,
                      cores = 2, rhat = NULL)
stopifnot(all(is.na(cal$runs$error)), recovered$estimates$truth == truth$draws$fixed[1],
          abs(recovered$estimates$estimate - mean(refit$draws$fixed)) < 1e-12,
          abs(cal$estimates$truth[2] - sum(dnorm(scores, truth$draws$fixed[1], log = TRUE))) < 1e-12,
          abs(cal$estimates$estimate[2] - mean(apply(refit$draws$log_likelihood, 1:2, sum))) < 1e-12,
          cal$runs$factor_rows[1] == refit$cost$factor_rows + nrow(d),
          all(cal$estimates$rank >= 0 & cal$estimates$rank <= cal$estimates$rank_draws))

# Task likelihoods share a covariance, and each receives only its own coefficient.
task_data <- data.frame(participant = rep(c("p2", "p1", "p3"), 2), condition = rep(1:2, each = 3))
task_designs <- list(a = matrix(task_data$condition, 6, 1, dimnames = list(NULL, "a")),
                     b = matrix(1, 6, 1, dimnames = list(NULL, "b")))
task_means <- list(a = matrix(c(1, 1, 1, -1, 0, 1), 3, 2,
                              dimnames = list(c("p1", "p2", "p3"), c("a_mean", "a_group"))))
task_y <- list(b = c(.7, -.1, .5), a = c(.1, .4, -.2))
task_blocks <- lapply(names(task_y), function(name)
  list(coefficients = name, likelihood = normal_likelihood(task_y[[name]], .5)))
names(task_blocks) <- names(task_y)
for (covariance_blocks in list(NULL, list(first = "b", second = "a"))) {
  args <- list(designs = task_designs, data = task_data, group = "participant",
               mean_designs = task_means, covariance_blocks = covariance_blocks,
               links = c(a = "exp", b = "identity"), target_id = "R-api-likelihood-blocks")
  original <- do.call(coefficient_model, args)
  blocked <- do.call(coefficient_model, c(args, list(likelihood_blocks = task_blocks,
                  observation_count = list(b = 3:5, a = 2))))
  original_prior <- sample_prior(original, 20, seed = 202)
  blocked_prior <- sample_prior(blocked, 20, seed = 202)
  stopifnot(identical(original_prior$draws, blocked_prior$draws),
            identical(coefficient_draws(original_prior), coefficient_draws(blocked_prior)),
            identical(draws(original_prior), draws(blocked_prior)))
  if (is.null(covariance_blocks)) tasks <- blocked
}
stopifnot(length(tasks$graph$random) == 1L,
          length(tasks$graph$random[[1]]$coefficient_names) == 2L,
          identical(vapply(tasks$graph$factors, `[[`, integer(1), "columns"), rep(2:1, 3)),
          identical(vapply(tasks$graph$factors, `[[`, integer(1), "observation_count"), c(3L, 2L, 4L, 2L, 5L, 2L)))
task_options <- list(model = tasks, iterations = 40, chains = 2, warmup = 24,
                     adapt = 24, seed = 203, cores = 2,
                     store_predictors = TRUE, progress = FALSE, rhat = NULL)
task_fit <- do.call(sample_mcmc, task_options)
task_checkpoint <- tempfile(fileext = ".byom")
invisible(do.call(sample_mcmc, modifyList(task_options,
                     list(iterations = 20, checkpoint = task_checkpoint))))
task_resumed <- do.call(sample_mcmc, modifyList(task_options,
                     list(checkpoint = task_checkpoint, resume = TRUE)))
stopifnot(identical(task_fit$draws, task_resumed$draws),
          task_resumed$cost$factor_rows - task_fit$cost$factor_rows == 12)
unlink(task_checkpoint)
alpha <- coefficient_draws(task_fit)
for (f in seq_along(tasks$graph$factors)) {
  factor <- tasks$graph$factors[[f]]
  j <- factor$columns
  expected <- dnorm(task_y[[factor$evaluator]][factor$data_index],
                     alpha[, , factor$data_index, j], .5, log = TRUE)
  stopifnot(max(abs(task_fit$draws$log_likelihood[, , f] - expected)) < 1e-12,
            max(abs(task_fit$draws$predictors[, , f, j] - alpha[, , factor$data_index, j])) < 1e-12,
            all(task_fit$draws$predictors[, , f, 3L - j] == 0))
}
task_bridge <- bridge_sampling(task_fit, cores = 2, seed = 204)
stopifnot(is.finite(task_bridge$logml), task_bridge$cost$factor_rows == 3 * 2 * 20 * 6)
cat("R construction, native sampling and continuation passed\n")
