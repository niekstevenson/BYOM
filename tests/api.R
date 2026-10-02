library(BYOM)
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
stopifnot(length(cross$graph$associations) == 2L, length(cross$graph$shifts) == 1L,
          identical(BYOM:::cpp_compile_graph(cross$graph), cross$graph))
explicit <- byom_graph(cross$graph$response_names, cross$graph$factors,
                       cross$graph$fixed, cross$graph$random, cross$likelihoods,
                       associations = cross$graph$associations, shifts = cross$graph$shifts,
                       data = cross$graph$design_data, grouping = cross$graph$grouping_variables)
stopifnot(identical(explicit$graph, cross$graph))
invalid <- cross$graph
invalid$shifts[[1]]$negative_direction <- 2 * invalid$shifts[[1]]$negative_direction
stopifnot(inherits(try(BYOM:::cpp_compile_graph(invalid), silent = TRUE), "try-error"))
# A non-null pointer to another native type must fail before reinterpretation.
wrong_type <- getDLLRegisteredRoutines("BYOM")$.Call[["_BYOM_cpp_sample"]]$address
wrong <- byom_model(location ~ 1, data.frame(row = 1:2), native_likelihood(wrong_type))
error <- try(sample_mcmc(wrong, 1, warmup = 0, population_sweeps = 0, progress = FALSE), silent = TRUE)
stopifnot(inherits(error, "try-error"), grepl("BYOM::Likelihood type tag", error, fixed = TRUE))
y <- c(-0.3, 0.2, 0.5, 0.8)
m <- byom_model(location ~ 1 + x + (1 | group) + (1 | item), cross_data,
                normal_likelihood(y, .5), target_id = "R-api-test")
checkpoint <- tempfile(fileext = ".byom")
a <- sample_mcmc(m, 20, chains = 4, warmup = 8, seed = 201, population_sweeps = 0,
                 store_predictors = TRUE, checkpoint = checkpoint, progress = FALSE,
                 collapsed_every = 7, hierarchy_sweeps = 2, transport_every = 3, transport_acceptance = .8)
b <- sample_mcmc(m, 30, chains = 4, warmup = 8, seed = 201, population_sweeps = 0,
                 store_predictors = TRUE, checkpoint = checkpoint, resume = TRUE, progress = FALSE,
                 collapsed_every = 7, hierarchy_sweeps = 2, transport_every = 3, transport_acceptance = .8)
full <- sample_mcmc(m, 30, chains = 4, warmup = 8, seed = 201, population_sweeps = 0,
                    store_predictors = TRUE, progress = FALSE,
                    collapsed_every = 7, hierarchy_sweeps = 2, transport_every = 3, transport_acceptance = .8)
stopifnot(identical(b$draws, full$draws), b$cost$factor_rows - full$cost$factor_rows == 16)
stopifnot(all(vapply(full$transport_diagnostics, function(x)
  identical(x$counts[["production_hamiltonian_updates"]], 10), logical(1))))
for (term in names(full$transport_diagnostics)) {
  attempted <- full$term_acceptance[[paste0(term, ":refresh")]]$attempted
  stopifnot(length(attempted) > 0, all(attempted == 16))
}
for (f in seq_along(y)) {
  expected <- dnorm(y[f], mean = b$draws$predictors[, , f, 1], sd = .5, log = TRUE)
  stopifnot(max(abs(b$draws$log_likelihood[, , f] - expected)) < 1e-12)
}
stopifnot(length(diagnostics(b)$fixed$rhat) == dim(b$draws$fixed)[3])
# Reporting uses the same engine for prior and posterior containers, and its
# individual linear output agrees with the sampler's retained predictor cache.
stopifnot(max(abs(draws(b, "individual", "linear") - b$draws$predictors)) < 1e-12)
as_prior <- structure(list(model = b$model, draws = b$draws), class = "byom_prior")
for (selection in c("individual", "mean", "variance", "covariance", "correlation")) {
  query <- if (selection == "mean") ~ x else ~ x | group
  stopifnot(identical(draws(b, selection, formula = query),
                      draws(as_prior, selection, formula = query)))
}
unlink(checkpoint)
cat("R construction, native sampling and continuation passed\n")
