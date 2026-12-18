# One joint generating draw, one new dataset and a fresh fit per replication.
recovery <- function(model, truth = NULL, simulations = NULL, iterations = 1000L,
                     selection = "fixed", scale = NULL, formula = NULL, parameters = NULL,
                     level = .95, cores = 1L, seed = 20261018,
                     samples_folder = NULL, save_fits = TRUE, ...) {
  .replications(model, truth, simulations, iterations, selection, scale, formula,
                parameters, level, cores, seed, FALSE, list(...), samples_folder, save_fits)
}

sbc <- function(model, simulations, iterations = 1000L, selection = "fixed",
                scale = NULL, formula = NULL, parameters = NULL,
                level = .95, cores = 1L, seed = 20261018,
                samples_folder = NULL, save_fits = TRUE, ...) {
  .replications(model, NULL, simulations, iterations, selection, scale, formula,
                parameters, level, cores, seed, TRUE, list(...), samples_folder, save_fits)
}

# Explicit values are on the coefficient scale. Generate any unspecified
# random deviations conditional on the supplied covariance matrices.
.generating_values <- function(model, truth) {
  if (is.numeric(truth) && is.null(dim(truth))) truth <- list(fixed = truth)
  if (!is.list(truth) || !length(truth) || is.null(names(truth)) ||
      anyDuplicated(names(truth)) || any(!names(truth) %in% c("fixed", "random", "covariance")))
    stop("Supply prior draws, a fit or generating values named fixed, random or covariance")
  template <- sample_prior(model, 1L)$draws
  align <- function(x, labels, what) {
    if (!is.numeric(x) || !is.null(dim(x)) || length(x) != length(labels) || any(!is.finite(x)))
      stop("Supply a vector of ", length(labels), " finite ", what, " values")
    if (!is.null(names(x))) {
      if (!setequal(names(x), labels)) stop("Use the ", what, " names from sample_prior(model)$draws")
      x <- x[labels]
    }
    as.numeric(x)
  }
  if (!is.null(truth$fixed))
    truth$fixed <- align(truth$fixed, dimnames(template$fixed)[[3L]], "fixed")
  if (!is.null(truth$random))
    truth$random <- align(truth$random, dimnames(template$effects)[[3L]], "random")
  if (!is.null(truth$covariance)) {
    terms <- model$graph$random
    cov <- truth$covariance
    if (is.matrix(cov) && length(terms) == 1L) cov <- stats::setNames(list(cov), terms[[1L]]$name)
    if (!length(terms) || !is.list(cov) || is.null(names(cov)) || anyDuplicated(names(cov)))
      stop("Name the generating covariance matrices by random term or grouping factor")
    index <- .covariance_blocks(terms, names(cov))
    if (any(index == 0L)) stop("Supply a generating covariance matrix for each random term")
    truth$covariance <- unlist(Map(function(term, V) {
      if (!is.null(term$covariance_model)) stop("Supply joint draws for a custom covariance model")
      labels <- term$coefficient_names
      if (!is.matrix(V) || !is.numeric(V) || nrow(V) != length(labels) || ncol(V) != length(labels))
        stop("Generating covariance has the wrong dimensions for ", term$name)
      if (!is.null(dimnames(V))) V <- V[labels, labels, drop = FALSE]
      cpp_pack_covariance(V)
    }, terms, cov[index]), use.names = FALSE)
  }
  truth
}

.generating_draw <- function(model, truth, index, seed) {
  if (inherits(truth, c("byom_prior", "byom_fit"))) {
    a <- truth$draws[c("fixed", "effects", "covariance_coordinates")]
    draws <- lapply(a, function(x) {
      chains <- dim(x)[1L]
      x[(index - 1L) %% chains + 1L, (index - 1L) %/% chains + 1L, , drop = FALSE]
    })
    return(.prior_draws(model, draws))
  }
  p <- sample_prior(model, 1L, seed, effects = is.null(truth$covariance) || !is.null(truth$random))
  if (!is.null(truth$fixed)) p$draws$fixed[] <- truth$fixed
  if (!is.null(truth$covariance)) {
    p$draws$covariance_coordinates[] <- truth$covariance
    if (is.null(truth$random))
      p$draws$effects <- cpp_new_effects(p$model, p$draws$covariance_coordinates, NULL,
                                         seq_along(p$model$random), seed)
  }
  if (!is.null(truth$random)) p$draws$effects[] <- truth$random
  p
}

# Each provider sees its own factors in design order. Two factors sharing an
# original data index still generate different responses in the new experiment.
.replication_design <- function(model, mapped = FALSE) {
  providers <- model$likelihoods
  if (!length(providers) || !all(vapply(providers, function(x) is.function(x$rebuild), TRUE)))
    stop("Each likelihood needs a rebuild function in native_likelihood()")
  refresh <- mapped && length(model$reports) == length(providers)
  factors <- model$graph$factors
  evaluator <- vapply(factors, `[[`, 0L, "evaluator")
  original <- vapply(factors, `[[`, 0L, "data_index")
  groups <- split(seq_along(factors), evaluator)
  if (!identical(as.integer(names(groups)), seq_along(providers)))
    stop("Each provider must correspond to at least one likelihood factor")
  local <- integer(length(factors))
  for (f in groups) local[f] <- seq_along(f)
  for (j in which(original != local)) factors[[j]]$data_index <- local[j]
  model$graph$factors <- factors
  model$graph$target_id <- ""
  fixed <- c(0, cumsum(vapply(model$graph$fixed, function(b) length(b$prior_mean), 0L)))
  terms <- model$graph$random
  offsets <- c(0, cumsum(vapply(terms, function(t) length(t$coefficient_names) * length(t$level_names), 0L)))
  measured <- which(vapply(terms, function(t) !is.null(t$observed), TRUE))

  function(draw, data) {
    if (is.data.frame(data)) data <- list(data)
    out <- model
    for (i in seq_along(providers)) {
      part <- data[[i]]
      f <- as.integer(part$.factor)
      part$postn <- NULL
      part$.data_index <- original[f]
      part$.factor <- local[f]
      rebuild <- providers[[i]]$rebuild
      remap <- refresh && "mapped" %in% names(formals(rebuild))
      provider <- if (remap) rebuild(part, mapped = TRUE) else rebuild(part)
      .check_provider(provider)
      if (remap && !is.null(provider$mapping)) out$reports[[i]]$mapping <- provider$mapping
      if (identical(provider$pointer, providers[[i]]$pointer))
        stop("rebuild must create a fresh likelihood for the simulated data")
      # Simulated responses may collapse into different numbers of unique rows.
      obs <- provider$observations
      if (!is.null(obs)) {
        counts <- vapply(split(obs$.observation, obs$.factor), max, 0)
        for (j in groups[[i]]) {
          if (!factors[[j]]$observation_count) next
          out$graph$factors[[j]]$observation_count <- as.integer(counts[as.character(local[j])])
        }
      }
      out$likelihoods[[i]] <- provider
    }
    # A jointly modelled measurement equals its population mean plus the
    # corresponding deviation, and must change with the simulated trials.
    for (j in measured) {
      term <- terms[[j]]
      k <- length(term$coefficient_names)
      r <- ncol(term$observed)
      mu <- draw$draws$fixed[1, 1, fixed[term$observed_fixed] + seq_len(r)]
      effects <- matrix(draw$draws$effects[1, 1, (offsets[j] + 1):offsets[j + 1L]], k)
      values <- t(effects[k - r + seq_len(r), , drop = FALSE] + mu)
      out$graph$random[[j]]$observed <- values
    }
    out
  }
}

# Select the same columns in the generating draw and every refit.
.study_quantities <- function(selection, scale, formula, parameters) {
  views <- lapply(selection, function(s) {
    view <- NULL
    select <- function(axes) {
      if (is.null(view)) {
        view <<- .plot_page(axes, s, parameters, NULL)
        if (anyDuplicated(view$titles)) stop("Choose distinct parameters")
      }
      view$columns
    }
    function(x) {
      arrays <- .extract_draws(x, s, scale, formula, select = select)
      n <- prod(dim(x$draws$fixed)[1:2])
      values <- if (length(arrays) == 1L) arrays[[1L]] else unlist(arrays, use.names = FALSE)
      dim(values) <- c(n, length(view$titles))
      if (is.unsorted(view$index$block))
        values <- values[, order(order(view$index$block)), drop = FALSE]
      colnames(values) <- if (length(selection) > 1L) paste(s, view$titles, sep = " | ") else view$titles
      values
    }
  })
  if (length(views) == 1L) return(views[[1L]])
  function(x) do.call(cbind, lapply(views, function(extract) extract(x)))
}

# Spread the rank sample over all chains. Randomizing within the rank bin
# handles ties and gives a common [0, 1] scale across different sample sizes.
.sbc_rank <- function(x, truth, ess) {
  chains <- nrow(x)
  n <- ncol(x)
  keep <- max(1L, min(n, floor(ess / chains)))
  offset <- stats::runif(chains)
  idx <- seq_len(chains) + chains * floor((rep(seq_len(keep) - 1L, each = chains) + offset) * n / keep)
  values <- x[idx]
  position <- sum(values < truth) + stats::runif(1L) * (1 + sum(values == truth))
  c(rank = floor(position), rank_draws = length(values), percentile = position / (length(values) + 1))
}

.recovery_stats <- function(fit, truth, extract, level, sbc) {
  values <- extract(fit)
  if (sbc) {
    truth <- c(truth, log_likelihood = fit$true_log_likelihood)
    values <- cbind(values, log_likelihood = as.vector(fit$log_likelihood))
  }
  if (!all(is.finite(truth))) stop("A generating value is undefined or nonfinite")
  shape <- dim(fit$draws$fixed)[1:2]
  dim(values) <- c(shape, ncol(values))
  d <- diagnostics(values)
  probs <- c(1 - level, 1 + level) / 2
  stats <- vapply(seq_along(truth), function(j) {
    y <- values[, , j, drop = FALSE]
    dim(y) <- shape
    interval <- stats::quantile(y, probs, names = FALSE)
    c(estimate = mean(y), sd = stats::sd(y), lower = interval[1L], upper = interval[2L],
      if (sbc) .sbc_rank(y, truth[j], d$bulk_ess[j]))
  }, numeric(if (sbc) 7L else 4L))
  data.frame(parameter = names(truth), truth = unname(truth), t(stats),
             rhat = d$rhat, bulk_ess = d$bulk_ess, row.names = NULL)
}

.replications <- function(model, truth, simulations, iterations, selection, scale, formula,
                          parameters, level, cores, seed, sbc, settings, samples_folder, save_fits) {
  if (!inherits(model, "byom_model")) stop("Supply a BYOM model")
  scale <- .reporting_scale(scale, formula)
  selection <- match.arg(selection, eval(formals(draws.default)$selection), several.ok = TRUE)
  if (anyDuplicated(selection) || (length(selection) > 1L && !is.null(parameters)))
    stop("Use one selection with parameters, or distinct selections without parameters")
  if (length(level) != 1L || !is.finite(level) || level <= 0 || level >= 1)
    stop("level must be between zero and one")
  allowed <- setdiff(names(formals(sample_mcmc)), c("checkpoint", "checkpoint_every", "resume",
    "store_predictors", "model", "seed", "cores", "iterations"))
  if (length(settings) && (is.null(names(settings)) || any(!names(settings) %in% allowed)))
    stop("Supply named sampling options for independent refits")
  settings$iterations <- .replicate_count(iterations, "iterations")
  if (iterations < 6L) stop("Diagnostics need at least six draws per chain")
  if (!"max_iterations" %in% names(settings)) settings$max_iterations <- settings$iterations
  settings$cores <- .replicate_count(cores, "cores")
  settings$study <- TRUE
  extract <- .study_quantities(selection, scale, formula, parameters)
  source <- inherits(truth, c("byom_prior", "byom_fit"))
  if (source) {
    if (!identical(truth$model, model$graph) || !identical(truth$reports, model$reports))
      stop("Use generating draws from this model")
    if (length(model$graph$random) && !length(truth$draws$effects))
      stop("Generating draws must include random effects")
    size <- prod(dim(truth$draws$fixed)[1:2])
    if (is.null(simulations) && inherits(truth, "byom_fit"))
      stop("Specify how many posterior draws to use with simulations")
    if (is.null(simulations)) simulations <- size
  } else if (!is.null(truth)) truth <- .generating_values(model, truth)
  if (is.null(simulations)) simulations <- 1L
  n <- .replicate_count(simulations, "simulations")
  set.seed(seed)
  # The draw order and the replication seeds must each have a stable prefix.
  seeds <- matrix(sample.int(.Machine$integer.max, 4L * n), ncol = 4L, byrow = TRUE)
  indices <- rep(NA_integer_, n)
  if (source) {
    set.seed(seeds[1L, 1L])
    indices <- if (inherits(truth, "byom_fit")) sample.int(size, min(n, size)) else seq_len(min(n, size))
    if (n > size) indices <- c(indices, sample.int(size, n - size, replace = TRUE))
  }
  runs <- data.frame(simulation = seq_len(n), draw = indices, truth_seed = seeds[, 1L],
    simulation_seed = seeds[, 2L], fit_seed = seeds[, 3L], rank_seed = seeds[, 4L],
    iterations = NA_integer_, stopping = NA_character_, max_rhat = NA_real_,
    min_bulk_ess = NA_real_, seconds = NA_real_, error = NA_character_)
  for (field in .cost_fields) runs[[field]] <- 0
  estimates <- vector("list", n)
  pending <- seq_len(n)
  if (!is.null(samples_folder)) {
    files <- .study_files(samples_folder, n, model, truth, sbc, seed, settings,
                          selection, scale, formula, parameters, level, save_fits)
    done <- file.exists(files$summary)
    if (save_fits) done <- done & file.exists(files$fit)
    if (any(done)) {
      saved <- lapply(files$summary[done], readRDS)
      runs[done, ] <- do.call(rbind, lapply(saved, `[[`, "run"))
      estimates[done] <- lapply(saved, `[[`, "estimates")
      pending <- which(!done)
      rm(saved)
    }
  }
  if (length(pending)) {
    rebuild <- .replication_design(model, scale != "coefficient")
    simulator <- .simulators(model$simulator, names(model$likelihoods), refit = TRUE)
    if (length(simulator) != length(model$likelihoods)) stop("Supply one simulator per likelihood")
  }
  progress <- if (is.null(settings$progress)) interactive() else settings$progress
  if (progress) {
    bar <- utils::txtProgressBar(max = n, style = 3)
    on.exit(close(bar))
  }
  width <- min(cores, 2L)
  completed <- n - length(pending)
  for (batch in split(pending, ceiling(seq_along(pending) / width))) {
    if (progress) utils::setTxtProgressBar(bar, completed)
    completed <- completed + length(batch)
    draws <- lapply(batch, function(i) .generating_draw(model, truth, indices[i], seeds[i, 1L]))
    models <- lapply(seq_along(batch), function(j) tryCatch({
      data <- predict(draws[[j]], simulator = simulator, seed = seeds[batch[j], 2L], cores = cores)
      refit <- rebuild(draws[[j]], data)
      if (!is.null(samples_folder) && save_fits) refit$simulated <- data
      refit
    }, error = identity))
    ok <- !vapply(models, inherits, TRUE, "error")
    if (any(!ok)) runs$error[batch[!ok]] <- vapply(models[!ok], conditionMessage, "")
    if (!any(ok)) next
    successful <- which(ok)
    targets <- lapply(successful, function(j) {
      p <- draws[[j]]
      p$reports <- models[[j]]$reports
      y <- extract(p)
      stats::setNames(as.vector(y), colnames(y))
    })
    packed <- if (sbc) do.call(rbind, lapply(draws[ok], function(p) c(p$draws$fixed, p$draws$effects)))
    fits <- .sample_refits(models[ok], settings, seeds[batch[ok], 3L], packed)
    for (k in seq_along(fits)) {
      j <- successful[k]
      i <- batch[j]
      fit <- .byom_fit(fits[[k]], models[[j]], settings)
      runs[i, .cost_fields] <- fit$cost[.cost_fields]
      runs$seconds[i] <- fit$wall_seconds
      if (!is.null(fit$error)) {
        runs$error[i] <- fit$error
        next
      }
      runs[i, c("stopping", "iterations", "max_rhat", "min_bulk_ess")] <- fit$stopping
      if (sbc) set.seed(seeds[i, 4L])
      stats <- tryCatch(.recovery_stats(fit, targets[[k]], extract, level, sbc), error = identity)
      if (inherits(stats, "error")) {
        runs$error[i] <- conditionMessage(stats)
        next
      }
      estimates[[i]] <- data.frame(simulation = i, stats)
      if (!is.null(samples_folder)) {
        if (save_fits)
          .write_study(list(truth = draws[[j]]$draws, data = models[[j]]$simulated,
                            fit = fits[[k]]), files$fit[i])
        .write_study(list(run = runs[i, ], estimates = estimates[[i]]), files$summary[i])
      }
    }
    rm(fits, fit)
  }
  if (progress) utils::setTxtProgressBar(bar, n)
  failed <- !is.na(runs$error)
  if (all(failed)) stop("All replications failed. First error: ", runs$error[1L])
  if (any(failed)) warning(sum(failed), " of ", n, " replications failed. See $runs$error.", call. = FALSE)
  structure(list(estimates = do.call(rbind, estimates), runs = runs, level = level,
                 selection = selection, scale = scale, formula = formula,
                 cost = .add_cost(as.list(colSums(runs[.cost_fields])))),
            class = c(if (sbc) "byom_sbc", "byom_recovery"))
}

summary.byom_recovery <- function(object, ...) {
  data <- object$estimates
  groups <- split(data, factor(data$parameter, levels = unique(data$parameter)))
  rows <- lapply(groups, function(x) {
    error <- x$estimate - x$truth
    correlation <- if (nrow(x) > 1L && stats::sd(x$truth) > 0 && stats::sd(x$estimate) > 0)
      stats::cor(x$truth, x$estimate) else NA_real_
    row <- data.frame(parameter = x$parameter[1], n = nrow(x), bias = mean(error),
      rmse = sqrt(mean(error^2)), correlation = correlation, mean_sd = mean(x$sd),
      coverage = mean(x$lower <= x$truth & x$truth <= x$upper))
    if (!is.null(x$percentile)) {
      row$mean_percentile <- mean(x$percentile)
      # Measure both sides of every jump, independently of the plotting grid.
      u <- sort(x$percentile)
      i <- seq_along(u)
      row$max_ecdf_error <- max(i / length(u) - u, u - (i - 1) / length(u))
    }
    row
  })
  do.call(rbind, unname(rows))
}

print.byom_recovery <- function(x, ...) {
  runs <- x$runs
  cat(if (inherits(x, "byom_sbc")) "Simulation-based calibration" else "Parameter recovery",
      "with", nrow(runs), "replications and", paste0(100 * x$level, "%"), "intervals\n")
  cat(sum(!is.na(runs$error)), "failed,",
      sum(runs$stopping == "max_iterations", na.rm = TRUE), "reached the draw limit before meeting targets\n")
  print(summary(x), row.names = FALSE, ...)
  invisible(x)
}

plot.byom_recovery <- function(x, type = if (inherits(x, "byom_sbc")) "ecdf" else "recovery",
                               parameters = NULL, page = 1L, ...) {
  type <- match.arg(type, c("recovery", "ecdf", "histogram"))
  if (type != "recovery" && !inherits(x, "byom_sbc")) stop("Use sbc() to plot ranks")
  data <- x$estimates
  view <- .plot_page(list(list(unique(data$parameter))), "fixed", parameters, page)
  if (type == "ecdf") {
    # Every panel uses the same successful replications and percentile grid.
    n <- sum(is.na(x$runs$error))
    lower <- cpp_sbc_lower(n, x$level)
    grid <- seq(0, 1, length.out = length(lower))
    lower <- lower / n - grid
    band <- list(x = c(grid, rev(grid)), y = c(lower, -lower))
    width <- max(abs(lower))
  }
  old <- .panel_layout(length(view$rows))
  on.exit(graphics::par(old))
  for (j in view$rows) {
    d <- data[data$parameter == view$titles[j], ]
    if (type == "recovery") {
      limits <- range(d$truth, d$estimate, d$lower, d$upper)
      constant <- all(d$truth == d$truth[1L])
      at <- if (constant) d$simulation else d$truth
      graphics::plot(at, d$estimate, xlim = if (constant) range(at) else limits,
                     ylim = limits, type = "n", bty = "l", ylab = "Posterior mean",
                     xlab = if (constant) "Replication" else "Generating value", ...)
      if (constant) graphics::abline(h = d$truth[1L], col = "#677887", lty = 2)
      else graphics::abline(0, 1, col = "#677887", lty = 2)
      graphics::segments(at, d$lower, at, d$upper, col = "#006E7344")
      graphics::points(at, d$estimate, pch = 16, col = "#006E73BB")
    } else if (type == "histogram") {
      n <- nrow(d)
      bins <- max(2L, min(20L, floor(sqrt(n))))
      graphics::hist(d$percentile, breaks = seq(0, 1, length.out = bins + 1L),
                     xlab = "Rank percentile", ylab = "Count", main = "", col = "#006E73",
                     border = "white", ...)
      graphics::abline(h = n / bins, lty = 2)
    } else {
      delta <- findInterval(grid, sort(d$percentile)) / n - grid
      extent <- max(width, abs(delta))
      graphics::plot(grid, delta, type = "n", ylim = c(-extent, extent), bty = "l",
                     xlab = "Rank percentile", ylab = "Observed minus uniform", ...)
      graphics::polygon(band, col = "#DDEFEF", border = NA)
      graphics::abline(h = 0, lty = 2, col = "#677887")
      graphics::lines(grid, delta, col = "#006E73")
    }
    .panel_title(view$titles[j])
  }
  invisible(view$titles)
}
