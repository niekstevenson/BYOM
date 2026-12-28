#' Assess a fitted model for a declared prediction task
#' @export
assess <- function(x, ...) UseMethod("assess")

.assessment_methods <- c("loo", "waic", "dic", "bpic_approx", "kfold", "lfo", "evidence")

.cost_fields <- c("factor_rows", "observation_rows", "physical_callbacks", "logical_factor_calls",
                  "same_factor_grouped_rows", "callback_seconds")

.add_cost <- function(cost, extra = NULL) {
  if (!is.null(extra))
    for (name in .cost_fields) cost[[name]] <- cost[[name]] + extra[[name]]
  cost$mean_rows_per_same_factor_call <- if (cost$logical_factor_calls) cost$factor_rows / cost$logical_factor_calls else 0
  cost$grouped_row_fraction <- if (cost$factor_rows) cost$same_factor_grouped_rows / cost$factor_rows else 0
  cost
}

.assessment_draws <- function(x) {
  do.call(cbind, lapply(x$draws[c("fixed", "effects", "covariance_coordinates")], function(a) {
    matrix(a, prod(dim(a)[1:2]), dim(a)[3L])
  }))
}

.assessment_observations <- function(x) {
  graph <- x$model
  factors <- graph$factors
  provider <- vapply(factors, `[[`, 0L, "evaluator")
  active <- which(vapply(factors, function(f) f$observation_count > 0L, TRUE))
  # Preserve the provider's trial order, even when a sequence spans factors.
  parts <- lapply(split(active, provider[active]), function(ids) {
    data <- x$likelihoods[[provider[ids[1L]]]]$observations
    if (is.null(data)) {
      data <- data.frame(.factor = ids, .observation = 1L,
                         .opaque = vapply(factors[ids], function(f) f$observation_count > 1L, TRUE))
    } else {
      sequence <- attr(data, "sequence", exact = TRUE)
      keys <- vapply(factors[ids], `[[`, 0L, "data_index")
      if (!all(keys %in% data$.factor)) stop("Likelihood observation metadata omit active factors")
      if (anyDuplicated(keys)) {
        rows <- split(seq_len(nrow(data)), data$.factor)[as.character(keys)]
        index <- unlist(rows, use.names = FALSE)
        factor_id <- rep.int(ids, lengths(rows))
      } else {
        factor_id <- ids[match(data$.factor, keys)]
        index <- !is.na(factor_id)
        factor_id <- factor_id[index]
      }
      data <- data[index, , drop = FALSE]
      data$.factor <- factor_id
      if (!is.null(sequence)) attr(data, "sequence") <- sequence[index]
      else if (isTRUE(attr(data, "ordered"))) attr(data, "sequence") <- factor_id
      data$.opaque <- FALSE
    }
    labels <- graph$design_data
    if (nrow(labels)) for (name in setdiff(names(labels), names(data)))
      data[[name]] <- labels[[name]][data$.factor]
    data
  })
  columns <- unique(unlist(lapply(parts, names)))
  # Sequence labels are local to a provider. Index each history by its first row.
  first <- NULL
  offset <- 0L
  for (i in seq_along(parts)) {
    d <- parts[[i]]
    sequence <- attr(d, "sequence", exact = TRUE)
    if (!is.null(sequence)) {
      if (is.null(first)) first <- seq_len(sum(vapply(parts, nrow, 0L)))
      first[offset + seq_len(nrow(d))] <- offset + match(sequence, sequence)
    }
    offset <- offset + nrow(d)
    for (name in setdiff(columns, names(d))) d[[name]] <- NA
    parts[[i]] <- d[columns]
  }
  data <- if (length(parts) == 1L) parts[[1L]] else do.call(rbind, parts)
  rownames(data) <- NULL
  if (!".id" %in% names(data)) data$.id <- seq_len(nrow(data))
  if (anyDuplicated(data$.id)) stop("Observation identities must be unique across likelihood factors")
  attr(data, "factor_counts") <- tabulate(data$.factor, length(graph$factors))
  attr(data, "level_counts") <- lapply(graph$random, function(t)
    tabulate(t$membership[data$.factor], length(t$level_names)))
  attr(data, "sequence_start") <- first
  data
}

.assessment_key <- function(data, variables) {
  if (!length(variables)) return(rep("all", nrow(data)))
  if (!all(variables %in% names(data)) || anyNA(data[variables]))
    stop("Grouping columns must be present and complete: ", paste(variables, collapse = ", "))
  if (length(variables) == 1L) return(factor(data[[variables]], levels = unique(data[[variables]])))
  # Integer grouping avoids collisions in user labels containing separators.
  do.call(interaction, c(lapply(data[variables], function(x) match(x, unique(x))),
                         list(drop = TRUE, lex.order = TRUE)))
}

.assessment_target <- function(holdout, data) {
  if (identical(holdout, "all")) return(list(variables = character(), crossed = FALSE,
      key = rep(1L, nrow(data)), label = "all"))
  if (identical(holdout, "observation")) return(list(variables = character(), crossed = FALSE,
      key = seq_len(nrow(data)), label = "observation"))
  if (!inherits(holdout, "formula") || length(holdout) != 2L)
    stop("holdout must be 'observation' or a one-sided grouping formula")
  terms <- stats::terms(holdout)
  labels <- attr(terms, "term.labels")
  variables <- all.vars(holdout)
  if (!length(variables) || any(!grepl("^[[:alnum:]_.`]+(:[[:alnum:]_.`]+)*$", labels)))
    stop("Use grouping names, + for unseen levels on each axis, or : for combinations")
  list(variables = variables, crossed = length(labels) > 1L,
       key = .assessment_key(data, variables), label = paste(deparse(holdout), collapse = " "))
}

.assessment_plan <- function(x, data, rows, training = NULL, integrate = TRUE) {
  parts <- lapply(split(rows, data$.factor[rows]), function(indices) {
    f <- data$.factor[indices[1L]]
    columns <- sort(unique(data$.observation[indices]))
    weights <- tabulate(match(data$.observation[indices], columns), length(columns))
    list(factor = f, columns = as.integer(columns), weights = as.numeric(weights),
         full = length(indices) == attr(data, "factor_counts")[f])
  })
  levels <- matrix(integer(), 0L, 2L)
  if (integrate) for (t in seq_along(x$model$random)) {
    membership <- x$model$random[[t]]$membership
    labels <- membership[data$.factor[rows]]
    test_levels <- unique(labels[!is.na(labels)])
    if (is.null(training)) {
      counts <- tabulate(labels, length(x$model$random[[t]]$level_names))
      unseen <- test_levels[counts[test_levels] == attr(data, "level_counts")[[t]][test_levels]]
    } else {
      seen <- if (is.list(training)) training[[t]] else membership[data$.factor[training]]
      unseen <- setdiff(test_levels, seen)
    }
    if (length(unseen)) levels <- rbind(levels, cbind(t, unseen))
  }
  list(parts = unname(parts), levels = levels)
}

.assessment_call <- function(x, packed, plans, reference, integration_draws, seed, cores, offset = -1L) {
  cpp_assessment_scores(x$model, lapply(x$likelihoods, `[[`, "pointer"),
    packed, reference, plans, as.integer(integration_draws), seed, as.integer(cores), offset)
}

.assessment_units <- function(data, groups) {
  if (all(lengths(groups) == 1L)) {
    out <- data[unlist(groups, use.names = FALSE), , drop = FALSE]
    out$.unit <- seq_along(groups)
    out$.observations <- 1L
    rownames(out) <- NULL
    return(out)
  }
  labels <- lapply(groups, function(i) {
    keep <- vapply(data, function(v) length(unique(v[i])) == 1L, logical(1))
    data[i[1L], keep, drop = FALSE]
  })
  columns <- Reduce(intersect, lapply(labels, names))
  out <- do.call(rbind, lapply(labels, `[`, columns))
  out$.unit <- seq_along(groups)
  out$.observations <- lengths(groups)
  rownames(out) <- NULL
  out
}

.log_mean_exp <- function(x) {
  maximum <- max(x)
  if (!is.finite(maximum)) return(maximum)
  maximum + log(mean(exp(x - maximum)))
}

.assessment_estimates <- function(pointwise) {
  cbind(Estimate = colSums(pointwise),
        SE = sqrt(nrow(pointwise) * apply(pointwise, 2L, stats::var)))
}

.loo_totals <- function(pointwise) {
  estimates <- .assessment_estimates(pointwise[, c("elpd_loo", "p_loo", "looic"), drop = FALSE])
  c(list(estimates = estimates), stats::setNames(as.list(estimates),
    c("elpd_loo", "p_loo", "looic", "se_elpd_loo", "se_p_loo", "se_looic")))
}

.assessment_loo <- function(ll, chains, cores, index = seq_len(ncol(ll))) {
  out <- cpp_loo(ll, chains, cores)
  pointwise <- out$pointwise[index, , drop = FALSE]
  result <- structure(c(.loo_totals(pointwise), list(pointwise = pointwise,
    diagnostics = list(pareto_k = pointwise[, 5L], n_eff = out$n_eff[index], r_eff = out$r_eff[index]),
    psis_object = NULL)), dims = c(nrow(ll), length(index)),
    class = c("psis_loo", "importance_sampling_loo", "loo"))
  if (nrow(ll) <= 20L)
    warning("Not enough tail samples to fit the generalized Pareto distribution.", call. = FALSE)
  else if (any(is.infinite(out$pointwise[, 5L])))
    warning("Can't fit generalized Pareto distribution because all tail values are the same.", call. = FALSE)
  if (length(loo::pareto_k_ids(result)))
    warning("Some Pareto k diagnostic values are too high. See help('pareto-k-diagnostic') for details.", call. = FALSE)
  result
}

.assessment_waic <- function(moments, draws, index = seq_len(nrow(moments))) {
  p <- moments[index, "variance"]
  elpd <- moments[index, "log_mean_exp"] - p
  pointwise <- cbind(elpd_waic = elpd, p_waic = p, waic = -2 * elpd)
  estimates <- .assessment_estimates(pointwise)
  bad <- sum(p > .4)
  if (bad) warning(sprintf("\n%d (%.1f%%) p_waic estimates greater than 0.4. We recommend trying loo instead.",
                           bad, 100 * bad / length(p)), call. = FALSE)
  structure(c(list(estimates = estimates, pointwise = pointwise),
    stats::setNames(as.list(estimates), c("elpd_waic", "p_waic", "waic", "se_elpd_waic", "se_p_waic", "se_waic"))),
    dims = c(draws, length(index)), class = c("waic", "loo"))
}

.assessment_refit_model <- function(x, data, training, offset) {
  plan <- .assessment_plan(x, data, training, integrate = FALSE)
  pointer <- cpp_assessment_mask(x$model, lapply(x$likelihoods, `[[`, "pointer"), plan, offset)
  active <- vapply(plan$parts, function(p) as.integer(p$factor), 0L)
  if (!length(active)) stop("A holdout split must leave training observations")
  graph <- .factor_graph(x$model, active, active)
  structure(list(graph = graph, likelihoods = list(native_likelihood(pointer))), class = "byom_model")
}

.assessment_refit_settings <- function(x, options, cores) {
  settings <- utils::modifyList(x$sampling, options, keep.null = TRUE)
  if (is.null(settings$iterations)) stop("Supply refit sampling settings for a fit created without them")
  settings[c("checkpoint", "checkpoint_every", "resume", "store_predictors")] <- NULL
  settings$progress <- FALSE
  settings$cores <- cores
  unknown <- setdiff(names(settings), names(formals(sample_mcmc)))
  if (length(unknown)) stop("Unknown refit arguments: ", paste(unknown, collapse = ", "))
  settings
}

# Bound concurrent refits by available memory. On Linux a job can have a
# smaller allocation than the host, even with ample free physical memory.
.refit_memory <- function() {
  available <- ps::ps_system_memory()$avail
  root <- "/sys/fs/cgroup"
  if (file.exists(file.path(root, "cgroup.controllers"))) {
    group <- grep("^0::/", readLines("/proc/self/cgroup"), value = TRUE)
    path <- file.path(root, sub("^0::/", "", group))
    while (length(path) && startsWith(path, root)) {
      file <- file.path(path, "memory.max")
      if (file.exists(file)) {
        limit <- readLines(file, n = 1L)
        if (limit != "max") {
          used <- readLines(file.path(path, "memory.current"), n = 1L)
          available <- min(available, as.numeric(limit) - as.numeric(used))
        }
      }
      path <- dirname(path)
    }
  }
  if (is.finite(available)) available / 2 else 0
}

.sample_refits <- function(settings, seeds, prepare, finish) {
  build <- function(i, offset, threads) {
    job <- prepare(i, offset, threads)
    if (!is.null(job$error)) return(job)
    job$graph <- job$model$graph
    job$pointers <- lapply(job$model$likelihoods, `[[`, "pointer")
    job
  }
  memory <- if (settings$cores > 1L && length(seeds) > 1L) .refit_memory() else 0
  cpp_sample_refits(settings, seeds, memory, build, finish)
}

.assessment_refits <- function(x, data, training, settings, seeds, score) {
  prepare <- function(i, offset, threads) {
    list(model = .assessment_refit_model(x, data, training(i), offset))
  }
  finish <- function(i, job, result, offset, cores) {
    fit <- .byom_fit(result, job$model, settings)
    score(i, fit, offset, cores)
  }
  .sample_refits(settings, seeds, prepare, finish)
}

.assessment_refit_diagnostics <- function(x) {
  if (dim(x$draws$fixed)[2L] < 6L)
    return(data.frame(family = names(.diagnostic_arrays(x)),
                      max_rhat = NA_real_, min_bulk_ess = NA_real_))
  values <- diagnostics(x)
  data.frame(family = names(values),
    max_rhat = vapply(values, function(z) max(z$rhat), numeric(1)),
    min_bulk_ess = vapply(values, function(z) min(z$bulk_ess), numeric(1)))
}

#' @export
assess.byom_fit <- function(x, holdout = NULL, method = "loo", folds = 5L,
    score = c("joint", "observation"), integration_draws = 2048L,
    cores = 1L, seed = 20261018, refit = list(), reloo = FALSE, horizon = 1L, initial = NULL,
    model = NULL, bridge = NULL, repetitions = 1L, ...) {
  method <- match.arg(method, .assessment_methods, several.ok = TRUE)
  score <- match.arg(score)
  rlang::check_dots_empty()
  evidence <- "evidence" %in% method
  if (is.null(holdout)) holdout <- if (evidence) "all" else "observation"
  if (evidence) {
    if (length(method) != 1L || !identical(holdout, "all") || score != "joint")
      stop("Evidence must be assessed separately with holdout = 'all' and score = 'joint'")
    if (!missing(folds) || !missing(integration_draws) || length(refit) || reloo ||
        !missing(horizon) || !is.null(initial))
      stop("Evidence does not use folds, random-effect integration, refits, reloo or forecast settings")
    if (!is.null(bridge) && !missing(repetitions)) stop("repetitions does not apply to a cached bridge")
  } else {
    if (identical(holdout, "all")) stop("holdout = 'all' is only available for evidence")
    if (!is.null(bridge) || !missing(repetitions)) stop("bridge and repetitions require method = 'evidence'")
  }
  if (!is.null(model)) {
    restore_cost <- .restore_likelihoods(x, model)
    x$likelihoods <- model$likelihoods
  }
  if (length(cores) != 1L || !is.finite(cores) || cores < 1 || cores != floor(cores) ||
      length(integration_draws) != 1L || !is.finite(integration_draws) || integration_draws < 2 || integration_draws != floor(integration_draws) ||
      length(seed) != 1L || !is.finite(seed) || seed < 0 || seed != floor(seed) || seed > 2^53 - 1)
    stop("cores and integration_draws must be positive integers (at least two integration draws); seed must be a nonnegative integer")
  start <- proc.time()[[3L]]
  data <- .assessment_observations(x)
  target <- .assessment_target(holdout, data)
  if (evidence) {
    cached <- !is.null(bridge)
    bridge <- if (cached) .bridge_check(bridge, x) else
      bridge_sampling(x, cores = cores, repetitions = repetitions, seed = seed)
    logml <- mean(bridge$logml)
    estimates <- rbind(evidence = c(elpd = NA_real_, ic = -2 * logml, p = NA_real_,
                                    log_evidence = logml, mcse_ic = 2 * mean(bridge$mcse)))
    cost <- bridge$cost
    if (cached) cost[] <- lapply(cost, function(value) 0 * value)
    if (!is.null(model)) cost <- .add_cost(cost, restore_cost)
    return(structure(list(estimates = estimates, pointwise = data.frame(evidence = logml),
      units = data.frame(.unit = 1L, .observations = nrow(data)), observations = data,
      groups = list(seq_len(nrow(data))), target = target, score = score,
      results = list(bridge = bridge), integration = list(), cost = cost, fit = x,
      wall_seconds = proc.time()[[3L]] - start), class = "byom_assessment"))
  }
  if ((!length(target$variables) || score == "observation") && any(data$.opaque))
    stop("Observation scoring requires observation metadata and a native pointwise callback")
  if (target$crossed && !identical(method, "kfold"))
    stop("Holding out new levels on multiple crossed axes requires method = 'kfold'")
  if (any(method %in% c("kfold", "lfo")) && length(method) > 1L)
    stop("Request refitted cross-validation separately from full-posterior criteria")
  first <- attr(data, "sequence_start")
  if (!is.null(first)) {
    unit <- as.integer(target$key)
    if (any(unit != unit[first]))
      stop(if (identical(method, "lfo"))
        "LFO grouping splits a shared history. Group by the complete sequence." else
        "This holdout splits a shared history. Hold out complete histories or use method = 'lfo' grouped by history.")
  }
  x$likelihoods <- lapply(x$likelihoods, .live_likelihood)
  groups <- unname(split(seq_len(nrow(data)), target$key))
  packed <- .assessment_draws(x)
  cost <- .add_cost(as.list(stats::setNames(numeric(length(.cost_fields)), .cost_fields)))
  add_cost <- function(used) cost <<- .add_cost(cost, used)
  if (!is.null(model)) add_cost(restore_cost)
  refitted <- any(method %in% c("kfold", "lfo"))
  if (refitted) refit <- .assessment_refit_settings(x, refit, cores)
  integration <- list()
  estimates <- list()
  pointwise <- list()
  results <- list()
  fold_id <- NULL
  if (!refitted) {
    if (score == "observation" && length(target$variables))
      stop("Observation scores with group holdouts require method = 'kfold'")
    scoring_groups <- groups
    score_index <- seq_along(groups)
    if (!length(target$variables)) {
      # Compressed duplicates share scores, but remain separate holdout units.
      key <- .level_id(data, c(".factor", ".observation"))
      first <- which(!duplicated(key))
      score_index <- match(key, key[first])
      scoring_groups <- groups[first]
    }
    plans <- lapply(scoring_groups, function(i) .assessment_plan(x, data, i))
    anchor <- if (any(method %in% c("dic", "bpic_approx"))) matrix(colMeans(packed), 1L) else NULL
    cached <- vapply(plans, function(p) !nrow(p$levels) &&
      all(vapply(p$parts, `[[`, logical(1), "full")), logical(1))
    if (is.null(x$draws$log_likelihood)) cached[] <- FALSE
    evaluated <- list()
    if (any(cached)) {
      evaluated$log_likelihood <- matrix(0, nrow(packed) + !is.null(anchor), length(plans))
      cache <- matrix(x$draws$log_likelihood, nrow(packed))
      for (i in which(cached)) {
        factors <- vapply(plans[[i]]$parts, `[[`, integer(1), "factor")
        evaluated$log_likelihood[seq_len(nrow(packed)), i] <- rowSums(cache[, factors, drop = FALSE])
      }
      if (!is.null(anchor)) {
        value <- .assessment_call(x, anchor, plans[cached], packed[1:2, , drop = FALSE],
                                  integration_draws, seed, cores)
        evaluated$log_likelihood[nrow(packed) + 1L, cached] <- value$log_likelihood
        add_cost(value$cost)
      }
    }
    if (any(!cached)) {
      value <- .assessment_call(x, if (is.null(anchor)) packed else rbind(packed, anchor),
                                plans[!cached], packed,
                                integration_draws, seed, cores)
      if (!any(cached)) evaluated <- value else {
        evaluated$log_likelihood[, !cached] <- value$log_likelihood
        for (name in c("integration_mcse", "integration_ess")) if (ncol(value[[name]])) {
          evaluated[[name]] <- matrix(0, nrow(evaluated$log_likelihood), length(plans))
          evaluated[[name]][, !cached] <- value[[name]]
        }
      }
      add_cost(value$cost)
    }
    ll <- evaluated$log_likelihood
    if ("loo" %in% method && !is.null(anchor)) ll <- ll[seq_len(nrow(packed)), , drop = FALSE]
    integration <- Filter(function(v) !is.null(v) && ncol(v) > 0L, evaluated[c("integration_mcse", "integration_ess")])
    if (any(method %in% c("waic", "dic", "bpic_approx")))
      moments <- cpp_assessment_moments(evaluated$log_likelihood, nrow(packed), "waic" %in% method, cores)
    if ("loo" %in% method) {
      results$loo <- .assessment_loo(ll, dim(x$draws$fixed)[1L], cores, score_index)
      if (reloo) {
        flagged <- loo::pareto_k_ids(results$loo)
        if (length(flagged)) {
          refit <- .assessment_refit_settings(x, refit, cores)
          train <- function(k) setdiff(seq_len(nrow(data)), groups[[flagged[k]]])
          corrections <- .assessment_refits(x, data, train, refit, seed + flagged, function(k, fitted, offset, threads) {
            i <- flagged[k]
            corrected <- .assessment_call(x, .assessment_draws(fitted), plans[score_index[i]], packed,
                                          integration_draws, seed + i, threads, offset)
            list(diagnostics = .assessment_refit_diagnostics(fitted), cost = .add_cost(fitted$cost, corrected$cost),
                 value = .log_mean_exp(corrected$log_likelihood[, 1L]),
                 integration = corrected[c("integration_mcse", "integration_ess")])
          })
          for (k in seq_along(flagged)) {
            i <- flagged[k]
            correction <- corrections[[k]]
            results$refits[[as.character(i)]] <- correction$diagnostics
            add_cost(correction$cost)
            value <- correction$value
            results$loo$pointwise[i, "elpd_loo"] <- value
            results$loo$pointwise[i, "p_loo"] <- .log_mean_exp(ll[, score_index[i]]) - value
            results$loo$pointwise[i, "looic"] <- -2 * value
            results$loo$pointwise[i, "mcse_elpd_loo"] <- NA_real_
            results$loo$diagnostics$pareto_k[i] <- 0
            results$loo$diagnostics$n_eff[i] <- NA_real_
            integration[[paste0("refit_", i)]] <- correction$integration
          }
          totals <- .loo_totals(results$loo$pointwise)
          results$loo[names(totals)] <- totals
          results$reloo <- flagged
        }
      }
      pointwise$loo <- results$loo$pointwise[, "elpd_loo"]
      estimates$loo <- c(elpd = sum(pointwise$loo), ic = -2 * sum(pointwise$loo),
                        p = results$loo$estimates["p_loo", "Estimate"])
    }
    if ("waic" %in% method) {
      results$waic <- .assessment_waic(moments, nrow(packed), score_index)
      pointwise$waic <- results$waic$pointwise[, "elpd_waic"]
      estimates$waic <- c(elpd = sum(pointwise$waic), ic = -2 * sum(pointwise$waic),
                         p = results$waic$estimates["p_waic", "Estimate"])
    }
    if (!is.null(anchor)) {
      mean_deviance <- -2 * moments[score_index, "mean"]
      anchor_deviance <- -2 * moments[score_index, "at_mean"]
      effective <- mean_deviance - anchor_deviance
      if ("dic" %in% method) {
        pointwise$dic <- -(mean_deviance + effective) / 2
        estimates$dic <- c(elpd = NA_real_, ic = -2 * sum(pointwise$dic), p = sum(effective))
      }
      if ("bpic_approx" %in% method) {
        pointwise$bpic_approx <- -(mean_deviance + 2 * effective) / 2
        estimates$bpic_approx <- c(elpd = NA_real_, ic = -2 * sum(pointwise$bpic_approx), p = sum(effective))
      }
      results$deviance <- data.frame(mean = mean_deviance, at_mean = anchor_deviance, p = effective)
    }
  } else {
    splits <- .assessment_splits(data, target, method, folds, horizon, initial, seed)
    train <- function(k) splits[[k]]$train
    scored <- .assessment_refits(x, data, train, refit, seed + seq_along(splits), function(k, fitted, offset, threads) {
      fold <- splits[[k]]
      test <- if (score == "observation") as.list(fold$test) else
        unname(split(fold$test, target$key[fold$test], drop = TRUE))
      plan_rows <- test
      if (method == "lfo" && score == "observation") {
        sequences <- split(fold$test, target$key[fold$test], drop = TRUE)
        for (sequence in sequences) for (j in seq_along(sequence))
          plan_rows[[match(sequence[j], fold$test)]] <- sequence[seq_len(j)]
      }
      seen <- lapply(x$model$random, function(t) unique(t$membership[data$.factor[fold$train]]))
      plans <- lapply(plan_rows, function(i) .assessment_plan(x, data, i, seen))
      evaluated <- .assessment_call(x, .assessment_draws(fitted), plans, packed,
                                    integration_draws, seed + k, threads, offset)
      values <- apply(evaluated$log_likelihood, 2L, .log_mean_exp)
      if (method == "lfo" && score == "observation") for (sequence in sequences) {
        indices <- match(sequence, fold$test)
        values[indices] <- diff(c(0, values[indices]))
      }
      list(groups = test, scores = values, diagnostics = .assessment_refit_diagnostics(fitted),
           cost = .add_cost(fitted$cost, evaluated$cost),
           integration = evaluated[c("integration_mcse", "integration_ess")])
    })
    for (fold in scored) add_cost(fold$cost)
    groups <- do.call(c, lapply(scored, `[[`, "groups"))
    scores <- unlist(lapply(scored, `[[`, "scores"), use.names = FALSE)
    fold_id <- rep.int(seq_along(scored), vapply(scored, function(f) length(f$groups), 0L))
    results$refits <- stats::setNames(lapply(scored, `[[`, "diagnostics"), seq_along(scored))
    integration <- lapply(scored, `[[`, "integration")
    pointwise[[method]] <- scores
    estimates[[method]] <- c(elpd = sum(scores), ic = -2 * sum(scores), p = NA_real_)
    results$folds <- splits
  }
  units <- .assessment_units(data, groups)
  if (!is.null(fold_id)) units$.fold <- fold_id
  structure(list(estimates = do.call(rbind, estimates), pointwise = as.data.frame(pointwise),
    units = units, observations = data, groups = groups, target = target, score = score,
    results = results, integration = integration, cost = cost, fit = x,
    wall_seconds = proc.time()[[3L]] - start), class = "byom_assessment")
}

.assessment_splits <- function(data, target, method, folds, horizon, initial, seed) {
  n <- nrow(data)
  if (method == "lfo") {
    if (length(target$variables) != 1L) stop("LFO needs one sequence grouping column in holdout")
    if (length(horizon) != 1L || !is.finite(horizon) || horizon < 1 || horizon != as.integer(horizon))
      stop("horizon must be a positive integer")
    sequences <- unname(split(seq_len(n), target$key))
    if (is.null(initial)) initial <- max(1L, floor(min(lengths(sequences)) / 2L))
    maximum <- max(lengths(sequences))
    if (length(initial) != 1L || !is.finite(initial) || initial < 1 || initial != as.integer(initial) || initial >= maximum)
      stop("initial must be a positive integer leaving future observations")
    return(lapply(seq.int(initial, maximum - 1L, by = horizon), function(end) {
      list(train = unlist(lapply(sequences, utils::head, end), use.names = FALSE),
           test = unlist(lapply(sequences, function(i)
             if (length(i) > end) i[seq.int(end + 1L, min(length(i), end + horizon))] else integer()), use.names = FALSE))
    }))
  }
  set.seed(seed)
  if (target$crossed) {
    if (length(folds) != 1L || folds < 2 || folds != as.integer(folds)) stop("Crossed folds must be an integer >= 2")
    assignment <- lapply(data[target$variables], function(v) {
      levels <- unique(v)
      if (length(levels) < folds) stop("Each crossed grouping axis needs at least folds distinct levels")
      sample(rep(seq_len(folds), length.out = length(levels)))[match(v, levels)]
    })
    grid <- expand.grid(rep(list(seq_len(folds)), length(assignment)))
    return(Filter(function(x) length(x$test) > 0L, lapply(seq_len(nrow(grid)), function(k) {
      held <- Map(function(a, b) a == b, assignment, as.list(grid[k, ]))
      list(train = which(!Reduce(`|`, held)), test = which(Reduce(`&`, held)))
    })))
  }
  ids <- match(target$key, unique(target$key))
  if (length(folds) == 1L) {
    if (folds < 2 || folds > max(ids) || folds != as.integer(folds)) stop("folds must be between two and the number of holdout units")
    assignment <- sample(rep(seq_len(folds), length.out = max(ids)))[ids]
  } else {
    if (length(folds) != n || anyNA(folds)) stop("Custom folds must assign every observation")
    assignment <- folds
    if (any(vapply(split(assignment, ids), function(z) length(unique(z)) > 1L, logical(1))))
      stop("A holdout unit cannot span folds")
  }
  lapply(unique(assignment), function(k) list(train = which(assignment != k), test = which(assignment == k)))
}

#' @export
summary.byom_assessment <- function(object, ...) {
  out <- as.data.frame(object$estimates)
  if (identical(rownames(out), "evidence")) {
    out <- out[c("ic", "log_evidence", "mcse_ic")]
    out$units <- 1L
    return(out)
  }
  out$se_elpd <- vapply(rownames(out), function(method) {
    if (method %in% c("dic", "bpic_approx")) return(NA_real_)
    .comparison_se(object$pointwise[[method]], object$units,
      object$target$variables, rep(1, nrow(object$units)))
  }, numeric(1))
  out$units <- nrow(object$units)
  out
}

#' @export
print.byom_assessment <- function(x, ...) {
  cat("BYOM assessment, holdout ", x$target$label, ", ", x$score, " score\n", sep = "")
  print(summary(x))
  if (!is.null(x$results$loo)) print(loo::pareto_k_table(x$results$loo))
  if (length(x$results$reloo)) cat(length(x$results$reloo), "LOO units evaluated by refitting\n")
  errors <- unlist(c(list(x$integration$integration_mcse),
                    lapply(Filter(is.list, x$integration), `[[`, "integration_mcse")))
  if (length(errors) && any(errors > 0))
    cat("Maximum integration log MCSE:", format(max(errors), digits = 3), "\n")
  cat(format(x$cost$factor_rows, big.mark = ","), "added likelihood rows;",
      format(x$wall_seconds, digits = 3), "seconds\n")
  invisible(x)
}

#' @export
plot.byom_assessment <- function(x, method = names(x$pointwise)[1L], ...) {
  if (!method %in% names(x$pointwise)) stop("Criterion is absent from this assessment")
  if (method == "loo") return(plot(x$results$loo, ...))
  if (method == "evidence") return(graphics::plot(1L, x$estimates["evidence", "ic"],
      xlab = "Dataset", ylab = "-2 log evidence", ...))
  graphics::plot(seq_len(nrow(x$units)), x$pointwise[[method]], xlab = "Scoring unit",
                 ylab = paste(method, "contribution"), ...)
}
