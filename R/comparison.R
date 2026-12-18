# Evidence includes the measured part of the joint Gaussian, once per level.
.observed_outcomes <- function(graph) {
  values <- list()
  for (term in graph$random) if (!is.null(term$observed)) {
    labels <- utils::tail(term$coefficient_names, ncol(term$observed))
    group <- paste(term$grouping_variables, collapse = ":")
    index <- order(term$level_names)
    for (j in seq_along(labels))
      values[[paste(group, labels[j], sep = ":")]] <-
        stats::setNames(term$observed[index, j], term$level_names[index])
  }
  if (length(values)) values[order(names(values))]
}

#' Compare models under a common predictive task
#' @export
compare <- function(models, holdout = NULL, method = "loo", weights = NULL, ...) {
  if (!is.list(models) || length(models) < 2L || is.null(names(models)) ||
      any(!nzchar(names(models))) || anyDuplicated(names(models)))
    stop("models must be a named list of at least two fitted models or assessments")
  cached <- which(vapply(models, inherits, logical(1), "byom_assessment"))
  if (length(cached) && missing(method)) method <- names(models[[cached[1L]]]$pointwise)
  method <- match.arg(method, .assessment_methods, several.ok = TRUE)
  if (length(cached)) {
    first <- models[[cached[1L]]]
    if (is.null(holdout)) holdout <- if (first$target$label %in% c("all", "observation"))
      first$target$label else stats::as.formula(first$target$label)
    for (i in cached) {
      x <- models[[i]]
      if (!setequal(method, names(x$pointwise)) ||
          !identical(.assessment_target(holdout, x$observations), x$target))
        stop("Requested criteria and holdout must match cached assessments")
    }
    if (length(cached) == length(models) && ...length())
      stop("Evaluation arguments do not apply to cached assessments")
  }
  if ("evidence" %in% method && !is.null(weights))
    stop("Observation weights do not apply to whole-dataset evidence")
  evaluated <- lapply(models, function(x) if (inherits(x, "byom_assessment")) x else
    assess(x, holdout = holdout, method = method, ...))
  first <- evaluated[[1L]]
  for (x in evaluated[-1L]) {
    if (!identical(x$target, first$target) || !identical(x$score, first$score) ||
        !identical(x$groups, first$groups) || !identical(x$results$folds, first$results$folds) ||
        !identical(x$observations$.id, first$observations$.id))
      stop("Models must use the same observations, holdout units, scoring rule and folds")
    outcomes <- union(grep("^\\.response", names(x$observations), value = TRUE),
                      grep("^\\.response", names(first$observations), value = TRUE))
    if (!identical(x$observations[outcomes], first$observations[outcomes]))
      stop("Models must score the same observed outcomes and measurement units")
    if ("evidence" %in% method && !identical(.observed_outcomes(x$results$bridge$model),
                                            .observed_outcomes(first$results$bridge$model)))
      stop("Evidence requires the same observed group measurements")
    if (!identical(names(x$pointwise), names(first$pointwise))) stop("Assessments must contain the same criteria")
  }
  if (is.null(weights)) weights <- rep(1, nrow(first$units))
  if (length(weights) != nrow(first$units) || any(!is.finite(weights) | weights < 0) || !any(weights > 0))
    stop("weights must contain one nonnegative weight per scoring unit")
  structure(list(assessments = evaluated, weights = weights, target = first$target,
                 units = first$units), class = "byom_comparison")
}

# Standard paired score-difference SE. Multiway inclusion-exclusion accounts for
# crossed clusters when each scoring unit has a single identity on each axis.
.comparison_se <- function(difference, units, variables, weights) {
  n <- length(difference)
  if (n < 2L || !sum(weights)) return(NA_real_)
  centered <- difference - weights * sum(difference) / sum(weights)
  if (!length(variables)) return(sqrt(n / (n - 1L) * sum(centered^2)))
  if (!all(variables %in% names(units))) return(NA_real_)
  variance <- 0
  for (size in seq_along(variables)) for (subset in utils::combn(variables, size, simplify = FALSE)) {
    totals <- rowsum(centered, .assessment_key(units, subset), reorder = FALSE)[, 1L]
    g <- length(totals)
    if (g < 2L) return(NA_real_)
    variance <- variance + (-1)^(size + 1L) * g / (g - 1) * sum(totals^2)
  }
  if (variance < 0) NA_real_ else sqrt(variance)
}

#' @export
summary.byom_comparison <- function(object, by = NULL, ...) {
  first <- object$assessments[[1L]]
  if (!is.null(by) && "evidence" %in% names(first$pointwise))
    stop("Whole-dataset evidence cannot be summarized by participant or another grouping")
  groups <- if (is.null(by)) list(all = seq_len(nrow(object$units))) else {
    if (!inherits(by, "formula")) stop("by must be a grouping formula")
    split(seq_len(nrow(object$units)), .assessment_key(object$units, all.vars(by)))
  }
  tables <- lapply(groups, function(indices) {
    output <- lapply(names(first$pointwise), function(method) {
      scores <- vapply(object$assessments, function(a) a$pointwise[[method]][indices], numeric(length(indices)))
      scores <- matrix(scores, nrow = length(indices), dimnames = list(NULL, names(object$assessments)))
      scores <- scores * object$weights[indices]
      total <- colSums(scores)
      best <- which.max(total)
      variables <- object$target$variables
      difference <- sweep(scores, 1L, scores[, best])
      predictive <- !method %in% c("dic", "bpic_approx", "evidence")
      out <- data.frame(model = names(total), method = method,
        elpd = if (predictive) total else NA_real_,
        ic = -2 * total, ic_difference = -2 * (total - total[best]),
        elpd_difference = if (predictive) total - total[best] else NA_real_,
        se_elpd_difference = if (!predictive) NA_real_ else
          apply(difference, 2L, .comparison_se, units = object$units[indices, , drop = FALSE], variables = variables, weights = object$weights[indices]),
        row.names = NULL)
      if (method == "evidence") {
        out <- out[c("model", "method", "ic", "ic_difference")]
        out$log_evidence <- total
        out$mcse_ic <- vapply(object$assessments, function(a) a$estimates["evidence", "mcse_ic"], numeric(1))
      }
      out
    })
    do.call(rbind, output)
  })
  if (is.null(by)) tables[[1L]] else tables
}

#' @export
print.byom_comparison <- function(x, ...) {
  cat("BYOM comparison, holdout ", x$target$label, "\n", sep = "")
  print(summary(x), row.names = FALSE)
  invisible(x)
}

#' Average predictive distributions or a declared common quantity
#' @export
model_average <- function(x, method = c("stacking", "bma"), prior = NULL,
                          quantity = NULL, cores = 1L, seed = 20261018,
                          bridge = NULL, repetitions = 1L) {
  method <- match.arg(method)
  if (method == "stacking") {
    if (!is.null(prior) || !is.null(bridge) || !missing(repetitions))
      stop("prior, bridge and repetitions require method = 'bma'")
    if (!inherits(x, "byom_comparison")) stop("Stacking needs a compare() result")
    first <- x$assessments[[1L]]
    criterion <- intersect(c("loo", "kfold", "lfo"), names(first$pointwise))[1L]
    if (is.na(criterion)) stop("Stacking requires held-out predictive scores from loo, kfold or lfo")
    predictive <- vapply(x$assessments, function(a) a$pointwise[[criterion]], numeric(nrow(first$units)))
    predictive <- matrix(predictive, nrow(first$units), length(x$assessments))
    keep <- x$weights > 0
    predictive <- predictive[keep, , drop = FALSE]
    if (anyNA(predictive) || any(predictive == Inf) || any(!is.finite(apply(predictive, 1L, max))))
      stop("Every scoring unit needs a finite predictive density in at least one model")
    utility <- x$weights[keep] / max(x$weights[keep])
    utility <- utility / sum(utility)
    if (nrow(predictive) == 1L) {
      weights <- as.numeric(predictive == max(predictive))
      weights <- weights / sum(weights)
    } else if (all(utility == utility[1L])) {
      weights <- loo::stacking_weights(predictive)
    } else {
      # The same concave simplex objective as loo, with normalized utility weights.
      shifted <- exp(predictive - apply(predictive, 1L, max))
      k <- ncol(predictive)
      mixture <- function(w) as.vector(shifted %*% c(w, 1 - sum(w)))
      objective <- function(w) -sum(utility * log(mixture(w)))
      difference <- sweep(shifted[, -k, drop = FALSE], 1L, shifted[, k])
      gradient <- function(w) -colSums(difference * (utility / mixture(w)))
      solution <- stats::constrOptim(rep(1 / k, k - 1L), objective, gradient,
        ui = rbind(rep(-1, k - 1L), diag(k - 1L)), ci = c(-1, rep(0, k - 1L)), method = "BFGS")
      if (solution$convergence) warning("Stacking optimization did not converge")
      weights <- c(solution$par, 1 - sum(solution$par))
    }
    models <- lapply(x$assessments, function(a) if (is.null(a$object)) a$fit else a$object)
    evidence <- NULL
    target <- x$target
  } else {
    models <- if (inherits(x, "byom_comparison"))
      lapply(x$assessments, function(a) if (is.null(a$object)) a$fit else a$object) else x
    if (!is.list(models) || length(models) < 2L || is.null(names(models))) stop("BMA needs a named model list")
    metadata <- if (inherits(x, "byom_comparison")) list() else lapply(models, function(m) {
      fitted <- if (inherits(m, "byom_fit")) m else m$fit
      if (inherits(fitted, "byom_fit")) .assessment_observations(fitted) else NULL
    })
    if (length(metadata) && all(vapply(metadata, Negate(is.null), logical(1)))) {
      first <- metadata[[1L]]
      for (data in metadata[-1L]) {
        response <- union(grep("^\\.response", names(first), value = TRUE),
                          grep("^\\.response", names(data), value = TRUE))
        if (!identical(data$.id, first$.id) || !identical(data[response], first[response]))
          stop("BMA requires the same observed outcomes in every model")
      }
    }
    if (!is.null(names(prior))) {
      if (!setequal(names(prior), names(models))) stop("Prior model weights must name every model")
      prior <- prior[names(models)]
    }
    if (is.null(prior)) prior <- rep(1 / length(models), length(models))
    if (length(prior) != length(models) || any(!is.finite(prior) | prior <= 0)) stop("Supply positive prior model weights")
    if (!is.null(bridge) && (!is.list(bridge) || is.null(names(bridge)) || anyDuplicated(names(bridge)) ||
                            !all(names(bridge) %in% names(models))))
      stop("bridge must be a named list of bridge results for these models")
    evidence <- lapply(seq_along(models), function(i) {
      fit <- models[[i]]
      supplied <- bridge[[names(models)[i]]]
      if (!is.null(supplied)) return(.bridge_check(supplied, if (inherits(fit, "byom_fit")) fit else fit$fit))
      if (inherits(x, "byom_comparison")) {
        stored <- x$assessments[[i]]$results$bridge
        if (!is.null(stored)) return(stored)
        fit <- x$assessments[[i]]$fit
      }
      bridge_sampling(fit, cores = cores, repetitions = repetitions, seed = seed + i)
    })
    observed <- lapply(evidence, function(e) .observed_outcomes(e$model))
    if (length(unique(observed)) > 1L)
      stop("BMA requires the same observed group measurements")
    if (any(vapply(evidence, function(e) any(!e$converged | !is.finite(e$logml)), logical(1))))
      stop("BMA requires converged finite bridge estimates")
    logweights <- vapply(evidence, function(e) mean(e$logml), numeric(1)) + log(prior / sum(prior))
    weights <- exp(logweights - max(logweights)); weights <- weights / sum(weights)
    target <- NULL
  }
  names(weights) <- names(models)
  if (!is.null(quantity) && (!is.list(quantity) || !setequal(names(quantity), names(models)) ||
      !all(vapply(quantity, is.function, logical(1)))))
    stop("quantity must give one named extraction function per model, returning aligned draw arrays")
  structure(list(models = models, weights = weights, method = method, target = target,
                 evidence = evidence, quantity = quantity), class = "byom_average")
}

#' @export
print.byom_average <- function(x, ...) {
  cat("BYOM ", x$method, " model average\n", sep = "")
  print(x$weights)
  invisible(x)
}

# One model per complete predictive replicate preserves within-replicate dependence.
#' @export
predict.byom_average <- function(object, n_post = 50L, seed = NULL, fun = NULL, ...) {
  n_post <- .replicate_count(n_post)
  if (!is.null(seed)) set.seed(seed)
  selected <- sample.int(length(object$models), n_post, replace = TRUE, prob = object$weights)
  groups <- split(seq_along(selected), factor(selected, levels = unique(selected)))
  generate <- if (is.null(fun)) stats::predict else fun
  values <- lapply(groups, function(i) generate(object$models[[selected[i[1L]]]], n_post = length(i), ...))
  models <- names(object$models)[selected]
  combine <- function(parts) .combine_predictions(parts, groups, models)
  if (!is.null(fun) || is.data.frame(values[[1L]])) return(combine(values))

  # All providers use the same sampled model for each replicate.
  keys <- names(values[[1L]])
  if (any(vapply(values, function(x) is.data.frame(x) || length(x) != length(values[[1L]]) ||
                 !identical(names(x), keys), TRUE)))
    stop("Averaged predictions must use the same providers")
  out <- lapply(seq_along(values[[1L]]), function(i) combine(lapply(values, `[[`, i)))
  names(out) <- keys
  out
}

.combine_predictions <- function(values, groups, models) {
  n_post <- length(models)
  output <- vector("list", n_post)
  fields <- c("pars", "draw_indices", "trialwise_parameters", "trialwise_feedback")
  metadata <- list()
  for (k in seq_along(groups)) {
    indices <- groups[[k]]
    value <- values[[k]]
    if (is.data.frame(value) && "postn" %in% names(value)) {
      for (name in fields) {
        extra <- attr(value, name)
        if (is.null(extra)) next
        count <- if (is.data.frame(extra)) nrow(extra) else length(extra)
        if (count != length(indices)) stop("Predictive ", name, " must have one entry per replicate")
        if (is.null(metadata[[name]])) metadata[[name]] <- vector("list", n_post)
        metadata[[name]][indices] <- if (is.data.frame(extra))
          lapply(seq_along(indices), function(j) extra[j, , drop = FALSE]) else as.list(extra)
        attr(value, name) <- NULL
      }
      rows <- split(seq_len(nrow(value)), factor(value$postn, levels = seq_along(indices)))
      for (j in seq_along(indices)) {
        item <- value[rows[[j]], , drop = FALSE]
        item$postn <- indices[j]
        item$.model <- models[indices[j]]
        output[[indices[j]]] <- item
      }
    } else {
      if (!is.list(value) || length(value) != length(indices))
        stop("Predictive generators must return a data frame with postn or a list of replicates")
      output[indices] <- value
    }
  }
  if (all(vapply(output, is.data.frame, logical(1)))) {
    columns <- lapply(output, names)
    if (!all(vapply(columns, identical, logical(1), columns[[1L]])))
      stop("Averaged predictions must use the same response representation")
    result <- do.call(rbind, output)
    rownames(result) <- NULL
  } else result <- output
  for (name in names(metadata)) {
    extra <- metadata[[name]]
    attr(result, name) <- if (name == "draw_indices" && all(vapply(extra, is.data.frame, logical(1)))) {
      out <- do.call(rbind, extra); rownames(out) <- NULL; out
    } else extra
  }
  attr(result, "model_indices") <- models
  result
}

.average_draws <- function(x) {
  if (is.null(x$quantity)) stop("Parameter averaging requires quantity functions defining the same scientific quantity for each model")
  values <- Map(function(model, f) f(model), x$models, x$quantity[names(x$models)])
  shape <- dim(values[[1L]])
  if (length(shape) < 3L) stop("quantity functions must return chain \u00d7 iteration \u00d7 quantity arrays")
  for (a in values) if (!identical(dim(a)[-(1:2)], shape[-(1:2)]) ||
                        !identical(dimnames(a)[-(1:2)], dimnames(values[[1L]])[-(1:2)]))
    stop("Common quantities must have identical dimensions and labels")
  n <- prod(shape[1:2])
  selected <- sample.int(length(values), n, replace = TRUE, prob = x$weights)
  result <- matrix(NA_real_, n, prod(shape[-(1:2)]))
  for (k in unique(selected)) {
    value <- matrix(values[[k]], prod(dim(values[[k]])[1:2]))
    index <- which(selected == k)
    result[index, ] <- value[sample.int(nrow(value), length(index), replace = TRUE), , drop = FALSE]
  }
  dim(result) <- c(1L, n, shape[-(1:2)])
  if (!is.null(dimnames(values[[1L]]))) dimnames(result) <- c(list(NULL, NULL), dimnames(values[[1L]])[-(1:2)])
  attr(result, "model_indices") <- names(x$models)[selected]
  result
}

#' @export
plot.byom_comparison <- function(x, method = names(x$assessments[[1L]]$pointwise)[1L],
                                 reference = names(x$assessments)[1L], ...) {
  if (!reference %in% names(x$assessments)) stop("Unknown reference model")
  if (!method %in% names(x$assessments[[1L]]$pointwise)) stop("Criterion is absent from this comparison")
  base <- x$assessments[[reference]]$pointwise[[method]]
  differences <- vapply(x$assessments, function(a) (a$pointwise[[method]] - base) * x$weights,
                         numeric(length(base)))
  differences <- matrix(differences, nrow = length(base), dimnames = list(NULL, names(x$assessments)))
  evidence <- method == "evidence"
  if (evidence) differences <- -2 * differences
  graphics::matplot(differences, type = "p", xlab = if (evidence) "Dataset" else "Scoring unit",
                    ylab = if (evidence) "Difference in -2 log evidence" else "Score difference", ...)
  graphics::abline(h = 0, lty = 2)
  graphics::legend("topright", legend = colnames(differences), col = seq_len(ncol(differences)),
                   pch = seq_len(ncol(differences)), bty = "n")
  invisible(x)
}
