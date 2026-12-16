# A scalar equality restricts the fitted joint prior by conditioning on its
# contrast. The nuisance prior is inherited, not replaced by a reduced model.
hypothesis <- function(x, parameter = NULL, H0 = 0, fun = NULL,
                       scale = NULL, formula = NULL,
                       prior_draws = 10000L, seed = 20261006, from = NULL, to = NULL,
                       selection = c("fixed", "mean", "variance", "covariance",
                                     "correlation", "sd_ratio"), block = NULL) {
  if (!inherits(x, "byom_fit")) stop("x must be a BYOM posterior fit")
  selection <- match.arg(selection)
  if (missing(H0) && selection == "sd_ratio") H0 <- 1
  if (!is.numeric(H0) || is.complex(H0) || length(H0) != 1L || !is.finite(H0))
    stop("H0 must be one finite real number")
  if (inherits(parameter, "formula")) {
    if (!is.null(formula)) stop("Supply one hypothesis formula")
    formula <- parameter
    parameter <- NULL
  }
  scale <- .reporting_scale(scale, formula)
  if (!selection %in% c("fixed", "mean")) {
    if (scale != "coefficient" || !is.null(formula) || !is.null(fun) ||
        !is.null(from) || !is.null(to))
      stop("For ", selection, ", use random coefficient names on the coefficient scale.")
    return(.hypothesis_covariance(x, parameter, H0, selection, block, seed))
  }
  if (!is.null(block)) stop("block selects a random-effect covariance block.")
  if (inherits(formula, "formula") && length(formula) == 3L) {
    if (!is.null(parameter) || !is.null(fun)) stop("Supply the hypothesis formula on its own")
    effect <- .formula_contrast(x, formula, from, to, scale, selection, H0)
    parameter <- effect$label
    contrast <- effect$contrast
    evaluate <- effect$evaluate
    posterior <- density_values <- evaluate(x)
    point <- H0
    log_jacobian <- 0
  } else {
    if (!is.null(from) || !is.null(to)) stop("Use from and to with a two-sided formula")
    if (is.null(parameter) == is.null(fun)) stop("Supply exactly one of parameter or fun")
    means <- .hypothesis_means(x, scale, formula, selection)
    if (!is.null(parameter)) {
      if (!is.character(parameter) || length(parameter) != 1L || !parameter %in% colnames(means))
        stop("Choose one name from ", paste(colnames(means), collapse = ", "))
      if (scale == "natural") {
        graph <- if (is.null(x$reporting_graph)) x$model else x$reporting_graph
        rows <- ncol(means) / length(graph$response_names)
        link <- graph$parameter_links[[ceiling(match(parameter, colnames(means)) / rows)]]
        .check_natural_null(link, H0)
      }
      fun <- function(p) p[[parameter]]
    }
    if (!is.function(fun)) stop("fun must be a function of one named vector")
    design <- .hypothesis_mean_design(x, scale, formula)
    coordinate <- .hypothesis_coordinate(fun, colnames(means), H0, design)
    point <- coordinate$point
    log_jacobian <- coordinate$log_jacobian
    contrast <- NULL
    affine <- coordinate$affine
    if (!is.null(design) && !is.null(affine)) {
      contrast <- drop(affine[-1L] %*% design)
      contrast[1L] <- contrast[1L] + affine[1L]
    }
    density_values <- if (is.null(contrast)) .hypothesis_values(coordinate$fun, means) else
      .linear_contrast(x, contrast)
    posterior <- if (identical(fun, coordinate$fun)) density_values else .hypothesis_values(fun, means)
    evaluate <- function(object)
      .hypothesis_values(coordinate$fun, .hypothesis_means(object, scale, formula, selection))
  }
  normal <- NULL
  if (!is.null(contrast))
    normal <- cpp_hypothesis_normal(x$model, x$draws, contrast[-1L], contrast[1L], point)
  ties <- NULL
  prior_log_density <- if (is.null(normal)) {
    prior <- sample_prior(x, prior_draws, seed, effects = FALSE)
    values <- evaluate(prior)
    # Only independent draws can identify ties. A chain can repeat after rejection.
    ties <- values[duplicated(values)]
    if (point %in% ties)
      stop("Repeated prior values at H0 prevent a continuous density test. Check rounding or saturation.")
    .hypothesis_log_density(values, point, "prior", ties)
  } else normal$prior_log_density
  conditional <- !is.null(normal) && normal$method == "conditional Gaussian"
  posterior_log_density <- if (conditional) normal$posterior_log_density else
    .hypothesis_log_density(density_values, point, "posterior", ties)
  .hypothesis_result(H0, parameter, selection, scale, formula, posterior,
                     prior_log_density + log_jacobian, posterior_log_density + log_jacobian,
                     if (is.null(normal)) "logspline" else "analytic Gaussian",
                     if (conditional) "conditional Gaussian" else "logspline",
                     normal$conditional_log_density)
}

.hypothesis_result <- function(H0, parameter, selection, scale, formula, posterior,
                               prior_log_density, posterior_log_density, prior_method,
                               posterior_method, logs = NULL, block = NULL) {
  if (!is.na(prior_log_density) && !is.finite(prior_log_density))
    stop("The prior density at H0 must be finite and positive, and numerically representable")
  mcse <- NA_real_
  if (!is.null(logs)) {
    # Nonoverlapping within-chain batch means, on a stable relative-density scale.
    size <- floor(sqrt(ncol(logs)))
    batches <- if (size > 0L) ncol(logs) %/% size else 0L
    if (batches >= 2L && all(is.finite(logs))) {
      relative <- exp(logs - max(logs))
      averages <- vapply(seq_len(batches), function(b)
        rowMeans(relative[, (b - 1L) * size + seq_len(size), drop = FALSE]), numeric(nrow(logs)))
      mcse <- stats::sd(as.vector(averages)) / sqrt(length(averages)) / mean(relative)
    }
  }
  log_BF01 <- posterior_log_density - prior_log_density
  structure(list(H0 = H0, parameter = parameter, selection = selection, scale = scale, formula = formula,
                 estimate = if (selection == "sd_ratio") stats::median(posterior) else mean(posterior),
                 interval = stats::quantile(posterior, c(.025, .975)),
                 BF01 = exp(log_BF01), BF10 = exp(-log_BF01), log_BF01 = log_BF01,
                 prior_density = exp(prior_log_density),
                 posterior_density = exp(posterior_log_density),
                 method = c(prior = prior_method, posterior = posterior_method),
                 mcse_log_BF01 = mcse, block = block), class = "byom_hypothesis")
}

.hypothesis_values <- function(fun, means) {
  vapply(seq_len(nrow(means)), function(i) {
    value <- fun(means[i, ])
    if (!is.numeric(value) || is.complex(value) || length(value) != 1L || !is.finite(value))
      stop("fun must return one finite real number per draw. For overflowing mapped means, use a stable coefficient/linear-scale contrast.")
    unname(value)
  }, numeric(1))
}

.hypothesis_log_density <- function(values, point, label, ties = NULL) {
  limits <- range(values)
  if (limits[1L] == limits[2L]) stop("The ", label, " contrast is constant; no continuous density can be estimated")
  if (point <= limits[1L] || point >= limits[2L]) {
    warning("H0 is outside the sampled ", label, " interior; returning NA instead of extrapolating a point density. This alone does not establish that the hypothesis is invalid.", call. = FALSE)
    return(NA_real_)
  }
  correction <- 0
  if (length(ties)) {
    # Fit inside the interval around H0 free of point masses. Transform its
    # endpoints to infinity and restore both the interval mass and Jacobian.
    lo <- max(limits[1L], ties[ties < point])
    hi <- min(limits[2L], ties[ties > point])
    keep <- values > lo & values < hi
    local <- values[keep]
    if (length(local) < 10L || min(local) >= point || max(local) <= point)
      stop("Too few distinct ", label, " values around H0 for a continuous density test.")
    probit <- function(x) {
      lower <- x - lo
      upper <- hi - x
      sign(upper - lower) * stats::qnorm(pmin(lower, upper) / (hi - lo))
    }
    values <- probit(local)
    point <- probit(point)
    correction <- log(mean(keep)) - log(hi - lo) - stats::dnorm(point, log = TRUE)
  }
  # Use the same spline knots for a contrast and its reverse.
  if (values[which.max(abs(values - point))] < point) {
    values <- -values
    point <- -point
  }
  center <- stats::median(values)
  width <- stats::IQR(values) / 1.349
  if (!(width > 0)) width <- stats::sd(values)
  fit <- logspline::logspline((values - center) / width, error.action = 0)
  value <- logspline::dlogspline((point - center) / width, fit, log = TRUE) - log(width)
  if (!is.finite(value)) {
    warning("The ", label, " point density could not be estimated; returning NA", call. = FALSE)
    return(NA_real_)
  }
  value + correction
}

# Smooth one-to-one scalar re-expressions share a Jacobian in both ordinates.
# Keeping that coordinate also avoids density-fitting distortion from exp/log.
.hypothesis_coordinate <- function(fun, labels, point, design) {
  log_jacobian <- 0
  subfunction <- function(e) { out <- fun; body(out) <- e; out }
  repeat {
    affine <- .hypothesis_affine(fun, labels)
    if (!is.null(affine)) break
    expression <- body(fun)
    while (is.call(expression) && is.symbol(expression[[1L]]) &&
           as.character(expression[[1L]]) %in% c("{", "(", "return") && length(expression) == 2L &&
           identical(get(as.character(expression[[1L]]), environment(fun), mode = "function", inherits = TRUE),
                     get(as.character(expression[[1L]]), baseenv())))
      expression <- expression[[2L]]
    if (!is.call(expression) || !is.symbol(expression[[1L]])) break
    op <- as.character(expression[[1L]])
    standard <- if (op %in% c("pnorm", "plogis", "qnorm", "qlogis")) asNamespace("stats") else baseenv()
    if (!exists(op, standard, inherits = FALSE) ||
        !identical(get(op, environment(fun), mode = "function", inherits = TRUE), get(op, standard))) break
    if (op == "^" && length(expression) == 3L) {
      exponent <- .hypothesis_affine(subfunction(expression[[3L]]), labels)
      power <- if (!is.null(exponent) && all(exponent[-1L] == 0)) exponent[1L] else NA_real_
      if (!is.na(power) && point == 0 && power > 1)
        stop("A power contrast at zero is a singular point-density test; test its signed base contrast instead")
      if (!is.na(power) && power < 0 && point == 0)
        stop("A negative power cannot equal zero at a finite parameter value")
      if (!is.na(power) && power %% 2 == 0 && point < 0)
        stop("H0 is outside the support of this even-power contrast")
    }
    if (op == "abs" && point <= 0)
      stop("An absolute-value null at or below zero needs a boundary density; test the signed contrast instead")
    if (op == "*" && length(expression) == 3L && point == 0 && !is.null(design)) {
      left <- .hypothesis_affine(subfunction(expression[[2L]]), labels)
      right <- .hypothesis_affine(subfunction(expression[[3L]]), labels)
      if (!is.null(left) && !is.null(right)) {
        constraints <- rbind(left[-1L], right[-1L]) %*% design
        constraints[, 1L] <- constraints[, 1L] + c(left[1L], right[1L])
        # Normalize each equation so the intersection test is invariant to units.
        norms <- apply(abs(constraints), 1L, max)
        constraints <- constraints / ifelse(norms > 0, norms, 1)
        weights <- constraints[, -1L, drop = FALSE]
        decomposition <- svd(weights)
        active <- decomposition$d > max(decomposition$d) * 64 * .Machine$double.eps
        if (any(active)) {
          residual <- constraints[, 1L] - decomposition$u[, active, drop = FALSE] %*%
            crossprod(decomposition$u[, active, drop = FALSE], constraints[, 1L])
          if (sqrt(sum(residual^2)) <= 64 * .Machine$double.eps * max(1, abs(constraints)))
            stop("This product-zero null has intersecting affine roots and a singular prior density; test a regular contrast instead")
        }
      }
    }
    if (op == "/" && length(expression) == 3L) {
      numerator <- .hypothesis_affine(subfunction(expression[[2L]]), labels)
      if (!is.null(numerator) && all(numerator[-1L] == 0) && numerator[1L] != 0) {
        if (point == 0) stop("A nonzero reciprocal cannot equal zero at a finite parameter value")
        log_jacobian <- log_jacobian + log(abs(numerator[1L])) - 2 * log(abs(point))
        point <- numerator[1L] / point
        if (!is.finite(point) || !is.finite(log_jacobian)) stop("The transformed null is not numerically representable")
        fun <- subfunction(expression[[3L]])
        next
      }
    }
    if (length(expression) != 2L || !op %in% c("exp", "log", "pnorm", "plogis", "qnorm", "qlogis", "tanh", "atanh")) break
    if (op == "exp") {
      if (point <= 0) stop("H0 must be positive for an exponential contrast")
      log_jacobian <- log_jacobian - log(point)
      point <- log(point)
    } else if (op == "log") {
      log_jacobian <- log_jacobian + point
      point <- exp(point)
    } else if (op %in% c("pnorm", "plogis")) {
      if (point <= 0 || point >= 1) stop("H0 must lie strictly between zero and one for this contrast")
      inverse <- if (op == "pnorm") stats::qnorm(point) else stats::qlogis(point)
      log_jacobian <- log_jacobian - if (op == "pnorm") stats::dnorm(inverse, log = TRUE) else log(point) + log1p(-point)
      point <- inverse
    } else if (op %in% c("qnorm", "qlogis")) {
      log_jacobian <- log_jacobian + if (op == "qnorm") stats::dnorm(point, log = TRUE) else
        stats::plogis(point, log.p = TRUE) + stats::plogis(point, lower.tail = FALSE, log.p = TRUE)
      point <- if (op == "qnorm") stats::pnorm(point) else stats::plogis(point)
    } else if (op == "tanh") {
      if (abs(point) >= 1) stop("H0 must lie strictly between minus one and one for tanh")
      log_jacobian <- log_jacobian - log1p(-point^2)
      point <- atanh(point)
    } else {
      log_jacobian <- log_jacobian + 2 * (log(2) - abs(point) - log1p(exp(-2 * abs(point))))
      point <- tanh(point)
    }
    if (!is.finite(point) || !is.finite(log_jacobian)) stop("The transformed null is not numerically representable")
    fun <- subfunction(expression[[2L]])
  }
  list(fun = fun, affine = affine, point = point, log_jacobian = log_jacobian)
}

print.byom_hypothesis <- function(x, ...) {
  if (!is.null(x$block)) {
    label <- if (x$selection == "sd_ratio") "SD ratio" else x$selection
    pair <- paste(x$parameter, collapse = if (x$selection == "sd_ratio") " / " else ", ")
    cat(label, " of ", pair, " in ", x$block, "\n", sep = "")
  }
  if (length(x$formula) == 3L) cat(x$parameter, " (", x$selection, ", ", x$scale, ")\n", sep = "")
  result <- data.frame(H0 = x$H0, estimate = x$estimate, lower = x$interval[1L],
                       upper = x$interval[2L], BF01 = x$BF01, BF10 = x$BF10)
  if (x$selection == "sd_ratio") names(result)[2L] <- "median"
  print(result, row.names = FALSE)
  cat("Prior (", x$method[["prior"]], "), posterior (", x$method[["posterior"]], ")\n", sep = "")
  invisible(x)
}
