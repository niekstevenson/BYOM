# A contrast is a signed average of observed cells. Factor order determines
# the direction even when the reporting graph stores rows in another order.
.effect_levels <- function(x) {
  if (is.factor(x)) levels(droplevels(x)) else sort(unique(x))
}

# Remove roundoff when a weighted contrast cancels a design column.
.contrast_design <- function(weights, X) {
  B <- weights %*% X
  B[is.finite(B) & abs(B) <= 64 * .Machine$double.eps * (abs(weights) %*% abs(X))] <- 0
  B
}

.effect_contrast <- function(data, variables, from = NULL, to = NULL, weights = rep(1, nrow(data))) {
  if (!length(variables)) {
    if (length(from) || length(to)) stop("from and to require a predictor")
    return(list(weights = weights / sum(weights), label = "average"))
  }
  if (xor(is.null(from), is.null(to)) ||
      (!is.null(from) && (length(from) != length(variables) || length(to) != length(variables))))
    stop("Supply one from and to level for each predictor")
  cell <- integer(nrow(data))
  label <- character(length(variables))
  for (j in seq_along(variables)) {
    name <- variables[j]
    x <- data[[name]]
    levels <- .effect_levels(x)
    if (is.null(from) && length(levels) != 2L)
      stop("Choose from and to for ", name, " from ", paste(levels, collapse = ", "))
    pair <- if (is.null(from)) levels else c(from[j], to[j])
    if (anyNA(pair) || anyDuplicated(pair) || !all(pair %in% levels))
      stop("Choose two distinct observed levels of ", name)
    cell <- 2L * cell + match(x, pair) - 1L
    label[j] <- paste0(name, " (", pair[2L], " - ", pair[1L], ")")
  }
  use <- !is.na(cell)
  if (length(unique(cell[use])) != 2^length(variables))
    stop("The comparison requires every selected combination")
  counts <- rowsum(weights[use], cell[use])
  signs <- Reduce(kronecker, rep(list(c(-1, 1)), length(variables)))
  w <- signs[cell + 1L] * weights / counts[cell + 1L, 1L]
  w[is.na(cell)] <- 0
  list(weights = w, label = paste(label, collapse = " x "))
}

# A two-sided formula specifies one average, difference or interaction.
.formula_contrast <- function(x, formula, from, to, scale, selection, H0) {
  reports <- .reports(x)
  if (is.name(formula[[2L]])) {
    parameter <- as.character(formula[[2L]])
    key <- NULL
  } else {
    joint <- .joint_formula(formula)
    formula <- joint$formula
    parameter <- joint$outputs
    key <- joint$key
  }
  if (!all(parameter %in% .report_names(reports)))
    stop("Choose model parameters on the left of the formula")
  parts <- lapply(parameter, function(label) .report_parameter(reports, label))
  graph <- parts[[1L]]$graph
  if (!all(vapply(parts, function(x) identical(x$graph, graph), TRUE)))
    stop("Use fun to compare parameters from different designs.")
  p <- vapply(parts, `[[`, 0L, "column")
  if (length(key) && key %in% names(graph$design_data))
    stop("Choose a contrast name distinct from data columns")
  rhs <- formula[[3L]]
  variables <- all.vars(rhs)
  if (!(identical(rhs, 1) || is.name(rhs) ||
        (is.call(rhs) && identical(rhs[[1L]], as.name(":")) &&
         identical(gsub(" ", "", deparse1(rhs)), paste(variables, collapse = ":")))))
    stop("Use one term, such as ~ 1, ~ condition or ~ condition:difficulty")
  if (scale == "coefficient") stop("Choose linear or natural for a condition comparison")
  predictors <- setdiff(variables, key)
  if (any(!predictors %in% setdiff(names(graph$design_data), graph$grouping_variables)))
    stop("Choose predictors from the model design")
  query <- if (length(predictors)) stats::reformulate(predictors) else ~ 1
  D <- cpp_hypothesis_design(graph, deparse1(query[[2L]]))
  rows <- attr(D, "rows")
  data <- graph$design_data[rows, , drop = FALSE]
  if (length(key)) data <- .joint_cells(data, key, parameter)
  contrast <- .effect_contrast(data, variables, from, to)
  columns <- as.vector(outer(seq_along(rows), (p - 1L) * length(rows), "+"))
  w <- contrast$weights
  links <- graph$parameter_links[p]
  link <- links[[1L]]
  same <- all(vapply(links, identical, TRUE, link)) &&
    !any(vapply(p, function(j) .has_post_transform(graph, j), TRUE))
  if (scale == "natural" && (length(p) == 1L || same))
    .check_natural_null(.natural_range(graph, p[1L]), H0, length(variables))
  label <- paste(paste(parameter, collapse = ", "), contrast$label)
  linear <- scale == "linear" || (same && link$link == 0L)
  if (linear && is.null(graph$mapping) && !any(graph$response_names[p] %in% names(graph$derived))) {
    a <- drop(.contrast_design(w, D[columns, , drop = FALSE]))
    if (scale == "natural") {
      a <- a * link$multiplier
      if (!length(variables)) a[1L] <- a[1L] + link$offset
    }
    evaluate <- function(object) .linear_contrast(object, a)
  } else {
    a <- NULL
    keep <- which(w != 0)
    evaluate <- function(object) {
      object$reports <- list(graph)
      values <- .extract_draws(object, selection, scale, query,
                               select = function(axes) list(columns[keep]))[[1L]]
      dim(values) <- c(prod(dim(values)[1:2]), length(keep))
      out <- drop(values %*% w[keep])
      if (any(!is.finite(out))) stop("The mapped contrast must be finite for all draws")
      out
    }
  }
  list(label = label, contrast = a, evaluate = evaluate)
}

.linear_contrast <- function(x, contrast) {
  b <- x$draws$fixed
  dim(b) <- c(prod(dim(b)[1:2]), dim(b)[3L])
  drop(b %*% contrast[-1L]) + contrast[1L]
}
