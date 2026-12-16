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
  graph <- if (is.null(x$reporting_graph)) x$model else x$reporting_graph
  if (!is.name(formula[[2L]]) || !as.character(formula[[2L]]) %in% graph$response_names)
    stop("Choose a model parameter on the left of the formula")
  parameter <- as.character(formula[[2L]])
  rhs <- formula[[3L]]
  variables <- all.vars(rhs)
  if (!(identical(rhs, 1) || is.name(rhs) ||
        (is.call(rhs) && identical(rhs[[1L]], as.name(":")) &&
         identical(gsub(" ", "", deparse1(rhs)), paste(variables, collapse = ":")))))
    stop("Use one term, such as ~ 1, ~ condition or ~ condition:difficulty")
  if (scale == "coefficient") stop("Choose linear or natural for a condition comparison")
  if (any(!variables %in% setdiff(names(graph$design_data), graph$grouping_variables)))
    stop("Choose predictors from the model design")
  D <- cpp_hypothesis_design(graph, deparse1(rhs))
  rows <- attr(D, "rows")
  contrast <- .effect_contrast(graph$design_data[rows, , drop = FALSE], variables, from, to)
  p <- match(parameter, graph$response_names)
  columns <- (p - 1L) * length(rows) + seq_along(rows)
  w <- contrast$weights
  link <- graph$parameter_links[[p]]
  if (scale == "natural")
    .check_natural_null(link, H0, length(variables))
  label <- paste(parameter, contrast$label)
  linear <- scale == "linear" || link$link == 0L
  if (linear && is.null(x$mapping)) {
    a <- drop(.contrast_design(w, D[columns, , drop = FALSE]))
    if (scale == "natural") {
      a <- a * link$multiplier
      if (!length(variables)) a[1L] <- a[1L] + link$offset
    }
    evaluate <- function(object) .linear_contrast(object, a)
  } else {
    a <- NULL
    keep <- which(w != 0)
    query <- stats::as.formula(call("~", rhs))
    evaluate <- function(object) {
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
