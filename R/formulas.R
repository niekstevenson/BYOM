# A definition is arithmetic on existing predictors. An ordinary formula
# estimates coefficients, even when it has the same right hand side.
derive <- function(formula, scale = c("linear", "natural")) {
  if (!inherits(formula, "formula") || length(formula) != 3L || !is.name(formula[[2L]]))
    stop("Use derive(parameter ~ expression)")
  expr <- formula[[3L]]
  functions <- setdiff(all.names(expr), all.vars(expr))
  unsupported <- setdiff(functions, c("(", "+", "-", "*", "/", "^", "exp", "log",
                                      "sqrt", "abs", "pnorm", "plogis", "tanh", "log1p", "expm1"))
  if (length(unsupported)) stop("Unsupported operation in derive(): ", unsupported[1L])
  attr(formula, "derive") <- match.arg(scale)
  formula
}

# The virtual factor exists only while building one joint regression.
.joint_formula <- function(f) {
  lhs <- f[[2L]]
  if (!is.call(lhs) || !identical(lhs[[1L]], quote(cbind)) || length(lhs) < 3L ||
      !all(vapply(as.list(lhs)[-1L], is.name, TRUE)))
    stop("Use one parameter or cbind(first, second, ...) on the left")
  outputs <- unname(vapply(as.list(lhs)[-1L], as.character, ""))
  if (anyDuplicated(outputs)) stop("Each parameter in cbind() must be distinct")
  default <- paste(outputs, collapse = ".")
  key <- NULL
  replace <- function(x) {
    if (!is.call(x)) return(x)
    if (!identical(x[[1L]], quote(contrast))) return(as.call(lapply(x, replace)))
    if (length(x) > 2L || (length(x) == 2L && !is.name(x[[2L]]) && !is.character(x[[2L]])))
      stop("Use contrast() or contrast(name) in a joint formula")
    name <- if (length(x) == 1L) default else as.character(x[[2L]])
    if (!nzchar(name)) stop("Choose a nonempty contrast name")
    if (!is.null(key) && name != key) stop("Use one contrast name per joint formula")
    key <<- name
    as.name(name)
  }
  f[[3L]] <- replace(f[[3L]])
  if (is.null(key)) key <- default
  f[[2L]] <- as.name(key)
  list(formula = f, outputs = outputs, key = key)
}

# Linear combinations can be evaluated once on the design itself.
.linear_weights <- function(expr, sources) {
  constant <- function(x) is.numeric(x) && length(x) == 1L && is.finite(x)
  if (is.name(expr)) return(sources[[as.character(expr)]])
  if (constant(expr)) return(expr)
  if (!is.call(expr) || !is.name(expr[[1L]])) stop("Use parameters and numeric literals in derive()")
  op <- as.character(expr[[1L]])
  if (!op %in% c("(", "+", "-", "*", "/") || length(expr) < 2L) return(NULL)
  a <- .linear_weights(expr[[2L]], sources)
  if (is.null(a)) return(NULL)
  if (length(expr) == 2L && op %in% c("(", "-", "+")) return(if (op == "-") -a else a)
  if (length(expr) != 3L) return(NULL)
  b <- .linear_weights(expr[[3L]], sources)
  if (is.null(b)) return(NULL)
  if (op %in% c("+", "-") && identical(is.null(names(a)), is.null(names(b))))
    return(if (op == "+") a + b else a - b)
  if (op == "*" && (is.null(names(a)) || is.null(names(b)))) return(a * b)
  if (op == "/" && is.null(names(b)) && b != 0) return(a / b)
  NULL
}

design_formulas <- function(formulas) {
  if (inherits(formulas, "byom_formulas")) return(formulas)
  if (inherits(formulas, "formula")) formulas <- list(formulas)
  if (inherits(formulas, "byom_mixed") ||
      any(vapply(formulas, function(f) any(c("|", "||") %in% all.names(f)), TRUE))) {
    p <- .mixed_formulas(formulas)
    plan <- .plain_formulas(p$formulas)
    for (f in p$selectors) {
      key <- as.character(f[[2L]][[2L]])
      plan$predictors[[key]] <- union(plan$predictors[[key]], all.vars(f[[3L]]))
    }
    plan$mixed <- p
    return(plan)
  }
  .plain_formulas(formulas)
}

.plain_formulas <- function(formulas) {
  if (inherits(formulas, "byom_formulas")) return(formulas)
  groups <- regressions <- definitions <- list()
  outputs <- character()
  for (i in seq_along(formulas)) {
    f <- stats::as.formula(formulas[[i]])
    name <- names(formulas)[i]
    if (length(f) == 2L) {
      if (!length(name) || !nzchar(name)) stop("Name each one-sided model formula")
      f <- stats::as.formula(call("~", as.name(name), f[[2L]]), env = environment(f))
    }
    if (is.name(f[[2L]])) {
      key <- parameters <- as.character(f[[2L]])
      if (length(name) && nzchar(name) && name != key)
        stop("Formula response disagrees with mapping key: ", name)
      if ("contrast" %in% setdiff(all.names(f[[3L]]), all.vars(f[[3L]])))
        stop("Use contrast() with cbind() on the left")
    } else {
      joint <- .joint_formula(f)
      f <- joint$formula
      key <- joint$key
      groups[[key]] <- parameters <- joint$outputs
    }
    if (key %in% c(names(regressions), names(definitions)) || any(parameters %in% outputs))
      stop("Each parameter and joint formula needs a unique name: ", key)
    outputs <- c(outputs, parameters)
    scale <- attr(f, "derive")
    if (is.null(scale)) regressions[[key]] <- f
    else definitions[[key]] <- list(expr = f[[3L]], natural = scale == "natural")
  }
  if (any(names(groups) %in% outputs)) stop("Use a contrast name distinct from the parameters")
  sources <- setdiff(outputs, names(definitions))
  if (!length(sources)) stop("Supply at least one regression before deriving parameters")
  predictors <- list()
  for (name in names(regressions)) {
    vars <- all.vars(regressions[[name]][[3L]])
    if (any(intersect(names(groups), vars) != name)) stop("Contrast names belong to a single joint formula")
    vars <- setdiff(vars, names(groups))
    for (p in if (name %in% names(groups)) groups[[name]] else name) predictors[[p]] <- vars
  }
  linear <- derived <- list()
  if (length(definitions)) {
    weights <- stats::setNames(lapply(sources, function(j)
      stats::setNames(as.numeric(sources == j), sources)), sources)
    dependencies <- lapply(definitions, function(x) all.vars(x$expr))
    missing <- setdiff(unlist(dependencies), outputs)
    if (length(missing)) stop("Unknown parameter in derive(): ", paste(missing, collapse = ", "))
    while (length(dependencies)) {
      ready <- names(dependencies)[!vapply(dependencies, function(v) any(v %in% names(dependencies)), TRUE)]
      if (!length(ready)) stop("Cyclic parameter definitions: ", paste(names(dependencies), collapse = ", "))
      for (name in ready) {
        d <- definitions[[name]]
        deps <- dependencies[[name]]
        predictors[name] <- list(unique(unlist(predictors[deps], use.names = FALSE)))
        a <- if (!d$natural) .linear_weights(d$expr, weights)
        if (length(names(a)) && all(is.finite(a))) {
          weights[[name]] <- a
          linear[[name]] <- a[a != 0]
        } else derived[[name]] <- d
      }
      dependencies[ready] <- NULL
    }
  }
  structure(list(regressions = regressions, groups = groups, outputs = outputs,
                 predictors = predictors, linear = linear, derived = derived),
            class = "byom_formulas")
}

.contrast_matrix <- function(coding, levels) {
  if (is.function(coding)) coding <- coding(levels)
  if (!is.matrix(coding) || !is.numeric(coding) || nrow(coding) != length(levels) ||
      !ncol(coding) || any(!is.finite(coding)))
    stop("Supply a finite contrast matrix with one row per level")
  rows <- rownames(coding)
  # contr.sum(k) and contr.treatment(k) use positional labels 1, ..., k.
  if (!is.null(rows)) {
    if (setequal(rows, levels)) coding <- coding[levels, , drop = FALSE]
    else if (!identical(rows, as.character(seq_along(levels))))
      stop("Contrast rows must match ", paste(levels, collapse = ", "))
  }
  coding
}

.joint_cells <- function(data, key, group) {
  n <- nrow(data)
  data <- data[rep(seq_len(n), length(group)), , drop = FALSE]
  data[[key]] <- factor(rep(group, each = n), levels = group)
  data
}

# Return ordinary matrices with shared coefficient names. Only the small
# predictor frame for the current joint formula is stacked.
design_matrices <- function(formulas, data, contrasts = list(), dynamic = character(), states = NULL) {
  plan <- design_formulas(formulas)
  if (length(states)) return(.state_matrices(plan, data, contrasts, dynamic, states))
  if (length(plan$mixed)) return(.mixed_matrices(plan, data, contrasts, dynamic))
  .matrices(plan, data, contrasts, dynamic)
}

.matrices <- function(plan, data, contrasts, dynamic, keep_terms = FALSE) {
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  if (length(intersect(names(plan$groups), names(data))))
    stop("Choose a contrast name distinct from data columns")
  out <- list()
  n <- nrow(data)
  columns <- character()
  multipliers <- assigned <- list()
  for (key in names(plan$regressions)) {
    f <- plan$regressions[[key]]
    group <- plan$groups[[key]]
    variables <- all.vars(f[[3L]])
    df <- .design_levels(data[intersect(variables, names(data))])
    stacked <- length(group) && key %in% variables
    if (stacked) df <- .joint_cells(df, key, group)
    coding <- contrasts
    local <- contrasts[[key]]
    if (is.list(local)) coding <- utils::modifyList(contrasts[names(contrasts) != key], local)
    codes <- list()
    default <- if (length(coding) && is.null(names(coding))) coding[[1L]] else stats::contr.treatment
    for (name in names(df)) {
      if (!is.factor(df[[name]])) next
      code <- coding[[name]]
      if (is.null(code)) code <- default
      codes[[name]] <- .contrast_matrix(code, levels(df[[name]]))
    }
    rhs <- stats::as.formula(call("~", f[[3L]]), env = environment(f))
    terms <- stats::terms(rhs, data = df)
    varying <- intersect(variables, dynamic)
    # Pull time-varying numeric factors out of each product. model.matrix
    # supplies all other weights, including factor contrasts and interactions.
    if (length(varying)) {
      labels <- attr(terms, "term.labels")
      parts <- strsplit(labels, ":", fixed = TRUE)
      if (!all(varying %in% unlist(parts)) ||
          any(vapply(attr(terms, "variables")[-1L], function(x)
            is.call(x) && any(all.vars(x) %in% varying), TRUE)))
        stop("Compute transformed dynamic predictors before using them in a regression")
      for (name in varying) df[[name]] <- 1
    }
    X <- .model_matrix(terms, df, codes)
    if (length(varying)) factors <- c(list(NULL), lapply(parts, intersect, y = varying))[attr(X, "assign") + 1L]
    labels <- colnames(X)
    if (length(group)) {
      first <- sub(":.*", "", attr(terms, "term.labels"))
      uses_contrast <- attr(X, "assign") %in% which(first == key)
      labels[uses_contrast] <- substring(labels[uses_contrast], nchar(key) + 1L)
    }
    if (keep_terms) terms_by_column <- c("(Intercept)", attr(terms, "term.labels"))[attr(X, "assign") + 1L]
    attributes(X) <- list(dim = dim(X))
    colnames(X) <- if (!ncol(X)) NULL else if (!keep_terms && ncol(X) == 1L && !length(group)) key else
      ifelse(labels == "(Intercept)", key, paste(key, labels, sep = "_"))
    if (keep_terms) assigned[[key]] <- stats::setNames(terms_by_column, colnames(X))
    if (anyDuplicated(colnames(X)) || any(colnames(X) %in% columns)) stop("Duplicated coefficient names in ", key)
    if (length(varying)) multipliers <- c(multipliers, stats::setNames(factors, colnames(X)))
    columns <- c(columns, colnames(X))
    if (!length(group)) group <- key
    for (j in seq_along(group))
      out[[group[j]]] <- if (stacked) X[seq_len(n) + n * (j - 1L), , drop = FALSE] else X
  }
  if (length(dynamic)) attr(out, "multipliers") <- Filter(length, multipliers)
  if (keep_terms) {
    attr(out, "terms") <- assigned
    return(out)
  }
  .complete_matrices(plan, out, n)
}

# Apply definitions after all contributing fixed and random columns are present.
.complete_matrices <- function(plan, out, n) {
  for (name in names(plan$linear)) {
    w <- plan$linear[[name]]
    vars <- unique(unlist(lapply(out[names(w)], colnames), use.names = FALSE))
    X <- matrix(0, n, length(vars), dimnames = list(NULL, vars))
    for (j in names(w)) {
      D <- out[[j]]
      X[, colnames(D)] <- X[, colnames(D), drop = FALSE] + w[j] * D
    }
    out[[name]] <- X
  }
  for (name in names(plan$derived)) out[[name]] <- matrix(0, n, 0)
  multipliers <- attr(out, "multipliers")
  out <- out[plan$outputs]
  attr(out, "multipliers") <- multipliers
  attr(out, "formulas") <- plan
  out
}

# Mixed models project both fixed and random designs onto the same outputs.
.projections <- function(plan) {
  keys <- names(plan$regressions)
  out <- stats::setNames(vector("list", length(keys)), keys)
  for (key in keys) {
    group <- if (key %in% names(plan$groups)) plan$groups[[key]] else key
    X <- matrix(0, length(plan$outputs), length(group), dimnames = list(plan$outputs, group))
    X[cbind(match(group, plan$outputs), seq_along(group))] <- 1
    for (target in names(plan$linear)) {
      w <- plan$linear[[target]]
      use <- intersect(group, names(w))
      X[target, use] <- w[use]
    }
    out[[key]] <- X
  }
  out
}
