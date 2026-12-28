# A section describes the coefficients shared by one covariance block.
mixed <- function(...) {
  sections <- list(...)
  if (!length(names(sections)) || any(!nzchar(names(sections))) || anyDuplicated(names(sections)))
    stop("Name each section fixed or give the name of a grouping factor.")
  sections <- lapply(sections, function(x) {
    if (inherits(x, "formula")) x <- list(x)
    if (!is.list(x) || !length(x) || !all(vapply(x, inherits, TRUE, "formula")))
      stop("Supply a formula or list of formulas in each section.")
    unname(x)
  })
  structure(sections, class = "byom_mixed")
}

# Strip random terms without evaluating | or changing the fixed intercept.
.bar_formulas <- function(formulas) {
  blocks <- list()
  strip <- function(x) {
    if (!is.call(x)) return(x)
    op <- as.character(x[[1L]])[1L]
    if (op == "(") return(strip(x[[2L]]))
    if (op %in% c("+", "-") && length(x) == 3L) {
      a <- strip(x[[2L]])
      b <- strip(x[[3L]])
      if (op == "-" && is.null(b)) stop("Specify random effects as additive terms.")
      if (is.null(a)) return(if (op == "-") call("-", b) else b)
      if (is.null(b)) return(a)
      return(call(op, a, b))
    }
    if (!op %in% c("|", "||")) return(x)
    lhs <- x[[2L]]
    id <- NULL
    if (is.call(lhs) && identical(lhs[[1L]], as.name("|"))) {
      id <- deparse1(lhs[[3L]])
      lhs <- lhs[[2L]]
    }
    group <- deparse1(x[[3L]])
    key <- paste(group, if (is.null(id)) length(blocks) + 1L else paste0("id.", id))
    random <- f
    random[[3L]] <- lhs
    b <- blocks[[key]]
    if (length(b) && isTRUE(b$independent) != (op == "||")) stop("Use one covariance rule for ", key)
    blocks[[key]] <<- list(group = group, formulas = c(b$formulas, list(random)),
                          id = id, independent = op == "||")
    NULL
  }
  for (i in seq_along(formulas)) {
    f <- formulas[[i]]
    if (!inherits(f, "formula") || !any(c("|", "||") %in% all.names(f))) next
    if (length(f) != 3L) stop("Name the parameter on the left of a mixed formula.")
    rhs <- strip(f[[3L]])
    if (any(c("|", "||") %in% all.names(rhs)))
      stop("Add random effects as separate terms, e.g. v ~ condition + (1 | item).")
    formulas[[i]][[3L]] <- if (is.null(rhs)) 1 else rhs
  }
  list(fixed = formulas, blocks = unname(blocks))
}

.formula_key <- function(f) deparse1(f[[2L]])
.has_dot <- function(f) "." %in% all.vars(f[[length(f)]])

.merge_regressions <- function(sections) {
  out <- list()
  for (fs in sections) for (f in fs) {
    key <- .formula_key(f)
    prev <- out[[key]]
    if (!is.null(prev) && !identical(prev[[3L]], f[[3L]])) {
      one <- function(x) stats::terms(stats::as.formula(call("~", x[[3L]])))
      a <- one(prev)
      b <- one(f)
      labels <- union(attr(a, "term.labels"), attr(b, "term.labels"))
      intercept <- max(attr(a, "intercept"), attr(b, "intercept"))
      f[[3L]] <- if (!length(labels)) as.numeric(intercept) else
        stats::reformulate(labels, intercept = as.logical(intercept))[[2L]]
    }
    out[[key]] <- f
  }
  unname(out)
}

.inherit_formulas <- function(fs, source) {
  keys <- vapply(source, .formula_key, "")
  inherit <- lengths(fs) == 2L
  if (any(inherit & !vapply(fs, function(f) identical(f[[2L]], quote(.)), TRUE)))
    stop("Use ~ . to inherit a whole section.")
  out <- if (any(inherit)) stats::setNames(source, keys) else list()
  fs <- fs[!inherit]
  if (anyDuplicated(vapply(fs, .formula_key, ""))) stop("Specify each parameter once per section.")
  for (f in fs) {
    key <- .formula_key(f)
    if (.has_dot(f)) {
      if (!key %in% keys) stop("No formula to inherit for ", key)
      f <- stats::update.formula(source[[match(key, keys)]], f)
    }
    out[[key]] <- f
  }
  unname(out)
}

.mixed_plan <- function(x) {
  if (!inherits(x, "byom_mixed")) return(.bar_formulas(x))
  if (any(vapply(unlist(unclass(x), recursive = FALSE), function(f) any(c("|", "||") %in% all.names(f)), TRUE)))
    stop("Use separate mixed() sections or bar terms in ordinary formulas.")
  fixed <- x[["fixed"]]
  random <- x[names(x) != "fixed"]
  selector <- vapply(fixed, function(f) length(f) == 3L && is.call(f[[2L]]) &&
    as.character(f[[2L]][[1L]]) %in% c("intercept", "effect"), TRUE)
  selectors <- fixed[selector]
  fixed <- fixed[!selector]
  dots <- function(fs) any(vapply(fs, .has_dot, TRUE))
  if (any(vapply(random, dots, TRUE))) {
    if (!length(fixed) || dots(fixed)) stop("Inherit in one direction. Supply the fixed formulas or the random formulas in full.")
    random <- lapply(random, .inherit_formulas, source = fixed)
  }
  template <- .merge_regressions(random)
  if (!length(fixed)) fixed <- template
  else fixed <- .inherit_formulas(fixed, template)
  blocks <- lapply(names(random), function(key) list(group = key, formulas = random[[key]]))
  list(fixed = fixed, blocks = blocks, selectors = selectors)
}

# Expand a/b to a and a:b. A colon alone gives only the nested term.
.group_keys <- function(group) {
  group <- gsub("[[:space:]]", "", group)
  if (!grepl("^[[:alnum:]_.]+([:/][[:alnum:]_.]+)*$", group))
    stop("Use a column name, lab:subjects or lab/subjects as the grouping factor.")
  Reduce(function(a, b) paste(a, b, sep = ":"), strsplit(group, "/", fixed = TRUE)[[1L]], accumulate = TRUE)
}

.mixed_formulas <- function(x) {
  p <- .mixed_plan(x)
  blocks <- list()
  for (b in p$blocks) for (group in .group_keys(b$group)) {
    b$group <- group
    blocks[[length(blocks) + 1L]] <- b
  }
  p$blocks <- blocks
  p$formulas <- .merge_regressions(c(list(p$fixed), lapply(blocks, function(b) b$formulas)))
  p
}

# A regression on a coefficient multiplies just its original design column.
.regress_columns <- function(fixed, selectors, data, contrasts, dynamic) {
  assigned <- attr(fixed, "terms")
  used <- character()
  for (f in selectors) {
    lhs <- f[[2L]]
    if (length(lhs) != (if (identical(lhs[[1L]], quote(intercept))) 2L else 3L))
      stop("Use intercept(parameter) or effect(parameter, term).")
    name <- as.character(lhs[[2L]])
    target <- if (identical(lhs[[1L]], quote(intercept))) "(Intercept)" else deparse1(lhs[[3L]])
    terms <- assigned[[name]]
    cols <- names(terms)[terms == target]
    if (!length(cols)) cols <- intersect(paste(name, target, sep = "_"), names(terms))
    if (!length(cols)) stop("No fixed coefficient for ", deparse1(lhs))
    if (any(cols %in% used)) stop("Specify a regression only once for each coefficient.")
    used <- c(used, cols)
    f[[2L]] <- as.name(name)
    reg <- .matrices(design_formulas(f), data, contrasts, dynamic, TRUE)
    for (col in cols) {
      X <- reg[[name]]
      labels <- paste0(col, substring(colnames(X), nchar(name) + 1L))
      if (any(setdiff(labels, col) %in% unlist(lapply(fixed, colnames))))
        stop("Repeated fixed coefficient in ", deparse1(lhs))
      colnames(X) <- labels
      for (p in names(fixed)) if (col %in% colnames(fixed[[p]])) {
        A <- fixed[[p]]
        j <- match(col, colnames(A))
        fixed[[p]] <- cbind(A[, seq_len(j - 1L), drop = FALSE], X * A[, j],
                            A[, seq_len(ncol(A)) > j, drop = FALSE])
      }
      base <- attr(fixed, "multipliers")[[col]]
      if (length(base)) attr(fixed, "multipliers")[[col]] <- NULL
      mul <- attr(reg, "multipliers")
      for (j in seq_along(labels)) {
        vars <- c(base, mul[[colnames(reg[[name]])[j]]])
        if (length(vars)) attr(fixed, "multipliers")[[labels[j]]] <- vars
      }
    }
  }
  fixed
}

.mixed_matrices <- function(plan, data, contrasts, dynamic) {
  p <- plan$mixed
  columns <- function(x) unique(unlist(lapply(x, colnames), use.names = FALSE))
  base <- .matrices(design_formulas(p$fixed), data, contrasts, dynamic, TRUE)
  fixed <- .regress_columns(base, p$selectors, data, contrasts, dynamic)
  out <- fixed
  blocks <- list()
  for (b in p$blocks) {
    inherited <- identical(b$formulas, p$fixed)
    X <- if (inherited) base else .matrices(design_formulas(b$formulas), data, contrasts, dynamic, TRUE)
    if (!inherited || length(p$selectors)) for (name in names(X)) {
      if (is.null(out[[name]])) out[[name]] <- X[[name]]
      else {
        old <- out[[name]]
        shared <- intersect(colnames(old), colnames(X[[name]]))
        if (length(shared) && !identical(old[, shared, drop = FALSE], X[[name]][, shared, drop = FALSE]))
          stop("Different design weights for the same coefficient in ", name)
        extra <- setdiff(colnames(X[[name]]), shared)
        if (length(extra)) out[[name]] <- cbind(old, X[[name]][, extra, drop = FALSE])
      }
    }
    for (key in names(attr(X, "multipliers")))
      attr(out, "multipliers")[[key]] <- attr(X, "multipliers")[[key]]
    cols <- columns(X)
    if (!length(cols)) stop("No random coefficients for ", b$group)
    parts <- if (isTRUE(b$independent)) as.list(cols) else list(cols)
    for (cols in parts) {
      name <- paste(c(b$group, b$id, if (isTRUE(b$independent)) cols), collapse = ":")
      blocks[[length(blocks) + 1L]] <- list(group = b$group, name = name, columns = cols)
    }
  }
  out <- .complete_matrices(plan, out, nrow(data))
  attr(out, "mixed") <- list(fixed = columns(fixed), blocks = blocks)
  out
}

# Stable IDs without constructing the Cartesian product of the levels.
.level_id <- function(data, vars) {
  missing <- setdiff(vars, names(data))
  if (length(missing)) stop("Missing grouping column: ", missing[1L])
  id <- rep.int(1L, nrow(data))
  for (v in vars) {
    x <- data[[v]]
    if (anyNA(x)) stop("Missing grouping level in ", v)
    pair <- id + (match(x, unique(x)) - 1) * max(id)
    id <- match(pair, unique(pair))
  }
  id
}

.group_columns <- function(blocks) {
  unique(unlist(lapply(blocks, function(b) strsplit(b$group, ":", fixed = TRUE)[[1L]]), use.names = FALSE))
}

# Units (e.g. participants) can be finer than the random grouping structure.
likelihood_groups <- function(formulas, data, unit = NULL) {
  p <- design_formulas(formulas)$mixed
  vars <- union(unit, .group_columns(p$blocks))
  id <- .level_id(data, vars)
  if (length(unit) == 1L && !anyDuplicated(data[[unit]][!duplicated(id)]))
    return(factor(data[[unit]], levels = unique(data[[unit]])))
  factor(id, levels = seq_len(max(id)))
}

.covariance_partition <- function(blocks, partition, constants) {
  groups <- vapply(blocks, function(b) b$group, "")
  if (length(partition) && (is.null(names(partition)) || any(!names(partition) %in% groups)))
    stop("Name covariance_blocks by grouping factor.")
  result <- list()
  for (b in blocks) {
    cols <- setdiff(b$columns, names(constants))
    parts <- partition[[b$group]]
    if (length(parts)) {
      choices <- unlist(parts, use.names = FALSE)
      if (sum(groups == b$group) != 1L || anyDuplicated(choices) || !setequal(choices, cols))
        stop("Partition all random coefficients of ", b$group, " exactly once.")
    } else parts <- list(cols)
    for (i in seq_along(parts)) {
      if (!length(parts[[i]])) next
      key <- b$name
      if (length(parts) > 1L) {
        tag <- names(parts)[i]
        key <- paste(key, if (length(tag) && nzchar(tag)) tag else i, sep = ":")
      }
      result[[length(result) + 1L]] <- list(name = key, group = b$group, columns = parts[[i]])
    }
  }
  if (anyDuplicated(unlist(lapply(result, function(b) paste(b$group, b$columns, sep = " ")), use.names = FALSE)))
    stop("Include each random coefficient once per grouping factor.")
  labels <- make.unique(vapply(result, function(b) b$name, ""))
  for (i in seq_along(result)) result[[i]]$name <- labels[i]
  result
}

# Each block selects columns of the same design. For a coefficient likelihood
# the provider applies the observation design, so the sampler needs only selectors.
.mixed_graph <- function(X, data, units, counts, target, prior, options, scale = 10,
                         constants = numeric(), partition = NULL, plan = attr(X, "formulas")) {
  layout <- attr(X, "mixed")
  keys <- setdiff(unique(unlist(lapply(X, colnames), use.names = FALSE)), names(constants))
  fixed <- intersect(keys, layout$fixed)
  blocks <- .covariance_partition(layout$blocks, partition, constants)
  grouping <- .group_columns(blocks)
  reporting <- .reporting_design(plan, names(X), data, grouping)
  data <- reporting$data
  direct <- is.null(units)
  if (direct) units <- seq_len(nrow(data))
  rows <- which(!duplicated(units))
  n <- length(rows)
  index <- match(units, units[rows])
  if (is.null(counts)) counts <- tabulate(index)
  if (!length(counts) %in% c(1L, n)) stop("Supply one observation count per likelihood group.")
  counts <- rep_len(as.integer(counts), n)
  channels <- if (direct) names(X) else keys
  if (direct) {
    weights <- do.call(cbind, unname(X))
    parameter <- rep.int(seq_along(X), vapply(X, ncol, 0L))
  }
  make_design <- function(cols) {
    if (!direct) return(rep(list(diag(length(keys))[, match(cols, keys), drop = FALSE]), n))
    # Locate the nonzero entries once for all rows of this block.
    at <- parameter + length(X) * (match(colnames(weights), cols) - 1L)
    keep <- which(!is.na(at))
    at <- at[keep]
    lapply(rows, function(r) {
      Z <- matrix(0, length(X), length(cols))
      Z[at] <- weights[r, keep]
      Z
    })
  }
  aligned <- function(x, cols, default) {
    if (is.null(x)) return(rep(default, length(cols)))
    if (length(names(x))) x <- x[cols]
    if (!length(x) %in% c(1L, length(cols)) || anyNA(x)) stop("Prior values must cover ", paste(cols, collapse = ", "))
    rep_len(as.numeric(x), length(cols))
  }
  if (length(setdiff(names(prior), c("mean", "covariance", "df", "scale"))))
    stop("Use mean, covariance, df and scale in prior.")
  V <- prior$covariance
  if (!is.finite(scale) || scale <= 0) stop("Use a positive fixed_prior_scale.")
  if (is.null(V)) V <- diag(scale^2, length(fixed))
  if (!is.null(rownames(V))) V <- V[fixed, fixed, drop = FALSE]
  mean <- if (length(fixed)) list(list(name = "mean", coefficient_names = fixed,
    design = make_design(fixed), prior_mean = aligned(prior$mean, fixed, 0), prior_covariance = V)) else list()
  groups <- unique(vapply(blocks, function(b) b$group, ""))
  levels <- lapply(stats::setNames(groups, groups), function(group) {
    vars <- strsplit(group, ":", fixed = TRUE)[[1L]]
    ids <- .level_id(data, vars)
    if (!identical(ids, ids[rows][index])) stop("Each likelihood group must identify one level of ", group)
    labels <- do.call(paste, c(as.list(data[!duplicated(ids), vars, drop = FALSE]), sep = ":"))
    list(grouping_variables = vars, level_names = make.unique(labels), membership = ids[rows])
  })
  random <- lapply(blocks, function(b) c(levels[[b$group]], list(
    name = b$name, coefficient_names = b$columns, design = make_design(b$columns),
    df = if (is.null(prior$df)) 2 else prior$df, scale = aligned(prior$scale, b$columns, 1))))
  labels <- as.character(units[rows])
  factors <- lapply(seq_len(n), function(i) list(name = labels[i],
    data_index = i, observation_count = counts[i]))
  # A matching column can move between the fixed effect and every level
  # without changing any predictor. Pass the exact selector instead of solving.
  associations <- list()
  if (length(fixed)) for (i in seq_along(blocks)) {
    b <- blocks[[i]]
    j <- match(fixed, b$columns)
    if (!anyNA(j)) associations[[length(associations) + 1L]] <- list(
      name = paste("mean", b$name, sep = "|"), fixed = 1L, term = i,
      maps = list(diag(length(b$columns))[, j, drop = FALSE]))
  }
  graph_options <- if (direct) options else list(report = list(
    designs = X, data = data, groups = index, constants = constants, options = options))
  graph_options$crossed <- TRUE
  graph <- cpp_compile_graph(list(response_names = channels, factors = factors, fixed = mean,
    random = random, associations = associations,
    design_data = data[rows, if (direct) names(data) else as.character(grouping), drop = FALSE],
    grouping_variables = as.character(grouping), target_id = target), graph_options)
  if (direct) graph <- list(graph = graph)
  else graph$observation_groups <- index
  graph$fixed_terms <- reporting$terms
  graph
}

summary.byom_model <- function(object, ...) {
  g <- object$graph
  describe <- function(b, type) data.frame(type = type, block = b$name,
    group = if (length(b$grouping_variables)) paste(b$grouping_variables, collapse = ":") else "",
    coefficients = paste(b$coefficient_names, collapse = ", "))
  do.call(rbind, c(lapply(g$fixed, describe, "fixed"), lapply(g$random, describe, "random")))
}
