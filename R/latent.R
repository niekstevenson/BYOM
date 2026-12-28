GaussianNoise <- function(column, error_sd = NULL, nodes = NULL) {
  label <- function(x) is.character(x) && length(x) == 1L && !is.na(x) && nzchar(x)
  if (!label(column)) stop("Supply the name of the measurement column.")
  if (!is.null(error_sd) && !label(error_sd) &&
      !(is.numeric(error_sd) && length(error_sd) == 1L && is.finite(error_sd) && error_sd > 0))
    stop("Supply a positive error SD or the name of its column.")
  if (is.null(nodes)) {
    # Nested open grids. Each refinement adds only the missing midpoints.
    steps <- 10L * 2^(0:9)
    u <- 1.5 * unlist(lapply(steps, function(n)
      2 * seq.int(1L, n - 1L, if (n == steps[1L]) 1L else 2L) / n - 1))
    y <- 8 * sinh(u) / sinh(1.5)
    log_weights <- log(cosh(u))
    ends <- steps - 1L
  } else {
    if (!is.numeric(nodes) || length(nodes) != 1L || !is.finite(nodes) || nodes < 2 || nodes != floor(nodes))
      stop("Supply an integer quadrature order of at least two.")
    y <- ((seq_len(nodes) - .5) / nodes * 2 - 1) * min(8, sqrt(pi * nodes))
    log_weights <- 0
    ends <- nodes
  }
  # Stretch only the tails appreciably. Include the Jacobian dx/dy in
  # the weights so the open grid integrates over the whole real line.
  power <- 14
  r <- (y / 8)^power
  stretch <- 1 - log1p(-r)
  x <- y * stretch
  log_weights <- log_weights + log(stretch + power * r / (1 - r)) - x^2 / 2
  structure(list(column = column, error = error_sd, nodes = x, ends = ends,
                 log_weights = log_weights, normalizer = log(cumsum(exp(log_weights))[ends])),
            class = "byom_measurement")
}

# Provider packages use the same latent parameter names and default links.
measurement_spec <- function(measurements, columns = character()) {
  name <- names(measurements)
  if (length(measurements) != 1L || !inherits(measurements[[1L]], "byom_measurement") ||
      is.null(name) || is.na(name) || !nzchar(name) || name != make.names(name))
    stop("Supply one named latent predictor, e.g. measurements = list(signal = GaussianNoise('EEG')).")
  m <- measurements[[1L]]
  m$name <- name
  m$columns <- c(m$column, if (is.character(m$error)) m$error)
  labels <- c(name, m$columns)
  if (name %in% columns || anyDuplicated(labels))
    stop("Use distinct names for the latent predictor, measurement and error SD.")
  pars <- c(mean = 0, sd = 0, intercept = 0, loading = 1, if (is.null(m$error)) c(error = 0))
  m$parameters <- paste0(name, ".", names(pars))
  m$defaults <- stats::setNames(pars, m$parameters)
  m$links <- stats::setNames(ifelse(names(pars) %in% c("sd", "error"), "exp", "identity"), m$parameters)
  m$sampled <- m$parameters[!names(pars) %in% c("intercept", "loading")]
  m
}

check_measurement <- function(m, data, observed = TRUE) {
  for (column in m$columns) {
    if (!observed && column == m$column) next
    x <- data[[column]]
    if (!is.numeric(x) || any(!is.finite(x))) stop("Supply finite numeric values for ", column, ".")
    if (column != m$column && any(x <= 0)) stop("Measurement SDs must be positive.")
  }
}

# Rows are origins, columns are destinations. Staying is the reference
# category in each row, so K states have K(K - 1) free logits.
hmm <- function(states, sequence = NULL, initial = NULL, transition = NULL) {
  k <- length(states)
  if (!is.character(states) || k < 2L || anyNA(states) || anyDuplicated(states) ||
      any(states != make.names(states))) stop("Supply at least two distinct state names.")
  if (!is.null(sequence) && (!inherits(sequence, "formula") || length(sequence) != 2L))
    stop("Use a one-sided sequence formula such as ~ participant + block.")
  probability <- function(p) is.numeric(p) && all(is.finite(p) & p >= 0) && abs(sum(p)-1) < 1e-10
  if (is.null(initial)) initial <- rep(1/k, k)
  if (!is.null(names(initial))) initial <- initial[states]
  if (length(initial) != k || !probability(initial)) stop("Supply initial probabilities in state order.")
  if (!is.null(transition)) {
    if (!is.matrix(transition) || !is.numeric(transition) || !identical(dim(transition), c(k,k)))
      stop("Supply a square transition matrix in state order.")
    if (!is.null(rownames(transition))) transition <- transition[states, , drop = FALSE]
    if (!is.null(colnames(transition))) transition <- transition[, states, drop = FALSE]
    if (!all(apply(transition, 1, probability))) stop("Each transition row must sum to one.")
    storage.mode(transition) <- "double"
  }
  edges <- if (is.null(transition)) unlist(lapply(states, function(from)
    paste("transition", from, setdiff(states, from), sep = ".")), use.names = FALSE) else character()
  if (anyDuplicated(edges)) stop("Choose state names that give unique transition names.")
  structure(list(states = states, sequence = all.vars(sequence), initial = as.numeric(initial),
                 transition = transition, parameters = edges), class = "byom_hmm")
}

# Expand transitions before compiling ordinary, shared or mixed regressions.
hmm_formulas <- function(formulas, hmm) {
  if (!inherits(hmm, "byom_hmm")) stop("Supply hmm(states = ...).")
  if (inherits(formulas, "formula")) formulas <- list(formulas)
  edge <- function(x) {
    if (!is.call(x)) return(x)
    if (!identical(x[[1L]], quote(transition))) return(as.call(lapply(x, edge)))
    if (length(x) != 3L) stop("Use transition(from, to) or transition() on its own.")
    key <- paste("transition", as.character(x[[2L]]), as.character(x[[3L]]), sep = ".")
    if (!key %in% hmm$parameters) stop("Unknown or fixed transition: ", deparse1(x))
    as.name(key)
  }
  expand <- function(fs) {
    out <- list()
    for (i in seq_along(fs)) {
      f <- fs[[i]]
      if (length(f) == 3L && identical(f[[2L]], quote(transition()))) {
        if (!length(hmm$parameters)) stop("The transition matrix is fixed.")
        for (p in hmm$parameters) {
          f[[2L]] <- as.name(p)
          out[[length(out)+1L]] <- f
        }
      } else {
        if (length(f) == 3L) f[[2L]] <- edge(f[[2L]])
        out[[length(out)+1L]] <- f
        if (!is.null(names(fs))) names(out)[length(out)] <- names(fs)[i]
      }
    }
    out
  }
  if (inherits(formulas, "byom_mixed")) {
    formulas[] <- lapply(formulas, expand)
    return(formulas)
  }
  expand(formulas)
}

# Sequence starts are computed on the complete, ordered history.
hmm_sequence <- function(hmm, data, group = NULL) {
  id <- .level_id(data, hmm$sequence)
  starts <- function(x) cumsum(c(TRUE, x[-1L] != x[-length(x)]))
  if (is.null(group)) return(starts(id))
  run <- stats::ave(id, group, FUN = starts)
  as.integer(interaction(group, run, drop = TRUE))
}

# The state is a categorical design variable. Compile its contrasts once.
# For each column X[r,k] = base[r] * code[k], including interactions.
.state_matrices <- function(plan, data, contrasts, dynamic, states) {
  if ("state" %in% names(data)) stop("The hidden state needs its own name. Rename the data column 'state'.")
  n <- nrow(data)
  grid <- .joint_cells(data, "state", states)
  x <- design_matrices(plan, grid, contrasts, dynamic)
  products <- attr(x, "multipliers")
  coding <- list()
  for (p in names(x)) {
    z <- x[[p]]
    base <- z[seq_len(n), , drop = FALSE]
    if ("state" %in% plan$predictors[[p]]) for (j in seq_len(ncol(z))) {
      a <- matrix(z[,j], n)
      if (!any(a != 0)) next
      pivot <- which.max(abs(a))
      values <- a[1L + (pivot - 1L) %% n, ]
      ref <- which.max(abs(values))
      w <- values / values[ref]
      if (all(w == 1)) next
      base[,j] <- a[,ref]
      if (max(abs(a - tcrossprod(base[,j], w))) > 1e-10 * max(abs(values)))
        stop("Use state as a factor in main effects or interactions.")
      name <- colnames(z)[j]
      key <- paste0(".state.", name)
      if (length(coding[[key]]) && !isTRUE(all.equal(w, coding[[key]])))
        stop("Inconsistent state contrasts for ", name)
      coding[[key]] <- w
      products[[name]] <- union(products[[name]], key)
    }
    x[[p]] <- base
  }
  if (!length(coding)) return(x)
  attr(products, "states") <- do.call(cbind, coding)
  attr(x, "multipliers") <- products
  x
}

check_latent <- function(plan, m = NULL, hmm = NULL) {
  if (!is.null(hmm) && "state" %in% c(m$name, m$columns))
    stop("Reserve state for the hidden process.")
  vars <- unlist(plan$predictors, use.names = FALSE)
  if (!is.null(m) && (m$column %in% vars || !m$name %in% vars))
    stop("Use the latent predictor in the formula in place of its recording.")
  if (!is.null(hmm) && !"state" %in% vars)
    stop("Include state in an observation parameter formula.")
  parents <- c(m$parameters, hmm$parameters)
  if (any(c(m$name, if (!is.null(hmm)) "state") %in% unlist(plan$predictors[parents])))
    stop("Measurement and transition parameters must depend on observed predictors.")
}

# A provider sees each observation once, even when its parameters occupy
# several rows. Keep original observation indices when grouping for sampling.
observation_model <- function(formulas, data, likelihood, observation = NULL, group = NULL,
                              measurements = NULL, hmm = NULL, contrasts = list(),
                              links = character(), offset = 0, multiplier = 1, constants = numeric(),
                              prior = list(), covariance = NULL, covariance_blocks = NULL,
                              target_id = "", post_transform = NULL) {
  data <- as.data.frame(data)
  if (is.null(observation)) observation <- seq_len(nrow(data))
  if (!nrow(data) || length(observation) != nrow(data) || anyNA(observation))
    stop("Supply an observation identifier for every parameter row.")
  id <- match(observation, unique(observation))
  if (is.unsorted(id)) stop("Keep all rows of an observation together.")
  first <- which(!duplicated(id))
  obs <- data[first,,drop = FALSE]
  if (!is.function(likelihood)) stop("Supply a function of the observations returning a native observation provider.")
  if (!is.null(hmm)) formulas <- hmm_formulas(formulas, hmm)
  m <- if (!is.null(measurements)) measurement_spec(measurements, names(data))
  if (!is.null(m)) check_measurement(m, data)
  plan <- design_formulas(formulas)
  check_latent(plan, m, hmm)
  extras <- c(m$parameters, hmm$parameters)
  missing <- setdiff(extras, plan$outputs)
  defaults <- intersect(missing, setdiff(m$parameters, m$sampled))
  constants <- c(constants, m$defaults[setdiff(defaults, names(constants))])
  for (p in missing) {
    f <- stats::reformulate("1", p, env = baseenv())
    plan$regressions[[p]] <- f
    plan$outputs <- c(plan$outputs, p)
    if (length(plan$mixed)) plan$mixed$fixed <- c(plan$mixed$fixed, list(f))
  }
  # A common link or scale applies to the observation model. The signal
  # and transition channels have their own units.
  if (length(extras)) {
    response <- setdiff(plan$outputs, extras)
    response_values <- function(x) {
      if (!length(x) || !is.null(names(x))) return(x)
      if (!length(x) %in% c(1L, length(response))) stop("Supply one value per observation parameter.")
      stats::setNames(rep_len(x, length(response)), response)
    }
    links <- response_values(links)
    offset <- response_values(offset)
    multiplier <- response_values(multiplier)
  }
  if (!is.null(m)) links <- c(links, m$links[setdiff(m$parameters, names(links))])
  if (is.null(group)) group <- character()
  units <- likelihood_groups(plan, data, group)
  if (any(units != units[first][id])) stop("A likelihood group splits an observation.")
  if (!is.null(hmm)) {
    grouping <- .group_columns(plan$mixed$blocks)
    if (!length(group) && length(grouping) > 1L && !length(hmm$sequence))
      stop("Specify the sequence grouping for a crossed model.")
    boundary <- if (length(group)) .level_id(obs, group) else if (length(grouping) == 1L) units[first]
    sequence <- hmm_sequence(hmm, obs, boundary)
    if (any(units[first] != units[first][match(sequence, sequence)]))
      stop("A likelihood group splits a hidden state sequence. Include the group in sequence.")
  }
  design <- design_matrices(plan, data, contrasts, m$name, hmm$states)
  if (!is.null(hmm) && !length(attr(attr(design, "multipliers"), "states")))
    stop("No observation parameters vary with state.")
  parents <- extras
  for (p in rev(names(plan$derived)))
    if (p %in% parents) parents <- union(parents, all.vars(plan$derived[[p]]$expr))
  for (p in parents) {
    X <- design[[p]]
    if (any(X != X[first,,drop = FALSE][id,,drop = FALSE]))
      stop(p, " must be constant within each observation.")
  }
  for (name in c(m$columns, hmm$sequence))
    if (!identical(as.vector(data[[name]]), as.vector(obs[[name]][id]))) stop(name, " must be constant within each observation.")
  # Use ordinary state-conditioned reporting rows, with one coefficient
  # hierarchy per sampling unit. A grouping column alone adds no deviations.
  k <- max(1L, length(hmm$states))
  index <- rep(seq_len(nrow(data)), each = k)
  report <- if (is.null(hmm)) data else data[index,,drop = FALSE]
  if (!is.null(hmm)) report$state <- factor(rep_len(hmm$states, length(index)), levels = hmm$states)
  X <- if (is.null(hmm)) design else design_matrices(plan, report, contrasts, m$name)
  if (!length(plan$mixed)) attr(X, "mixed") <- list(fixed = unique(unlist(lapply(X, colnames))), blocks = list())
  if (nzchar(target_id)) target_id <- rlang::hash(list(
    target_id, m, hmm, data, id, design[names(design)], attr(design, "multipliers"),
    constants, links, offset, multiplier, post_transform, plan$derived))
  model <- coefficient_model(X, report, units[index], prior = prior, formulas = plan,
    constants = constants, links = links, offset = offset, multiplier = multiplier,
    covariance = covariance, covariance_blocks = covariance_blocks, target_id = target_id,
    observation_count = tabulate(units[first]), mapping = if (!is.null(m)) .observation_mapping,
    post_transform = post_transform)
  # The native operation uses a single parameter order for inputs and outputs.
  if (!is.null(post_transform))
    post_transform <- post_transform[colnames(post_transform), , drop = FALSE]
  groups <- unname(split(seq_len(nrow(data)), units))
  blocks <- unname(split(seq_len(nrow(obs)), units[first]))
  obs$.id <- seq_len(nrow(obs))
  obs$.factor <- as.integer(units[first])
  obs$.observation <- stats::ave(id[first], units[first], FUN = seq_along)
  if (!is.null(hmm)) attr(obs, "sequence") <- sequence
  spec <- list(coefficients = model$graph$response_names, constants = constants, measurement = m,
               hmm = hmm, links = model$reports[[1L]]$parameter_links,
               derived = plan$derived, post = post_transform, multipliers = attr(design, "multipliers"))
  subset <- function(x, r) lapply(x, function(a) a[r,,drop = FALSE])
  specs <- Map(function(r, i) list(rows = r, index = i, designs = subset(design, r),
    sequence = if (!is.null(hmm)) sequence[i], offsets = c(0L, cumsum(tabulate(match(id[r],i))))), groups, blocks)
  if (!is.null(m)) {
    report_spec <- spec
    report_spec[c("hmm", "multipliers")] <- list(NULL, attr(X, "multipliers"))
    reports <- lapply(specs, function(s) {
      rows <- rep((s$rows-1L)*k, each = k) + seq_len(k)
      list(rows = rows, index = id[index[rows]], designs = subset(X, rows),
           offsets = seq.int(0L, length(rows), by = 1L))
    })
    model$reports[[1L]]$mapping <- .observation_mapping(report_spec, reports, obs)
  }
  build <- .observation_factory(likelihood, spec, specs, obs, model$reports[[1L]]$mapping)
  model$likelihoods <- list(build())
  if (isTRUE(attr(model$likelihoods[[1L]]$pointer, "simulator"))) model$simulator <- .observation_simulator(build)
  model
}

.observation_simulator <- function(build) {
  force(build)
  function() build(simulate = TRUE)
}

.observation_mapping <- function(spec, reports, obs) {
  force(spec); force(reports); force(obs)
  function(population = FALSE, data = obs) {
    if (population) return(NULL)
    cpp_observations(spec, reports, data, NULL, "mapping")
  }
}

.observation_factory <- function(likelihood, spec, specs, obs, mapping) {
  force(likelihood); force(spec); force(specs); force(obs); force(mapping)
  rebuild <- function(simulated = NULL, mapped = FALSE, simulate = FALSE) {
    data <- obs
    if (!is.null(simulated)) {
      cols <- setdiff(names(simulated), c(".data_index", ".factor", ".observation"))
      data[unlist(lapply(specs, `[[`, "index")), cols] <- simulated[cols]
    }
    pointer <- cpp_observations(spec, specs, data, likelihood(data), if (simulate) "simulate" else "likelihood")
    if (simulate) return(pointer)
    for (key in c(attr(pointer, "outcomes"), spec$measurement$column))
      data[[paste0(".response_", key)]] <- data[[key]]
    provider <- native_likelihood(pointer, data, rebuild)
    if (mapped && !is.null(mapping)) provider$mapping <- function(population) mapping(population, data)
    provider
  }
  rebuild
}

state_probabilities <- function(x) {
  if (!inherits(x, "byom_fit") || length(x$likelihoods) != 1L)
    stop("Supply a fitted model with one hidden process.")
  provider <- .live_likelihood(x$likelihoods[[1L]])
  result <- cpp_state_probabilities(x$model, x$draws, provider$pointer)
  names(result) <- vapply(x$model$factors, `[[`, "", "name")
  result[lengths(result) > 0L]
}
