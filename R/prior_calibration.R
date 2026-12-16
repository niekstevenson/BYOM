# Elicit two summaries per effect. A normal equivalent also gives starting
# values for the nonlinear solve, in the units used by the researcher.
.prior_target <- function(x) {
  if (!is.numeric(x) || length(x) != 2L || any(!is.finite(x)) || is.null(names(x)))
    stop("Supply mean and sd or two quantiles, e.g. c(q05 = .2, q95 = .4)")
  if (setequal(names(x), c("mean", "sd"))) {
    if (x["sd"] <= 0) stop("Prior SD must be positive")
    return(list(mean = unname(x["mean"]), sd = unname(x["sd"]), values = x[c("mean","sd")]))
  }
  if (!all(grepl("^q[0-9]{1,2}([.][0-9]+)?$", names(x))))
    stop("Specify quantiles as percentiles, e.g. q05 and q95")
  p <- as.numeric(substring(names(x), 2L)) / 100
  z <- stats::qnorm(p)
  sd <- diff(unname(x)) / diff(z)
  if (any(!is.finite(z)) || !is.finite(sd) || sd <= 0)
    stop("Supply two distinct, increasing quantiles strictly between the 0th and 100th percentiles")
  list(mean = unname(x[1L]) - sd * z[1L], sd = sd, values = x, p = p, z = z)
}

.link_moments <- function(mu, V, link) {
  if (link == 1L) {
    m <- exp(mu + diag(V) / 2)
    return(list(mean = m, cov = tcrossprod(m) * expm1(V)))
  }
  cpp_probit_moments(mu, V)
}

.calibrate_prior <- function(plan, spec, mu, V, requested) {
  W <- plan$W
  B <- plan$B
  keys <- rownames(W)
  d <- length(keys)
  spec <- spec[keys[keys %in% names(spec)]]
  indices <- match(names(spec), keys)
  targets <- lapply(spec, .prior_target)
  raw <- vapply(spec, inherits, TRUE, "byom_coefficient")
  if (any(plan$direct[indices] & !raw)) stop("Use coefficient() for direct regression coefficients")
  idx <- plan$columns
  for (j in indices[raw]) {
    candidates <- which(abs(B[j, ]) > 1e-12)
    if (length(candidates) != 1L)
      stop(keys[j], " involves several coefficients. Specify it in parameter units.")
    B[j, ] <- 0
    B[j, candidates] <- 1
    plan$labels[j] <- plan$names[candidates]
  }
  attr(spec, "labels") <- unname(plan$labels[indices])
  offset <- plan$X[, 1L]
  link <- plan$link$link
  b <- plan$link$multiplier
  a <- plan$link$offset
  natural <- indices[!raw]
  if (length(natural) && (!b || any(!is.finite(offset))))
    stop("The requested effect needs a nonconstant link and finite offsets")
  means <- vapply(targets, `[[`, 0, "mean")
  sds <- vapply(targets, `[[`, 0, "sd")
  if (link == 0L && length(natural)) {
    shift <- drop(W[natural, , drop = FALSE] %*% (a + b * offset))
    means[!raw] <- (means[!raw] - shift) / b
    sds[!raw] <- sds[!raw] / abs(b)
  }
  # A one-coefficient identity-link contrast is a coefficient edit too.
  selected <- B[indices, , drop = FALSE]
  if ((all(raw) || link == 0L) && all(rowSums(selected != 0) == 1L)) {
    columns <- idx[max.col(abs(selected), ties.method = "first")]
    weight <- rowSums(selected)
    mu[columns] <- means / weight
    # Rescale both axes, including covariances with other model parameters.
    ratio <- (sds / abs(weight)) / sqrt(V[cbind(columns, columns)])
    V[columns, ] <- V[columns, , drop = FALSE] * ratio
    V[, columns] <- sweep(V[, columns, drop = FALSE], 2L, ratio, "*")
    return(list(mean = mu, cov = V, spec = spec))
  }
  A <- solve(B)
  m <- drop(B %*% mu[idx])
  covariance <- B %*% V[idx, idx, drop = FALSE] %*% t(B)
  s <- sqrt(diag(covariance))
  # Standardize each contrast, decorrelating only those elicited together.
  standardize <- diag(1 / s, d)
  joint <- which(keys %in% requested)
  if (length(joint) > 1L)
    standardize[joint, joint] <- solve(t(chol(covariance[joint, joint])))
  old_mean <- m
  linear <- raw | link == 0L
  m[indices[linear]] <- means[linear]
  s[indices[linear]] <- sds[linear]
  if (link != 0L) {
    X <- plan$X[, -1L, drop = FALSE] %*% A
    root <- standardize %*% t(chol(covariance))
    fun <- switch(link, exp, stats::pnorm, stats::plogis)
    inverse <- switch(link, log, stats::qnorm, stats::qlogis)
    bounded <- link != 1L
    inside <- function(y) all(is.finite(y) & y > 0 & (!bounded | y < 1))
    # Linearize at the requested average, then solve for the actual
    # moments after transforming each cell and averaging over conditions.
    center <- if ("average" %in% names(spec)) {
      target <- targets$average
      y <- (target$values - a) / b
      if (length(target$p)) {
        if (!inside(y)) stop("Quantiles must be inside the parameter's range")
        fun(mean(inverse(y)))
      } else unname(y[1L])
    } else fun(mean(offset + X %*% m))
    if (!inside(center)) stop("The prior average lies outside the parameter's range")
    eta <- inverse(center)
    slope <- b * switch(link, center, stats::dnorm(eta), center * (1 - center))
    for (j in natural) {
      target <- targets[[keys[j]]]
      m[j] <- if (keys[j] == "average") eta - sum(W[j, ] * offset) else
        target$mean / slope - sum(W[j, ] * offset)
      s[j] <- target$sd / abs(slope)
    }
    # All rows with the same predictor share one transformed random value.
    cells <- asplit(unname(cbind(offset, X)), 1L)
    if (anyDuplicated(cells)) {
      group <- match(cells, unique(cells))
      keep <- !duplicated(group)
      W <- t(rowsum(t(W), group, reorder = FALSE))
      X <- X[keep, , drop = FALSE]
      offset <- offset[keep]
    }
    if (nrow(X) == 1L && d == 1L && length(targets[[1L]]$p)) {
      target <- targets[[1L]]
      y <- (target$values - a) / b
      if (!inside(y)) stop("Quantiles must be inside the parameter's range")
      q <- inverse(y)
      s[1] <- abs(diff(q) / diff(target$z))
      m[1] <- q[1L] - sign(b) * s[1L] * target$z[1L] - offset
    } else if (nrow(X) == 1L && d == 1L && link == 1L) {
      s[1] <- sqrt(log1p(s[1]^2))
      m[1] <- m[1] - s[1]^2 / 2
    } else {
      summaries <- targets[keys[natural]]
      quantiles <- vapply(summaries, function(t) length(t$p) > 0L, TRUE)
      T <- W[natural, , drop = FALSE]
      # Bound temporary storage for continuous covariates. Use common
      # normal points throughout calibration so the objective is deterministic.
      simulation <- link == 3L || nrow(X) > 512L
      if (any(quantiles) || simulation) {
        z <- matrix(stats::qnorm(qrng::sobol(8191L, d, skip = 1L)), ncol = d)
        batches <- split(seq_len(nrow(X)), (seq_len(nrow(X)) - 1L) %/% 128L)
      }
      residual <- function(theta) {
        m[natural] <- theta[seq_along(natural)]
        s[natural] <- exp(theta[-seq_along(natural)])
        M <- drop(X %*% m) + offset
        L <- sweep(X, 2L, s, "*")
        L <- L %*% root
        if (any(quantiles) || simulation) {
          samples <- matrix(0, nrow(z), nrow(T))
          for (batch in batches) {
            eta <- sweep(tcrossprod(z, L[batch, , drop = FALSE]), 2L, M[batch], "+")
            samples <- samples + tcrossprod(a + b * fun(eta), T[, batch, drop = FALSE])
          }
        }
        if (any(!quantiles) && !simulation) {
          moments <- .link_moments(M, tcrossprod(L), link)
          means <- drop(T %*% (a + b * moments$mean))
          sds <- abs(b) * sqrt(pmax(0, rowSums((T %*% moments$cov) * T)))
        }
        as.vector(vapply(seq_along(summaries), function(i) {
          target <- summaries[[i]]
          value <- if (quantiles[i]) stats::quantile(samples[,i], target$p, names = FALSE) else
            if (simulation) c(mean(samples[,i]), stats::sd(samples[,i])) else c(means[i], sds[i])
          (value - target$values) / target$sd
        }, numeric(2)))
      }
      fit <- nleqslv::nleqslv(c(m[natural], log(s[natural])), residual, method = "Newton",
        control = list(ftol = 1e-9, stepmax = 2))
      if (max(abs(fit$fvec)) > 1e-6) {
        other <- setdiff(keys, names(spec))
        stop("Could not match the prior for ", paste(keys[natural], collapse = ", "),
             if (length(other)) paste0(". Also specify ", paste(other, collapse = ", ")),
             ". Check the link bounds and the requested spread.")
      }
      m[natural] <- fit$x[seq_along(natural)]
      s[natural] <- exp(fit$x[-seq_along(natural)])
    }
  }
  # Apply the change to both axes, including any cross-parameter covariances.
  transform <- A %*% (s * standardize) %*% B
  V[idx, ] <- transform %*% V[idx, , drop = FALSE]
  V[, idx] <- tcrossprod(V[, idx, drop = FALSE], transform)
  mu[idx] <- mu[idx] + drop(A %*% (m - old_mean))
  list(mean = mu, cov = V, spec = spec)
}
