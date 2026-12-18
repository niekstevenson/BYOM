library(BYOM)
d <- data.frame(participant = c("b", "a", "b", "a"), condition = c(0, 0, 1, 1))
D <- cbind(intercept = 1, slope = d$condition)
zero <- matrix(1, 4, 1, dimnames = list(NULL, "log_zero"))
model <- coefficient_model(list(location = D, zero = zero), d, "participant",
                           constants = c(log_zero = -Inf), links = "exp")
stopifnot(identical(model$graph$response_names, c("intercept", "slope")),
          identical(model$observation_groups, c(1L, 2L, 1L, 2L)),
          identical(model$graph$random[[1]]$level_names, c("b", "a")))
p <- sample_prior(model, 2, seed = 31)
p$draws$fixed[] <- c(.2, .2, -.1, -.1)
p$draws$effects[] <- 0
p$draws$covariance_coordinates[] <- c(log(.5), log(.5), log(.2), log(.2), atanh(.3), atanh(.3))
combined <- draws(p)
stopifnot(identical(dim(combined), c(1L, 2L, 4L, 2L)), all(combined[, , , 2] == 0),
          max(abs(combined[1, 1, , 1] - exp(.2 - .1 * d$condition))) < 1e-13)
mean <- draws(p, "mean")
variance <- draws(p, "variance")$participant
stopifnot(identical(dim(mean), c(1L, 2L, 3L)), all(mean[, , "zero"] == 0),
          all(variance[, , "zero"] == 0),
          max(abs(mean[1, 1, 1:2] - exp(c(.2, .1) + c(.25, .35) / 2))) < 1e-13)
M <- matrix(c(1, 1, 1, 0), 2, byrow = TRUE,
             dimnames = list(c("a", "b"), c("intercept", "intercept_group")))
grouped <- coefficient_model(list(location = D), d, "participant", mean_designs = list(intercept = M))
stopifnot(identical(grouped$graph$fixed[[1]]$coefficient_names,
                    c("intercept", "intercept_group", "slope")),
          identical(unname(grouped$graph$fixed[[1]]$design[[1]][1, ]), c(1, 0, 0)),
          identical(unname(grouped$graph$fixed[[1]]$design[[2]][1, ]), c(1, 1, 0)))
stopifnot(identical(unname(design_matrix(~ 1, d[FALSE])$matrix), matrix(1, nrow(d), 1)))
single <- coefficient_model(list(location = D, zero = zero), d,
                            constants = c(log_zero = -Inf), links = "exp")
p <- sample_prior(single, 2, seed = 31)
p$draws$fixed[] <- c(.2, .2, -.1, -.1)
stopifnot(length(single$graph$random) == 0L, length(single$graph$factors) == 1L,
          identical(draws(p, "combined", "coefficient"), draws(p, "mean", "coefficient")),
          max(abs(draws(p)[1, 1, , 1] - exp(.2 - .1 * d$condition))) < 1e-13,
          all(draws(p)[, , , 2] == 0),
          max(abs(as.numeric(coefficient_draws(p)) - as.numeric(p$draws$fixed))) < 1e-13)
# Joint designs use the order in cbind(), even with reordered contrast rows.
coding <- rbind(slow = c(1, 0), fast = c(0, 0), medium = c(0, 1))
colnames(coding) <- c("s", "m")
joint <- cbind(fast, medium, slow) ~ contrast(speed) * condition
codes <- list(speed = coding)
trials <- data.frame(condition = factor(c("A", "B", "C")))
D <- design_matrices(joint, trials, codes)
beta <- c(2, 3, 5, .1, .5, .2, .3, .4, .6)
expected <- rbind(c(2, 7, 5), c(2.1, 7.4, 5.3), c(2.5, 8.1, 5.9))
for (model in list(byom_model(joint, trials, contrasts = codes), coefficient_model(D, trials))) {
  p <- sample_prior(model, 1)
  p$draws$fixed[] <- beta
  stopifnot(max(abs(draws(p)[1, 1, , ] - expected)) < 1e-13)
}
shared <- design_matrices(cbind(left, right) ~ condition, d)
separate <- design_matrix(cbind(left, right) ~ 0 + contrast(), d)$matrix
stopifnot(identical(shared$left, shared$right),
          all(separate == diag(2)[rep(1:2, each = nrow(d)), ]))

# A linear definition inherits the shared random effects and their covariance.
definitions <- list(derive(gap ~ right - left), cbind(left, right) ~ contrast(side))
model <- coefficient_model(design_matrices(definitions, d), d, "participant")
p <- sample_prior(model, 2)
v <- drop(draws(p, "covariance", "linear")$participant)
stopifnot(max(abs(v[, "gap", "gap"] - v[, "left", "left"] -
  v[, "right", "right"] + 2 * v[, "left", "right"])) < 1e-10,
  inherits(try(design_formulas(list(left ~ 1, derive(x ~ y), derive(y ~ x))), silent = TRUE), "try-error"),
  inherits(try(design_formulas(list(cbind(left, right) ~ 1, right ~ 1)), silent = TRUE), "try-error"))

# Participant and item regressions share the intercept, but have different slopes.
d <- expand.grid(condition = factor(c("A", "B")), item = 1:2, participant = 1:3)
d$age <- d$participant - 2
d$length <- d$item + 1
f <- mixed(participant = list(v ~ condition, a ~ 1), item = v ~ length,
           fixed = list(~ ., effect(v, condition) ~ age, intercept(a) ~ age))
X <- design_matrices(f, d)
stopifnot(identical(colnames(X$v), c("v", "v_conditionB", "v_conditionB_age", "v_length")),
          all(X$v[, "v_conditionB_age"] == (d$condition == "B") * d$age),
          all(X$a[, "a_age"] == d$age))
m <- coefficient_model(X, d)
p <- sample_prior(m, 3, seed = 72)
direct <- byom_model(f, d)
stopifnot(length(m$graph$factors) == 6L, length(m$graph$shifts) == 1L,
          identical(summary(m), summary(direct)),
          max(abs(draws(p) - draws(sample_prior(direct, 3, seed = 72)))) < 1e-12,
          identical(names(draws(p, "covariance")), c("participant", "item")))
blocks <- list(participant = list(c("v", "v_conditionB"), "a"))
m <- byom_model(mixed(fixed = list(v ~ condition, a ~ 1), participant = ~ ., item = v ~ 1),
                d, covariance_blocks = blocks)
bars <- byom_model(list(v ~ condition + (1 + condition | participant) + (1 | item),
                        a ~ 1 + (1 | participant)), d)
stopifnot(length(m$graph$random) == 3L,
          identical(m$graph$random[[1]]$coefficient_names, c("v", "v_conditionB")),
          length(bars$graph$random) == 3L)
shared <- byom_model(mixed(participant = v ~ condition, item = v ~ 1), d)
stopifnot(length(shared$graph$associations) == 1L, length(shared$graph$shifts) == 1L)
nested <- coefficient_model(formulas = v ~ condition + (1 | item/participant), data = d)
stopifnot(identical(vapply(nested$graph$random, function(b) length(b$level_names), 0L), c(2L, 6L)))

# A derived quantity must include random-only slopes too.
m <- coefficient_model(formulas = mixed(fixed = list(v ~ 1, derive(b ~ 2 * v)),
                                        participant = v ~ condition), data = d)
mapped <- draws(sample_prior(m, 2))
stopifnot(max(abs(mapped[, , , "b"] - 2 * mapped[, , , "v"])) < 1e-12)
cat("coefficient-model construction, mapped reporting and linear design composition passed\n")
