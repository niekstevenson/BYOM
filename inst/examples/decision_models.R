# Do the LBA and DDM predict choices and response times better with item effects?
# Run in order with the current BYOM, rtdists, Rcpp, RcppEigen, BH and C++17.
# Run section 2 as a block. The model formulas start in section 3.
library(BYOM)

# 1. Simulate a picture identification task ----
# Each person sees each picture twice, once noisy (0) and once clear (1).
# In the linear ballistic accumulator (LBA), the faster accumulator wins.
# The two speeds come from normal distributions truncated at zero. Before
# truncation, the error mean is 1 and clarity adds 0.7 to the correct mean.
set.seed(42)
trials <- expand.grid(participant = factor(1:8), item = factor(1:10), clear = 0:1)
advantage <- 0.6 + 0.7 * trials$clear + rnorm(8, 0, 0.4)[trials$participant] +
  rnorm(10, 0, 0.6)[trials$item]
t0 <- 0.2  # nondecision time in seconds
b <- 0.6  # distance to the threshold in each LBA accumulator
simulate_lba <- function(advantage) {
  race <- function(x) rtdists::rlba_norm(
    1, A = 0, b = b, t0 = t0, mean_v = c(1, 1 + x), sd_v = 1)
  out <- vapply(advantage, race, numeric(2))
  data.frame(rt = out[1, ], correct = out[2, ] == 2)
}
trials <- cbind(trials, simulate_lba(advantage))
by_clarity <- function(data) aggregate(cbind(correct, rt) ~ clear, data, mean)
print(by_clarity(trials))

# 2. Connect choice and response time to BYOM ----
# In the drift diffusion model (DDM), evidence moves between two boundaries.
# Hitting the upper boundary gives a correct choice.
# We estimate drift in the DDM and the correct accumulator's speed advantage
# in the LBA. All other parameters are fixed. Zero means chance in both.
#
# BYOM supplies a trial index and a column of proposals. Compute the parts
# that depend on the proposal in C++ and the rest once in R.
Rcpp::cppFunction(depends = c("BYOM", "RcppEigen", "BH"), plugins = "cpp17",
  includes = "#include <byom/api.hpp>", code = '
SEXP trial_scores(std::vector<double> time, std::vector<int> correct,
                  std::vector<double> base, double distance, bool ddm) {
    auto score = [=](int i, const byom::Mat& proposals) -> byom::Vec {
        auto x = proposals.col(0).array();
        if (ddm) {
            // Change in log density from zero drift, with unit diffusion.
            double hit = correct[i] ? distance : -distance;
            return base[i] + hit * x - 0.5 * time[i] * x.square();
        }
        // A finish at time t requires speed b/t. The loser must be slower.
        double speed = distance / time[i];
        byom::Vec ll(x.size());
        for (int j = 0; j < x.size(); ++j) {
            double mu = 1 + x[j];
            double norm = R::pnorm(mu, 0, 1, true, true);
            ll[j] = base[i] + (correct[i] ?
                R::dnorm(speed, mu, 1, true) - norm :
                std::log(-std::expm1(R::pnorm(mu - speed, 0, 1, true, true) - norm)));
        }
        return ll;
    };
    return Rcpp::XPtr<byom::Likelihood>(new byom::Likelihood{score}, true,
                                        Rf_install(byom::likelihood_pointer_tag));
}')

obs <- with(trials, data.frame(.factor = seq_along(rt), .observation = 1L,
                              .response_rt = rt, .response_correct = correct))
decision_time <- trials$rt - t0

# At zero drift the two DDM boundaries have the same density.
a <- 1.2  # boundary separation, starting halfway
zero <- rtdists::ddiffusion(trials$rt, a = a, v = 0, t0 = t0, precision = 6)
ddm <- native_likelihood(
  trial_scores(decision_time, trials$correct, log(zero), a / 2, TRUE), obs)

# The error accumulator either survives to the observed time or wins.
error <- ifelse(trials$correct,
  log1p(-rtdists::plba_norm(trials$rt, 0, b, t0, 1, 1)) + log(b / decision_time^2),
  log(rtdists::dlba_norm(trials$rt, 0, b, t0, 1, 1)))
lba <- native_likelihood(
  trial_scores(decision_time, trials$correct, error, b, FALSE), obs)

# 3. Give each decision model the same two designs ----
# Each participant has a baseline and a clarity effect. In the crossed
# models, each picture also has an effect shared by everyone who sees it.
# LKJ(2) favours weaker correlations between baseline and clarity effects.
people <- lkj(eta = 2, sd = half_t(4, 0.5))
crossed <- list(participant = people, item = huang_wand(df = 4, scale = 0.5))
models <- list(
  DDM = byom_model(drift ~ clear + (1 + clear | participant),
                   trials, ddm, fixed_prior_scale = 1, covariance = people),
  DDM_crossed = byom_model(drift ~ clear + (1 + clear | participant) + (1 | item),
                           trials, ddm, fixed_prior_scale = 1, covariance = crossed),
  LBA = byom_model(advantage ~ clear + (1 + clear | participant),
                   trials, lba, fixed_prior_scale = 1, covariance = people),
  LBA_crossed = byom_model(advantage ~ clear + (1 + clear | participant) + (1 | item),
                           trials, lba, fixed_prior_scale = 1, covariance = crossed)
)
print(models$LBA_crossed)
prior <- sample_prior(models$LBA_crossed, 1000)
print(prior)

# 4. Fit four chains per model ----
# Look for overlapping traces and Rhat near 1. ESS counts effective draws.
fits <- lapply(models, sample_mcmc, iterations = 1000, rhat = 1.05, seed = 43)
fit <- fits$LBA_crossed
print(fit)
chain_summary <- function(f) {
  d <- diagnostics(f)
  c(max_rhat = max(sapply(d, function(x) max(x$rhat))),
    min_ess = min(sapply(d, function(x) min(x$bulk_ess))))
}
print(t(sapply(fits, chain_summary)))
plot_chains(fit)
plot_posterior(fit, prior = prior)

# 5. How much does clarity help? ----
# In the crossed LBA, subtract noisy from clear within each population draw.
# Compare the median and 95% credible interval with the simulated effect of 0.7.
means <- draws(fit, "mean", formula = ~ clear)$all
change <- means[, , "clear=1", ] - means[, , "clear=0", ]
print(quantile(change, c(0.025, 0.5, 0.975)))
# BF10 above one favours a model with a freely estimated effect over zero.
print(hypothesis(fit, scale = "linear", formula = ~ clear,
  fun = function(p) p["advantage[clear=1]"] - p["advantage[clear=0]"], H0 = 0))

# How much do people and pictures vary? Report the median population SD.
variance <- draws(fit, "variance", formula = ~ clear)
print(sapply(variance, function(x) apply(sqrt(x), 3, median)))

# 6. Which model predicts another trial for familiar people and pictures? ----
# Leave out one trial at a time. If Pareto k flags an unreliable estimate,
# reloo fits the model again without that trial.
scores <- lapply(fits, assess, method = "loo", reloo = TRUE)
print(scores$DDM_crossed)
plot(scores$DDM_crossed)
comparison <- compare(scores)
# Higher expected log predictive density (elpd) is better. Compare the two
# DDM rows, then the two LBA rows. How much does each gain from item effects?
print(comparison)
plot(comparison, reference = "LBA")

# Stacking combines predictions using the held-out scores. Each simulated
# experiment uses one model and one joint posterior draw for all its trials.
average <- model_average(comparison)
print(average)
simulate_task <- function(model, n_post) {
  x <- draws(model)
  lapply(seq_len(n_post), function(i) {
    v <- x[sample.int(dim(x)[1], 1), sample.int(dim(x)[2], 1), , ]
    if ("advantage" %in% dimnames(x)[[4]]) {
      outcome <- simulate_lba(v)
    } else {
      y <- rtdists::rdiffusion(length(v), a = a, v = v, t0 = t0)
      outcome <- data.frame(rt = y$rt, correct = y$response == "upper")
    }
    data.frame(clear = trials$clear, outcome)
  })
}
predicted <- predict(average, n_post = 50, fun = simulate_task, seed = 44)
print(rbind(observed = by_clarity(trials), predicted = by_clarity(predicted)))

# 7. Compare model evidence ----
# Evidence averages the likelihood over the prior. Smaller values of
# -2 log evidence are better. Reuse the estimates for Bayesian averaging.
bridges <- lapply(fits, bridge_sampling)
print(bridges$LBA_crossed)
evidence <- compare(Map(function(f, b) assess(f, method = "evidence", bridge = b),
                        fits, bridges))
print(evidence)
print(model_average(evidence, method = "bma"))

# Optional. Explore two alternative priors without fitting again ----
# A. Keep the crossed design but halve the prior SD of the clarity effect.
# byom_graph() lets us change one block of the formula model.
g <- models$LBA_crossed$graph
g$fixed[[2]]$prior_covariance <- matrix(0.5^2)
narrow <- byom_graph(g$response_names, g$factors, g$fixed, g$random,
                     data = trials, grouping = g$grouping_variables,
                     formulas = advantage ~ clear)
slope_sd <- function(p) sd(draws(p, "mean", "coefficient")[, , 2])
print(c(original = slope_sd(prior), narrower = slope_sd(sample_prior(narrow))))

# B. Focus on participants alone and choose a prior for the correlation
# between their baseline and clarity effect.
# Each row of X turns those two coefficients into the advantage on one trial.
X <- design_matrix(~ clear, trials)$matrix
print(unique(X))
designs <- parameter_designs(list(advantage = X))
custom <- covariance_model(
  list(s = half_normal(0.5, dim = 2), z = normal(0, 0.5, dim = 1)),
  function(s, z) {
    r <- tanh(z)  # maps z to a correlation between -1 and 1
    diag(s) %*% rbind(cbind(1, r), cbind(r, 1)) %*% diag(s)
  })
participant_model <- coefficient_model(designs, trials, group = "participant",
  formulas = advantage ~ clear,
  prior = list(mean = c(0, 0), covariance = diag(2)), covariance = custom)
p <- sample_prior(participant_model)
print(coefficient_draws(p)[1, 1, , ])  # one draw for all eight people
print(quantile(tanh(covariance_parameters(p)$participant$z), c(0.025, 0.975)))
