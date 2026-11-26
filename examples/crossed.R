library(BYOM)
Rcpp::sourceCpp(system.file("examples", "normal_likelihood.cpp", package = "BYOM"), echo = FALSE)

set.seed(42)
data <- expand.grid(participant = factor(seq_len(6)), item = factor(seq_len(4)))
y <- 0.5 + rnorm(6, 0, 0.7)[data$participant] +
  rnorm(4, 0, 0.4)[data$item] + rnorm(nrow(data), 0, 0.3)
model <- byom_model(location ~ 1 + (1 | participant) + (1 | item), data,
                    normal_likelihood(y, 0.3), fixed_prior_scale = 2,
                    target_id = "crossed-normal-example-v1")
fit <- sample_mcmc(model, 1000, warmup = 500, seed = 43)
print(fit)
summaries <- diagnostics(fit)
for (family in names(summaries)) {
  result <- summaries[[family]]
  cat(family, ": min ESS =", round(min(result$bulk_ess), 1),
      "; max Rhat =", round(max(result$rhat), 3), "\n")
}
