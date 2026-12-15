#pragma once
#include <Rcpp.h>
#include <byom/model.hpp>

// Shared conversions for the thin R interfaces. Numerical work stays in the core.
namespace byom_r {
inline uint64_t checked_seed(double seed) {
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        Rcpp::stop("seed must be a nonnegative exactly represented integer");
    return uint64_t(seed);
}

byom::Mat matrix(SEXP);
byom::Vec vector(SEXP);
byom::DataFrame data_frame(SEXP);
Rcpp::List model_list(const byom::Model&);
void parameter_options(byom::Model&, const Rcpp::List&);
enum class ModelUse { Sampling, Reporting, Coefficients, Prior };
byom::Model model_value(const Rcpp::List&, ModelUse use = ModelUse::Sampling);
std::vector<std::string> fixed_names(const byom::Model&);
std::vector<std::string> effect_names(const byom::Model&);
std::vector<std::string> covariance_names(const byom::Model&);
std::vector<byom::Likelihood> likelihood_values(const byom::Model&, const Rcpp::List&);
Rcpp::List cost_list(const byom::Cost&);
}
