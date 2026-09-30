#include "r_api.hpp"
#include <byom/kernels.hpp>

// [[Rcpp::export]]
Rcpp::NumericVector cpp_new_effects(Rcpp::List graph, Rcpp::NumericVector covariance,
                                   double seed) {
    auto model = byom_r::model_value(graph);
    Rcpp::IntegerVector shape = covariance.attr("dim");
    if (shape.size() != 3 || shape[0] < 1 || shape[1] < 1 ||
        shape[2] != model.covariance_dimension)
        Rcpp::stop("covariance draws must match the compiled model");
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        Rcpp::stop("seed must be a nonnegative exactly represented integer");
    const int chains = shape[0], iterations = shape[1];
    const R_xlen_t stride = R_xlen_t(chains) * iterations;
    Rcpp::NumericVector out(stride * model.effect_dimension);
    byom::RNG rng(static_cast<std::uint64_t>(seed));
    for (int n = 0; n < iterations; ++n) {
        if (n % 64 == 0) Rcpp::checkUserInterrupt();
        for (int c = 0; c < chains; ++c) {
            const R_xlen_t draw = c + R_xlen_t(chains) * n;
            for (const auto& term : model.terms) {
                byom::Vec packed(term.covariance_dimension());
                for (int j = 0; j < packed.size(); ++j)
                    packed[j] = covariance[draw + stride * (term.covariance_offset + j)];
                byom::Mat factor = byom::unpack_covariance(packed, term.dimension());
                for (int g = 0; g < term.levels(); ++g) {
                    byom::Vec value = factor * byom::normal_vector(rng, term.dimension());
                    for (int j = 0; j < value.size(); ++j)
                        out[draw + stride * (term.effect_offset + g * term.dimension() + j)] = value[j];
                }
            }
        }
    }
    out.attr("dim") = Rcpp::IntegerVector::create(chains, iterations, model.effect_dimension);
    out.attr("dimnames") = Rcpp::List::create(R_NilValue, R_NilValue, byom_r::effect_names(model));
    return out;
}
