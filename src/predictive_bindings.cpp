#include "r_api.hpp"
#include <byom/kernels.hpp>

// [[Rcpp::export]]
Rcpp::NumericVector cpp_new_effects(Rcpp::List graph, Rcpp::NumericVector covariance,
                                   Rcpp::Nullable<Rcpp::NumericVector> effects,
                                   Rcpp::IntegerVector selected, double seed) {
    auto model = byom_r::model_value(graph);
    Rcpp::IntegerVector shape = covariance.attr("dim");
    if (shape.size() != 3 || shape[0] < 1 || shape[1] < 1 ||
        shape[2] != model.covariance_dimension)
        Rcpp::stop("covariance draws must match the compiled model");
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        Rcpp::stop("seed must be a nonnegative exactly represented integer");
    const int chains = shape[0], iterations = shape[1];
    const R_xlen_t stride = R_xlen_t(chains) * iterations;
    std::vector<bool> regenerate(model.terms.size(), false);
    for (int t : selected) {
        if (t < 1 || t > int(model.terms.size())) Rcpp::stop("Unknown random term");
        regenerate[t - 1] = true;
    }
    Rcpp::NumericVector out;
    if (std::all_of(regenerate.begin(), regenerate.end(), [](bool value) { return value; })) {
        out = Rcpp::NumericVector(stride * model.effect_dimension);
    } else {
        if (effects.isNull()) Rcpp::stop("Retaining groups requires their fitted effect draws");
        Rcpp::NumericVector original(effects);
        Rcpp::IntegerVector dimensions = original.attr("dim");
        if (dimensions.size() != 3 || dimensions[0] != chains || dimensions[1] != iterations ||
            dimensions[2] != model.effect_dimension)
            Rcpp::stop("Retaining groups requires their fitted effect draws");
        out = Rcpp::clone(original);
    }
    const auto random_seed = static_cast<std::uint64_t>(seed);
    for (int t = 0; t < int(model.terms.size()); ++t) if (regenerate[t]) {
        const auto& term = model.terms[t];
        // A term's stream does not depend on which other groups are selected.
        std::seed_seq sequence{uint32_t(random_seed), uint32_t(random_seed >> 32), uint32_t(t)};
        byom::RNG rng(sequence);
        byom::Vec packed(term.covariance_dimension());
        for (int n = 0; n < iterations; ++n) {
            if (n % 64 == 0) Rcpp::checkUserInterrupt();
            for (int c = 0; c < chains; ++c) {
                const R_xlen_t draw = c + R_xlen_t(chains) * n;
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
