#include "r_api.hpp"
#include <byom/bridge.hpp>

using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::List cpp_bridge(Rcpp::List graph, Rcpp::List providers, Rcpp::List draws,
                      double cores, double repetitions, double seed, std::string method) {
    const auto start = std::chrono::steady_clock::now();
    auto model = byom_r::model_value(graph);
    auto positive_integer = [](double value) {
        return std::isfinite(value) && value >= 1 && value <= std::numeric_limits<int>::max() &&
               value == std::floor(value);
    };
    if (!positive_integer(cores) || !positive_integer(repetitions))
        stop("cores and repetitions must be positive integers");
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        stop("seed must be a nonnegative exactly represented integer");
    NumericVector fixed = draws["fixed"];
    IntegerVector dim = fixed.attr("dim");
    if (dim.size() != 3 || dim[0] < 1 || dim[1] < 8)
        stop("bridge sampling requires complete posterior arrays and at least eight draws per chain");
    const int chains = dim[0], iterations = dim[1], n = chains * iterations;
    byom::Mat packed(n, model.fixed_dimension + model.effect_dimension + model.covariance_dimension);
    const char* fields[] = {"fixed", "effects", "covariance"};
    const int widths[] = {model.fixed_dimension, model.effect_dimension, model.covariance_dimension};
    int offset = 0;
    for (int k = 0; k < 3; ++k) {
        NumericVector values = draws[fields[k]];
        IntegerVector shape = values.attr("dim");
        if (shape.size() != 3 || shape[0] != chains || shape[1] != iterations || shape[2] != widths[k])
            stop("joint draw arrays do not match the model and chain dimensions");
        for (int j = 0; j < widths[k]; ++j)
            for (int c = 0; c < chains; ++c)
                for (int t = 0; t < iterations; ++t)
                    packed(c * iterations + t, offset + j) = values[c + R_xlen_t(chains) * (t + R_xlen_t(iterations) * j)];
        offset += widths[k];
    }
    NumericVector logs = draws["log_likelihood"];
    IntegerVector shape = logs.attr("dim");
    if (shape.size() != 3 || shape[0] != chains || shape[1] != iterations || shape[2] != model.factor_count())
        stop("posterior likelihood cache does not match the model and draws");
    byom::Mat cached(n, model.factor_count());
    for (int f = 0; f < model.factor_count(); ++f)
        for (int c = 0; c < chains; ++c)
            for (int t = 0; t < iterations; ++t)
                cached(c * iterations + t, f) = logs[c + R_xlen_t(chains) * (t + R_xlen_t(iterations) * f)];
    const auto mode = method == "warp" ? byom::BridgeMethod::Warp :
                      method == "annealed" ? byom::BridgeMethod::Annealed : byom::BridgeMethod::Auto;
    auto result = byom::warp_bridge(model, byom_r::likelihood_values(model, providers), packed, cached,
        chains, iterations, {int(cores), int(repetitions), uint64_t(seed), mode}, [] { checkUserInterrupt(); });
    NumericVector logml(repetitions), mcse(repetitions), ess(repetitions), proposal_ess(repetitions), overlap(repetitions);
    IntegerVector niter(repetitions);
    LogicalVector converged(repetitions);
    for (int i = 0; i < repetitions; ++i) {
        const auto& x = result.estimates[i];
        logml[i] = x.logml; mcse[i] = x.mcse; ess[i] = x.posterior_ess;
        proposal_ess[i] = x.proposal_ess; overlap[i] = x.overlap;
        niter[i] = x.iterations; converged[i] = x.converged;
    }
    return List::create(_["logml"] = logml, _["mcse"] = mcse, _["converged"] = converged,
        _["posterior_ess"] = ess, _["proposal_ess"] = proposal_ess, _["overlap"] = overlap,
        _["iterations"] = niter, _["dimension"] = result.dimension, _["shrinkage"] = result.shrinkage,
        _["representation"] = result.representation,
        _["selection_scores"] = NumericVector::create(_["conditional"] = result.selection_scores[0],
                                                       _["collapsed"] = result.selection_scores[1]),
        _["fitting_draws"] = result.fitting_draws, _["evaluation_draws"] = result.evaluation_draws,
        _["cost"] = byom_r::cost_list(result.cost),
        _["seconds"] = NumericVector::create(_["warp"] = result.fit_seconds,
            _["evaluation"] = result.evaluation_seconds, _["solve"] = result.solve_seconds),
        _["wall_seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}
