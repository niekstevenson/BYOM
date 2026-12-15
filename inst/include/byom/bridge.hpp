#pragma once
#include "model.hpp"

namespace byom {
enum class BridgeMethod { Auto, Warp, Annealed };
struct BridgeOptions {
    int cores = 1, repetitions = 1;
    uint64_t seed = 20261006;
    BridgeMethod method = BridgeMethod::Auto;
};
struct BridgeEstimate {
    double logml = std::numeric_limits<double>::quiet_NaN(), mcse = std::numeric_limits<double>::infinity();
    double posterior_ess = 0, proposal_ess = 0, overlap = 0;
    int iterations = 0;
    bool converged = false;
};
struct BridgeResult {
    std::vector<BridgeEstimate> estimates;
    std::string representation;
    Vec selection_scores;
    Cost cost;
    int dimension = 0, fitting_draws = 0, evaluation_draws = 0;
    double shrinkage = 0, fit_seconds = 0, evaluation_seconds = 0, solve_seconds = 0;
};

// Joint rows are chain-major, with columns [fixed, effects, covariance].
// Cached likelihood columns are the exact factors for these joint draws.
BridgeResult warp_bridge(const Model&, std::vector<Likelihood>, const Mat& samples,
                         const Mat& log_likelihood, int chains, int iterations,
                         const BridgeOptions&, const std::function<void()>& interrupt = {});
} // namespace byom
