#pragma once
#include "core.hpp"
#include "design.hpp"
#include "mapping.hpp"
#include "model.hpp"
#include "parameters.hpp"
#include "prior.hpp"
#include <cstddef>

// A provider exposes an owning external pointer to byom::Likelihood in its R
// adapter. The callback receives a zero-based data index and candidate rows.
// Captured prepared data live as long as the callback. Optional prepare(cores)
// runs once before sampling; it can allocate private worker scratch on the main
// thread. evaluate receives a complete same-factor batch and can parallelize its
// rows using parallel.hpp. Worker code must not call R or share mutable scratch.
// evaluate_worker optionally evaluates a batch using one prepared worker's
// scratch. BYOM uses it to evaluate independent factors together.
// gradient(data_index, rows, worker, derivatives) optionally returns the same
// log likelihoods and fills a pre-sized matrix with their partial derivatives
// with respect to each input row. Use the same worker isolation as evaluate_worker.
// pointwise optionally returns candidate rows by compact observations, before
// multiplicity weights. Assessment metadata map original observations to these
// columns. It uses worker-local scratch and is never called by ordinary sampling.
// propose optionally scores candidates with access to the current inputs.
// Providers return the same scores as evaluate. The worker is -1 for a full
// batch. Otherwise only the supplied worker's workspace is available.
// See examples/custom_likelihood.cpp.

namespace byom {
inline constexpr char likelihood_pointer_tag[] = "BYOM::Likelihood/6";
inline constexpr char simulator_pointer_tag[] = "BYOM::Simulator/2";

// A factor writes its observations directly into the replicated datasets.
// Index draws, observations and outcome columns from zero.
struct Simulation {
    int observations;
    const std::vector<double*>& columns;
    std::ptrdiff_t offset, stride;
    int factors = 1;

    double& operator()(int draw, int observation = 0, int outcome = 0) const {
        return columns[outcome][offset + draw * stride + observation];
    }
};

// Same data index and parameter rows as Likelihood. Use the supplied RNG and
// keep trial history local to each draw. Different factors can run concurrently.
struct Simulator {
    std::vector<std::string> outcomes;
    std::function<void(int, const Mat&, RNG&, const Simulation&)> simulate;
    // Optional original observation counts by data index for compressed data.
    std::vector<int> observations;
    // Consecutive factors with the same sequence ID share one callback.
    // Inputs are stacked by factor, with a full batch of draws per factor.
    std::vector<int> sequence;
};
}
