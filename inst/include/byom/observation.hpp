#pragma once
#include "api.hpp"

namespace byom {

// A hidden state and a noisy predictor both belong to the complete observation.
struct ObservationRows {
    std::vector<int> offsets, observation;

    explicit ObservationRows(std::vector<int> rows)
        : offsets(std::move(rows)), observation(offsets.back()) {
        for (int t = 0; t + 1 < int(offsets.size()); ++t)
            std::fill(observation.begin() + offsets[t], observation.begin() + offsets[t+1], t);
    }
};

// 'index' identifies the original observations in this factor, in time order.
// Observation t owns parameter rows [offsets[t], offsets[t+1]). Write one log
// density per observation. If provided, fill derivatives on the same rows as
// the parameter matrix. All callbacks may run concurrently.
struct Observations {
    std::vector<std::string> parameters, outcomes;
    bool differentiable = false;
    std::function<void(const std::vector<int>& index, const std::vector<int>& offsets,
                       const Mat& parameters, double* loglik, Mat* derivatives)> evaluate;
    std::function<void(const std::vector<int>& index, const std::vector<int>& offsets,
                       const Mat& parameters, RNG&, const Simulation&, int draw)> simulate;
};
inline constexpr char observation_tag[] = "BYOM::Observations/1";
}
