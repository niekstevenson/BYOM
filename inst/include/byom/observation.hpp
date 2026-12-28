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

// One conditional evaluation. Observation t owns rows [offsets[t], offsets[t+1]).
// index refers to the original observations. During integration, completed
// observations may be skipped. The worker slot is exclusive to this call.
struct ObservationBatch {
    int factor, worker;
    const std::vector<int>& index;
    const std::vector<int>& offsets;
    const int* finished;
};

// One observation can span several parameter rows. The position in the
// output may differ from chronological order for crossed designs.
struct ObservationStep {
    int draw, t, index, first, count, position;
    Mat& data;
    RNG& rng;
    const Simulation& output;

    double& operator[](int column) const { return output(draw, position, column); }
};

// A private sequence per batch. Only observations within a draw share history.
struct ObservationSequence {
    virtual ~ObservationSequence() = default;
    virtual void reset(Mat& data) {}
    virtual void start(const ObservationStep&) {}
    virtual void simulate(const ObservationStep&, const Mat& parameters) = 0;
    Mat* trajectory = nullptr; // optional mapped values for a single draw
};

struct Observations {
    std::vector<std::string> parameters, outcomes;
    bool differentiable = false;
    double floor = neg_inf;
    // Prepare private workspaces on the calling thread before parallel evaluation.
    std::function<void(int workers)> prepare;
    // Write one unweighted log density per observation. When requested, write
    // derivatives in the same row and column order as the parameter matrix.
    std::function<void(const ObservationBatch&, const Mat& parameters,
                       std::vector<double>& loglik, Mat* derivatives)> evaluate;
    std::function<std::unique_ptr<ObservationSequence>(int factor)> sequence;
    std::function<void(const std::vector<int>& index, const std::vector<int>& offsets,
                       const Mat& parameters, RNG&, const Simulation&, int draw)> simulate;
};
inline constexpr char observation_tag[] = "BYOM::Observations/3";
}
