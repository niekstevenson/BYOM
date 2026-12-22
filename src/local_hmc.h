#pragma once
#include <byom/sampler.hpp>

namespace byom {
Mat population_offset(const Model&, const Mat& fixed, int term, int level);
ResidualForce fit_residual_force(const Mat& centered, const Vec& center, Vec residual);
Vec local_hmc_training_gain(Scorer&, const MapTraining&, int cores);
void local_hmc_sweep(const Model&, State&, std::vector<RNG>&, LevelExecutor&, const LocalHMCTuning&,
                     int cores, Stage, std::vector<KernelStats>&, int steps = 1,
                     PosteriorMeans* sums = nullptr);
// Local proposals share scratch within a worker, never across threads.
struct ScoreProposal {
    Eigen::LLT<Mat> chol;
    Mat slope;
    Vec start, offset, z, p, delta, x, a, y, force, tmp, feat;
    const Vec& propose(const ScoreChart&, const Vec& current, const Vec& mean, const Mat& precision,
                       RNG&, double time, double& ratio);
};
struct LocalHMCWork {
    ScoreProposal score;
    Mat deltas, logs;
    Vec ratio, jump, position, force, acceleration, next;
    std::vector<Mat> predictors;
};
void local_hmc_level(const Model&, Scorer&, State&, std::vector<RNG>&, int term, int level,
                     const LocalHMCTerm&, const std::vector<Mat>& precision, KernelStats&, Stage,
                     Mat* expected_jump, LocalHMCWork&);
} // namespace byom
