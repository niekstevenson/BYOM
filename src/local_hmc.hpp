#pragma once
#include <byom/sampler.hpp>

namespace byom {
ResidualForce fit_residual_force(const Mat& centered, const Vec& center, Vec residual);
Vec local_hmc_training_gain(Scorer&, const MapTraining&, int cores);
using FrozenSweep = std::function<void(Scorer&, State&, std::vector<RNG>&, LevelExecutor&, int)>;
void calibrate_local_hmc(const Model&, Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&);
void local_hmc_sweep(const Model&, State&, std::vector<RNG>&, LevelExecutor&, const LocalHMCTuning&,
                     int cores, const std::string&, std::vector<KernelStats>&, int steps = 1);
void local_hmc_level(const Model&, Scorer&, State&, std::vector<RNG>&, int term, int level,
                     const LocalHMCTerm&, const std::vector<Mat>& precision, KernelStats&, const std::string&,
                     Mat* expected_jump);
Mat overrelax_covariance(RNG&, const Mat& current, const Mat& effects, const Vec& auxiliary, double degrees,
                         double correlation);
} // namespace byom
