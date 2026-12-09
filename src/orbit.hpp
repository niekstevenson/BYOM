#pragma once
#include <byom/sampler.hpp>

namespace byom {
OrbitTuning fit_orbits(const Model&, const std::deque<TransportState>&, int cores);
Vec orbit_training_gain(Scorer&, const MapTraining&, int cores);
using FrozenSweep = std::function<void(Scorer&, State&, std::vector<RNG>&, LevelExecutor&, int)>;
void calibrate_orbits(const Model&, Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&);
void orbit_sweep(const Model&, State&, std::vector<RNG>&, LevelExecutor&, const OrbitTuning&, int cores,
                 const std::string&, std::vector<KernelStats>&);
void orbit_level(const Model&, Scorer&, State&, std::vector<RNG>&, int term, int level, const OrbitTerm&,
                 const std::vector<Mat>& precision, KernelStats&, const std::string&);
Mat overrelax_covariance(RNG&, const Mat& current, const Mat& effects, const Vec& auxiliary, double degrees,
                         double correlation);
} // namespace byom
