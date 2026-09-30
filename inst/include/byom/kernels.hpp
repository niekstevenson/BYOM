#pragma once
#include "core.hpp"
#include "model.hpp"
#include "scorer.hpp"
#include <functional>

namespace byom {
struct Guide;

Mat unpack_covariance(const Vec &packed, int dimension);
Vec pack_covariance(const Mat &cholesky);
Mat inverse_wishart_factor(RNG &rng, double degrees, const Mat &gram_rows);
Vec hw_auxiliary(RNG &rng, const Mat &cholesky, double degrees, const Vec &scale);
Mat hw_conditional_factor(RNG &rng, const Mat &effects, const Vec &auxiliary, double degrees);
Mat hw_prior_factor(RNG &rng, int dimension, double degrees, const Vec &scale);
Mat leave_one_out_factor(const Mat &effects, int level, const Vec &auxiliary, double degrees);
double hw_log_density(const Vec &packed, int dimension, double degrees, const Vec &scale);

struct KernelStats {
    Mat accepted;
    Mat squared_jump;
    Vec energy_defect;
    Vec residual_change;
    Vec invalid;
    std::uint64_t rows = 0;
    std::uint64_t cheap_evaluations = 0;
};
using LevelObserver = std::function<void(int, int, int, std::uint64_t)>;

State initialize(const Model &model, Scorer &scorer, std::vector<RNG> &rngs,
                 int maximum_attempts = 64);
void update_covariances(const Model &, State &, std::vector<RNG> &, int scans = 1);
KernelStats fixed_update(const Model &, Scorer &, State &, std::vector<RNG> &, int block,
                         double scale, const Guide &, const std::string &stage);
KernelStats collapsed_update(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                             const Vec &scales, const std::vector<int> &slice_dimensions,
                             const Guide &, const std::string &stage,
                             const LevelObserver &observer = {});
void centered_updates(const Model &, State &, std::vector<RNG> &);
void invariant_updates(const Model &, State &, std::vector<RNG> &);
void structural_updates(const Model &, State &, std::vector<RNG> &);
Mat density_components(const Model &, const State &);
KernelStats scalar_transport(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                             const Guide &, const Vec &probabilities, const std::string &stage);
KernelStats hamiltonian_transport(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                                  const Guide &, double step_size, const std::string &stage);
std::pair<double, Vec> collapsed_value_gradient(const Vec &packed, const Mat &natural,
                                                const std::vector<Mat> &curvature,
                                                const Vec &prior_scale, double degrees);
} // namespace byom
