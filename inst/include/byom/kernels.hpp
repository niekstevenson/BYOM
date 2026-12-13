#pragma once
#include "core.hpp"
#include "model.hpp"
#include "scorer.hpp"
#include <functional>
#include <memory>

namespace byom {
struct Guide;
class LocalTransport;
class FixedGuide;

Mat unpack_covariance(const Vec &packed, int dimension);
Vec pack_covariance(const Mat &cholesky);
Mat inverse_wishart_factor(RNG &rng, double degrees, const Mat &gram_rows);
Vec hw_auxiliary(RNG &rng, const Mat &cholesky, double degrees, const Vec &scale);
Mat hw_conditional_factor(RNG &rng, const Mat &effects, const Vec &auxiliary, double degrees);
Mat hw_prior_factor(RNG &rng, int dimension, double degrees, const Vec &scale);
double hw_scale_change(const RandomTerm&, const Vec& packed, int coordinate, double delta);
double hw_log_density(const Vec &packed, int dimension, double degrees, const Vec &scale);

struct ForcePatch {
    int first, second;
    Mat value;
    template<class A> void serialize(A& a) { a(first, second, value); }
};
struct ResidualForce {
    Mat axes;
    Vec center;
    std::vector<Vec> knots;
    std::vector<ForcePatch> patches;
    Vec gradient(const Vec& projections) const;
    template<class A> void serialize(A& a) { a(axes, center, knots, patches); }
};
struct LocalHMCChart {
    Mat curvature;
    Vec linear;
    ResidualForce force;
    Vec duration_cdf = Vec::Ones(4);
    template<class A> void serialize(A& a) { a(curvature, linear, force, duration_cdf); }
};
struct LocalHMCTerm {
    std::vector<LocalHMCChart> levels;
    template<class A> void serialize(A& a) { a(levels); }
};

struct KernelStats {
    Mat accepted;
    Mat squared_jump;
    Vec invalid;
    std::uint64_t rows = 0;
    std::uint64_t cheap_evaluations = 0;
    std::uint64_t batch_attempted = 0, batch_accepted = 0;
};
using LevelObserver = std::function<void(int, int, int, std::uint64_t)>;

// Levels have disjoint factor caches. Collapsed batches get one joint correction.
class LevelExecutor {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    LevelExecutor(Scorer&, int chains, int cores);
    ~LevelExecutor();
    KernelStats local_hmc(State&, std::vector<RNG>&, int term, const LocalHMCTerm&,
                      const std::string& stage, Mat* expected_jump = nullptr);
    KernelStats update(State&, std::vector<RNG>&, int term, const Vec& scales,
                       const std::vector<int>& methods, const Guide&, const Guide& independent,
                       const std::string& stage, const LevelObserver& observer = {},
                       const LocalTransport* transport = nullptr, int collapsed_batch = 0);
};

State initialize(const Model &model, Scorer &scorer, std::vector<RNG> &rngs,
                 int maximum_attempts = 64);
void update_covariances(const Model &, State &, std::vector<RNG> &, int scans = 1, int cores = 1, double correlation = 0);
KernelStats fixed_update(const Model &, Scorer &, State &, std::vector<RNG> &, int block,
                         double scale, const FixedGuide &, const std::string &stage,
                         const LocalTransport* transport = nullptr);
KernelStats collapsed_update(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                             const Vec &scales, const std::vector<int> &methods,
                             const Guide &, const Guide &independent, const std::string &stage,
                             const LevelObserver &observer = {}, const LocalTransport* transport = nullptr);
void centered_updates(const Model &, State &, std::vector<RNG> &, int cores = 1, double correlation = 0);
void invariant_updates(const Model &, State &, std::vector<RNG> &, int cores = 1);
void gibbs_sweeps(const Model &, State &, std::vector<RNG> &, int scans,
                  bool include_invariant, int cores = 1);
Mat density_components(const Model &, const State &);
struct TransportGeometry {
    std::vector<Mat> curvature, design, cross;
    std::vector<int> blocks, offsets, columns, factors;
    int scan_width = 0;
};
TransportGeometry transport_geometry(const Model &, int term, const Guide &);
KernelStats scalar_transport(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                             const Guide &, const TransportGeometry &, const Vec &probabilities,
                             const std::string &stage, int cores = 1);
KernelStats hamiltonian_transport(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                                  const Guide &, const TransportGeometry &, double step_size,
                                  const std::string &stage, int cores = 1);
inline constexpr int coordinate_passes = 2;
KernelStats coordinate_transport(const Model &, Scorer &, State &, std::vector<RNG> &, int term,
                                  const Guide &, const TransportGeometry &, const Mat &root, const Vec &steps,
                                  const std::string &stage, int cores = 1);
double collapsed_reference(const Vec &, const Mat &, const std::vector<Mat> &, const Vec &, double);
} // namespace byom
