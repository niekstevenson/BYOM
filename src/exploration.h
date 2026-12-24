#pragma once
#include "local_hmc.h"

namespace byom {
SamplerRun sample_in_pool(const Model&, Scorer&, const SamplerOptions&, const Progress&);
struct SweepStats {
    std::vector<KernelStats> fixed, terms, hamiltonian, coordinate, scalar;
    std::vector<std::vector<uint64_t>> level_rows;
    uint64_t rows = 0, background_rows = 0;
    Vec fixed_jump, other_jump;
    std::vector<Vec> coordinate_jump, background_jump, local_jump;
};
using FrozenSweep = std::function<SweepStats(Scorer&, State&, std::vector<RNG>&, LevelExecutor&, int, Stage)>;
// Work in the coordinates in which the associated fixed contribution and
// the deviations add. All other terms, including crossed effects, stay fixed.
struct GaussianBlock {
    const Association& a;
    const RandomTerm& t;
    const FixedBlock& fixed;
    const int d, levels;
    Vec mean;
    GaussianBlock(const Model& m, int index)
        : a(m.associations[index]), t(m.terms[a.term]), fixed(m.fixed[a.fixed]), d(t.dimension()),
          levels(t.levels()), mean(a.map(0) * fixed.prior_mean) {}

    template <class S> Vec location(const S& s, int c) const {
        return a.map(0) * s.fixed.row(c).segment(fixed.offset, d).transpose();
    }
    template <class S> Mat root(const S& s, int c) const {
        return unpack_covariance(
            s.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()), d);
    }
    template <class S> Mat effects(const S& s, int c) const {
        Mat out(d, levels);
        for (int j = 0; j < levels; ++j) out.col(j) = s.effects.row(c).segment(t.effect_offset + j * d, d);
        return out;
    }
};

inline bool joint_mapping(const Association& a, const RandomTerm& t) {
    return t.covariance.conjugate() && !t.observed.cols() && !t.affected.empty() &&
           a.maps.size() == 1 && a.map(0).cols() == t.dimension() && a.map(0).fullPivLu().isInvertible();
}

inline bool differentiable(const Scorer& sc, const std::vector<int>& factors) {
    return !factors.empty() && std::all_of(factors.begin(), factors.end(), [&](int f) {
        return bool(sc.plan->evaluators[sc.model.factors[f].evaluator].gradient);
    });
}

struct GradientTraining {
    std::vector<int> snapshots;
    std::vector<std::vector<Mat>> scores; // term, level, stacked snapshot × chain
};
// Take the midpoint of each time block, keeping all chains at that sweep.
inline std::vector<int> replay_indices(int count, int limit) {
    std::vector<int> indices(std::min(count, limit));
    for (size_t j = 0; j < indices.size(); ++j)
        indices[j] = (2 * j + 1) * count / (2 * indices.size());
    return indices;
}
bool gradient_starts(Scorer&, SamplerRun&, const SamplerOptions&);
GradientTraining train_gradients(Scorer&, const MapTraining&);
GradientTraining numerical_scores(Scorer&, const TransportHistory&, int term);
double refit_local_hmc(Scorer&, LocalHMCTuning&, const MapTraining&, const MapTraining&,
                       const GradientTraining&, uint64_t seed, int cores);
double refit_transport(Scorer&, GradientTransport&, const MapTraining&, const MapTraining&,
                       const GradientTraining&, int steps);
double paired_gain(const Vec& blocks);
bool review_proposals(Scorer&, SamplerRun&, const SamplerOptions&, double rhat);
void calibrate_transport(Scorer&, SamplerRun&, const GradientTraining&, uint64_t seed);
void move_transport(Scorer&, State&, GradientTransport&, Stage);
void calibrate_local_hmc(const Model&, Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&,
                         const GradientTraining&);
void calibrate_joint_hmc(Scorer&, SamplerRun&, const GradientTraining&, const SamplerOptions&);
double joint_hmc(Scorer&, State&, std::vector<RNG>&, JointHMC&, Stage);
void discover_modes(Scorer&, SamplerRun&, const SamplerOptions&);
void move_modes(Scorer&, State&, std::vector<RNG>&, std::vector<ModeMove>&, Stage);

class ReplicaExchange {
    struct Worker {
        Scorer score;
        LevelExecutor levels;
        Worker(Scorer& sc, int chains, int cores, int group)
            : score(sc, cores, group, group), levels(score, chains, cores) {}
    };
    std::deque<Worker> workers;

  public:
    ReplicaExchange(Scorer&, const SamplerOptions&, bool native_chains);
    void calibrate(Scorer&, SamplerRun&, const SamplerOptions&, const FrozenSweep&);
    SweepStats step(Scorer&, SamplerRun&, std::vector<RNG>&, const FrozenSweep&, int index, Stage);
};
} // namespace byom
