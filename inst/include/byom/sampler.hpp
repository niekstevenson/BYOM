#pragma once
#include "guides.hpp"
#include "kernels.hpp"
#include "archive.hpp"
#include "local_transport.hpp"
#include <optional>

namespace byom {
struct SamplerOptions {
    int iterations = 1000, chains = 4, warmup = 500, checkpoint_every = 1000, cores = 1;
    int adapt = 4096, collapsed_batch = 1;
    double transport_acceptance = 0.65, coordinate_acceptance = 0.75;
    uint64_t seed = 20260812;
    bool store_predictors = false, resume = false, joint_hmc = true, gradients = true;
    std::string checkpoint;
    std::optional<double> rhat = 1.1, ess;
    std::optional<int> max_iterations;
    int draw_limit() const {
        return rhat || ess ? max_iterations.value_or(
            std::min<int64_t>(20LL * iterations, std::numeric_limits<int>::max())) : iterations;
    }
    enum class LogLikelihood { Factors, Total, None };
    LogLikelihood log_likelihood = LogLikelihood::Factors;
};
struct Movement {
    Vec accepted,attempted,squared_jump;
    template<class A> void serialize(A& a) { a(accepted, attempted, squared_jump); }
};
struct TransportCounts {
    double updates = 0, attempted = 0, accepted = 0, density_evaluations = 0;
    double likelihood_rows = 0, squared_jump = 0, invalid = 0;
    void add(const KernelStats& stats);
};
struct TransportDiagnostics {
    struct Phase { TransportCounts hamiltonian, coordinate, scalar; };
    Phase warmup, adaptation, production;
    using Named = std::map<std::string, double>;
    Named named() const;
    void serialize(Writer& a) { a(named()); }
    void serialize(Reader&);
};
struct TransportTuning {
    Mat root;
    Vec steps, accepted;
    int attempts=0, windows=0;
    double step_size=.05, hmc_accepted=0, hmc_attempts=0;
    uint64_t hmc_updates=0;
    double frequency=.125, disagreement=0, coordinate_rows=0, other_rows=0;
    Vec coordinate_jump, other_jump, coordinate_rate, other_rate;
    int allocation_windows=0, coordinate_sweeps=0, allocation_sweeps=0;
    TransportDiagnostics diagnostics;
    template<class A> void serialize(A& a) {
        a(root, steps, accepted, attempts, windows);
        a(step_size, hmc_accepted, hmc_attempts, hmc_updates);
        a(frequency, disagreement, coordinate_rows, other_rows);
        a(coordinate_jump, other_jump, coordinate_rate, other_rate);
        a(allocation_windows, coordinate_sweeps, allocation_sweeps, diagnostics);
    }
};
struct AxisTuning {
    std::vector<std::string> names;
    Vec width, cumulative;
    template<class A> void serialize(A& a) { a(names, width, cumulative); }
};
struct DirectionalMove {
    int association=-1, pivot=0, start=-1, pairs=0;
    Vec effects, mean;
    double width=0, mean_frequency=0, row_frequency=0, coherence=0;
    double reference=0, log_gain=0, window_rows=0;
    // Derived once from the design, also when a checkpoint is reopened.
    Mat to, from, mean_design, row_design;
    Vec precision;
    template<class A> void serialize(A& a) {
        a(association, pivot, start, pairs, effects, mean);
        a(width, mean_frequency, row_frequency, coherence, reference, log_gain, window_rows);
    }
};
struct LearningWindows {
    RNG rng;
    int completed=0,sweeps=0,length=64;
    void finish(bool final) {
        ++completed;
        sweeps=0;
        if (!final) {
            const int base=64+completed;
            length=base+std::uniform_int_distribution<int>(0,int(std::sqrt(base)))(rng);
        }
    }
    template<class A> void serialize(A& a) { a(rng, completed, sweeps, length); }
};
struct FixedAllocation {
    Vec probability, fixed_jump, other_jump, fixed_rows, fixed_rate, other_rate;
    double other_rows=0;
    int windows=0;
    template<class A> void serialize(A& a) {
        a(probability, fixed_jump, other_jump, fixed_rows, fixed_rate);
        a(other_rate, other_rows, windows);
    }
};
inline bool sweep_due(int index, double frequency) {
    return std::floor((index + 1) * frequency) > std::floor(index * frequency);
}
struct SweepAllocation {
    double collapsed=.5;
    int windows=0;
    Mat jump, rate;
    Vec rows=Vec::Zero(2), sweeps=Vec::Zero(2), production=Vec::Zero(2);
    uint64_t batch_attempted=0,batch_accepted=0;
    bool collapse(int index) const {
        return sweep_due(index, collapsed);
    }
    template<class A> void serialize(A& a) {
        a(collapsed, windows, jump, rate, rows);
        a(sweeps, production, batch_attempted, batch_accepted);
    }
};
struct Draws {
    std::vector<Mat> fixed, effects, covariance_coordinates, loglik;
    std::vector<std::vector<Mat>> predictors;
    template<class A> void serialize(A& a) { a(fixed, effects, covariance_coordinates, loglik, predictors); }
};
struct PosteriorMeans {
    Vec fixed, effects;
    std::vector<Mat> covariance;
    uint64_t intermediate = 0;
    void reset(const Model&);
    void add(const Model&, const State&, double weight);
    template<class A> void serialize(A& a) { a(fixed, effects, covariance, intermediate); }
};
struct SamplingCheck {
    bool met=false;
    double max_rhat=std::numeric_limits<double>::quiet_NaN();
    double min_bulk_ess=std::numeric_limits<double>::quiet_NaN();
};
SamplingCheck check_sampling(const Model&, const Draws&, const SamplerOptions&);
struct PhaseLearning {
    bool stopped=false;
    int stable_windows=0;
    double seconds=0;
    Vec tuning;
    std::vector<Vec> history;
    template<class A> void serialize(A& a) { a(stopped, stable_windows, seconds, tuning, history); }
};
struct MapTraining {
    static constexpr int window = 512, capacity = 4096;
    int stride = 1, activated = 0;
    TransportHistory recent, states;
    std::deque<Mat> logs;
    std::vector<Vec> reviews;
    bool disagreement() const { return reviews.back()[1] > 1.1; }
    bool improving() const { return reviews.back()[6] != 0; }
    bool refitted() const { return reviews.back()[7] != 0; }
    void clear_states() {
        stride = 1;
        recent.clear();
        states.clear();
        logs.clear();
    }
    void record(const State& state, int adapt_sweep = 0);
    double max_rhat(int count, int cores) const;
    void append(const State& state, int sweep, int capacity, Snapshot snapshot = {});
    bool review(const Model&, Guide&, int completed, double rhat, int cores);
    bool record_review(int iteration, double rhat, double guide, double population, double local,
                       double transport, bool refitted);
    Mat refit(const Model&, QuadraticGuide&, int cores) const;
    Vec population_gain() const;
    void serialize(Writer&);
    void serialize(Reader&);
};
struct LocalHMCTuning {
    std::vector<LocalHMCTerm> charts;
    double frequency = 0;
    int steps = 1;
    template<class A> void serialize(A& a) { a(charts, frequency, steps); }
};
struct GradientTransport {
    struct Direction {
        Mat generator;
        double step = 0, weight = 0, additional = 0;
        bool curved = false;
        template<class A> void serialize(A& a) { a(generator, step, weight, additional, curved); }
    };
    int association = -1, pivot = -1;
    double curvature = 0, frequency = 0;
    Mat precision, inverse, slope;
    Vec center;
    std::vector<Direction> directions;
    std::vector<RNG> streams, auxiliary;
    uint64_t attempts = 0, accepted = 0;
    template<class A> void serialize(A& a) {
        a(association, pivot, curvature, frequency, precision, inverse, slope, center,
          directions, streams, auxiliary, attempts, accepted);
    }
};
struct JointHMC {
    int association = -1, rank = 0;
    bool numerical = false;
    std::vector<int> block;
    Mat transform, inverse, fixed_map, precision, metric;
    double step = 0, rotation = 0;
    std::vector<Vec> momentum;
    std::vector<RNG> streams;
    Vec threshold;
    uint64_t attempts = 0, accepted = 0;
    void restart();
    template<class A> void serialize(A& a) {
        a(association, rank, numerical, block, transform, inverse, fixed_map, precision, metric,
          step, rotation, momentum, streams, threshold, attempts, accepted);
    }
};
struct Mode {
    Vec center, gradient;
    Mat information;
    double loglik;
    template<class A> void serialize(A& a) { a(center, gradient, information, loglik); }
};
struct ModeMove {
    int term, level, block;
    std::vector<Mode> modes;
    uint64_t attempts = 0, accepted = 0;
    template<class A> void serialize(A& a) { a(term, level, block, modes, attempts, accepted); }
};
struct Replica {
    State state;
    std::vector<RNG> rngs;
    int sweeps = 0;
    template<class A> void serialize(A& a) { a(state, state.beta, rngs, sweeps); }
};
struct Tempering {
    std::vector<Replica> hot;
    std::vector<RNG> exchange;
    Vec attempts, accepted;
    template<class A> void serialize(A& a) { a(hot, exchange, attempts, accepted); }
};
struct SamplerRun {
    uint64_t fingerprint=0;
    State state;
    std::vector<RNG> rngs;
    bool population_completed=false,guides_ready=false,production_started=false;
    int population_sweeps=0,warmup_completed=0,adapt_completed=0;
    long long population_reference_fits=0,population_brackets=0;
    PopulationStability stability;
    GuideController guidance;
    Guide independent_guide;
    LocalController local;
    LearningWindows windows;
    PhaseLearning warmup_learning,adapt_learning;
    std::vector<double> fixed_scales;
    FixedAllocation fixed_allocation;
    std::vector<SweepAllocation> sweep_allocation;
    std::vector<Vec> term_scales,scale_probabilities;
    std::vector<TransportTuning> transport;
    AxisTuning axes;
    DirectionalMove directional;
    MapTraining training;
    LocalHMCTuning local_hmc;
    bool gradient_start = false;
    JointHMC joint;
    std::vector<GradientTransport> gradient_transport;
    std::vector<ModeMove> modes;
    Tempering tempering;
    Mat fixed_tuning;
    LocalTransport local_transport;
    Draws draws;
    PosteriorMeans sums;
    std::vector<CoordinateScan> scans;
    SamplingCheck stopping; // Recomputed from retained draws on resume.
    std::map<std::string,Movement> fixed_movement,term_movement;
    Cost cost;
    CostMap factor_cost,kernel_cost,stage_cost,evaluator_cost;
    double wall_seconds=0;
    int sweep_origin() const {
        return warmup_completed + (training.activated && !production_started ? training.activated : adapt_completed);
    }
    template<class A> void serialize(A& a) {
        a(fingerprint, state, rngs);
        a(population_completed, guides_ready, production_started);
        a(population_sweeps, warmup_completed, adapt_completed);
        a(population_reference_fits, population_brackets, stability);
        a(guidance, independent_guide, local, windows, warmup_learning, adapt_learning);
        a(fixed_scales, fixed_allocation, sweep_allocation, term_scales, scale_probabilities);
        a(transport, axes, fixed_tuning, training.recent, local_transport);
        a(draws, fixed_movement, term_movement);
        a(cost, factor_cost, kernel_cost, stage_cost, evaluator_cost, wall_seconds);
        a(directional, training, local_hmc, gradient_start, joint, gradient_transport, modes, tempering, sums, scans);
    }
};
using Progress = std::function<void(Stage, int)>;
SamplerRun sample_mcmc(const Model&,Scorer&,const SamplerOptions&,const Progress& progress={});
void save_checkpoint(const std::string&,const SamplerRun&);
SamplerRun load_checkpoint(const std::string&);
}
