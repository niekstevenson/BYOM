#pragma once
#include "scorer.hpp"
#include <deque>
#include <map>

namespace byom {

struct Conditional {
  Vec mean;
  Mat precision_chol;
};
struct Candidate {
  Vec value;
  double log_correction;
};
struct QuadraticGuide {
  std::vector<Vec> anchors, gradients;
  std::vector<Mat> precisions;
  Conditional conditional(const Vec &current, const Mat &prior_precision, const Vec &prior_mean,
                          const std::vector<Mat> &designs, const std::vector<int> &factors,
                          const Mat &predictors) const;
  double difference(int factor, const Vec &old_value, const Vec &new_value) const;
  template <class A> void serialize(A &a) { a(anchors, gradients, precisions); }
};
struct Guide {
  std::vector<QuadraticGuide> components;
  const QuadraticGuide &first_chart() const { return components[0]; }
  Conditional conditional(const Vec &current, const Mat &prior_precision, const Vec &prior_mean,
                          const std::vector<Mat> &designs, const std::vector<int> &factors,
                          const Mat &predictors) const;
  Candidate candidate(RNG &rng, const Vec &current, double scale, const Mat &prior_precision,
                      const Vec &prior_mean, const std::vector<Mat> &designs,
                      const std::vector<int> &factors, const Mat &predictors) const;
  template <class A> void serialize(A &a) { a(components); }
};
// Fixed-block curvature is constant between guide refreshes, across all chains.
class FixedGuide {
  struct Chart {
    Mat cholesky;
    std::vector<Mat> weighted;
    std::vector<Vec> gradient;
  };
  const FixedBlock* block_;
  const Guide* guide_;
  Vec prior_linear_;
  std::vector<Chart> charts_;
public:
  FixedGuide(const FixedBlock&, const Guide&);
  Candidate candidate(RNG&, const Vec&, double scale, const Mat& predictors) const;
};
Guide fit_quadratic(Scorer &, const State &, int components = 4,
                    const std::string &stage = "construction",
                    const std::vector<int> &selected = {});

struct RegressionFit {
  double ridge_penalty = 0, effective_parameters = 0, gcv = 0;
  bool unchanged = false;
  int design_rank = 0, negative_curvature = 0;
  template <class A> void serialize(A &a) {
    a(ridge_penalty, effective_parameters, gcv, unchanged, design_rank, negative_curvature);
  }
};
struct PaidPair {
  Vec old_value, new_value;
  double old_log = 0, new_log = 0;
  template <class A> void serialize(A &a) { a(old_value, new_value, old_log, new_log); }
};
std::pair<QuadraticGuide, RegressionFit> fit_quadratic_pairs(const QuadraticGuide&, int factor,
                                                          const std::deque<PaidPair>&);
struct GuideFactorHistory {
  std::deque<PaidPair> recent;
  std::vector<PaidPair> window, archive;
  Vec archive_center, archive_scale;
  bool archive_initialized = false, pending_ready = false;
  QuadraticGuide pending;
  long long window_seen = 0, seen = 0, checked = 0, unsupported = 0;
  long long prospective_rows = 0, attempts = 0, accepted = 0, promoted = 0;
  double old_loss = 0, new_loss = 0;
  template <class A> void serialize(A &a) {
    a(recent, window, archive, archive_center, archive_scale, archive_initialized, pending_ready,
      pending, window_seen, seen, checked, unsupported,
      prospective_rows, attempts, accepted, promoted, old_loss, new_loss);
  }
};
struct GuideFactorEvent {
  int factor = 0, selected = 0, training_pairs = 0, validation_pairs = 0, archive_pairs = 0;
  bool installed = false, regression_selected = false;
  double archive_before = 0, archive_after = 0, old_loss = 0, new_loss = 0, selected_loss = 0;
  RegressionFit fit;
  template <class A> void serialize(A &a) {
    a(factor, selected, training_pairs, validation_pairs, archive_pairs, installed,
      regression_selected, archive_before, archive_after, old_loss, new_loss, selected_loss, fit);
  }
};
struct GuideEvent {
  int sweep = 0;
  std::string stage;
  std::vector<GuideFactorEvent> factors;
  template <class A> void serialize(A &a) { a(sweep, stage, factors); }
};
class GuideController {
public:
  static constexpr int capacity = 256;
  Guide guide;
  RNG rng;
  int updates = 0, last_sweep = -1;
  std::vector<GuideFactorHistory> history;
  std::deque<GuideEvent> events;
  GuideController() = default;
  GuideController(const Guide &, unsigned long long seed);
  void observe(int factor, const Mat &old_predictors, const Mat &new_predictors,
               const Vec &old_logs, const Vec &new_logs);
  const Guide &update(int sweep, const std::string &stage, int cores = 1);
  template <class A> void serialize(A &a) {
    a(guide, rng, updates, last_sweep, history, events);
  }
};

struct RewardObservation {
  double time = 0;
  std::vector<int> methods;
  Vec rewards;
  template <class A> void serialize(A &a) { a(time, methods, rewards); }
};
struct VariancePrior {
  bool present = false;
  double degrees = 0, scale = 0;
  template <class A> void serialize(A &a) { a(present, degrees, scale); }
};
struct RewardUncertainty {
  Mat location, scale, degrees, counts, historical_mean;
  VariancePrior prior;
  double drift = 0;
};
RewardUncertainty dynamic_uncertainty(const std::vector<RewardObservation> &, int levels, int arms,
                                      double now);
struct LocalTermRecord {
  std::vector<int> methods;
  Mat visits, scores, current_scores, uncertainty, probabilities;
  Mat production_updates, production_rows;
  Vec rows, mh_updates;
  std::vector<std::vector<Mat>> trace; // sweeps -> levels -> chain x dimension
  std::vector<Vec> centers, feature_variance;
  std::vector<Mat> choleskies, projections;
  std::vector<RewardObservation> reward_observations;
  VariancePrior variance_prior;
  double drift = 0;
  template <class A> void serialize(A &a) {
    a(methods, visits, scores, current_scores, uncertainty, probabilities, production_updates,
      production_rows, rows, mh_updates, trace, centers, feature_variance, choleskies, projections,
      reward_observations, variance_prior, drift);
  }
};
class LocalController {
public:
  RNG rng;
  int chains = 0, completed_windows = 0, sweeps = 0, window = 64;
  double previous_rows = 0;
  bool frozen = false;
  std::string stage = "warmup";
  std::vector<LocalTermRecord> terms;
  LocalController() = default;
  LocalController(const Model &, int chains, unsigned long long seed);
  std::vector<std::vector<int>> methods();
  void begin_production() { stage = "production"; }
  void observe_level(int term, int level, int dimension, long long rows);
  Vec scale_gain(int term) const;
  void observe_sweep(const Model &, const State &, double total_rows);
  bool update(bool final = false, const std::string &stage = "warmup", int cores = 1);
  template <class A> void serialize(A &a) {
    a(rng, chains, completed_windows, sweeps, window, previous_rows, frozen,
      stage, terms);
  }

private:
  void draw_methods(LocalTermRecord &);
  void score_window(LocalTermRecord &);
  Mat allocation(LocalTermRecord &, int cores);
};

struct StudentReference {
  Vec mean;
  Mat scale_chol;
  double degrees = 5;
  double logpdf(const Vec &) const;
  template<class A> void serialize(A& a) { a(mean, scale_chol, degrees); }
};
StudentReference fit_robust_student(const Mat &rows, const Mat &reference_covariance, double degrees = 5);
struct GessResult {
  Mat values;
  std::vector<int> steps;
};
using GessTarget = std::function<Vec(const Mat &, const std::vector<int> &)>;
GessResult gess_update(const Mat &, const Vec &, std::vector<RNG> &,
                       const std::vector<StudentReference> &, const GessTarget &);
int population_size(const Model &, int chains);
State subset_state(const State &, const std::vector<int> &indices);
struct PopulationSweep {
  long long reference_fits = 0;
  std::map<std::string, std::vector<int>> brackets;
};
PopulationSweep population_sweep(const Model &, Scorer &, State &, std::vector<RNG> &, int cores = 1);
struct PopulationReduction {
  State state;
  std::vector<RNG> rngs;
};
PopulationReduction reduce_population(const Model &, const State &, const std::vector<RNG> &,
                                      const Guide &, int chains);
struct StabilityEvent {
  int sweep = 0;
  double regret = 0, tail = 0;
  Vec bootstrap;
  bool stop = false;
  template <class A> void serialize(A &a) { a(sweep, regret, tail, bootstrap, stop); }
};
struct PopulationStability {
  RNG rng;
  State comparison;
  bool stopped = false;
  long long reference_fits = 0, reference_density_rows = 0;
  std::vector<StabilityEvent> history;
  explicit PopulationStability(unsigned long long seed = 0);
  void observe(const Model &, const State &, int completed);
  template <class A> void serialize(A &a) {
    a(rng, comparison, stopped, reference_fits, reference_density_rows, history);
  }
};

} // namespace byom
