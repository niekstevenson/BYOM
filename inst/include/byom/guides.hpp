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
struct ProposalPairs;
struct QuadraticGuide {
  std::vector<Vec> anchors, gradients;
  std::vector<Mat> precisions;
  Conditional conditional(const Vec &current, const Mat &prior_precision, const Vec &prior_mean,
                          const std::vector<Mat> &designs, const std::vector<int> &factors,
                          const Mat &predictors) const;
  Vec differences(int factor, const ProposalPairs&) const;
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
void quadratic_stencil(Mat&, int start, const Vec& anchor, const Vec& step, const std::vector<int>& columns);
void quadratic_derivatives(const Vec& values, double baseline, const Vec& step,
                           const std::vector<int>& columns, Vec& gradient, Mat& precision);
Guide fit_quadratic(Scorer &, const State &, int components = 4,
                    Stage stage = Stage::construction,
                    const std::vector<int> &selected = {});

// Two endpoints and their log likelihoods occupy one column. Only the recent
// history wraps. Row order matters when the guide is fitted or checkpointed.
struct ProposalPairs {
  struct Pair {
    Eigen::Map<const Vec> old_value, new_value;
    double old_log, new_log;
  };
  Mat data;
  int count = 0, first = 0;
  int size() const { return count; }
  bool empty() const { return count == 0; }
  Pair operator[](int i) const {
    const int p = data.rows() / 2 - 1;
    const double* x = data.col((first + i) % count).data();
    return {Eigen::Map<const Vec>(x, p), Eigen::Map<const Vec>(x + p, p), x[2*p], x[2*p+1]};
  }
  template<class X, class Y>
  void set(int i, const X& x, const Y& y, double a, double b, int limit) {
    if (i == count) {
      if (count == limit) {
        i = first;
        first = (first + 1) % count;
      } else {
        if (count == data.cols())
          data.conservativeResize(2 * x.size() + 2, std::min(limit, std::max(8, count * 2)));
        ++count;
      }
    }
    data.col(i) << x, y, a, b;
  }
  void serialize(class Writer&);
  void serialize(class Reader&);
};
QuadraticGuide fit_quadratic_pairs(const QuadraticGuide&, int factor, const ProposalPairs&);
QuadraticGuide fit_anchored_guide(const Mat& predictors, const Vec& loglik, const Vec& center, int anchor);
struct GuideFactorHistory {
  ProposalPairs recent, window, archive;
  Vec archive_center, archive_scale;
  bool archive_initialized = false, pending_ready = false;
  QuadraticGuide pending;
  long long window_seen = 0, seen = 0, checked = 0, unsupported = 0;
  long long prospective_rows = 0, attempts = 0, accepted = 0, promoted = 0;
  int archived_pairs = 0;
  template <class A> void serialize(A &a) {
    a(recent, window, archive, archive_center, archive_scale, archive_initialized, pending_ready,
      pending, window_seen, seen, checked, unsupported,
      prospective_rows, attempts, accepted, promoted, archived_pairs);
  }
};
class GuideController {
public:
  static constexpr int capacity = 256;
  Guide guide;
  RNG rng;
  int updates = 0;
  std::vector<GuideFactorHistory> history;
  GuideController() = default;
  GuideController(const Guide &, unsigned long long seed);
  void observe(int factor, const Mat &old_predictors, const Mat &new_predictors,
               const Vec &old_logs, const Vec &new_logs);
  void update(bool final = false, int cores = 1);
  void finish();
  template <class A> void serialize(A &a) {
    a(guide, rng, updates, history);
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
  double drift = 0;
  template <class A> void serialize(A &a) {
    a(methods, visits, scores, current_scores, uncertainty, probabilities, production_updates,
      production_rows, rows, mh_updates, trace, centers, feature_variance, choleskies, projections,
      reward_observations, drift);
  }
};
class LocalController {
public:
  RNG rng;
  int chains = 0, completed_windows = 0;
  double previous_rows = 0;
  bool frozen = false;
  std::vector<LocalTermRecord> terms;
  LocalController() = default;
  LocalController(const Model &, int chains, unsigned long long seed);
  std::vector<std::vector<int>> methods() const;
  void observe_level(int term, int level, int dimension, long long rows);
  Vec scale_gain(int term) const;
  void observe_sweep(const Model &, const State &, double total_rows);
  void update(int sweeps, bool final = false, int cores = 1);
  template <class A> void serialize(A &a) {
    a(rng, chains, completed_windows, previous_rows, frozen, terms);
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
  void observe(const Model &, const State &, int completed, int cores = 1);
  template <class A> void serialize(A &a) {
    a(rng, comparison, stopped, reference_fits, reference_density_rows, history);
  }
};

} // namespace byom
