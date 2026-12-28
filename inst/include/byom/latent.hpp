#pragma once
#include "hmm.hpp"
#include "measurement.hpp"

namespace byom {

// All rows in [offsets[t], offsets[t+1]) share one latent value and score.
inline std::vector<int> observation_offsets(const Rcpp::List& spec, int rows) {
  if (spec.containsElementNamed("offsets")) {
    auto x = Rcpp::as<std::vector<int>>(spec["offsets"]);
    if (x.size() < 2 || x.front() != 0 || x.back() != rows ||
        std::adjacent_find(x.begin(), x.end(), std::greater_equal<int>()) != x.end())
      Rcpp::stop("Observation offsets must partition the parameter rows.");
    return x;
  }
  int block = Rcpp::as<int>(spec["block"]);
  if (block < 1 || rows % block) Rcpp::stop("Incomplete observation block.");
  std::vector<int> x(rows/block + 1);
  for (int i = 0; i < int(x.size()); ++i) x[i] = i * block;
  return x;
}

// One conditional score per observation. The provider owns its parameter buffer
// and returns derivatives in observation order (possibly in a different layout).
struct MarginalScratch {
  std::vector<QuadratureScratch> nodes;
  std::vector<Mat> scores;
  Mat derivative, emissions;
  Vec weights;
  Vec partial;
};

struct Marginal {
  std::shared_ptr<const Measurement> measurement;
  std::shared_ptr<Markov> hmm;
  int signal_index = -1, state_index = -1;
  std::vector<int> offsets;
  Vec counts;
  int coefficients = 0;

  void attach(MappingPlan& plan, const Rcpp::List& spec, const Rcpp::DataFrame& data) {
    const bool signal = spec.containsElementNamed("measurement") && !Rf_isNull(spec["measurement"]);
    const bool chain = spec.containsElementNamed("hmm") && !Rf_isNull(spec["hmm"]);
    if (signal || chain) {
      auto rows = std::make_shared<const ObservationRows>(observation_offsets(spec, plan.rows));
      if (signal) measurement = add_measurement(plan, spec, data, rows);
      if (chain) hmm = add_hmm(plan, spec, rows);
    }
    if (spec.containsElementNamed("multipliers") && !Rf_isNull(spec["multipliers"])) {
      Rcpp::List terms = spec["multipliers"];
      if (terms.size()) for (auto& name : Rcpp::as<std::vector<std::string>>(terms.names())) {
        auto predictors = Rcpp::as<std::vector<std::string>>(terms[name]);
        for (const auto& variable : predictors) {
          const std::string channel = "data:" + variable;
          auto& labels = plan.data_names;
          if (std::find(labels.begin(), labels.end(), channel) != labels.end()) continue;
          if (std::any_of(plan.operations.begin(), plan.operations.end(), [&](const auto& op) {
            return std::find(op.outputs.begin(), op.outputs.end(), channel) != op.outputs.end();
          })) continue;
          labels.push_back(channel);
          plan.data.conservativeResize(plan.rows, labels.size());
          plan.data.col(labels.size()-1).setZero();
        }
        multiply_design_column(plan, name, predictors);
      }
    }
  }

  void bind(const MappingPlan& plan) {
    coefficients = plan.coefficient_names.size();
    if (hmm) {
      state_index = plan.operation_index("hmm");
      hmm->bind(plan.operation_rows(state_index));
    }
    if (measurement) signal_index = plan.operation_index("measurement");
  }

  void observations(const std::vector<int>& rows, const std::vector<int>& multiplicity) {
    offsets = rows;
    counts = Eigen::Map<const IVec>(multiplicity.data(), multiplicity.size()).cast<double>();
    if (int(offsets.size()) != counts.size()+1) throw std::invalid_argument("Incomplete observation layout");
  }

  template<class Scratch> SignalWorkspace* signal(Scratch& s) const {
    return measurement ? static_cast<SignalWorkspace*>(s.workspace[signal_index].get()) : nullptr;
  }

  template<class Scratch> StateWorkspace* states(Scratch& s) const {
    return hmm ? static_cast<StateWorkspace*>(s.workspace[state_index].get()) : nullptr;
  }

  void accumulate(MappingScratch& scratch, Mat& total) const {
    auto& w = *states(scratch);
    hmm->smooth(w,false);
    if (!total.size()) total = w.probabilities;
    else total += w.probabilities;
  }

  // The evaluator writes one log density per observation. Reuse unchanged
  // mapping channels and stop refining observations independently.
  template<bool Gradient, class Map, class Score, class Reverse>
  double evaluate(MappingScratch& scratch, MarginalScratch& work, const Quadrature* grid,
                  double floor, std::vector<double>& ll, Vec* gradient,
                  Map map, Score score, Reverse reverse) const {
    auto* z = signal(scratch);
    const int n = counts.size();
    auto* chain = states(scratch);
    const int K = chain ? hmm->k : 1;
    if (z) z->condition = true;
    if (chain) {
      chain->prepare = true;
      work.emissions.resize(n,K);
    }
    if constexpr (Gradient) {
      if (z) work.nodes.resize(K);
      else work.scores.resize(K);
    } else if (z && work.nodes.empty()) work.nodes.resize(1);
    for (int state = 0; state < K; ++state) {
      if (chain) chain->state = state;
      if (z) {
        auto& q = work.nodes[Gradient ? state : 0];
        q.reset(n);
        int k = 0;
        for (int j = 0; j < int(grid->ends.size()); ++j) {
          const int end = grid->ends[j];
          for (; k < end; ++k) {
            z->node = grid->nodes[k];
            map(k == 0 && state == 0);
            z->condition = false;
            score(j >= 2 ? q.used.data() : nullptr);
            if constexpr (Gradient) q.begin();
            for (int t = 0; t < n; ++t) {
              if (q.used[t]) continue;
              const bool active = std::isfinite(ll[t]) && ll[t] > floor;
              const double w = grid->log_weights[k] + (active ? ll[t] : floor);
              q.add(t, w);
              if constexpr (Gradient) if (active) q.save(t, w, work.derivative, offsets);
            }
          }
          bool done = true;
          for (int t = 0; t < n; ++t) {
            if (q.used[t]) continue;
            const double total = q.peak[t] + std::log(q.sum[t]);
            const double integral = total - grid->normalizer[j];
            // A flat floor can hide a narrow peak. Refine concentrated peaks
            // beyond the ordinary grid while one node carries over 1/4 of the mass.
            const bool stable = j && std::abs(integral - q.previous[t]) < 1e-5 && integral > floor + 1e-5;
            if (stable || (end >= 513 && q.sum[t] >= 4) || j+1 == int(grid->ends.size())) {
              q.used[t] = end;
              q.peak[t] = total;
            } else done = false;
            q.previous[t] = integral;
          }
          if (done) break;
        }
        for (int t = 0; t < n; ++t)
          ll[t] = z->trials[measurement->trial(t)].log_density + q.previous[t];
        if constexpr (Gradient) q.offsets.push_back(q.trials.size());
      } else {
        map(state == 0);
        score(nullptr);
        for (int t = 0; t < n; ++t) if (!std::isfinite(ll[t]) || ll[t] <= floor) {
          ll[t] = floor;
          if constexpr (Gradient) work.derivative.middleRows(offsets[t],offsets[t+1]-offsets[t]).setZero();
        }
        if constexpr (Gradient) work.scores[state].swap(work.derivative);
      }
      if (chain) work.emissions.col(state) = Eigen::Map<Vec>(ll.data(),n);
    }
    double result = 0;
    if (chain) result = hmm->forward(*chain,work.emissions,ll);
    else for (int t = 0; t < n; ++t) result += counts[t] * ll[t];
    if constexpr (Gradient) {
      if (!std::isfinite(result)) {
        gradient->setZero(coefficients);
        return result;
      }
      if (chain) hmm->smooth(*chain, true);
      for (int state = K-1; state >= 0; --state) {
        if (chain) {
          work.weights.resize(n);
          chain->state = state;
          for (int t = 0; t < int(hmm->scored.size()); ++t)
            if (hmm->scored[t] >= 0) work.weights[hmm->scored[t]] = chain->probabilities(t,state);
        }
        const Vec& weights = chain ? work.weights : counts;
        const int steps = z ? int(work.nodes[state].starts.size()) : 1;
        for (int i = steps-1; i >= 0; --i) {
          const bool last = state == K-1 && i+1 == steps;
          // Reverse the recording once per weighted state and the transition
          // probabilities once per sequence, including flat responses.
          if (chain) chain->seed = last && !hmm->fixed.size() ? &chain->edge_gradient : nullptr;
          if (z) {
            const auto& q = work.nodes[state];
            if (!last && i && q.offsets[i] == q.offsets[i+1]) continue;
            z->node = grid->nodes[i];
            z->counts = i == 0 ? weights.data() : nullptr;
            q.restore(i, work.derivative, offsets, weights);
          } else {
            work.derivative.swap(work.scores[state]);
            for (int t = 0; t < n; ++t)
              work.derivative.middleRows(offsets[t],offsets[t+1]-offsets[t]) *= weights[t];
          }
          if (!last) map(false);
          reverse(work.derivative, last ? *gradient : work.partial);
          if (!last) *gradient += work.partial;
        }
      }
    }
    return result;
  }
};

} // namespace byom
