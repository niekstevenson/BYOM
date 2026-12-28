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

// The provider returns one score per observation and gradients in parameter order.
struct MarginalScratch {
  std::vector<QuadratureScratch> nodes;
  std::vector<Mat> scores;
  Mat derivative, emissions, base, slope, jacobian;
  Vec weights, partial, gradient;

  // The two basis mappings include every coefficient, design and interaction.
  // Apply the final link and its derivative at the actual integration node.
  template<bool Gradient>
  void project(const std::vector<std::pair<int,LinkTransform>>& links, double u, double* parameters,
               const std::vector<int>& offsets, const int* done) {
    for (int c = 0; c < int(links.size()); ++c) {
      const auto& link = links[c].second;
      Eigen::Map<Vec> y(parameters + base.rows()*links[c].first, base.rows());
      if (link.identity()) {
        y = base.col(c) + u*slope.col(c);
        continue;
      }
      auto transform = [&](int r) {
        const double x = base(r,c) + u*slope(r,c);
        y[r] = link.apply(x);
        if constexpr (Gradient)
          jacobian(r,c) = link.link == Link::Exp && link.offset == 0 ? y[r] : link.derivative(x);
      };
      if (!done) {
        for (int r = 0; r < y.size(); ++r) transform(r);
      } else for (int t = 0; t+1 < int(offsets.size()); ++t)
        if (!done[t]) for (int r = offsets[t]; r < offsets[t+1]; ++r) transform(r);
    }
  }
};

struct Marginal {
  std::shared_ptr<const Measurement> measurement;
  std::shared_ptr<Markov> hmm;
  int signal_index = -1, state_index = -1;
  std::vector<int> offsets;
  std::vector<std::pair<int,LinkTransform>> links;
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
    if (measurement) {
      signal_index = plan.operation_index("measurement");
      links = plan.signal_links();
    }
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
                  double floor, std::vector<double>& ll, Vec* gradient, double* parameters,
                  Map map, Score score, Reverse reverse) const {
    auto* z = signal(scratch);
    const int n = counts.size();
    auto* chain = states(scratch);
    const int K = chain ? hmm->k : 1;
    const bool affine = !links.empty();
    if (z) z->condition = true;
    scratch.linear_outputs = affine;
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
        const int rows = offsets.back();
        if (affine) {
          work.base.resize(rows,links.size());
          work.slope.resize(rows,links.size());
          if constexpr (Gradient) work.jacobian.resize(rows,links.size());
          z->node = 0;
          map(state == 0);
          z->condition = false;
          for (int c = 0; c < int(links.size()); ++c)
            work.base.col(c) = Eigen::Map<Vec>(parameters + rows*links[c].first,rows);
          z->node = 1;
          map(false);
          for (int c = 0; c < int(links.size()); ++c) {
            Eigen::Map<const Vec> at_one(parameters + rows*links[c].first,rows);
            // Equal infinite constants (e.g. log zero) have zero slope.
            const auto base = work.base.col(c);
            work.slope.col(c) = (at_one.array() == base.array()).select(0., at_one - base);
          }
        }
        int k = 0;
        for (int j = 0; j < int(grid->ends.size()); ++j) {
          const int end = grid->ends[j];
          const int* finished = j >= 2 ? q.used.data() : nullptr;
          for (; k < end; ++k) {
            z->node = grid->nodes[k];
            if (!affine) {
              map(k == 0 && state == 0);
              z->condition = false;
            } else work.project<Gradient>(links, z->node, parameters, offsets, finished);
            score(finished);
            if constexpr (Gradient) {
              for (int c = 0; c < int(links.size()); ++c) {
                const auto& [column, link] = links[c];
                if (!link.identity())
                  work.derivative.col(column).array() *= work.jacobian.col(c).array();
              }
              if (!affine) q.begin();
              else if (!k) {
                q.at_zero.setZero(rows,work.derivative.cols());
                q.at_one.setZero(rows,work.derivative.cols());
              }
            }
            for (int t = 0; t < n; ++t) {
              if (q.used[t]) continue;
              const bool active = std::isfinite(ll[t]) && ll[t] > floor;
              const double w = grid->log_weights[k] + (active ? ll[t] : floor);
              q.add<Gradient>(t,w,z->node,work.derivative,offsets,active,affine);
            }
          }
          if (!q.refine(end, grid->normalizer[j], floor, j+1 == int(grid->ends.size()))) break;
        }
        for (int t = 0; t < n; ++t)
          ll[t] = z->trials[measurement->trial(t)].log_density + q.previous[t];
        if constexpr (Gradient) if (!affine) q.offsets.push_back(q.trials.size());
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
        scratch.linear_outputs = false;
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
        const int steps = !z ? 1 : affine ? 2 : int(work.nodes[state].starts.size());
        for (int i = steps-1; i >= 0; --i) {
          const bool last = state == K-1 && i+1 == steps;
          // Reverse the recording once per weighted state and the transition
          // probabilities once per sequence, including flat responses.
          if (chain) chain->seed = last && !hmm->fixed.size() ? &chain->edge_gradient : nullptr;
          if (z) z->counts = i == 0 ? weights.data() : nullptr;
          if (affine) {
            auto& q = work.nodes[state];
            z->node = i;
            work.derivative.swap(i ? q.at_one : q.at_zero);
            for (int t = 0; t < n; ++t)
              work.derivative.middleRows(offsets[t],offsets[t+1]-offsets[t]) *= weights[t] * q.sum[t];
          } else if (z) {
            const auto& q = work.nodes[state];
            if (!last && i && q.offsets[i] == q.offsets[i+1]) continue;
            z->node = grid->nodes[i];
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
    scratch.linear_outputs = false;
    return result;
  }
};

// Native model packages can supply compiled plans with their own operations.
// A factor with no scored observations has an empty index and contributes zero.
struct ObservationModel {
  struct Factor {
    MappingPlan plan;
    Marginal latent;
    std::vector<int> index;
    // Simulation only. Optional input factor and output position per observation.
    std::vector<int> units, positions;
    bool dynamic = false;

    // Without a global index, the provider owns a compact table per factor.
    void observations(std::vector<int> offsets, const std::vector<int>& counts) {
      if (index.empty()) {
        index.resize(counts.size());
        std::iota(index.begin(), index.end(), 0);
      }
      if (index.size() != counts.size() || offsets.size() != counts.size()+1)
        throw std::invalid_argument("Inconsistent observation layout");
      latent.offsets = std::move(offsets);
      const Eigen::Map<const IVec> weights(counts.data(), counts.size());
      if (latent.measurement || latent.hmm || !weights.isOnes())
        latent.counts = weights.cast<double>();
    }
  };
  Observations obs;
  Vec coefficients;
  std::vector<Factor> factors;
  std::unique_ptr<Quadrature> grid;
};

} // namespace byom
