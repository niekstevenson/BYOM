#pragma once
#include "observation.hpp"
#include <Rcpp.h>
#include <numeric>

namespace byom {

struct StateWorkspace {
  int state = 0, last = -1;
  bool prepare = true, logarithmic = false;
  RNG* rng = nullptr;
  Mat transition, edge_gradient, filtered, probabilities;
  Vec predicted;
  const Mat* seed = nullptr;
};

// One state per observation. Logits are ordered by origin, skipping the
// diagonal (the reference). Each transition uses the arriving trial's design.
struct Markov {
  std::vector<std::string> labels;
  Mat codes, fixed;
  Vec initial;
  // Leave exponent range for products in the forward and backward passes.
  static constexpr double min_probability = 1e-100;
  bool log_fixed = false;
  std::shared_ptr<const ObservationRows> rows;
  std::vector<int> scored, starts, transition_row;
  int k;
  Markov(const Rcpp::List& spec, const MappingPlan& plan,
         const std::shared_ptr<const ObservationRows>& layout) : rows(layout) {
    using namespace Rcpp;
    List h = spec["hmm"];
    labels = as<std::vector<std::string>>(h["states"]);
    NumericVector p = h["initial"]; initial = Eigen::Map<const Vec>(p.begin(),p.size());
    k = initial.size();
    if (!Rf_isNull(h["transition"])) {
      NumericMatrix x = as<NumericMatrix>(h["transition"]);
      fixed = Eigen::Map<const Mat>(x.begin(),k,k);
    }
    // Structural zeros can isolate a state for arbitrarily long sequences.
    log_fixed = initial.minCoeff() < min_probability || (fixed.size() && fixed.minCoeff() < min_probability);
    if (log_fixed && fixed.size()) fixed = fixed.array().log();
    const int n = rows->offsets.size()-1;
    starts = as<std::vector<int>>(spec["sequence"]);
    if (int(starts.size()) != n) stop("Supply one sequence label per observation.");
    scored.resize(n, -1);
    if (plan.output_rows.empty()) std::iota(scored.begin(), scored.end(), 0);
    else {
      int i = 0;
      for (int r : plan.output_rows) {
        int t = rows->observation[r];
        if (rows->offsets[t] == r) scored[t] = i++;
      }
    }
  }

  template<class Row> void probabilities(const Mat& x, int row, int from, Row out, bool logarithmic = false) const {
    int j = from * (k-1);
    for (int b = 0; b < k; ++b) out[b] = b == from ? 0. : x(row,j++);
    const double m = out.maxCoeff();
    out.array() -= m;
    if (logarithmic) out.array() -= std::log(out.array().exp().sum());
    else {
      out.array() = out.array().exp();
      out /= out.sum();
    }
  }

  bool reset(int t) const { return !t || starts[t] != starts[t-1]; }

  // Compile one softmax per distinct row of transition predictors.
  void bind(const std::vector<int>& index) {
    if (fixed.size()) return;
    transition_row.resize(starts.size());
    for (int t = 0; t < int(starts.size()); ++t) transition_row[t] = index[rows->offsets[t]];
  }

  void transitions(const Mat& in, StateWorkspace& w) const {
    w.logarithmic = log_fixed;
    if (fixed.size()) return;
    // The largest possible within-row logit gap is twice the maximum magnitude.
    w.logarithmic |= 2 * in.cwiseAbs().maxCoeff() > -std::log(k * min_probability);
    w.transition.resize(k, k * in.rows());
    for (int r = 0; r < in.rows(); ++r)
      for (int a = 0; a < k; ++a) probabilities(in, r, a, w.transition.row(a).segment(r*k,k), w.logarithmic);
  }

  // Incoming transition weights for each destination are contiguous.
  const double* incoming(const StateWorkspace& w, int t) const {
    return fixed.size() ? fixed.data() : w.transition.data() + transition_row[t]*k*k;
  }

  double forward(StateWorkspace& w, const Mat& emissions, std::vector<double>& ll) const {
    return w.logarithmic ? filter<true>(w, emissions, ll) : filter<false>(w, emissions, ll);
  }

  // Normalize at each observation. The forward increments sum to the sequence
  // log likelihood. A missing emission advances the chain with unit likelihood.
  template<bool Log>
  double filter(StateWorkspace& w, const Mat& emissions, std::vector<double>& ll) const {
    const int n = starts.size();
    w.filtered.resize(k,n);
    w.predicted.resize(k);
    double total = 0;
    for (int t = 0; t < n; ++t) {
      auto current = w.filtered.col(t);
      if (reset(t)) {
        if constexpr (Log) current = initial.array().log();
        else current = initial;
      } else {
        const auto* tr = incoming(w,t);
        for (int b = 0; b < k; ++b) {
          Eigen::Map<const Vec> incoming(tr + b*k, k);
          if constexpr (Log) {
            w.predicted = w.filtered.col(t-1) + incoming;
            current[b] = logsumexp(w.predicted);
          } else current[b] = w.filtered.col(t-1).dot(incoming);
        }
      }
      int r = scored[t];
      double scale;
      if constexpr (Log) {
        if (r >= 0) current += emissions.row(r).transpose();
        scale = logsumexp(current);
        current.array() -= scale;
      } else {
        const double peak = r < 0 ? 0 : emissions.row(r).maxCoeff();
        if (r >= 0) for (int b = 0; b < k; ++b)
          current[b] *= std::exp(emissions(r,b) - peak);
        const double mass = current.sum();
        current /= mass;
        scale = peak + std::log(mass);
      }
      if (!std::isfinite(scale)) {
        std::fill(ll.begin(),ll.end(),neg_inf);
        return neg_inf;
      }
      if (r >= 0) total += ll[r] = scale;
    }
    return total;
  }

  // Some vectorized exp implementations round exp(-Inf) to a subnormal.
  // Structural zeros must stay exactly zero in the backward recursion.
  template<class Vector> static void exponentiate(Vector& x) {
    for (int i = 0; i < x.size(); ++i) x[i] = std::exp(x[i]);
  }

  // p(S[t-1]=a | S[t]=b, y) is proportional to filter[t-1,a] * P[t,a,b].
  // Accumulate derivatives of row logits as expected counts minus fitted counts.
  void smooth(StateWorkspace& w, bool gradient) const {
    const int n = starts.size();
    w.probabilities.resize(n,k);
    const bool learn = gradient && !fixed.size();
    if (learn) w.edge_gradient.setZero(w.transition.cols()/k,k*(k-1));
    for (int t = n-1; t >= 0; --t) {
      auto current = w.probabilities.row(t);
      if (t == n-1 || reset(t+1)) {
        current = w.filtered.col(t).transpose();
        if (w.logarithmic) exponentiate(current);
      }
      if (reset(t)) continue;
      const auto* tr = incoming(w,t);
      auto prev = w.probabilities.row(t-1);
      prev.setZero();
      for (int b = 0; b < k; ++b) {
        if (current[b] == 0) continue;
        Eigen::Map<const Vec> incoming(tr + b*k, k);
        if (w.logarithmic) {
          w.predicted = w.filtered.col(t-1) + incoming;
          w.predicted.array() -= w.predicted.maxCoeff();
          exponentiate(w.predicted);
        } else w.predicted = w.filtered.col(t-1).cwiseProduct(incoming);
        const double scale = current[b] / w.predicted.sum();
        for (int a = 0; a < k; ++a) {
          const double mass = w.predicted[a] * scale;
          prev[a] += mass;
          if (learn && a != b) w.edge_gradient(transition_row[t],a*(k-1)+b-(b>a)) += mass;
        }
      }
      if (learn) {
        int j = 0;
        for (int a = 0; a < k; ++a)
          for (int b = 0; b < k; ++b) if (a != b)
            w.edge_gradient(transition_row[t],j++) -= prev[a] * (w.logarithmic ? std::exp(tr[b*k+a]) : tr[b*k+a]);
      }
    }
  }

  void simulate(const Mat& in, Eigen::Ref<Mat> out, StateWorkspace& w, int row) const {
    int t = rows->observation[row];
    if (w.last != t) {
      w.last = t;
      w.predicted.resize(k);
      if (reset(t)) w.predicted = initial;
      else if (fixed.size()) {
        w.predicted = fixed.row(w.state).transpose();
        if (log_fixed) exponentiate(w.predicted);
      } else probabilities(in,0,w.state,w.predicted.col(0));
      double u = w.rng ? uniform(*w.rng) : R::runif(0,1);
      int b = 0;
      while (b < k-1 && (u -= w.predicted[b]) > 0) ++b;
      w.state = b;
    }
    out.row(0) = codes.row(w.state);
  }
};

// Only HMM providers expose a smoother. The sampler sees its usual likelihood.
struct Smoother {
  std::vector<std::string> labels;
  std::function<void(int, const Mat&, Mat&)> accumulate;
};

inline void attach_smoother(SEXP pointer, const Markov& chain, decltype(Smoother::accumulate) read) {
  Rcpp::XPtr<Smoother> smoother(new Smoother{chain.labels,std::move(read)}, true,
                               Rf_install("BYOM::Smoother"));
  Rf_setAttrib(pointer,Rf_install("smoother"),smoother);
}

inline std::shared_ptr<Markov> add_hmm(MappingPlan& plan, const Rcpp::List& spec,
                                       const std::shared_ptr<const ObservationRows>& rows) {
  using namespace Rcpp;
  auto h = std::make_shared<Markov>(spec, plan, rows);
  List m = spec["hmm"], terms = spec["multipliers"];
  NumericMatrix codes = terms.attr("states");
  h->codes = Eigen::Map<const Mat>(codes.begin(), codes.nrow(), codes.ncol());
  if (codes.nrow() != h->k) stop("State contrasts do not match the HMM.");
  MappingOperation op;
  op.name = "hmm";
  op.phase = MappingPhase::Transform;
  op.inputs = as<std::vector<std::string>>(m["parameters"]);
  for (const auto& key : as<std::vector<std::string>>(colnames(codes)))
    op.outputs.push_back("data:" + key);
  op.rowwise = op.varying = op.compact_varying = op.affine_signal = true;
  op.prepare = []() { return std::make_shared<StateWorkspace>(); };
  op.apply = [h](const Mat& in, Eigen::Ref<Mat> out, void* state) {
    auto& w = *static_cast<StateWorkspace*>(state);
    if (w.prepare) {
      h->transitions(in,w);
      w.prepare = false;
    }
    out.rowwise() = h->codes.row(w.state);
  };
  op.reverse = [](const Mat&, const Mat&, Eigen::Ref<Mat> out, void* state) {
    const auto& w = *static_cast<StateWorkspace*>(state);
    if (w.seed) out = *w.seed;
    else out.setZero();
  };
  op.reset = [](void* state) { static_cast<StateWorkspace*>(state)->last = -1; };
  op.step = [h](const Mat& in, Eigen::Ref<Mat> out, void* state, int row) {
    h->simulate(in,out,*static_cast<StateWorkspace*>(state),row);
  };
  plan.operations.push_back(std::move(op));
  return h;
}

} // namespace byom
