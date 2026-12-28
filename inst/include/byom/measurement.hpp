#pragma once
#include "observation.hpp"
#include <Rcpp.h>

namespace byom {

// y = intercept + loading * z + error, z ~ N(mu, sd^2).
// Integrate under z | y, so a precise recording concentrates the nodes
// around the trial's signal without requiring a finer integration grid.
struct ConditionalSignal {
  double inv_sd, residual, p, q, mean, sd, log_density;

  void condition(double y, double mu, double tau, double a, double b, double error) {
    const double h = std::hypot(b * tau, error);
    inv_sd = 1 / h;
    residual = (y - a - b * mu) * inv_sd;
    p = b * tau * inv_sd;
    q = error * inv_sd;
    mean = mu + tau * p * residual;
    sd = tau * q;
    log_density = -0.9189385332046727 - std::log(h) - 0.5 * residual * residual;
    if (!(tau > 0 && error > 0 && std::isfinite(log_density)))
      log_density = -INFINITY;
  }

  // Reverse both z = mean + sd * u and the marginal log density of y.
  void reverse(const Mat& in, Eigen::Ref<Mat> out, int row,
               double u, double dz, double weight) const {
    const double mu = in(row, 0), tau = in(row, 1), b = in(row, 3);
    const double dr = dz * tau * p - weight * residual;
    const double dp = dz * tau * residual, dq = dz * tau * u;
    const double dh = -(weight + dr * residual + dp * p + dq * q) * inv_sd;
    const double dt = dp * inv_sd + p * dh, dy = dr * inv_sd;
    out(row, 0) = dz - b * dy;
    out(row, 1) = dz * (p * residual + q * u) + b * dt;
    out(row, 2) = -dy;
    out(row, 3) = tau * dt - mu * dy;
    if (in.cols() == 5) out(row, 4) = dq * inv_sd + q * dh;
  }
};

struct SignalWorkspace {
  std::vector<ConditionalSignal> trials;
  double node = 0;
  bool condition = true;
  const double* counts = nullptr;
  int last = -1;
  RNG* rng = nullptr;
  double z, y;
  explicit SignalWorkspace(int n) : trials(n) {}
};

struct Measurement {
  std::string column;
  std::shared_ptr<const ObservationRows> rows;
  std::vector<double> observed, errors;
  std::vector<int> selected;
  bool conditional;
  double error(const Mat& in, int row, int trial) const {
    return errors.empty() ? in(row, 4) : errors[trial];
  }
  int trial(int i) const { return selected.empty() ? i : selected[i]; }
};

inline std::shared_ptr<Measurement> add_measurement(MappingPlan& plan,
    const Rcpp::List& spec, const Rcpp::DataFrame& data,
    const std::shared_ptr<const ObservationRows>& rows) {
  using namespace Rcpp;
  List m = spec["measurement"];
  auto model = std::make_shared<Measurement>();
  model->column = as<std::string>(m["column"]);
  model->rows = rows;
  const auto& offsets = rows->offsets;
  const int trials = offsets.size()-1;
  model->conditional = spec.containsElementNamed("condition_measurement") && as<bool>(spec["condition_measurement"]);
  IntegerVector index;
  if (spec.containsElementNamed("index")) index = spec["index"];
  auto column = [&](SEXP name) {
    NumericVector values = as<NumericVector>(data[as<std::string>(name)]);
    std::vector<double> out(trials);
    for (int t = 0; t < trials; ++t) out[t] = values[index.size() ? index[t]-1 : offsets[t]];
    return out;
  };
  if (data.containsElementNamed(model->column.c_str())) model->observed = column(m["column"]);
  SEXP error = m["error"];
  if (TYPEOF(error) == STRSXP) model->errors = column(error);
  else if (!Rf_isNull(error)) model->errors.assign(trials, as<double>(error));
  if (!plan.output_rows.empty())
    for (int i : plan.output_rows) if (offsets[model->rows->observation[i]] == i)
      model->selected.push_back(model->rows->observation[i]);

  MappingOperation op;
  op.name = "measurement";
  op.inputs = as<std::vector<std::string>>(m["parameters"]);
  op.outputs = {"data:" + as<std::string>(m["name"])};
  op.phase = MappingPhase::Transform;
  op.rowwise = op.varying = op.affine_signal = true;
  op.prepare = [trials]() { return std::make_shared<SignalWorkspace>(trials); };
  op.apply = [model](const Mat& in, Eigen::Ref<Mat> out, void* state) {
    auto& w = *static_cast<SignalWorkspace*>(state);
    const auto& offset = model->rows->offsets;
    if (w.condition)
      for (int t = 0; t < int(w.trials.size()); ++t) {
        const int r = offset[t];
        w.trials[t].condition(model->observed[t], in(r,0), in(r,1), in(r,2), in(r,3), model->error(in, r, t));
      }
    for (int t = 0; t < int(w.trials.size()); ++t) {
      const int r = offset[t], block = offset[t+1]-r;
      const auto& x = w.trials[t];
      out.col(0).segment(r, block).setConstant(x.mean + x.sd * w.node);
    }
  };
  op.reverse = [model](const Mat& in, const Mat& adj,
                       Eigen::Ref<Mat> out, void* state) {
    const auto& w = *static_cast<SignalWorkspace*>(state);
    const int n = model->selected.empty() ? w.trials.size() : model->selected.size();
    const auto& offset = model->rows->offsets;
    if (n != out.rows()) out.setZero();
    for (int i = 0; i < n; ++i) {
      const int t = model->trial(i), r = offset[t], block = offset[t+1]-r;
      const double weight = w.counts ? w.counts[i] : 0;
      w.trials[t].reverse(in, out, r, w.node, adj.col(0).segment(r, block).sum(), weight);
    }
  };
  op.reset = [](void* state) { static_cast<SignalWorkspace*>(state)->last = -1; };
  op.step = [model](const Mat& in, Eigen::Ref<Mat> out, void* state, int row) {
    auto& w = *static_cast<SignalWorkspace*>(state);
    const int t = model->rows->observation[row];
    if (w.last != t) {
      w.last = t;
      const double mu = in(0,0), tau = in(0,1), a = in(0,2), b = in(0,3), e = model->error(in, 0, t);
      if (!(e > 0 && tau > 0)) throw std::domain_error("Signal and measurement SDs must be positive.");
      auto sample = [&](double m, double sd) {
        return m + sd * normal(*w.rng);
      };
      if (model->conditional) {
        w.y = model->observed[t];
        auto& x = w.trials[t];
        x.condition(w.y, mu, tau, a, b, e);
        w.z = sample(x.mean, x.sd);
      } else {
        w.z = sample(mu, tau);
        w.y = sample(a + b * w.z, e);
      }
    }
    out(0,0) = w.z;
  };
  plan.operations.push_back(std::move(op));
  return model;
}

struct QuadratureScratch {
  // For eta(u) = (1-u) eta(0) + u eta(1), two accumulated gradients
  // suffice. Nonlinear mappings keep the active node scores for replay.
  Mat at_zero, at_one;
  IVec used;
  Vec previous, peak, sum, moment, square, previous_mean, previous_square;
  std::vector<int> trials;
  std::vector<double> weights, gradients;
  std::vector<size_t> offsets, starts;

  void reset(int n) {
    used.setZero(n);
    previous.setConstant(n, neg_inf);
    moment.setZero(n);
    previous_mean.setZero(n);
    square.setZero(n);
    previous_square.setZero(n);
    peak.setConstant(n, -INFINITY);
    sum.setZero(n);
    trials.clear();
    weights.clear();
    gradients.clear();
    offsets.clear();
    starts.clear();
  }

  void begin() {
    offsets.push_back(trials.size());
    starts.push_back(gradients.size());
  }

  template<bool Gradient>
  void add(int t, double w, double u, const Mat& g, const std::vector<int>& rows,
           bool active, bool affine) {
    if (w == neg_inf) return;
    const double a = w > peak[t] ? std::exp(peak[t] - w) : 1;
    const double b = w > peak[t] ? 1 : std::exp(w - peak[t]);
    peak[t] = std::max(peak[t], w);
    sum[t] = a * sum[t] + b;
    moment[t] = a * moment[t] + b * u;
    square[t] = a * square[t] + b * u * u;
    if constexpr (Gradient) {
      if (!affine) {
        if (active) save(t,w,g,rows);
        return;
      }
      for (int c = 0; c < g.cols(); ++c)
        for (int r = rows[t]; r < rows[t+1]; ++r) {
          const double v = active ? b * g(r,c) : 0;
          at_zero(r,c) = a * at_zero(r,c) + (1-u) * v;
          at_one(r,c) = a * at_one(r,c) + u * v;
        }
    }
  }

  // Two grids can agree on mass by chance. Require the first two moments
  // of the standardized signal to stabilize too, especially near RT bounds.
  bool refine(int end, double normalizer, double floor, bool last) {
    bool more = false;
    for (int t = 0; t < used.size(); ++t) {
      if (used[t]) continue;
      const double total = peak[t] + std::log(sum[t]);
      const double integral = total - normalizer;
      const double inverse = sum[t] > 0 ? 1 / sum[t] : 0;
      const double mean = moment[t] * inverse, second = square[t] * inverse;
      const bool stable = integral > floor + 1e-5 && std::abs(integral - previous[t]) < 1e-4 &&
        std::abs(mean - previous_mean[t]) < 3e-4 && std::abs(second - previous_square[t]) < 3e-4;
      // Keep refining concentrated peaks when one node carries over 1/4 of the mass.
      if (last || stable || (end >= 639 && sum[t] >= 4)) {
        used[t] = end;
        peak[t] = total;
        // Store the reciprocal for both affine pullbacks. Impossible
        // emissions contribute zero even when every node has zero mass.
        sum[t] = inverse;
      } else more = true;
      previous[t] = integral;
      previous_mean[t] = mean;
      previous_square[t] = second;
    }
    return more;
  }

  void save(int t, double w, const Mat& g, const std::vector<int>& rows) {
    trials.push_back(t);
    weights.push_back(w);
    for (int c = 0; c < g.cols(); ++c)
      for (int a = rows[t]; a < rows[t+1]; ++a)
        gradients.push_back(g(a,c));
  }

  void restore(int i, Mat& g, const std::vector<int>& rows, const Vec& counts) const {
    if (offsets[i+1] - offsets[i] != rows.size()-1) g.setZero();
    size_t pos = starts[i];
    for (size_t r = offsets[i]; r < offsets[i+1]; ++r) {
      const int t = trials[r];
      const double mass = counts[t] * std::exp(weights[r] - peak[t]);
      for (int c = 0; c < g.cols(); ++c)
        for (int a = rows[t]; a < rows[t+1]; ++a)
          g(a, c) = mass * gradients[pos++];
    }
  }
};

// One grid per likelihood provider, one reusable workspace per worker.
struct Quadrature {
  std::vector<double> nodes, log_weights, normalizer;
  std::vector<int> ends;

  explicit Quadrature(const Rcpp::List& m)
    : nodes(Rcpp::as<std::vector<double>>(m["nodes"])),
      log_weights(Rcpp::as<std::vector<double>>(m["log_weights"])),
      normalizer(Rcpp::as<std::vector<double>>(m["normalizer"])),
      ends(Rcpp::as<std::vector<int>>(m["ends"])) {}
};

} // namespace byom
