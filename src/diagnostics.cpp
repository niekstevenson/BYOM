#include <boost/math/distributions/normal.hpp>
#include <byom/diagnostics.hpp>
#include <byom/parallel.hpp>
#include <byom/sampler.hpp>
#include <functional>
#include <unsupported/Eigen/FFT>

namespace byom {
namespace {
template<class Column>
Mat split_feature(int count, int c, Column column) {
  const int half = count / 2;
  Mat out(2 * c, half);
  for (int t = 0; t < half; ++t) {
    out.col(t).head(c) = column(t);
    out.col(t).tail(c) = column(count - half + t);
  }
  return out;
}
Mat split_feature(const std::vector<Mat>& trace, int feature) {
  return split_feature(trace.size(), trace.front().rows(), [&](int i) { return trace[i].col(feature); });
}
Mat ranks(const Mat& values, double* median = nullptr) {
  std::vector<std::pair<double, int>> order(values.size());
  for (int i = 0; i < values.size(); ++i)
    order[i] = {values.data()[i], i};
  std::sort(order.begin(), order.end());
  if (median) *median = .5 * (order[(order.size() - 1) / 2].first + order[order.size() / 2].first);
  Mat out(values.rows(), values.cols());
  boost::math::normal_distribution<double> nd;
  for (size_t first = 0; first < order.size();) {
    size_t last = first + 1;
    while (last < order.size() && order[last].first == order[first].first)
      ++last;
    double rank = 0.5 * (first + 1 + last),
           z = boost::math::quantile(nd,
                                     (rank - 0.375) / (values.size() + 0.25));
    for (size_t j = first; j < last; ++j)
      out.data()[order[j].second] = z;
    first = last;
  }
  return out;
}
void moments(const Mat &x, double &within, double &variance) {
  Vec mean = x.rowwise().mean();
  Mat centered = x.colwise() - mean;
  within = centered.squaredNorm() / (x.rows() * (x.cols() - 1));
  double between =
      x.cols() * (mean.array() - mean.mean()).square().sum() / (x.rows() - 1);
  variance = (x.cols() - 1.0) / x.cols() * within + between / x.cols();
}
double rhat(const Mat &x) {
  double w, v;
  moments(x, w, v);
  if (w == 0)
    return x.maxCoeff() == x.minCoeff()
               ? 1
               : std::numeric_limits<double>::infinity();
  return std::sqrt(v / w);
}
double ess(const Mat &x) {
  double w, v;
  moments(x, w, v);
  if (!(v > 0) || !std::isfinite(v))
    return x.maxCoeff() == x.minCoeff() ? x.size() : 0;
  int n = x.cols(), size = 1;
  while (size < 2 * n)
    size *= 2;
  Vec covariance = Vec::Zero(n);
  Eigen::FFT<double> fft;
  std::vector<double> input(size, 0), back;
  std::vector<std::complex<double>> transformed;
  for (int c = 0; c < x.rows(); ++c) {
    double mean = x.row(c).mean();
    for (int t = 0; t < n; ++t)
      input[t] = x(c, t) - mean;
    fft.fwd(transformed, input);
    for (auto &z : transformed)
      z = std::norm(z);
    fft.inv(back, transformed);
    for (int t = 0; t < n; ++t)
      covariance[t] += back[t] / (n * x.rows());
  }
  Vec rho = Vec::Ones(n) - (Vec::Constant(n, w) - covariance) / v;
  rho[0] = 1;
  double total = 0, previous = std::numeric_limits<double>::infinity();
  for (int lag = 0; lag < n - 1; lag += 2) {
    double pair = rho[lag] + rho[lag + 1];
    if (pair <= 0)
      break;
    pair = std::min(pair, previous);
    total += pair;
    previous = pair;
  }
  return std::min(double(x.size()), x.size() / std::max(1.0, -1 + 2 * total));
}
double split_rhat(const Mat& x, double* bulk, double* folded) {
  double median;
  const Mat z = ranks(x, &median);
  const Mat deviations = ranks((x.array() - median).abs().matrix());
  if (bulk) *bulk = ess(z);
  if (folded) *folded = ess(deviations);
  return std::max(rhat(z), rhat(deviations));
}
} // namespace
double mean_ess(const Mat& chains) {
  if (chains.rows() > 1) return ess(chains);
  const int half = chains.cols() / 2;
  Mat split(2, half);
  split.row(0) = chains.leftCols(half);
  split.row(1) = chains.rightCols(half);
  return ess(split);
}
Vec rank_rhat(const std::vector<Mat>& trace, int cores, Vec* bulk, Vec* folded) {
  Vec out(trace.front().cols());
  if (bulk) bulk->resize(out.size());
  if (folded) folded->resize(out.size());
  parallel_for(cores, out.size(), [&](int f) {
    out[f] = split_rhat(split_feature(trace, f), bulk ? &(*bulk)[f] : nullptr,
                       folded ? &(*folded)[f] : nullptr);
  });
  return out;
}

// Read each coordinate directly from the rolling window without copying the entire trace.
double MapTraining::max_rhat(int count, int cores) const {
  const auto first = recent.end() - count;
  const int chains = recent.back()->fixed.rows();
  double maximum = 0;
  for (auto member : {&TransportState::fixed, &TransportState::effects, &TransportState::covariance_coordinates}) {
    const auto block = std::mem_fn(member);
    Vec rhats(block(recent.back()).cols());
    if (!rhats.size()) continue;
    parallel_for(cores, rhats.size(), [&](int j) {
      auto column = [&](int i) { return block(first[i]).col(j); };
      rhats[j] = split_rhat(split_feature(count, chains, column), nullptr, nullptr);
    });
    maximum = std::max(maximum, rhats.maxCoeff());
  }
  return maximum;
}

Vec bulk_ess(const std::vector<Mat> &trace, int cores) {
  Vec out(trace.front().cols());
  parallel_for(cores, out.size(), [&](int f) {
    out[f] = ess(ranks(split_feature(trace, f)));
  });
  return out;
}

void sampling_diagnostics(const std::vector<Mat>& trace, int cores, Vec* rhats, Vec* bulk) {
  const int width = trace.front().cols();
  if (rhats) rhats->resize(width);
  if (bulk) bulk->resize(width);
  parallel_for(cores, width, [&](int j) {
    const Mat x = split_feature(trace, j);
    if (!x.allFinite() || (x.rowwise().maxCoeff().array() == x.rowwise().minCoeff().array()).any()) {
      if (rhats) (*rhats)[j] = std::numeric_limits<double>::infinity();
      if (bulk) (*bulk)[j] = 0;
    } else if (rhats) {
      (*rhats)[j] = split_rhat(x, bulk ? &(*bulk)[j] : nullptr, nullptr);
    } else if (bulk) {
      (*bulk)[j] = ess(ranks(x));
    }
  });
}

void covariance_diagnostics(const Model& model, const std::vector<Mat>& coordinates, int cores,
                            Vec* rhats, Vec* bulk) {
  const int n = coordinates.size(), chains = coordinates.front().rows();
  if (rhats) rhats->resize(model.covariance_dimension);
  if (bulk) bulk->resize(model.covariance_dimension);
  for (const auto& term : model.terms) {
    const int start = term.covariance_offset, width = term.covariance_dimension();
    std::vector<Mat> trace(n, Mat(chains, width));
    parallel_for(cores, n, [&](int t) {
      const auto block = coordinates[t].middleCols(start, width);
      // Custom matrices can have fixed entries. Monitor their free coordinates.
      if (term.covariance.custom()) {
        trace[t] = block;
        return;
      }
      for (int c = 0; c < chains; ++c) {
        const Mat L = term.covariance.factor(block.row(c).transpose());
        const Mat sigma = L * L.transpose();
        int k = 0;
        for (int i = 0; i < term.dimension(); ++i)
          for (int j = 0; j <= i; ++j) trace[t](c, k++) = sigma(i, j);
      }
    });
    Vec r, e;
    sampling_diagnostics(trace, cores, rhats ? &r : nullptr, bulk ? &e : nullptr);
    if (rhats) rhats->segment(start, width) = r;
    if (bulk) bulk->segment(start, width) = e;
  }
}

SamplingCheck check_sampling(const Model& model, const Draws& draws, const SamplerOptions& options) {
  SamplingCheck check;
  if (draws.fixed.size() < 6) return check;
  Vec rhat, ess;
  auto review = [&](const auto& trace, bool covariance = false) {
    if (!trace.front().cols()) return;
    Vec* r = options.rhat ? &rhat : nullptr;
    Vec* e = options.ess ? &ess : nullptr;
    if (covariance) covariance_diagnostics(model, trace, options.cores, r, e);
    else sampling_diagnostics(trace, options.cores, r, e);
    if (r) check.max_rhat = std::fmax(check.max_rhat, rhat.maxCoeff());
    if (e) check.min_bulk_ess = std::fmin(check.min_bulk_ess, ess.minCoeff());
  };
  review(draws.fixed);
  review(draws.effects);
  review(draws.covariance_coordinates, true);
  check.met = (!options.rhat || check.max_rhat < *options.rhat) &&
              (!options.ess || check.min_bulk_ess >= *options.ess);
  return check;
}
} // namespace byom
