#include <boost/math/distributions/normal.hpp>
#include <byom/diagnostics.hpp>
#include <byom/parallel.hpp>
#include <byom/sampler.hpp>
#include <unsupported/Eigen/FFT>

namespace byom {
namespace {
Mat split_feature(const std::vector<Mat> &trace, int feature) {
  int half = trace.size() / 2, c = trace.front().rows();
  Mat out(2 * c, half);
  for (int t = 0; t < half; ++t) {
    out.col(t).head(c) = trace[t].col(feature);
    out.col(t).tail(c) = trace[trace.size() - half + t].col(feature);
  }
  return out;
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

SamplingCheck check_sampling(const Model& model, const Draws& draws, const SamplerOptions& options) {
  SamplingCheck check;
  const int n = draws.fixed.size();
  if (n < 6) return check;

  auto review = [&](const std::vector<Mat>& trace) {
    const int width = trace.front().cols();
    if (!width) return;
    Vec rhats, sizes;
    sampling_diagnostics(trace, options.cores, options.rhat ? &rhats : nullptr, options.ess ? &sizes : nullptr);
    if (options.rhat) check.max_rhat = std::fmax(check.max_rhat, rhats.maxCoeff());
    if (options.ess) check.min_bulk_ess = std::fmin(check.min_bulk_ess, sizes.minCoeff());
  };
  review(draws.fixed);
  review(draws.effects);
  // Structured covariances can have fixed entries. Monitor their free parameters.
  for (const auto& term : model.terms) {
    if (term.covariance.custom()) {
      std::vector<Mat> parameters;
      parameters.reserve(n);
      for (const auto& row : draws.covariance)
        parameters.push_back(row.middleCols(term.covariance_offset, term.covariance_dimension()));
      review(parameters);
      continue;
    }
    const int d = term.dimension(), width = term.covariance_entries();
    std::vector<Mat> covariance(n, Mat(options.chains, width));
    parallel_for(options.cores, n, [&](int t) {
      for (int c = 0; c < options.chains; ++c) {
        const Mat L = term.covariance.factor(draws.covariance[t].row(c)
            .segment(term.covariance_offset, term.covariance_dimension()).transpose());
        const Mat sigma = L * L.transpose();
        int k = 0;
        for (int i = 0; i < d; ++i)
          for (int j = 0; j <= i; ++j) covariance[t](c, k++) = sigma(i, j);
      }
    });
    review(covariance);
  }
  check.met = (!options.rhat || check.max_rhat < *options.rhat) &&
              (!options.ess || check.min_bulk_ess >= *options.ess);
  return check;
}
} // namespace byom
