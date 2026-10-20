#include <boost/math/distributions/normal.hpp>
#include <byom/diagnostics.hpp>
#include <byom/parallel.hpp>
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
Mat ranks(const Mat &values) {
  std::vector<std::pair<double, int>> order(values.size());
  for (int i = 0; i < values.size(); ++i)
    order[i] = {values.data()[i], i};
  std::sort(order.begin(), order.end());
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
Mat folded(const Mat& x) {
  std::vector<double> sorted(x.data(), x.data() + x.size());
  std::sort(sorted.begin(), sorted.end());
  const double median = .5 * (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]);
  return (x.array() - median).abs().matrix();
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
  for (int c = 0; c < x.rows(); ++c) {
    std::vector<double> input(size, 0), back;
    std::vector<std::complex<double>> transformed;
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
} // namespace
double mean_ess(const Mat& chains) {
  if (chains.rows() > 1) return ess(chains);
  const int half = chains.cols() / 2;
  Mat split(2, half);
  split.row(0) = chains.leftCols(half);
  split.row(1) = chains.rightCols(half);
  return ess(split);
}
Vec rank_rhat(const std::vector<Mat> &trace, int cores) {
  Vec out(trace.front().cols());
  parallel_for(cores, out.size(), [&](int f) {
    Mat x = split_feature(trace, f);
    out[f] = std::max(rhat(ranks(x)), rhat(ranks(folded(x))));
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
Vec folded_ess(const std::vector<Mat>& trace, int cores) {
  Vec out(trace.front().cols());
  parallel_for(cores, out.size(), [&](int f) {
    out[f] = ess(ranks(folded(split_feature(trace, f))));
  });
  return out;
}
} // namespace byom
