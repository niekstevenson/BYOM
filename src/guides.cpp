#include <byom/parallel.hpp>
#include <Eigen/SVD>
#include <byom/guides.hpp>

namespace byom {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
double bounded_minimum(const std::function<double(double)> &f, double lo, double hi) {
  const double ratio = (std::sqrt(5.0) - 1) / 2;
  double a = hi - ratio * (hi - lo), b = lo + ratio * (hi - lo), fa = f(a), fb = f(b);
  for (int i = 0; i < 150 && hi - lo > 1e-8 * (1 + std::abs(a) + std::abs(b)); ++i) {
    if (fa < fb) {
      hi = b;
      b = a;
      fb = fa;
      a = hi - ratio * (hi - lo);
      fa = f(a);
    } else {
      lo = a;
      a = b;
      fa = fb;
      b = lo + ratio * (hi - lo);
      fb = f(b);
    }
  }
  return fa < fb ? a : b;
}
double overlap_loss(double r) { return -std::expm1(-std::abs(r)); }
double median(Vec x) {
  std::sort(x.data(), x.data() + x.size());
  const auto n = x.size();
  return n % 2 ? x[n / 2] : .5 * (x[n / 2 - 1] + x[n / 2]);
}
Candidate reference_candidate(RNG &rng, const Vec &current, double scale, const Conditional &q) {
  Vec white = q.precision_chol.transpose() * (current - q.mean);
  const double old_radius = white.squaredNorm();
  const double mixing = gamma(rng, .5 * (5 + current.size()), 2 / (5 + old_radius));
  Vec innovation = q.precision_chol.transpose().triangularView<Eigen::Upper>().solve(
                       normal_vector(rng, current.size())) /
                   std::sqrt(mixing);
  Vec value = q.mean + std::sqrt(1 - scale * scale) * (current - q.mean) + scale * innovation;
  white = q.precision_chol.transpose() * (value - q.mean);
  const double correction = .5 * (5 + current.size()) *
                            (std::log1p(white.squaredNorm() / 5) - std::log1p(old_radius / 5));
  return {std::move(value), correction};
}
Vec component_logs(const Vec &x, const std::vector<Conditional> &refs) {
  Vec out(refs.size());
  for (size_t j = 0; j < refs.size(); ++j) {
    const auto &r = refs[j];
    const double q = (r.precision_chol.transpose() * (x - r.mean)).squaredNorm();
    out[j] =
        r.precision_chol.diagonal().array().log().sum() - .5 * (5 + x.size()) * std::log1p(q / 5);
  }
  return out;
}
template<class Reference>
Candidate mixture_candidate(RNG& rng, const Vec& current, double scale, int count,
                            const Reference& reference) {
  if (count == 1 || uniform(rng) < .8)
    return reference_candidate(rng, current, scale, reference(0));
  std::vector<Conditional> refs;
  refs.reserve(count);
  for (int i = 0; i < count; ++i)
    refs.push_back(reference(i));
  const double old_log = logsumexp(component_logs(current, refs));
  const auto &selected = refs[std::uniform_int_distribution<int>(0, refs.size() - 1)(rng)];
  const double mixing = gamma(rng, 2.5, .4);
  Vec value =
      selected.mean + selected.precision_chol.transpose().triangularView<Eigen::Upper>().solve(
                          normal_vector(rng, current.size())) /
                          std::sqrt(mixing);
  const double correction = old_log - logsumexp(component_logs(value, refs));
  return {std::move(value), correction};
}
} // namespace
std::pair<QuadraticGuide, RegressionFit> fit_quadratic_pairs(const QuadraticGuide &chart, int factor,
                                                    const std::deque<PaidPair> &pairs) {
  const int n = pairs.size(), p = chart.anchors[factor].size(), q = p + p * (p + 1) / 2;
  Mat design(n, q);
  Vec residual(n), row_scale(n), direction(p), midpoint(p);
  for (int i = 0; i < n; ++i) {
    const auto &x = pairs[i];
    direction = x.new_value - x.old_value;
    midpoint = .5 * (x.new_value + x.old_value) - chart.anchors[factor];
    design.row(i).head(p) = direction.transpose();
    int k = p;
    for (int a = 0; a < p; ++a)
      for (int b = a; b < p; ++b)
        design(i, k++) =
            -(direction[a] * midpoint[b] + midpoint[a] * direction[b]) * (a == b ? .5 : 1);
    const double difference = x.new_log - x.old_log;
    row_scale[i] = 1 / (1 + std::abs(difference));
    residual[i] = row_scale[i] *
        (difference - direction.dot(chart.gradients[factor] - chart.precisions[factor] * midpoint));
    design.row(i) *= row_scale[i];
  }
  Vec scales = design.array().square().colwise().mean().sqrt();
  for (int j = 0; j < q; ++j) {
    if (scales[j] <= 0)
      scales[j] = 1;
    design.col(j) /= scales[j];
  }
  Eigen::JacobiSVD<Mat> svd(design, Eigen::ComputeThinU | Eigen::ComputeThinV);
  const Vec all = svd.singularValues();
  const double tolerance = eps * std::max(n, q) * (all.size() ? all[0] : 0);
  int rank = 0;
  while (rank < all.size() && all[rank] > tolerance)
    ++rank;
  Vec singular = all.head(rank), projected = svd.matrixU().leftCols(rank).transpose() * residual;
  const double norm = residual.squaredNorm(),
               remainder = (residual - svd.matrixU().leftCols(rank) * projected).squaredNorm();
  const double singular_scale = rank ? singular[0] * singular[0] : 1;
  Vec squares = singular.array().square() / singular_scale;
  auto criterion = [&](double penalty) {
    Vec shrink = (squares.array() / (squares.array() + penalty)).matrix();
    const double denominator = n - shrink.sum();
    if (denominator <= eps * n)
      return std::numeric_limits<double>::infinity();
    const double error = remainder + ((1 - shrink.array()) * projected.array()).square().sum();
    return error * n / (denominator * denominator);
  };
  const double bound = -std::log(eps),
               optimal = std::exp(bounded_minimum([&](double x) { return criterion(std::exp(x)); },
                                                  -bound, bound));
  double penalty = std::numeric_limits<double>::infinity(), gcv = norm / n;
  if (criterion(0) < gcv) {
    penalty = 0;
    gcv = criterion(0);
  }
  if (criterion(optimal) < gcv) {
    penalty = optimal;
    gcv = criterion(optimal);
  }
  Vec coefficients = Vec::Zero(q);
  RegressionFit fit;
  fit.unchanged = std::isinf(penalty);
  fit.ridge_penalty = penalty * singular_scale;
  fit.design_rank = rank;
  fit.gcv = gcv;
  if (!fit.unchanged) {
    Vec weights =
        (singular.array() / (singular.array().square() + penalty * singular_scale)).matrix();
    coefficients =
        ((svd.matrixV().leftCols(rank) * (weights.array() * projected.array()).matrix()).array() /
         scales.array())
            .matrix();
    fit.effective_parameters = (squares.array() / (squares.array() + penalty)).sum();
  }
  Vec gradient = chart.gradients[factor] + coefficients.head(p);
  Mat precision = chart.precisions[factor];
  int k = p;
  for (int a = 0; a < p; ++a)
    for (int b = a; b < p; ++b) {
      precision(a, b) += coefficients[k++];
      precision(b, a) = precision(a, b);
    }
  if (!fit.unchanged) {
    Eigen::SelfAdjointEigenSolver<Mat> es(precision);
    fit.negative_curvature = (es.eigenvalues().array() < 0).count();
    precision = symmetric(es.eigenvectors() * es.eigenvalues().cwiseMax(0).asDiagonal() *
                          es.eigenvectors().transpose());
    // Projection changes the fitted curvature; refit its gradient under the
    // same weighted ridge objective rather than retaining an inconsistent slope.
    Vec adjusted(n);
    for (int i = 0; i < n; ++i) {
      const auto &x = pairs[i];
      Vec direction = x.new_value - x.old_value,
          midpoint = .5 * (x.new_value + x.old_value) - chart.anchors[factor];
      adjusted[i] = row_scale[i] *
                    (x.new_log - x.old_log + direction.dot(precision * midpoint) -
                     direction.dot(chart.gradients[factor]));
    }
    Eigen::JacobiSVD<Mat> linear(design.leftCols(p), Eigen::ComputeThinU | Eigen::ComputeThinV);
    Vec values = linear.singularValues(), weights = Vec::Zero(values.size());
    const double cutoff = eps * std::max(n, p) * (values.size() ? values[0] : 0);
    for (int j = 0; j < values.size(); ++j)
      if (values[j] > cutoff)
        weights[j] = values[j] / (values[j] * values[j] + fit.ridge_penalty);
    Vec correction = linear.matrixV() *
                     (weights.array() * (linear.matrixU().transpose() * adjusted).array()).matrix();
    gradient = chart.gradients[factor] + (correction.array() / scales.head(p).array()).matrix();
  }
  return {QuadraticGuide{{chart.anchors[factor]}, {gradient}, {precision}}, fit};
}
namespace {
void archive_pairs(GuideFactorHistory &h) {
  if (h.window.empty())
    return;
  const int p = h.window[0].old_value.size();
  if (!h.archive_initialized) {
    Mat endpoints(2 * h.window.size(), p);
    for (size_t i = 0; i < h.window.size(); ++i) {
      endpoints.row(2 * i) = h.window[i].old_value.transpose();
      endpoints.row(2 * i + 1) = h.window[i].new_value.transpose();
    }
    h.archive_center.resize(p);
    h.archive_scale.resize(p);
    for (int j = 0; j < p; ++j) {
      h.archive_center[j] = median(endpoints.col(j));
      Vec delta = (endpoints.col(j).array() - h.archive_center[j]).abs();
      double scale = median(delta);
      if (scale <= 0)
        scale = delta.maxCoeff();
      h.archive_scale[j] = scale > 0 ? scale : 1;
    }
    h.archive_initialized = true;
  }
  std::vector<PaidPair> combined = h.archive;
  combined.insert(combined.end(), h.window.begin(), h.window.end());
  std::vector<PaidPair> unique;
  std::vector<Vec> geometry;
  for (const auto &pair : combined) {
    Vec mid = ((.5 * pair.old_value + .5 * pair.new_value - h.archive_center).array() /
               h.archive_scale.array())
                  .matrix();
    Vec delta = ((pair.new_value - pair.old_value).array() / h.archive_scale.array()).matrix();
    Eigen::Index axis;
    delta.cwiseAbs().maxCoeff(&axis);
    if (delta[axis] < 0)
      delta = -delta;
    Vec g(2 * p);
    for (int j = 0; j < p; ++j) {
      g[j] = std::atan(mid[j]);
      g[j + p] = std::atan(delta[j]);
    }
    bool duplicate = false;
    for (const Vec &x : geometry)
      if ((x.array() == g.array()).all()) {
        duplicate = true;
        break;
      }
    if (!duplicate) {
      geometry.push_back(g);
      unique.push_back(pair);
    }
  }
  if (unique.size() <= GuideController::capacity) {
    h.archive = std::move(unique);
    return;
  }
  const int n = unique.size();
  Vec norm(n);
  for (int i = 0; i < n; ++i)
    norm[i] = geometry[i].squaredNorm();
  auto distance_from = [&](int i) {
    Vec distance(n);
    for (int j = 0; j < n; ++j)
      distance[j] = std::max(0.0, norm[i] + norm[j] - 2 * geometry[i].dot(geometry[j]));
    return distance;
  };
  Eigen::Index first;
  norm.minCoeff(&first);
  std::vector<int> selected{int(first)};
  Vec nearest = distance_from(first);
  nearest[first] = neg_inf;
  while (selected.size() < GuideController::capacity) {
    Eigen::Index j;
    nearest.maxCoeff(&j);
    selected.push_back(j);
    nearest = nearest.cwiseMin(distance_from(j));
    for (int s : selected)
      nearest[s] = neg_inf;
  }
  h.archive.clear();
  for (int j : selected)
    h.archive.push_back(unique[j]);
}
Vec losses(const QuadraticGuide &chart, int f, const std::vector<PaidPair> &pairs) {
  Vec result(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    const auto &p = pairs[i];
    result[i] = overlap_loss(p.new_log - p.old_log - chart.difference(f, p.old_value, p.new_value));
  }
  return result;
}
void copy_factor(QuadraticGuide &to, int target, const QuadraticGuide &from, int source) {
  to.anchors[target] = from.anchors[source];
  to.gradients[target] = from.gradients[source];
  to.precisions[target] = from.precisions[source];
}
} // namespace

double QuadraticGuide::difference(int factor, const Vec &old_value, const Vec &new_value) const {
  const Vec delta = new_value - old_value,
            midpoint = .5 * (old_value + new_value) - anchors[factor];
  return delta.dot(gradients[factor] - precisions[factor] * midpoint);
}
Conditional QuadraticGuide::conditional(const Vec &current, const Mat &prior_precision,
                                        const Vec &prior_mean, const std::vector<Mat> &designs,
                                        const std::vector<int> &factors,
                                        const Mat &predictors) const {
  Mat precision = prior_precision;
  Vec linear = prior_precision * prior_mean;
  for (size_t j = 0; j < factors.size(); ++j) {
    const int f = factors[j];
    const Mat &d = designs[f];
    Mat weighted = d.transpose() * precisions[f];
    precision.noalias() += weighted * d;
    const Vec other = predictors.row(j).transpose() - d * current - anchors[f];
    linear.noalias() += d.transpose() * gradients[f] - weighted * other;
  }
  Mat chol = cholesky(precision);
  Vec mean = chol.transpose().triangularView<Eigen::Upper>().solve(
      chol.triangularView<Eigen::Lower>().solve(linear));
  return {std::move(mean), std::move(chol)};
}
Conditional Guide::conditional(const Vec &current, const Mat &precision, const Vec &mean,
                               const std::vector<Mat> &design, const std::vector<int> &factors,
                               const Mat &predictors) const {
  return first_chart().conditional(current, precision, mean, design, factors, predictors);
}
Candidate Guide::candidate(RNG &rng, const Vec &current, double scale, const Mat &precision,
                           const Vec &mean, const std::vector<Mat> &design,
                           const std::vector<int> &factors, const Mat &predictors) const {
  return mixture_candidate(rng, current, scale, components.size(), [&](int i) {
    return components[i].conditional(current, precision, mean, design, factors, predictors);
  });
}

FixedGuide::FixedGuide(const FixedBlock& block, const Guide& guide)
    : block_(&block), guide_(&guide) {
  const int d = block.dimension();
  Mat inverse = block.prior_cholesky.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
  Mat prior_precision = inverse.transpose() * inverse;
  prior_linear_ = prior_precision * block.prior_mean;
  for (const auto& component : guide.components) {
    Chart chart;
    Mat precision = prior_precision;
    for (int f : block.affected) {
      const Mat& design = block.design[f];
      chart.weighted.push_back(design.transpose() * component.precisions[f]);
      chart.gradient.push_back(design.transpose() * component.gradients[f]);
      precision.noalias() += chart.weighted.back() * design;
    }
    chart.cholesky = cholesky(precision);
    charts_.push_back(std::move(chart));
  }
}
Candidate FixedGuide::candidate(RNG& rng, const Vec& current, double scale, const Mat& predictors) const {
  return mixture_candidate(rng, current, scale, charts_.size(), [&](int i) {
    const auto& chart = charts_[i];
    Vec linear = prior_linear_;
    for (size_t j = 0; j < block_->affected.size(); ++j) {
      const int f = block_->affected[j];
      Vec other = predictors.row(j).transpose() - block_->design[f] * current - guide_->components[i].anchors[f];
      linear.noalias() += chart.gradient[j] - chart.weighted[j] * other;
    }
    Vec mean = chart.cholesky.transpose().triangularView<Eigen::Upper>().solve(
        chart.cholesky.triangularView<Eigen::Lower>().solve(linear));
    return Conditional{std::move(mean), chart.cholesky};
  });
}

Guide fit_quadratic(Scorer &scorer, const State &state, int components,
                    const std::string &stage, const std::vector<int> &selected) {
  const int factors = state.predictors.size(), p = state.predictors[0].cols();
  std::vector<int> all(p);
  std::iota(all.begin(), all.end(), 0);
  Guide out;
  out.components.resize(components);
  for (auto &q : out.components) {
    q.anchors.resize(factors);
    q.gradients.resize(factors);
    q.precisions.resize(factors);
  }
  std::vector<int> active = selected;
  if (active.empty()) {
    active.resize(factors);
    std::iota(active.begin(), active.end(), 0);
  }
  for (int f : active) {
    const auto& selected_columns = scorer.model.factors[f].columns;
    const auto& columns = selected_columns.empty() ? all : selected_columns;
    const int q = columns.size(), probes = 2 * q * q;
    std::vector<int> order(state.chains());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return state.loglik(a, f) > state.loglik(b, f); });
    Mat rows(components * probes, p);
    std::vector<Vec> steps;
    Vec baseline(components);
    for (int c = 0; c < components; ++c) {
      Vec anchor = state.predictors[f].row(order[c]).transpose(),
          step = .01 * anchor.cwiseAbs().cwiseMax(1.);
      out.components[c].anchors[f] = anchor;
      steps.push_back(step);
      baseline[c] = state.loglik(order[c], f);
      int k = c * probes;
      for (int j = 0; j < q; ++j)
        for (int sign : {1, -1}) {
          rows.row(k) = anchor.transpose();
          rows(k++, columns[j]) += sign * step[columns[j]];
        }
      for (int j = 0; j < q; ++j)
        for (int l = 0; l < j; ++l)
          for (auto signs : std::vector<std::pair<int, int>>{{1, 1}, {1, -1}, {-1, 1}, {-1, -1}}) {
            rows.row(k) = anchor.transpose();
            rows(k, columns[j]) += signs.first * step[columns[j]];
            rows(k++, columns[l]) += signs.second * step[columns[l]];
          }
    }
    const Vec values = scorer.score(f, rows, "quadratic:" + stage, stage);
    for (int c = 0; c < components; ++c) {
      Vec gradient = Vec::Zero(q);
      Mat precision = Mat::Zero(q, q);
      Vec values_c = values.segment(c * probes, probes);
      if (values_c.allFinite()) {
        const Vec &step = steps[c];
        for (int j = 0; j < q; ++j) {
          gradient[j] = (values_c[2 * j] - values_c[2 * j + 1]) / (2 * step[columns[j]]);
          precision(j, j) =
              -(values_c[2 * j] - 2 * baseline[c] + values_c[2 * j + 1]) / (step[columns[j]] * step[columns[j]]);
        }
        int k = 2 * q;
        for (int j = 0; j < q; ++j)
          for (int l = 0; l < j; ++l) {
            precision(j, l) = precision(l, j) =
                -(values_c[k] - values_c[k + 1] - values_c[k + 2] + values_c[k + 3]) /
                (4 * step[columns[j]] * step[columns[l]]);
            k += 4;
          }
        Eigen::SelfAdjointEigenSolver<Mat> es(precision);
        Vec eig = es.eigenvalues();
        Vec projected = es.eigenvectors().transpose() * gradient;
        for (int j = 0; j < q; ++j)
          if (eig[j] <= 0)
            projected[j] = 0;
        gradient = es.eigenvectors() * projected;
        precision = symmetric(es.eigenvectors() * eig.cwiseMax(0).asDiagonal() *
                              es.eigenvectors().transpose());
      }
      auto& chart = out.components[c];
      chart.gradients[f] = Vec::Zero(p);
      chart.precisions[f] = Mat::Zero(p, p);
      for (int j = 0; j < q; ++j) {
        chart.gradients[f][columns[j]] = gradient[j];
        for (int l = 0; l < q; ++l)
          chart.precisions[f](columns[j], columns[l]) = precision(j, l);
      }
    }
  }
  return out;
}

GuideController::GuideController(const Guide &initial, unsigned long long seed)
    : guide(initial), rng(seed + 49201), history(initial.first_chart().anchors.size()) {}
void GuideController::observe(int factor, const Mat &old_values, const Mat &new_values,
                              const Vec &old_logs, const Vec &new_logs) {
  // Support rejections have a -infinity likelihood and cannot enter the regression.
  auto &h = history[factor];
  for (int i = 0; i < old_values.rows(); ++i) {
    if (!std::isfinite(old_logs[i]) || !std::isfinite(new_logs[i])) {
      ++h.unsupported;
      continue;
    }
    PaidPair pair;
    if (h.recent.size() == capacity) {
      pair = std::move(h.recent.front());
      h.recent.pop_front();
    }
    pair.old_value = old_values.row(i).transpose();
    pair.new_value = new_values.row(i).transpose();
    pair.old_log = old_logs[i];
    pair.new_log = new_logs[i];
    const long long arrival = h.window_seen++;
    const long long chosen =
        arrival < capacity ? arrival : std::uniform_int_distribution<long long>(0, arrival)(rng);
    if (chosen < capacity) {
      if (chosen >= static_cast<long long>(h.window.size()))
        h.window.push_back(pair);
      else
        h.window[chosen] = pair;
    }
    ++h.seen;
    h.recent.push_back(std::move(pair));
  }
}
const Guide &GuideController::update(int sweep, const std::string &stage, int cores) {
  if (sweep <= last_sweep)
    return guide;
  last_sweep = sweep;
  ++updates;
  Guide next = guide;
  GuideEvent event;
  event.sweep = sweep;
  event.stage = stage;
  const int charts = guide.components.size();
  std::vector<Vec> bootstrap(history.size());
  std::vector<GuideFactorEvent> factor_events(history.size());
  std::vector<int> recorded(history.size(), 0);
  for (size_t f = 0; f < history.size(); ++f) {
    const auto &h = history[f];
    if (h.recent.size() < 4 || h.seen == h.checked || h.window.empty())
      continue;
    bootstrap[f].resize(h.window.size());
    for (int i = 0; i < bootstrap[f].size(); ++i)
      bootstrap[f][i] = -std::log(uniform(rng));
    bootstrap[f] /= bootstrap[f].sum();
  }
  parallel_for(cores, history.size(), [&](int f) {
    auto &h = history[f];
    if (h.recent.size() < 4 || h.seen == h.checked)
      return;
    h.checked = h.seen;
    archive_pairs(h);
    const int n = h.window.size();
    if (!n)
      return;
    Mat existing(charts, n), archived(charts, h.archive.size());
    for (int j = 0; j < charts; ++j) {
      existing.row(j) = losses(guide.components[j], f, h.window).transpose();
      archived.row(j) = losses(guide.components[j], f, h.archive).transpose();
    }
    GuideFactorEvent fe;
    fe.factor = f;
    fe.training_pairs = h.recent.size();
    fe.archive_pairs = h.archive.size();
    fe.archive_before = archived.colwise().minCoeff().mean();
    fe.archive_after = fe.archive_before;
    Mat loss = existing;
    if (h.pending_ready) {
      loss.conservativeResize(charts + 1, n);
      loss.row(charts) = losses(h.pending, 0, h.window).transpose();
      h.prospective_rows += n;
      fe.validation_pairs = n;
    }
    Vec average = loss * bootstrap[f];
    Eigen::Index selected;
    average.minCoeff(&selected);
    fe.selected = selected;
    fe.installed = selected != 0;
    h.old_loss = existing.row(0).mean();
    h.new_loss = h.pending_ready ? loss.row(charts).mean() : h.old_loss;
    fe.old_loss = h.old_loss;
    fe.new_loss = h.new_loss;
    fe.selected_loss = loss.row(selected).mean();
    const QuadraticGuide *base = &guide.components[0];
    int base_factor = f;
    if (selected > 0 && selected < charts) {
      copy_factor(next.components[0], f, guide.components[selected], f);
      copy_factor(next.components[selected], f, guide.components[0], f);
      ++h.promoted;
      base = &guide.components[selected];
    } else if (selected == charts) {
      copy_factor(next.components[0], f, h.pending, 0);
      base = &h.pending;
      base_factor = 0;
      Vec covered = losses(h.pending, 0, h.archive);
      std::vector<bool> available(charts, true);
      for (int slot = 1; slot < charts; ++slot) {
        double best = std::numeric_limits<double>::infinity();
        int chosen = -1;
        for (int j = 0; j < charts; ++j)
          if (available[j]) {
            const double score = covered.cwiseMin(archived.row(j).transpose()).mean();
            if (score < best) {
              best = score;
              chosen = j;
            }
          }
        copy_factor(next.components[slot], f, guide.components[chosen], f);
        available[chosen] = false;
        covered = covered.cwiseMin(archived.row(chosen).transpose());
      }
      fe.archive_after = covered.mean();
      fe.regression_selected = true;
      ++h.accepted;
    }
    auto fitted = fit_quadratic_pairs(*base, base_factor, h.recent);
    h.pending = std::move(fitted.first);
    fe.fit = fitted.second;
    h.pending_ready = true;
    ++h.attempts;
    h.window.clear();
    h.window_seen = 0;
    factor_events[f] = std::move(fe);
    recorded[f] = 1;
  });
  for (size_t f = 0; f < history.size(); ++f)
    if (recorded[f])
      event.factors.push_back(std::move(factor_events[f]));
  guide = std::move(next);
  events.push_back(std::move(event));
  if (events.size() > 64)
    events.pop_front();
  return guide;
}
} // namespace byom
