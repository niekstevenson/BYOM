#include <Eigen/SVD>
#include <boost/math/distributions/normal.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <byom/guides.hpp>
#include <byom/parallel.hpp>

namespace byom {
namespace {
constexpr double eps = std::numeric_limits<double>::epsilon();
constexpr double inf = std::numeric_limits<double>::infinity();
template<class Function>
double minimize(const Function &f, double lo, double hi) {
  const double r = (std::sqrt(5.) - 1) / 2;
  double a = hi - r * (hi - lo), b = lo + r * (hi - lo), fa = f(a), fb = f(b);
  for (int i = 0; i < 120 && hi - lo > 1e-8; ++i) {
    if (fa < fb) {
      hi = b;
      b = a;
      fb = fa;
      a = hi - r * (hi - lo);
      fa = f(a);
    } else {
      lo = a;
      a = b;
      fa = fb;
      b = lo + r * (hi - lo);
      fb = f(b);
    }
  }
  return fa < fb ? a : b;
}
template<class Function>
double root(const Function &f, double lo, double hi) {
  double a = f(lo), b = f(hi);
  if (a == 0)
    return lo;
  if (b == 0)
    return hi;
  if (a * b > 0)
    throw std::runtime_error("variance profile root is not bracketed");
  for (int i = 0; i < 100 && hi - lo > 1e-10; ++i) {
    double mid = .5 * (lo + hi), v = f(mid);
    if ((v > 0) == (a > 0)) {
      lo = mid;
      a = v;
    } else
      hi = mid;
  }
  return .5 * (lo + hi);
}
struct Moments {
  double count = 0, mean = 0, variance = 0;
};
Moments pooled(const Mat &count, const Mat &mean, const Mat &m2) {
  Moments out;
  out.count = count.sum();
  if (out.count == 0)
    return out;
  out.mean = (count.array() * mean.array()).sum() / out.count;
  out.variance = (m2.array() + count.array() * (mean.array() - out.mean).square()).sum() /
                 std::max(1., out.count - 1);
  return out;
}
VariancePrior variance_prior(const Mat &counts, const Mat &m2) {
  std::vector<double> degrees, scatter;
  double total_scatter = 0, total_df = 0;
  for (int i = 0; i < counts.size(); ++i)
    if (counts.data()[i] > 1) {
      degrees.push_back(counts.data()[i] - 1);
      scatter.push_back(m2.data()[i]);
      total_scatter += m2.data()[i];
      total_df += counts.data()[i] - 1;
    }
  if (degrees.size() < 2 || total_scatter <= 0)
    return {};
  const double pool = total_scatter / total_df;
  std::vector<double> variances;
  double lower = inf, upper = 0;
  for (size_t i = 0; i < scatter.size(); ++i) {
    scatter[i] = std::max(scatter[i] / pool, degrees[i] * eps);
    variances.push_back(scatter[i] / degrees[i]);
    lower = std::min(lower, variances.back());
    upper = std::max(upper, variances.back());
  }
  lower = std::max(lower, eps);
  upper = std::max(upper, lower);
  const double common_loss = .5 * std::accumulate(scatter.begin(), scatter.end(), 0.0);
  auto profile = [&](double h) {
    const double prior_df = 1 / h - 1;
    auto score = [&](double log_scale) {
      double scale = std::exp(log_scale), sum = 0;
      for (size_t i = 0; i < degrees.size(); ++i)
        sum += degrees[i] * (variances[i] - scale) / (scatter[i] + prior_df * scale);
      return sum;
    };
    const double log_scale =
        lower == upper ? std::log(lower) : root(score, std::log(lower), std::log(upper));
    const double scale = std::exp(log_scale), half = prior_df / 2,
                 log_half = std::log(half), gamma_half = std::lgamma(half);
    double log_density = 0;
    for (size_t i = 0; i < degrees.size(); ++i)
      log_density += std::lgamma(half + degrees[i] / 2) - gamma_half -
                     degrees[i] / 2 * (log_half + log_scale) -
                     (half + degrees[i] / 2) * std::log1p(scatter[i] / (prior_df * scale));
    return std::make_pair(-log_density, VariancePrior{true, prior_df, scale * pool});
  };
  const double h = minimize([&](double value) { return profile(value).first; }, 0, 1);
  auto fitted = profile(h);
  if (!std::isfinite(fitted.first) || fitted.first >= common_loss)
    return {true, inf, pool};
  return fitted.second;
}
struct RewardMoments {
  Mat count, mean, m2;
};
RewardMoments ordinary_moments(const std::vector<RewardObservation> &observations, int levels,
                               int arms) {
  RewardMoments x{Mat::Zero(levels, arms), Mat::Zero(levels, arms), Mat::Zero(levels, arms)};
  for (const auto &o : observations)
    for (int l = 0; l < levels; ++l) {
      const int a = o.methods[l];
      ++x.count(l, a);
      double delta = o.rewards[l] - x.mean(l, a);
      x.mean(l, a) += delta / x.count(l, a);
      x.m2(l, a) += delta * (o.rewards[l] - x.mean(l, a));
    }
  return x;
}
RewardUncertainty stationary_uncertainty(const RewardMoments &x) {
  RewardUncertainty out;
  out.location = x.mean;
  out.scale = Mat::Zero(x.mean.rows(), x.mean.cols());
  out.degrees = Mat::Constant(x.mean.rows(), x.mean.cols(), inf);
  out.prior = variance_prior(x.count, x.m2);
  out.counts = x.count;
  out.historical_mean = x.mean;
  const Moments all = pooled(x.count, x.mean, x.m2);
  for (int a = 0; a < x.count.cols(); ++a) {
    const Moments arm = pooled(x.count.col(a), x.mean.col(a), x.m2.col(a));
    for (int l = 0; l < x.count.rows(); ++l) {
      double n = x.count(l, a);
      if (n) {
        double variance;
        if (!out.prior.present)
          variance = n > 1 ? x.m2(l, a) / (n - 1) : all.variance;
        else if (std::isinf(out.prior.degrees))
          variance = out.prior.scale;
        else {
          out.degrees(l, a) = out.prior.degrees + n - 1;
          variance = (out.prior.degrees * out.prior.scale + x.m2(l, a)) / out.degrees(l, a);
        }
        out.scale(l, a) = std::sqrt(std::max(0., variance) / n);
      } else {
        out.location(l, a) = arm.count ? arm.mean : all.mean;
        out.scale(l, a) = std::sqrt(std::max(0., arm.count ? arm.variance : all.variance));
      }
    }
  }
  return out;
}
struct Filter {
  Mat count, location, variance, scatter, logdet, last;
};
Filter filter(const std::vector<RewardObservation> &observations, int levels, int arms,
              double drift) {
  const Mat zero = Mat::Zero(levels, arms);
  Filter out{zero, zero, zero, zero, zero, zero};
  double noise = 1 - drift;
  for (const auto &o : observations)
    for (int l = 0; l < levels; ++l) {
      const int a = o.methods[l];
      if (out.count(l, a) > 0) {
        double age = o.time - out.last(l, a);
        double predicted = out.variance(l, a) + drift * age,
               innovation_variance = predicted + noise,
               innovation = o.rewards[l] - out.location(l, a);
        out.scatter(l, a) += innovation * innovation / innovation_variance;
        out.logdet(l, a) += std::log(innovation_variance);
        out.location(l, a) += predicted / innovation_variance * innovation;
        out.variance(l, a) = predicted * noise / innovation_variance;
      } else {
        out.location(l, a) = o.rewards[l];
        out.variance(l, a) = noise;
      }
      ++out.count(l, a);
      out.last(l, a) = o.time;
    }
  return out;
}
double innovation_loss(const Filter &x, const VariancePrior &prior) {
  const bool gaussian = std::isinf(prior.degrees);
  const double log_scale = std::log(prior.scale), half = prior.degrees / 2,
               gamma_half = gaussian ? 0 : std::lgamma(half),
               log_half = gaussian ? 0 : std::log(half), rate = prior.degrees * prior.scale;
  double loss = 0;
  for (int i = 0; i < x.count.size(); ++i)
    if (x.count.data()[i] > 1) {
      double df = x.count.data()[i] - 1, scatter = x.scatter.data()[i];
      if (gaussian)
        loss += .5 * (df * log_scale + scatter / prior.scale);
      else {
        loss -= std::lgamma(half + df / 2) - gamma_half -
                df / 2 * (log_half + log_scale) -
                (half + df / 2) * std::log1p(scatter / rate);
      }
      loss += .5 * x.logdet.data()[i];
    }
  return loss;
}
Mat pseudoinverse(const Mat &x) {
  if (!x.rows())
    return Mat::Zero(x.cols(), 0);
  Eigen::JacobiSVD<Mat> svd(x, Eigen::ComputeThinU | Eigen::ComputeThinV);
  Vec v = svd.singularValues();
  double cutoff = 1e-15 * (v.size() ? v[0] : 0);
  for (int i = 0; i < v.size(); ++i)
    v[i] = v[i] > cutoff ? 1 / v[i] : 0;
  return svd.matrixV() * v.asDiagonal() * svd.matrixU().transpose();
}
double quantile(Vec x, double p) {
  std::sort(x.data(), x.data() + x.size());
  const double position = p * (x.size() - 1);
  const int lo = std::floor(position), hi = std::ceil(position);
  return x[lo] + (position - lo) * (x[hi] - x[lo]);
}
Mat features(const Mat &rows, const Vec &center, const Mat &chol) {
  const int p = rows.cols(), q = 2 * p + p * (p - 1) / 2;
  Mat white = chol.triangularView<Eigen::Lower>()
                  .solve((rows.rowwise() - center.transpose()).transpose())
                  .transpose();
  Mat result(rows.rows(), q);
  result.leftCols(p) = white;
  result.middleCols(p, p) = white.array().square();
  int k = 2 * p;
  for (int a = 0; a < p; ++a)
    for (int b = a + 1; b < p; ++b)
      result.col(k++) = white.col(a).array() * white.col(b).array();
  return result;
}
} // namespace

RewardUncertainty dynamic_uncertainty(const std::vector<RewardObservation> &observations,
                                      int levels, int arms, double now) {
  RewardMoments moments = ordinary_moments(observations, levels, arms);
  RewardUncertainty out = stationary_uncertainty(moments);
  if (!out.prior.present)
    return out;
  struct CandidateFit {
    double loss;
    Filter state;
    VariancePrior prior;
  };
  std::map<double, CandidateFit> candidates;
  auto evaluate = [&](double drift) {
    auto found = candidates.find(drift);
    if (found != candidates.end())
      return found->second.loss;
    Filter state = filter(observations, levels, arms, drift);
    VariancePrior prior = variance_prior(state.count, state.scatter);
    double loss = prior.present ? innovation_loss(state, prior) : inf;
    candidates.emplace(drift, CandidateFit{loss, std::move(state), prior});
    return loss;
  };
  evaluate(0);
  evaluate(1);
  const double optimum = minimize(evaluate, 0, 1);
  evaluate(optimum);
  auto best =
      std::min_element(candidates.begin(), candidates.end(),
                       [](const auto &a, const auto &b) { return a.second.loss < b.second.loss; });
  if (!best->second.prior.present)
    return out;
  out.drift = best->first;
  out.prior = best->second.prior;
  const auto &x = best->second.state;
  for (int a = 0; a < arms; ++a)
    for (int l = 0; l < levels; ++l)
      if (moments.count(l, a) > 0) {
        double predicted = x.variance(l, a) + out.drift * (now - x.last(l, a));
        out.location(l, a) = x.location(l, a);
        if (std::isinf(out.prior.degrees)) {
          out.scale(l, a) = std::sqrt(predicted * out.prior.scale);
          out.degrees(l, a) = inf;
        } else {
          out.degrees(l, a) = out.prior.degrees + moments.count(l, a) - 1;
          double scale =
              (out.prior.degrees * out.prior.scale + x.scatter(l, a)) / out.degrees(l, a);
          out.scale(l, a) = std::sqrt(predicted * scale);
        }
      }
  return out;
}

LocalController::LocalController(const Model &model, int n, unsigned long long seed)
    : rng(seed + 73183), chains(n) {
  for (const auto &term : model.terms) {
    const int levels = term.levels(), arms = term.local_dimension() + 2;
    LocalTermRecord r;
    r.methods.assign(levels, 0);
    r.visits = r.scores = r.current_scores = r.uncertainty = r.probabilities =
        r.production_updates = r.production_rows = Mat::Zero(levels, arms);
    r.probabilities.col(0).setOnes();
    r.rows = r.mh_updates = Vec::Zero(levels);
    for (const auto &factors : term.level_factors) {
      Mat design(factors.size() * model.response_count(), term.dimension());
      for (size_t k = 0; k < factors.size(); ++k)
        design.middleRows(k * model.response_count(), model.response_count()) =
            term.design[factors[k]];
      r.projections.push_back(pseudoinverse(design));
    }
    terms.push_back(std::move(r));
  }
}
void LocalController::draw_methods(LocalTermRecord &r) {
  for (int l = 0; l < r.probabilities.rows(); ++l) {
    const double draw = uniform(rng);
    double sum = 0;
    int chosen = r.probabilities.cols() - 1;
    for (int a = 0; a < r.probabilities.cols(); ++a) {
      sum += r.probabilities(l, a);
      if (draw < sum) {
        chosen = a;
        break;
      }
    }
    r.methods[l] = chosen;
  }
}
std::vector<std::vector<int>> LocalController::methods() {
  std::vector<std::vector<int>> out;
  for (auto &r : terms) {
    if (frozen)
      draw_methods(r);
    out.push_back(r.methods);
  }
  return out;
}
void LocalController::observe_level(int term, int level, int dimension, long long rows) {
  auto &r = terms[term];
  if (stage == "production") {
    r.production_updates(level, dimension) += chains;
    r.production_rows(level, dimension) += rows;
  }
  if (!frozen) {
    r.rows[level] += rows;
    r.mh_updates[level] += dimension == 0;
  }
}
Vec LocalController::scale_gain(int term) const {
  return terms[term].mh_updates.array().max(1).pow(-.6).matrix();
}
void LocalController::observe_sweep(const Model &model, const State &state, double total_rows) {
  if (frozen)
    return;
  double local = 0;
  int incidence = 0;
  for (const auto &r : terms)
    local += r.rows.sum();
  for (const auto &term : model.terms)
    for (const auto &f : term.level_factors)
      incidence += f.size();
  const double overhead = std::max(0., total_rows - (local - previous_rows));
  for (size_t ti = 0; ti < model.terms.size(); ++ti) {
    const auto &term = model.terms[ti];
    auto &r = terms[ti];
    std::vector<Mat> trace;
    for (int l = 0; l < term.levels(); ++l) {
      const auto &factors = term.level_factors[l];
      Mat predictor(chains, factors.size() * model.response_count());
      for (size_t k = 0; k < factors.size(); ++k)
        predictor.middleCols(k * model.response_count(), model.response_count()) =
            state.predictors[factors[k]];
      trace.push_back(predictor * r.projections[l].transpose());
      r.rows[l] += overhead * factors.size() / std::max(1, incidence);
    }
    r.trace.push_back(std::move(trace));
  }
  previous_rows = 0;
  for (const auto &r : terms)
    previous_rows += r.rows.sum();
  ++sweeps;
}
void LocalController::score_window(LocalTermRecord &r) {
  const int levels = r.methods.size(), time = r.trace.size(), dimension = r.trace[0][0].cols();
  const bool first = r.centers.empty();
  if (first) {
    for (int l = 0; l < levels; ++l) {
      Mat rows(time * chains, dimension);
      for (int t = 0; t < time; ++t)
        rows.middleRows(t * chains, chains) = r.trace[t][l];
      Vec center = rows.colwise().mean();
      Mat centered = rows.rowwise() - center.transpose(),
          covariance = centered.transpose() * centered / (time * chains);
      Vec diagonal = covariance.diagonal().cwiseMax(1e-12);
      covariance *= .9;
      covariance.diagonal() += .1 * diagonal;
      covariance.diagonal() += 1e-8 * diagonal;
      r.centers.push_back(center);
      r.choleskies.push_back(cholesky(covariance));
    }
  }
  Vec rewards(levels);
  for (int l = 0; l < levels; ++l) {
    std::vector<Mat> trace;
    for (int t = 0; t < time; ++t)
      trace.push_back(features(r.trace[t][l], r.centers[l], r.choleskies[l]));
    const int nfeatures = trace[0].cols();
    if (first) {
      Mat all(time * chains, nfeatures);
      for (int t = 0; t < time; ++t)
        all.middleRows(t * chains, chains) = trace[t];
      Vec center = all.colwise().mean();
      r.feature_variance.push_back(
          (all.rowwise() - center.transpose()).array().square().colwise().mean().matrix());
    }
    std::vector<Mat> movements;
    for (int lag : {1, 4, 16}) {
      Mat movement = Mat::Zero(chains, nfeatures);
      for (int t = lag; t < time; ++t)
        movement.array() += (trace[t] - trace[t - lag]).array().square();
      movement /= 2. * lag * (time - lag);
      movements.push_back(movement);
    }
    const double rows_per_step = std::max(r.rows[l] / (time * chains), 1e-12);
    double sum = 0;
    for (int c = 0; c < chains; ++c) {
      Vec log_rates = Vec::Zero(nfeatures);
      for (const auto &movement : movements)
        for (int j = 0; j < nfeatures; ++j)
          log_rates[j] += std::log(std::max(
                              movement(c, j) / std::max(r.feature_variance[l][j], 1e-12), 1e-12)) /
                          movements.size();
      Vec rates = log_rates.array().exp();
      sum += std::log(std::max(quantile(rates, .2) / rows_per_step, 1e-12));
    }
    rewards[l] = sum / chains;
  }
  r.reward_observations.push_back({double(completed_windows), r.methods, rewards});
}
Mat LocalController::allocation(LocalTermRecord &r, int cores) {
  const int levels = r.probabilities.rows(), arms = r.probabilities.cols();
  Mat exploration = Mat::Constant(levels, arms, 1. / (3. * (arms - 2)));
  exploration.col(0).setConstant(1. / 3.);
  exploration.col(arms - 1).setConstant(1. / 3.);
  if (r.reward_observations.empty())
    return exploration;
  const RewardUncertainty fit =
      dynamic_uncertainty(r.reward_observations, levels, arms, completed_windows);
  r.visits = fit.counts;
  r.scores = fit.historical_mean.array().exp();
  for (int i = 0; i < r.visits.size(); ++i)
    if (r.visits.data()[i] == 0)
      r.scores.data()[i] = 0;
  r.drift = fit.drift;
  r.current_scores = fit.location.array().exp();
  r.uncertainty = fit.scale;
  r.variance_prior = fit.prior;
  Mat probabilities = Mat::Zero(levels, arms);
  // Generate in the original order; deterministic transforms can then run in parallel.
  Mat normals(arms + 1, 256 * levels), ties(arms, 256 * levels);
  for (int draw = 0; draw < normals.cols(); ++draw) {
    for (int a = 0; a < normals.rows(); ++a) normals(a, draw) = normal(rng);
    for (int a = 0; a < arms; ++a) ties(a, draw) = uniform(rng);
  }
  parallel_for(cores, levels, [&](int l) {
    boost::math::normal normal_distribution;
    Vec counts = Vec::Zero(arms), simulated(arms);
    for (int replicate = 0; replicate < 256; ++replicate) {
      const int draw = replicate * levels + l;
      int next = 0;
      auto draw_reward = [&](int a) {
        double z = normals(next++, draw);
        if (std::isfinite(fit.degrees(l, a))) {
          double p = std::clamp(boost::math::cdf(normal_distribution, z), eps, 1 - eps);
          z = boost::math::quantile(boost::math::students_t(fit.degrees(l, a)), p);
        }
        return fit.location(l, a) + fit.scale(l, a) * z;
      };
      int slice = 1;
      double slice_best = -std::numeric_limits<double>::infinity();
      for (int a = 1; a < arms - 1; ++a) {
        double value = draw_reward(a);
        if (value > slice_best) {
          slice_best = value;
          slice = a;
        }
      }
      // Redraw the chosen slice reward to avoid favoring its larger family.
      simulated.setConstant(-std::numeric_limits<double>::infinity());
      for (int a : {0, slice, arms - 1}) simulated[a] = draw_reward(a);
      const double best = simulated.maxCoeff();
      int winner = 0;
      double best_tie = -1;
      for (int a = 0; a < arms; ++a) {
        const double random_tie = ties(a, draw);
        if (simulated[a] == best && random_tie > best_tie) {
          winner = a;
          best_tie = random_tie;
        }
      }
      ++counts[winner];
    }
    probabilities.row(l) = counts.transpose();
  });
  probabilities /= 256.;
  const double explore = 1. / (1 + completed_windows);
  return (1 - explore) * probabilities + explore * exploration;
}
bool LocalController::update(bool final, const std::string &current_stage, int cores) {
  if (frozen)
    return false;
  stage = current_stage;
  if (!sweeps) {
    frozen = final;
    return false;
  }
  if (!final && sweeps < window)
    return false;
  ++completed_windows;
  for (auto &r : terms) {
    if (sweeps >= 32)
      score_window(r);
    r.probabilities = allocation(r, cores);
    if (!final)
      draw_methods(r);
    r.rows.setZero();
    r.trace.clear();
  }
  sweeps = 0;
  previous_rows = 0;
  frozen = final;
  if (!final) {
    const int base = 64 + completed_windows;
    window = base + std::uniform_int_distribution<int>(0, int(std::sqrt(base)))(rng);
  }
  return true;
}
} // namespace byom
