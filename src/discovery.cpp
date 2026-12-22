#include "scatter.h"
#include <byom/guides.hpp>
#include <byom/kernels.hpp>
#include <byom/parallel.hpp>
#include <set>

namespace byom {
namespace {
Mat precision_from_cholesky(const Mat &l) {
  return l.transpose().triangularView<Eigen::Upper>().solve(
      l.triangularView<Eigen::Lower>().solve(Mat::Identity(l.rows(), l.cols())));
}
Mat effect_rows(const State &state, const RandomTerm &term, int chain) {
  Mat out(term.levels(), term.dimension());
  for (int l = 0; l < term.levels(); ++l)
    out.row(l) = state.effects.row(chain).segment(term.effect_offset + l * term.dimension(),
                                                  term.dimension());
  return out;
}
std::vector<Mat> centered_offsets(const Model &model, const State &state, int term_index) {
  const auto &term = model.terms[term_index];
  std::vector<Mat> out(term.levels(), Mat::Zero(state.chains(), term.dimension()));
  for (const auto &association : model.associations)
    if (association.term == term_index) {
      const auto &block = model.fixed[association.fixed];
      Mat beta = state.fixed.middleCols(block.offset, block.dimension());
      for (int l = 0; l < term.levels(); ++l)
        out[l].noalias() += beta * association.map(l).transpose();
    }
  return out;
}
std::string fixed_key(int block) { return "fixed:" + std::to_string(block); }
std::string term_key(int term, int level) {
  return "term:" + std::to_string(term) + ":" + std::to_string(level);
}
struct FittingBlock {
  std::string key;
  Mat rows, covariance;
};
std::vector<FittingBlock> fitting_blocks(const Model &model, const State &state) {
  std::set<int> associated;
  for (const auto &a : model.associations)
    associated.insert(a.fixed);
  std::vector<FittingBlock> out;
  for (size_t b = 0; b < model.fixed.size(); ++b) {
    const auto &block = model.fixed[b];
    if (!associated.count(b) && !block.affected.empty())
      out.push_back({fixed_key(b), state.fixed.middleCols(block.offset, block.dimension()),
                     block.prior_cholesky * block.prior_cholesky.transpose()});
  }
  for (size_t ti = 0; ti < model.terms.size(); ++ti) {
    const auto &term = model.terms[ti];
    const auto offsets = centered_offsets(model, state, ti);
    Mat covariance = Mat::Zero(term.dimension(), term.dimension());
    for (int c = 0; c < state.chains(); ++c) {
      Mat l = term.covariance.factor(state.covariance_coordinates.row(c)
                                    .segment(term.covariance_offset, term.covariance_dimension())
                                    .transpose());
      covariance.noalias() += l * l.transpose();
    }
    covariance /= state.chains();
    for (int level = 0; level < term.levels(); ++level)
      if (!term.level_factors[level].empty())
        out.push_back({term_key(ti, level),
                       state.effects.middleCols(term.effect_offset + level * term.dimension(),
                                                term.dimension()) +
                           offsets[level],
                       covariance});
  }
  return out;
}
using References = std::map<std::string, StudentReference>;
References fit_references(const Model &model, const State &state, int cores) {
  auto blocks = fitting_blocks(model, state);
  std::vector<StudentReference> fits(blocks.size());
  parallel_for(cores, blocks.size(), [&](int i) {
    fits[i] = fit_robust_student(blocks[i].rows, blocks[i].covariance);
  });
  References out;
  for (size_t i = 0; i < blocks.size(); ++i)
    out.emplace(std::move(blocks[i].key), std::move(fits[i]));
  return out;
}
std::vector<Mat> select_designs(const std::vector<Mat> &designs, const std::vector<int> &factors) {
  std::vector<Mat> out;
  for (int f : factors)
    out.push_back(designs[f]);
  return out;
}
void replace_members(State &state, const std::vector<int> &selected, const State &sub) {
  for (size_t j = 0; j < selected.size(); ++j) {
    const int c = selected[j];
    state.fixed.row(c) = sub.fixed.row(j);
    state.effects.row(c) = sub.effects.row(j);
    state.covariance_coordinates.row(c) = sub.covariance_coordinates.row(j);
    state.loglik.row(c) = sub.loglik.row(j);
    for (size_t f = 0; f < state.predictors.size(); ++f)
      state.predictors[f].row(c) = sub.predictors[f].row(j);
  }
}
struct BlockUpdate {
  Mat value;
  std::vector<Mat> predictors;
  Mat loglik;
  std::vector<int> steps;
};
struct ConditionalStudent {
  const LocalBlock &block;
  Vec mean, other_mean;
  Mat regression, factor, other_factor;
  double degrees;
  ConditionalStudent(const StudentReference &joint, const LocalBlock &selected)
      : block(selected), mean(block.dimension()), other_mean(block.other.size()),
        degrees(joint.degrees) {
    const Mat covariance = joint.scale_chol * joint.scale_chol.transpose();
    Mat own(mean.size(), mean.size()), cross(mean.size(), other_mean.size()),
        other(other_mean.size(), other_mean.size());
    for (int i = 0; i < mean.size(); ++i) {
      mean[i] = joint.mean[block.columns[i]];
      for (int j = 0; j < mean.size(); ++j)
        own(i, j) = covariance(block.columns[i], block.columns[j]);
      for (int j = 0; j < other_mean.size(); ++j)
        cross(i, j) = covariance(block.columns[i], block.other[j]);
    }
    for (int i = 0; i < other_mean.size(); ++i) {
      other_mean[i] = joint.mean[block.other[i]];
      for (int j = 0; j < other_mean.size(); ++j)
        other(i, j) = covariance(block.other[i], block.other[j]);
    }
    other_factor = cholesky(other);
    regression = cross * precision_from_cholesky(other_factor);
    factor = cholesky(own - regression * cross.transpose());
  }
  StudentReference conditional(const Vec &value, const Vec &offset) const {
    Vec residual(other_mean.size());
    for (int j = 0; j < residual.size(); ++j)
      residual[j] = value[block.other[j]] + offset[block.other[j]] - other_mean[j];
    Vec center = mean + regression * residual;
    for (int j = 0; j < center.size(); ++j) center[j] -= offset[block.columns[j]];
    if (!degrees) return {center, factor, 0};
    const double radius = other_factor.triangularView<Eigen::Lower>().solve(residual).squaredNorm();
    return {center, factor * std::sqrt((degrees + radius) / (degrees + residual.size())),
            degrees + residual.size()};
  }
};
BlockUpdate block_update(Scorer &scorer, const State &state, std::vector<RNG> &rngs,
                         const Mat &current, const std::vector<Mat> &precision,
                         const Vec &prior_mean, const std::vector<Mat> &design,
                         const std::vector<int> &factors, const std::vector<StudentReference> &refs,
                         const std::string &label, const std::vector<Mat> &roots = {},
                         double degrees = 0, const LocalBlock *block = nullptr,
                         const Mat *retained = nullptr) {
  const int chains = current.rows(), d = current.cols();
  BlockUpdate out;
  out.value = current;
  out.steps.assign(chains, 0);
  out.loglik.resize(chains, factors.size());
  for (size_t j = 0; j < factors.size(); ++j) {
    out.predictors.push_back(state.predictors[factors[j]]);
    out.loglik.col(j) = state.loglik.col(factors[j]);
  }
  if (factors.empty()) {
    auto radius = [](RNG &rng, double df, bool standardized = false) {
      if (!df) return 1.;
      return std::sqrt(gamma(rng, df / 2, standardized ? 2. / df : 2.));
    };
    for (int c = 0; c < chains; ++c) {
      if (block) {
        const Vec zero = Vec::Zero(retained->cols());
        const ConditionalStudent prior({zero, roots[c] / (degrees ? std::sqrt(degrees) : 1.), degrees}, *block);
        const auto ref = prior.conditional(retained->row(c).transpose(), zero);
        out.value.row(c) = (ref.mean + ref.scale_chol * normal_vector(rngs[c], d) /
                          radius(rngs[c], ref.degrees, true)).transpose();
      } else if (!roots.empty())
        out.value.row(c) =
            (roots[c] * normal_vector(rngs[c], d) / radius(rngs[c], degrees))
                .transpose();
      else
        out.value.row(c) =
            (prior_mean + cholesky(precision[c].inverse()) * normal_vector(rngs[c], d)).transpose();
    }
    return out;
  }
  std::function<double(const Vec &, int)> prior;
  std::vector<Mat> projection;
  std::vector<Vec> origin;
  if (block) {
    Mat selected = Mat::Zero(retained->cols(), d);
    for (int j = 0; j < d; ++j) selected(block->columns[j], j) = 1.;
    for (int c = 0; c < chains; ++c) {
      Vec other = retained->row(c).transpose();
      for (int j : block->columns) other[j] = 0.;
      projection.push_back(roots[c].triangularView<Eigen::Lower>().solve(selected));
      origin.push_back(roots[c].triangularView<Eigen::Lower>().solve(other));
    }
    prior = [&](const Vec &row, int chain) {
      const double r = (origin[chain] + projection[chain] * row).squaredNorm();
      return -.5 * (degrees ? (degrees + retained->cols()) * std::log1p(r) : r);
    };
  } else if (!roots.empty()) {
    prior = [&](const Vec &row, int chain) {
      Vec white = roots[chain].triangularView<Eigen::Lower>().solve(row);
      return -.5 * (degrees ? (degrees + d) * std::log1p(white.squaredNorm()) : white.squaredNorm());
    };
  } else {
    prior = [&](const Vec &row, int chain) {
      Vec delta = row - prior_mean;
      return -.5 * delta.dot(precision[chain] * delta);
    };
  }
  Vec cached(chains);
  for (int c = 0; c < chains; ++c)
    cached[c] = prior(current.row(c).transpose(), c) + out.loglik.row(c).sum();
  const auto counters = scorer.account(label, Stage::population);
  GessTarget target = [&](const Mat &rows, const std::vector<int> &pending) {
    Vec values(rows.rows());
    for (int c = 0; c < rows.rows(); ++c)
      values[c] = prior(rows.row(c).transpose(), pending[c]);
    for (size_t j = 0; j < factors.size(); ++j) {
      Mat eta(rows.rows(), state.predictors[factors[j]].cols());
      for (int k = 0; k < rows.rows(); ++k)
        eta.row(k) = state.predictors[factors[j]].row(pending[k]) +
                     (design[j] * (rows.row(k) - current.row(pending[k])).transpose()).transpose();
      const Vec logs = scorer.score(factors[j], eta, counters, {&state.predictors[factors[j]], pending.data()});
      values += logs;
      for (int k = 0; k < rows.rows(); ++k) {
        out.predictors[j].row(pending[k]) = eta.row(k);
        out.loglik(pending[k], j) = logs[k];
      }
    }
    return values;
  };
  auto result = gess_update(current, cached, rngs, refs, target);
  out.value = std::move(result.values);
  out.steps = std::move(result.steps);
  return out;
}
void install_block(State &state, const std::vector<int> &factors, const BlockUpdate &update) {
  for (size_t j = 0; j < factors.size(); ++j) {
    state.predictors[factors[j]] = update.predictors[j];
    state.loglik.col(factors[j]) = update.loglik.col(j);
  }
}
PopulationSweep group_sweep(const Model &model, Scorer &scorer, State &state, const References &references,
                            std::vector<RNG> &rngs, int cores) {
  PopulationSweep result;
  std::set<int> associated;
  for (const auto &a : model.associations)
    associated.insert(a.fixed);
  for (size_t bi = 0; bi < model.fixed.size(); ++bi) {
    if (associated.count(bi))
      continue;
    const auto &block = model.fixed[bi];
    auto reference = references.find(fixed_key(bi));
    std::vector<StudentReference> refs;
    if (reference != references.end())
      refs.assign(state.chains(), reference->second);
    std::vector<Mat> precisions(state.chains(), precision_from_cholesky(block.prior_cholesky));
    const std::string label = "population:fixed:" + block.name;
    auto updated =
        block_update(scorer, state, rngs, state.fixed.middleCols(block.offset, block.dimension()),
                     precisions, block.prior_mean, select_designs(block.design, block.affected),
                     block.affected, refs, label);
    state.fixed.middleCols(block.offset, block.dimension()) = updated.value;
    install_block(state, block.affected, updated);
    result.brackets.emplace(label, updated.steps);
  }
  for (size_t ti = 0; ti < model.terms.size(); ++ti) {
    const auto &term = model.terms[ti];
    const double degrees = term.covariance.conjugate() ? term.covariance.df + term.levels() - 1. : 0.;
    std::vector<Mat> scatter(state.chains());
    std::vector<Vec> auxiliary;
    std::vector<detail::ScatterScan> scatter_scans;
    scatter_scans.reserve(state.chains());
    for (int c = 0; c < state.chains(); ++c) {
      Mat l = term.covariance.factor(state.covariance_coordinates.row(c)
                                    .segment(term.covariance_offset, term.covariance_dimension())
                                    .transpose());
      if (!degrees) {
        scatter[c] = std::move(l);
        continue;
      }
      auxiliary.push_back(hw_auxiliary(rngs[c], l, term.covariance.df, term.covariance.scale));
      scatter_scans.emplace_back(effect_rows(state, term, c), auxiliary.back(), term.covariance.df);
    }
    const auto offsets = centered_offsets(model, state, ti);
    for (int level = 0; level < term.levels(); ++level) {
      auto reference = references.find(term_key(ti, level));
      for (size_t c = 0; c < scatter_scans.size(); ++c)
        scatter[c] = scatter_scans[c].factor(level);
      const int offset = term.effect_offset + level * term.dimension();
      for (int b = 0; b < int(term.local_blocks.size()); ++b) {
        const auto &block = term.local_blocks[b];
        const bool split = !block.other.empty();
        const auto &factors = block.level_factors[level];
        const Mat retained = state.effects.middleCols(offset, term.dimension());
        Mat current(state.chains(), block.dimension());
        for (int j = 0; j < block.dimension(); ++j)
          current.col(j) = retained.col(block.columns[j]);
        std::vector<StudentReference> refs;
        if (reference != references.end()) {
          if (split) {
            const ConditionalStudent conditional(reference->second, block);
            for (int c = 0; c < state.chains(); ++c)
              refs.push_back(conditional.conditional(retained.row(c).transpose(),
                                                    offsets[level].row(c).transpose()));
          } else {
            for (int c = 0; c < state.chains(); ++c) {
              StudentReference ref = reference->second;
              ref.mean -= offsets[level].row(c).transpose();
              refs.push_back(std::move(ref));
            }
          }
        }
        const std::string label = "population:term:" + term.name + ":" + std::to_string(level) +
                                 (split ? ":block:" + std::to_string(b) : "");
        const auto &design = block.design.empty() ? term.design : block.design;
        auto updated = block_update(scorer, state, rngs, current, {},
                                    Vec::Zero(block.dimension()), select_designs(design, factors),
                                    factors, refs, label, scatter, degrees,
                                    split ? &block : nullptr, split ? &retained : nullptr);
        for (int j = 0; j < block.dimension(); ++j)
          state.effects.col(offset + block.columns[j]) = updated.value.col(j);
        install_block(state, factors, updated);
        result.brackets.emplace(label, updated.steps);
      }
      for (size_t c = 0; c < scatter_scans.size(); ++c)
        scatter_scans[c].advance(state.effects.row(c).segment(offset, term.dimension()).transpose());
    }
    for (size_t c = 0; c < scatter_scans.size(); ++c)
      state.covariance_coordinates.row(c).segment(term.covariance_offset, term.covariance_dimension()) =
          pack_covariance(
              hw_conditional_factor(rngs[c], effect_rows(state, term, c), auxiliary[c], term.covariance.df))
              .transpose();
  }
  invariant_updates(model, state, rngs, cores);
  gibbs_sweeps(model, state, rngs, 8, false, cores);
  return result;
}
// A reference has the same normalizer for all rows in a comparison or slice.
double log_normalizer(const StudentReference &ref) {
  const double d = ref.mean.size(), df = ref.degrees;
  return std::lgamma(.5 * (df + d)) - std::lgamma(.5 * df) -
         .5 * (d * std::log(df * pi) + logdet_cholesky(ref.scale_chol));
}
double log_kernel(const StudentReference &ref, double radius2) {
  return -.5 * (ref.degrees + ref.mean.size()) * std::log1p(radius2 / ref.degrees);
}
template<class Row>
double row_density(const StudentReference &ref, double constant, const Row &row, Vec &white) {
  white = row.transpose() - ref.mean;
  ref.scale_chol.triangularView<Eigen::Lower>().solveInPlace(white);
  return constant + log_kernel(ref, white.squaredNorm());
}
double regret(const std::vector<FittingBlock> &left, const std::vector<FittingBlock> &right, int cores) {
  std::vector<double> losses(left.size());
  parallel_for(cores, left.size(), [&](int i) {
    const auto &x = left[i].rows, &y = right[i].rows;
    const auto a = fit_robust_student(x, left[i].covariance);
    const auto b = fit_robust_student(y, right[i].covariance);
    const double ca = log_normalizer(a), cb = log_normalizer(b);
    Vec white(x.cols());
    double forward = 0, reverse = 0;
    for (int j = 0; j < x.rows(); ++j)
      forward += row_density(a, ca, x.row(j), white) - row_density(b, cb, x.row(j), white);
    for (int j = 0; j < y.rows(); ++j)
      reverse += row_density(b, cb, y.row(j), white) - row_density(a, ca, y.row(j), white);
    losses[i] = std::max({0., forward / x.rows(), reverse / y.rows()});
  });
  return losses.empty() ? 0. : *std::max_element(losses.begin(), losses.end());
}
State coefficient_rows(const State &s, const std::vector<int> &rows) {
  State out;
  out.fixed = s.fixed(rows, Eigen::all);
  out.effects = s.effects(rows, Eigen::all);
  out.covariance_coordinates = s.covariance_coordinates(rows, Eigen::all);
  return out;
}
} // namespace

double StudentReference::logpdf(const Vec &value) const {
  Vec white;
  return row_density(*this, log_normalizer(*this), value.transpose(), white);
}
StudentReference fit_robust_student(const Mat &rows, const Mat &reference_covariance, double degrees) {
  const double shrink = .02;
  const int d = rows.cols();
  Mat reference = symmetric(reference_covariance) * (degrees - 2) / degrees;
  Vec center = rows.colwise().mean();
  Mat residual = rows.rowwise() - center.transpose();
  Mat scale = (1 - shrink) * (residual.transpose() * residual / (rows.rows() - 1)) * (degrees - 2) /
                  degrees +
              (shrink + 1e-10) * reference;
  Mat work, previous;
  Vec weights, previous_center;
  for (int iteration = 0; iteration < 50; ++iteration) {
    const Mat l = cholesky(scale);
    work = residual.transpose();
    l.triangularView<Eigen::Lower>().solveInPlace(work);
    weights = ((degrees + d) / (degrees + work.array().square().colwise().sum())).transpose();
    center.swap(previous_center);
    center = rows.transpose() * weights / weights.sum();
    residual = rows.rowwise() - center.transpose();
    work = residual.transpose() * weights.asDiagonal();
    scale.swap(previous);
    scale = (1 - shrink) * (work * residual / rows.rows()) + (shrink + 1e-10) * reference;
    if (center == previous_center && scale == previous) break;
  }
  return {center, cholesky(scale), degrees};
}
GessResult gess_update(const Mat &current, const Vec &cached, std::vector<RNG> &rngs,
                       const std::vector<StudentReference> &references, const GessTarget &target) {
  const int chains = current.rows(), d = current.cols();
  GessResult out{current, std::vector<int>(chains, 0)};
  Mat centered(chains, d), directions(chains, d);
  Vec threshold(chains), angle(chains), lower(chains), upper(chains), constants(chains), white(d);
  std::vector<int> pending(chains);
  std::iota(pending.begin(), pending.end(), 0);
  for (int c = 0; c < chains; ++c) {
    const auto &ref = references[c];
    white = current.row(c).transpose() - ref.mean;
    centered.row(c) = white.transpose();
    ref.scale_chol.triangularView<Eigen::Lower>().solveInPlace(white);
    const double radius2 = white.squaredNorm();
    const double mixing = gamma(rngs[c], .5 * (ref.degrees + d), 2 / (ref.degrees + radius2));
    if (!(mixing > 0) || !std::isfinite(mixing))
      throw std::runtime_error("GESS conditional precision is invalid");
    directions.row(c) =
        (ref.scale_chol * normal_vector(rngs[c], d) / std::sqrt(mixing)).transpose();
    constants[c] = log_normalizer(ref);
    threshold[c] = cached[c] - (constants[c] + log_kernel(ref, radius2)) + std::log(uniform(rngs[c]));
    angle[c] = 2 * pi * uniform(rngs[c]);
    lower[c] = angle[c] - 2 * pi;
    upper[c] = angle[c];
  }
  while (!pending.empty()) {
    Mat candidate(pending.size(), d);
    for (size_t i = 0; i < pending.size(); ++i) {
      int c = pending[i];
      if (++out.steps[c] > 1000)
        throw std::runtime_error("GESS bracket failed to close");
      candidate.row(i) = current.row(c) -
                         2 * std::pow(std::sin(.5 * angle[c]), 2) * centered.row(c) +
                         std::sin(angle[c]) * directions.row(c);
    }
    Vec values = target(candidate, pending);
    std::vector<int> rejected;
    for (size_t i = 0; i < pending.size(); ++i) {
      int c = pending[i];
      const auto &ref = references[c];
      if (values[i] - row_density(ref, constants[c], candidate.row(i), white) > threshold[c]) {
        out.values.row(c) = candidate.row(i);
      } else {
        if (angle[c] < 0)
          lower[c] = angle[c];
        else
          upper[c] = angle[c];
        angle[c] = lower[c] + (upper[c] - lower[c]) * uniform(rngs[c]);
        rejected.push_back(c);
      }
    }
    pending = std::move(rejected);
  }
  return out;
}
int population_size(const Model &model, int chains) {
  int dimension = 1;
  std::set<int> associated;
  for (const auto &a : model.associations)
    associated.insert(a.fixed);
  for (const auto &term : model.terms)
    dimension = std::max(dimension, term.dimension());
  for (size_t b = 0; b < model.fixed.size(); ++b)
    if (!associated.count(b))
      dimension = std::max(dimension, model.fixed[b].dimension());
  return 2 * std::max({32, dimension + 2, (chains + 1) / 2});
}
State subset_state(const State &state, const std::vector<int> &indices) {
  State out = coefficient_rows(state, indices);
  out.loglik = state.loglik(indices, Eigen::all);
  for (const auto &eta : state.predictors)
    out.predictors.emplace_back(eta(indices, Eigen::all));
  return out;
}
PopulationSweep population_sweep(const Model &model, Scorer &scorer, State &state,
                                 std::vector<RNG> &rngs, int cores) {
  const int n = state.chains() / 2;
  const int lanes = scorer.plan->native ? std::min(cores, n) : 1;
  std::vector<Scorer> workers;
  if (lanes > 1) {
    workers.reserve(lanes);
    for (int w = 0; w < lanes; ++w) workers.emplace_back(scorer, 1, w, w);
  }
  std::vector<PopulationSweep> parts(lanes);
  PopulationSweep total;
  for (int half = 0; half < 2; ++half) {
    std::vector<int> held(n);
    std::iota(held.begin(), held.end(), (1 - half) * n);
    auto refs = fit_references(model, coefficient_rows(state, held), cores);
    total.reference_fits += refs.size();
    // The active members are independent conditional on the held half.
    // Each batch advances through its own slice brackets without waiting for the others.
    auto collect = [&] { for (auto& worker : workers) scorer.collect(worker); };
    try {
      parallel_for(lanes, lanes, [&](int w) {
        const int start = n * w / lanes, end = n * (w + 1) / lanes;
        std::vector<int> active(end - start);
        std::iota(active.begin(), active.end(), half * n + start);
        State updated = subset_state(state, active);
        auto first = rngs.begin() + active.front();
        std::vector<RNG> streams(first, first + active.size());
        parts[w] = group_sweep(model, lanes > 1 ? workers[w] : scorer, updated, refs,
                               streams, lanes > 1 ? 1 : cores);
        replace_members(state, active, updated);
        std::copy(streams.begin(), streams.end(), first);
      });
    } catch (...) { collect(); throw; }
    collect();
    for (auto &part : parts)
      for (auto &[key, steps] : part.brackets) {
        auto &values = total.brackets["half" + std::to_string(half) + ":" + key];
        values.insert(values.end(), steps.begin(), steps.end());
      }
  }
  return total;
}
PopulationReduction reduce_population(const Model &model, const State &state,
                                      const std::vector<RNG> &rngs, const Guide &guide,
                                      int chains) {
  const int population = state.chains();
  if (chains < 1 || chains > population || int(rngs.size()) != population)
    throw std::invalid_argument("invalid construction reduction size");
  Vec maximum = Vec::Zero(population);
  auto measure = [&](const Mat &current, const std::vector<Mat> &precision, const Vec &prior,
                     const std::vector<Mat> &design, const std::vector<int> &factors) {
    if (factors.empty())
      return;
    for (int c = 0; c < population; ++c) {
      Mat eta(factors.size(), model.response_count());
      for (size_t j = 0; j < factors.size(); ++j)
        eta.row(j) = state.predictors[factors[j]].row(c);
      const Vec value = current.row(c).transpose();
      Conditional ref =
          guide.conditional(value, precision[c], prior, design, factors, eta);
      const double radius =
          (ref.precision_chol.transpose() * (value - ref.mean)).squaredNorm() / current.cols();
      maximum[c] = std::isfinite(radius) ? std::max(maximum[c], radius)
                                         : std::numeric_limits<double>::infinity();
    }
  };
  for (const auto &block : model.fixed)
    measure(state.fixed.middleCols(block.offset, block.dimension()),
            std::vector<Mat>(population, precision_from_cholesky(block.prior_cholesky)),
            block.prior_mean, block.design, block.affected);
  for (const auto &term : model.terms) {
    std::vector<Mat> precision;
    for (int c = 0; c < population; ++c)
      precision.push_back(precision_from_cholesky(
          term.covariance.factor(state.covariance_coordinates.row(c)
                                .segment(term.covariance_offset, term.covariance_dimension())
                                .transpose())));
    for (int l = 0; l < term.levels(); ++l)
      measure(state.effects.middleCols(term.effect_offset + l * term.dimension(), term.dimension()),
              precision, Vec::Zero(term.dimension()), term.design, term.level_factors[l]);
  }
  PopulationReduction out;
  std::vector<int> indices;
  int start = 0;
  for (int stratum = 0; stratum < chains; ++stratum) {
    const int width = population / chains + (stratum < population % chains);
    int best = start;
    for (int i = start + 1; i < start + width; ++i)
      if (maximum[i] < maximum[best])
        best = i;
    indices.push_back(best);
    out.rngs.push_back(rngs[best]);
    start += width;
  }
  out.state = subset_state(state, indices);
  return out;
}
PopulationStability::PopulationStability(unsigned long long seed) : rng(seed + 70231) {}
void PopulationStability::observe(const Model &model, const State &state, int completed, int cores) {
  constexpr int interval = 50, lookback = 25, bootstrap_pairs = 199;
  if (completed % interval == interval - lookback) {
    comparison.fixed = state.fixed;
    comparison.effects = state.effects;
    comparison.covariance_coordinates = state.covariance_coordinates;
  }
  if (completed % interval)
    return;
  const auto left = fitting_blocks(model, comparison), right = fitting_blocks(model, state);
  StabilityEvent event;
  event.sweep = completed;
  event.regret = regret(left, right, cores);
  event.bootstrap.resize(bootstrap_pairs);
  const int members = state.chains();
  // Draw indices in order, then fit independent replicates without copying trial predictors.
  std::vector<std::vector<int>> samples(2 * bootstrap_pairs, std::vector<int>(members));
  std::uniform_int_distribution<int> index(0, members - 1);
  for (auto &sample : samples)
    for (int &i : sample) i = index(rng);
  parallel_for(cores, bootstrap_pairs, [&](int r) {
    auto blocks = [&](int j) { return fitting_blocks(model, coefficient_rows(state, samples[j])); };
    event.bootstrap[r] = regret(blocks(2 * r), blocks(2 * r + 1), 1);
  });
  const int exceed = (event.bootstrap.array() >= event.regret).count();
  event.tail = (1. + exceed) / (bootstrap_pairs + 1);
  stopped = event.tail > .05;
  event.stop = stopped;
  history.push_back(std::move(event));
  reference_fits += 2 * (bootstrap_pairs + 1) * right.size();
  reference_density_rows += 4 * members * (bootstrap_pairs + 1) * right.size();
  comparison = State{};
}
} // namespace byom
