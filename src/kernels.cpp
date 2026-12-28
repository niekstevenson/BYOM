#include <byom/parallel.hpp>
#include "byom/kernels.hpp"
#include "byom/guides.hpp"
#include "scatter.h"
#include "local_hmc.h"
#include "proposal_tape.h"
#include <byom/local_transport.hpp>
#include <atomic>
#include <cmath>
#include <limits>
#include <numeric>
#include <boost/math/special_functions/beta.hpp>
#include <boost/math/special_functions/gamma.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>

namespace byom {
namespace {
using detail::gram_factor;
using detail::ScatterScan;
double logadd(double a, double b) {
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}
// Match radial CDFs, using complementary probabilities in the upper tail.
template<class Real>
Real mapped_radius(Real radius, int dimension, double degrees, bool gaussian) {
    using std::sqrt;
    using std::log;
    using std::exp;
    using std::abs;
    const Real a = Real(dimension) / 2, b = Real(degrees) / 2;
    const Real square = radius * radius;
    const bool lower = square < dimension;
    Real probability;
    if (gaussian) {
        probability = lower ? boost::math::ibeta(a, b, square / (degrees + square))
                            : boost::math::ibeta(b, a, degrees / (degrees + square));
        if (probability < std::numeric_limits<Real>::min())
            return lower ? Real(0) : std::numeric_limits<Real>::infinity();
        return sqrt(2 * (lower ? boost::math::gamma_p_inv(a, probability)
                               : boost::math::gamma_q_inv(a, probability)));
    }
    probability = lower ? boost::math::gamma_p(a, square / 2)
                        : boost::math::gamma_q(a, square / 2);
    if (probability < std::numeric_limits<Real>::min())
        return lower ? Real(0) : std::numeric_limits<Real>::infinity();
    Real complement, quantile;
    // A log-coordinate solve avoids inverse-beta initialization failure in tiny tails.
    if (probability < std::numeric_limits<double>::epsilon()) {
        const Real first = lower ? a : b, second = lower ? b : a;
        const Real log_beta = boost::math::lgamma(first) + boost::math::lgamma(second) -
            boost::math::lgamma(first + second), log_probability = log(probability);
        Real log_quantile = (log_probability + log(first) + log_beta) / first;
        for (;;) {
            quantile = exp(log_quantile);
            const Real log_cdf = log(boost::math::ibeta(first, second, quantile));
            const Real derivative = exp(first * log_quantile + (second - 1) * log(1 - quantile) -
                log_beta - log_cdf);
            const Real step = (log_cdf - log_probability) / derivative;
            log_quantile -= step;
            if (abs(step) <= 8 * std::numeric_limits<Real>::epsilon() * abs(log_quantile)) break;
        }
        quantile = exp(log_quantile);
        complement = 1 - quantile;
    } else quantile = lower ? boost::math::ibeta_inv(a, b, probability, &complement)
                            : boost::math::ibeta_inv(b, a, probability, &complement);
    return sqrt(lower ? degrees * quantile / complement : degrees * complement / quantile);
}
void radial_gaussianize(Vec& value, double degrees, bool gaussian) {
    const double radius = value.stableNorm();
    if (radius == 0) return;
    double mapped = mapped_radius(radius, value.size(), degrees, gaussian);
    if (mapped == 0 || !std::isfinite(mapped)) {
        // Wider exponents preserve tails whose probabilities underflow a double.
        using Wide = boost::multiprecision::number<boost::multiprecision::cpp_bin_float<64,
            boost::multiprecision::digit_base_2>>;
        mapped = static_cast<double>(mapped_radius(Wide(radius), value.size(), degrees, gaussian));
    }
    value *= mapped / radius;
}
Vec k_normal(RNG &rng, int n) {
    std::normal_distribution<double> dist;
    Vec x(n);
    for (int i = 0; i < n; ++i)
        x[i] = dist(rng);
    return x;
}

Mat term_values(const State &state, const RandomTerm &term, int chain) {
    Mat out(term.levels(), term.dimension());
    for (int g = 0; g < term.levels(); ++g)
        out.row(g) = state.effects.row(chain).segment(term.effect_offset + g * term.dimension(),
                                                      term.dimension());
    return out;
}
void set_term_values(State &state, const RandomTerm &term, int chain, const Mat &values) {
    for (int g = 0; g < term.levels(); ++g)
        state.effects.row(chain).segment(term.effect_offset + g * term.dimension(),
                                         term.dimension()) = values.row(g);
}
Mat predictor_row(const State &state, int chain, const std::vector<int> &factors, int p) {
    Mat out(factors.size(), p);
    for (int j = 0; j < int(factors.size()); ++j)
        out.row(j) = state.predictors[factors[j]].row(chain);
    return out;
}
double student_reference(const Vec &x, const Conditional &q, Vec &delta, Vec &white) {
    delta = x - q.mean;
    white.noalias() = q.precision_chol.transpose() * delta;
    double radius = white.squaredNorm();
    return -.5 * (5 + x.size()) * std::log1p(radius / 5.);
}
} // namespace

State initialize(const Model &model, Scorer &scorer, std::vector<RNG> &rngs, int maximum_attempts) {
    const int C = rngs.size(), F = model.factor_count(), P = model.response_count();
    State out;
    out.fixed.resize(C, model.fixed_dimension);
    out.effects.resize(C, model.effect_dimension);
    out.covariance_coordinates.resize(C, model.covariance_dimension);
    out.predictors.assign(F, Mat(C, P));
    out.loglik.resize(C, F);
    std::vector<int> pending(C);
    std::iota(pending.begin(), pending.end(), 0);
    for (int attempt = 0; !pending.empty(); ++attempt) {
        if (attempt >= maximum_attempts)
            throw std::runtime_error("coherent initialization found no finite state");
        State trial;
        int n = pending.size();
        trial.fixed.resize(n, model.fixed_dimension);
        trial.effects.resize(n, model.effect_dimension);
        trial.covariance_coordinates.resize(n, model.covariance_dimension);
        for (int r = 0; r < n; ++r) {
            RNG &rng = rngs[pending[r]];
            for (const auto &b : model.fixed)
                trial.fixed.row(r).segment(b.offset, b.dimension()) =
                    (b.prior_mean + b.prior_cholesky * k_normal(rng, b.dimension())).transpose();
            for (const auto &t : model.terms) {
                Mat L;
                trial.covariance_coordinates.row(r).segment(t.covariance_offset, t.covariance_dimension()) =
                    t.covariance.draw(rng, &L).transpose();
                if (t.observed.size()) {
                    const int p = t.observed.cols(), k = t.latent_dimension();
                    auto mean = trial.fixed.row(r).segment(model.fixed[t.observed_fixed].offset, p);
                    mean = t.observed.colwise().mean();
                    Mat root = observed_first(L, p);
                    for (int g = 0; g < t.levels(); ++g) {
                        auto e = trial.effects.row(r).segment(t.effect_offset + g * t.dimension(), t.dimension());
                        e.tail(p) = t.observed.row(g) - mean;
                        Vec z = root.topLeftCorner(p, p).triangularView<Eigen::Lower>().solve(e.tail(p).transpose());
                        e.head(k) = (root.bottomLeftCorner(k, p) * z +
                                     root.bottomRightCorner(k, k) * k_normal(rng, k)).transpose();
                    }
                    continue;
                }
                for (int g = 0; g < t.levels(); ++g)
                    trial.effects.row(r).segment(t.effect_offset + g * t.dimension(),
                                                 t.dimension()) =
                        (L * k_normal(rng, t.dimension())).transpose();
            }
        }
        trial.predictors = model.predictors(trial.fixed, trial.effects);
        trial.loglik = attempt == 0
                           ? scorer.initial_panel(trial.predictors)
                           : scorer.panel(trial.predictors, "initialization", Stage::initialization);
        std::vector<int> next;
        for (int r = 0; r < n; ++r) {
            int c = pending[r];
            if (!trial.loglik.row(r).allFinite()) {
                next.push_back(c);
                continue;
            }
            out.fixed.row(c) = trial.fixed.row(r);
            out.effects.row(c) = trial.effects.row(r);
            out.covariance_coordinates.row(c) = trial.covariance_coordinates.row(r);
            out.loglik.row(c) = trial.loglik.row(r);
            for (int f = 0; f < F; ++f)
                out.predictors[f].row(c) = trial.predictors[f].row(r);
        }
        pending = std::move(next);
    }
    return out;
}

static void update_covariances(const Model& model, State& state, int c, RNG& rng, int scans, double correlation) {
    for (const auto& t : model.terms) {
        auto coordinates = state.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension());
        coordinates = t.covariance.update(rng, coordinates.transpose(), term_values(state, t, c),
                                          scans, correlation).transpose();
    }
}

void update_covariances(const Model &model, State &state, std::vector<RNG> &rngs, int scans, int cores, double correlation) {
    parallel_for(cores, state.chains(), [&](int c) {
        update_covariances(model, state, c, rngs[c], scans, correlation);
    });
}

KernelStats fixed_update(const Model &model, Scorer &scorer, State &state, std::vector<RNG> &rngs,
                         int block, double scale, const FixedGuide &guide, Stage stage,
                         const LocalTransport* transport) {
    const auto &b = model.fixed[block];
    const int C = state.chains(), d = b.dimension();
    auto before = scorer.cost.factor_rows;
    Mat current = state.fixed.middleCols(b.offset, d), candidate(C, d);
    if (transport) {
        Mat mapped(C, d), logs(C, b.affected.size());
        std::vector<Mat> predictors(b.affected.size(), Mat(C, model.response_count()));
        Vec cached = Vec::Zero(C);
        auto prior = [&](const Vec& x) {
            return -.5 * b.prior_cholesky.triangularView<Eigen::Lower>().solve(x - b.prior_mean).squaredNorm();
        };
        for (int c = 0; c < C; ++c) {
            Vec x = current.row(c).transpose();
            cached[c] = prior(x);
            for (int f : b.affected) cached[c] += state.beta * state.loglik(c, f);
            cached[c] += transport->fixed_transform(x, true, block);
            mapped.row(c) = x.transpose();
        }
        std::vector<StudentReference> references(C, transport->fixed_reference(block));
        gess_update(mapped, cached, rngs, references, [&](const Mat& points, const std::vector<int>& chains) {
            Mat values(points.rows(), d);
            Vec target(points.rows());
            for (int i = 0; i < points.rows(); ++i) {
                Vec x = points.row(i).transpose();
                target[i] = transport->fixed_transform(x, false, block);
                target[i] += prior(x);
                values.row(i) = x.transpose();
                candidate.row(chains[i]) = values.row(i);
            }
            for (int j = 0; j < int(b.affected.size()); ++j)
                for (int i = 0; i < points.rows(); ++i) {
                    const int c = chains[i], f = b.affected[j];
                    predictors[j].row(c) = state.predictors[f].row(c) +
                        (values.row(i) - current.row(c)) * b.design[f].transpose();
                }
            Mat evaluated = scorer.changed_panel(b.affected, state, predictors, chains, "fixed:" + b.name, stage);
            for (int i = 0; i < points.rows(); ++i) {
                logs.row(chains[i]) = evaluated.row(chains[i]);
                target[i] += state.beta * evaluated.row(chains[i]).sum();
            }
            return target;
        });
        state.fixed.middleCols(b.offset, d) = candidate;
        for (int j = 0; j < int(b.affected.size()); ++j) {
            state.predictors[b.affected[j]] = std::move(predictors[j]);
            state.loglik.col(b.affected[j]) = logs.col(j);
        }
        KernelStats stats;
        stats.accepted = Mat::Ones(C, 1);
        stats.squared_jump = b.prior_cholesky.triangularView<Eigen::Lower>()
            .solve(Mat((candidate - current).transpose())).array().square().colwise().sum().transpose() / d;
        stats.rows = scorer.cost.factor_rows - before;
        return stats;
    }
    Vec ratio(C);
    for (int c = 0; c < C; ++c) {
        Vec x = current.row(c).transpose();
        Candidate proposal =
            guide.candidate(rngs[c], x, scale,
                            predictor_row(state, c, b.affected, model.response_count()));
        candidate.row(c) = proposal.value.transpose();
        Vec old_white = b.prior_cholesky.triangularView<Eigen::Lower>().solve(x - b.prior_mean),
            new_white = b.prior_cholesky.triangularView<Eigen::Lower>().solve(proposal.value -
                                                                              b.prior_mean);
        ratio[c] =
            proposal.log_correction + .5 * (old_white.squaredNorm() - new_white.squaredNorm());
    }
    const Mat change = candidate - current;
    std::vector<Mat> predictors(b.affected.size());
    for (int j = 0; j < int(b.affected.size()); ++j) {
        int f = b.affected[j];
        predictors[j].noalias() = change * b.design[f].transpose();
        predictors[j] += state.predictors[f];
    }
    std::vector<int> chains(C);
    std::iota(chains.begin(), chains.end(), 0);
    Mat logs = scorer.changed_panel(b.affected, state, predictors, chains, "fixed:" + b.name, stage);
    for (int j = 0; j < int(b.affected.size()); ++j)
        ratio += state.beta * (logs.col(j) - state.loglik.col(b.affected[j]));
    KernelStats stats;
    stats.accepted = Mat::Zero(C, 1);
    stats.squared_jump = Mat::Zero(C, 1);
    for (int c = 0; c < C; ++c) {
        if (!(std::log(uniform(rngs[c])) < std::min(ratio[c], 0.)))
            continue;
        stats.accepted(c, 0) = 1;
        Vec delta = b.prior_cholesky.triangularView<Eigen::Lower>().solve(
            (candidate.row(c) - current.row(c)).transpose());
        stats.squared_jump(c, 0) = delta.squaredNorm() / d;
        state.fixed.row(c).segment(b.offset, d) = candidate.row(c);
        for (int j = 0; j < int(b.affected.size()); ++j) {
            int f = b.affected[j];
            state.predictors[f].row(c) = predictors[j].row(c);
            state.loglik(c, f) = logs(c, j);
        }
    }
    stats.rows = scorer.cost.factor_rows - before;
    return stats;
}

namespace {
struct LocalPrior {
    Mat factor, precision;
    double df = 0;
    Vec mean;
    double log_density(const Vec& x) const {
        double radius = factor.triangularView<Eigen::Lower>().solve(x - mean).squaredNorm();
        return df ? -.5 * (df + x.size()) * std::log1p(radius) : -.5 * radius;
    }
};

// Conditional Gaussian/Student geometry. Gaussian geometry is shared across levels;
// collapsed geometry changes after each complete level update.
struct BlockPrior {
    LocalPrior prior;
    Mat regression, marginal_precision;
    BlockPrior(const LocalPrior& joint, const LocalBlock& block) {
        const int d = block.dimension(), n = block.other.size();
        const Mat precision = joint.precision / (joint.df ? joint.df : 1.);
        Mat selected(d, d), cross(d, n), other(n, n);
        for (int i = 0; i < d; ++i) {
            for (int j = 0; j < d; ++j)
                selected(i, j) = precision(block.columns[i], block.columns[j]);
            for (int j = 0; j < n; ++j)
                cross(i, j) = precision(block.columns[i], block.other[j]);
        }
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                other(i, j) = precision(block.other[i], block.other[j]);
        const Mat covariance = byom::precision(cholesky(selected));
        regression = -covariance * cross;
        marginal_precision = other + cross.transpose() * regression;
        prior.df = joint.df ? joint.df + n : 0.;
        prior.factor = cholesky(covariance);
        prior.precision = (prior.df ? prior.df : 1.) * selected;
    }
    LocalPrior conditional(const Mat& values, int level, const LocalBlock& block) const {
        Vec other(block.other.size());
        for (int j = 0; j < other.size(); ++j) other[j] = values(level, block.other[j]);
        LocalPrior result = prior;
        result.mean = regression * other;
        if (prior.df) {
            const double scale = 1. + std::max(0., other.dot(marginal_precision * other));
            result.factor *= std::sqrt(scale);
            result.precision /= scale;
        }
        return result;
    }
};
struct LevelPrior {
    std::vector<LocalPrior> joint;
    std::vector<std::vector<BlockPrior>> blocks;
    LevelPrior(const RandomTerm& term, std::vector<LocalPrior> values) : joint(std::move(values)) {
        if (term.local_blocks.front().other.empty()) return;
        for (const auto& block : term.local_blocks) {
            blocks.emplace_back();
            for (const auto& prior : joint) blocks.back().emplace_back(prior, block);
        }
    }
};
void block_update(const Model& model, Scorer& scorer, State& state, std::vector<RNG>& rngs,
                  int term, int g, const LocalBlock& block, const Vec& scales, const std::vector<int>& methods,
                  const Guide& guide, const Guide& independent, Scorer::Account counters,
                  std::vector<Mat>& values, const std::vector<Mat>& old_factors,
                  const std::vector<LocalPrior>& priors, KernelStats& stats,
                  const LocalTransport* transport, int block_index) {
    const auto& t = model.terms[term];
    const int C = state.chains(), d = block.dimension();
    const auto& design = block.design.empty() ? t.design : block.design;
    auto accept = [&](int chain, const auto& candidate, const auto& current) {
        Vec delta = Vec::Zero(t.dimension());
        for (int j = 0; j < d; ++j) {
            values[chain](g, block.columns[j]) = candidate[j];
            delta[block.columns[j]] = candidate[j] - current[j];
        }
        const Vec white = old_factors[chain].triangularView<Eigen::Lower>().solve(delta);
        stats.accepted(chain, g) += 1. / t.local_blocks.size();
        stats.squared_jump(chain, g) += white.squaredNorm() / t.dimension();
    };
    if (!transport && methods[g] == t.local_dimension() + 1) {
        constexpr int K = 8;
        const auto &factors = block.level_factors[g];
        const int F = factors.size(), P = model.response_count();
        Mat current(C, d), candidates(C * K, d), weights(C, K + 1);
        for (int c = 0; c < C; ++c) {
            for (int j = 0; j < d; ++j) current(c, j) = values[c](g, block.columns[j]);
            Vec x = current.row(c).transpose();
            const Mat &prior_precision = priors[c].precision;
            Mat eta = predictor_row(state, c, factors, P);
            std::vector<Conditional> references;
            references.reserve(independent.components.size());
            for (const auto &chart : independent.components)
                references.push_back(chart.conditional(x, prior_precision, priors[c].mean,
                                                       design, factors, eta));
            Vec normalizers(references.size()), density(references.size());
            for (int j = 0; j < int(references.size()); ++j)
                normalizers[j] = references[j].precision_chol.diagonal().array().log().sum();
            const double log_components = std::log(double(references.size()));
            Vec delta(d), white(d);
            auto log_proposal = [&](const Vec &value) {
                for (int j = 0; j < int(references.size()); ++j)
                    density[j] = student_reference(value, references[j], delta, white) + normalizers[j];
                return logsumexp(density) - log_components;
            };
            weights(c, 0) = priors[c].log_density(x) - log_proposal(x);
            for (int f : factors)
                weights(c, 0) += state.beta * state.loglik(c, f);
            for (int k = 0; k < K; ++k) {
                const auto &ref = references[std::uniform_int_distribution<int>(
                    0, references.size() - 1)(rngs[c])];
                Vec value = ref.mean + ref.precision_chol.transpose()
                    .triangularView<Eigen::Upper>().solve(k_normal(rngs[c], d)) /
                    std::sqrt(gamma(rngs[c], 2.5, .4));
                candidates.row(c * K + k) = value.transpose();
                weights(c, k + 1) = priors[c].log_density(value) - log_proposal(value);
            }
        }
        std::vector<Mat> predictors(F);
        Mat logs(C * K, F);
        for (int j = 0; j < F; ++j) {
            const int f = factors[j];
            Mat old(C * K, P);
            Vec old_logs(C * K);
            predictors[j].resize(C * K, P);
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < K; ++k) {
                    const int row = c * K + k;
                    old.row(row) = state.predictors[f].row(c);
                    old_logs[row] = state.loglik(c, f);
                    predictors[j].row(row) = old.row(row) +
                        (candidates.row(row) - current.row(c)) * design[f].transpose();
                }
            logs.col(j) = scorer.changed(f, old, predictors[j], old_logs, counters, {&state.predictors[f], nullptr, K});
            for (int c = 0; c < C; ++c)
                for (int k = 0; k < K; ++k)
                    weights(c, k + 1) += state.beta * logs(c * K + k, j);
        }
        for (int c = 0; c < C; ++c) {
            Vec probabilities = (weights.row(c).array() - weights.row(c).maxCoeff()).exp();
            const int selected = std::discrete_distribution<int>(probabilities.data(),
                probabilities.data() + probabilities.size())(rngs[c]);
            if (selected == 0)
                continue;
            const int row = c * K + selected - 1;
            accept(c, candidates.row(row), current.row(c));
            for (int j = 0; j < F; ++j) {
                state.predictors[factors[j]].row(c) = predictors[j].row(row);
                state.loglik(c, factors[j]) = logs(row, j);
            }
        }
        return;
    }
    const auto &factors = block.level_factors[g];
    const int F = factors.size(),
              slice_dim = transport ? d : std::min(d, methods[g]);
    Mat current(C, d), candidate(C, d);
    Vec ratio(C);
    std::vector<Conditional> conditionals;
    conditionals.reserve(C);
    std::vector<LocalTransport::Reference> references;
    if (transport) references.reserve(C);
    auto encode = [&](const Vec& x, int c) {
        const auto& q = conditionals[c];
        return Vec(q.precision_chol.transpose() * (x - q.mean));
    };
    auto decode = [&](Vec value, int c, int component) {
        const auto& q = conditionals[c];
        if (component < 2) transport->warp(value, false, term, g, block_index);
        if (component < 3) transport->transform(value, false, term, g, block_index);
        return Vec(q.mean + q.precision_chol.transpose().triangularView<Eigen::Upper>().solve(value));
    };
    auto mixture_logs = [&](const Vec& value, int c) {
        const auto& ref = references[c];
        Vec sheared = value;
        transport->transform(sheared, true, term, g, block_index);
        Vec warped = sheared;
        const double inverse_jacobian = transport->warp(warped, true, term, g, block_index);
        return std::array<double, 4>{
            std::log(ref.weights[0]) + ref.student[0].logpdf(warped) - inverse_jacobian,
            std::log(ref.weights[1]) + ref.student[1].logpdf(warped) - inverse_jacobian,
            std::log(ref.weights[2]) + ref.student[2].logpdf(sheared),
            std::log(ref.weights[3]) + ref.student[3].logpdf(value)};
    };
    for (int c = 0; c < C; ++c) {
        for (int j = 0; j < d; ++j) current(c, j) = values[c](g, block.columns[j]);
        Vec x = current.row(c).transpose();
        const Mat &prior_precision = priors[c].precision;
        Mat eta = predictor_row(state, c, factors, model.response_count());
        if (transport) {
            references.push_back(transport->reference(x, eta, priors[c].mean, priors[c].factor,
                priors[c].df, prior_precision, term, g, block_index));
            conditionals.push_back(std::move(references.back().affine));
        } else if (slice_dim) {
            conditionals.push_back(
                guide.conditional(x, prior_precision, priors[c].mean, design, factors, eta));
        } else {
            Candidate prop = guide.candidate(rngs[c], x, scales[g], prior_precision,
                                             priors[c].mean, design, factors, eta);
            candidate.row(c) = prop.value.transpose();
            ratio[c] = prop.log_correction + priors[c].log_density(prop.value) -
                       priors[c].log_density(x);
        }
    }
    std::vector<Mat> proposed(F);
    Mat proposed_logs(C, F);
    if (slice_dim) {
        Vec reference_delta(d), reference_white(d);
        auto log_reference = [&](const Vec& x, int c) {
            if (!transport) return student_reference(x, conditionals[c], reference_delta, reference_white);
            const auto logs = mixture_logs(encode(x, c), c);
            return logadd(logadd(logs[0], logs[1]), logadd(logs[2], logs[3]));
        };
        std::vector<int> component(C, 0);
        auto selected_reference = [&](int c) -> const StudentReference& {
            return references[c].student[component[c]];
        };
        Mat centered = Mat::Zero(C, d), directions = Mat::Zero(C, d);
        Vec angles(C), lower(C), upper(C), threshold(C);
        std::vector<int> pending(C);
        std::iota(pending.begin(), pending.end(), 0);
        auto draw_height = [&](int c) {
            const Vec x = current.row(c).transpose();
            double ll = 0;
            for (int f : factors) ll += state.loglik(c, f);
            threshold[c] = state.beta * ll + priors[c].log_density(x) -
                           log_reference(x, c) + std::log(uniform(rngs[c]));
        };
        auto initialize_ellipse = [&](int c) {
            Vec x = current.row(c).transpose(), white;
            double degrees = 5;
            if (transport) {
                Vec mapped = encode(x, c);
                const auto logs = mixture_logs(mapped, c);
                // The selected component is Gaussianized radially; the full
                // mixture remains in the slice residual.
                const double largest = *std::max_element(logs.begin(), logs.end());
                std::array<double, 4> probabilities;
                for (int j = 0; j < 4; ++j) probabilities[j] = std::exp(logs[j] - largest);
                component[c] = std::discrete_distribution<int>(probabilities.begin(), probabilities.end())(rngs[c]);
                const auto& ref = selected_reference(c);
                if (component[c] < 3) transport->transform(mapped, true, term, g, block_index);
                if (component[c] < 2) transport->warp(mapped, true, term, g, block_index);
                white = ref.scale_chol.triangularView<Eigen::Lower>().solve(mapped - ref.mean);
                degrees = ref.degrees;
                radial_gaussianize(white, degrees, true);
            } else white = conditionals[c].precision_chol.transpose() * (x - conditionals[c].mean);
            double gp = transport ? 1 :
                gamma(rngs[c], .5 * (degrees + d), 2. / (degrees + white.squaredNorm()));
            std::vector<int> coordinates(d);
            std::iota(coordinates.begin(), coordinates.end(), 0);
            std::shuffle(coordinates.begin(), coordinates.end(), rngs[c]);
            for (int k = 0; k < slice_dim; ++k) {
                int j = coordinates[k];
                centered(c, j) = white[j];
                directions(c, j) = normal(rngs[c]) / std::sqrt(gp);
            }
            if (!transport) draw_height(c);
            angles[c] = 2 * pi * uniform(rngs[c]);
            lower[c] = angles[c] - 2 * pi;
            upper[c] = angles[c];
        };
        bool independent_attempt = transport != nullptr;
        for (int c = 0; c < C; ++c)
            if (independent_attempt) draw_height(c);
            else initialize_ellipse(c);
        for (int j = 0; j < F; ++j)
            proposed[j].resize(C, model.response_count());
        std::vector<Mat> eta(F);
        while (!pending.empty()) {
            const int n = pending.size();
            Mat endpoints(n, d), delta(n, d), logs(n, F);
            for (int r = 0; r < n; ++r) {
                int c = pending[r];
                if (independent_attempt) {
                    const auto& weights = references[c].weights;
                    component[c] = std::discrete_distribution<int>(weights.data(),
                        weights.data() + weights.size())(rngs[c]);
                    const auto& ref = selected_reference(c);
                    const double mixing = gamma(rngs[c], .5 * ref.degrees, 2 / ref.degrees);
                    Vec mapped = ref.mean + ref.scale_chol * k_normal(rngs[c], d) / std::sqrt(mixing);
                    endpoints.row(r) = decode(std::move(mapped), c, component[c]).transpose();
                    delta.row(r) = endpoints.row(r) - current.row(c);
                    continue;
                }
                Vec change = (-2 * std::pow(std::sin(.5 * angles[c]), 2) * centered.row(c) +
                              std::sin(angles[c]) * directions.row(c))
                                 .transpose();
                if (transport) {
                    // The zero-angle endpoint is the incumbent, without a map round trip.
                    if (angles[c] == 0) {
                        endpoints.row(r) = current.row(c);
                        delta.row(r).setZero();
                        continue;
                    }
                    const auto& ref = selected_reference(c);
                    Vec white = centered.row(c).transpose() + change;
                    radial_gaussianize(white, ref.degrees, false);
                    Vec mapped = ref.mean + ref.scale_chol * white;
                    endpoints.row(r) = decode(std::move(mapped), c, component[c]).transpose();
                    delta.row(r) = endpoints.row(r) - current.row(c);
                } else {
                    delta.row(r) = conditionals[c].precision_chol.transpose()
                        .triangularView<Eigen::Upper>().solve(change).transpose();
                    endpoints.row(r) = current.row(c) + delta.row(r);
                }
            }
            Mat old(n, model.response_count());
            Vec old_logs(n);
            for (int j = 0; j < F; ++j) {
                int f = factors[j];
                for (int r = 0; r < n; ++r) {
                    old.row(r) = state.predictors[f].row(pending[r]);
                    old_logs[r] = state.loglik(pending[r], f);
                }
                eta[j] = old;
                eta[j].noalias() += delta * design[f].transpose();
                logs.col(j) = scorer.changed(f, old, eta[j], old_logs, counters, {&state.predictors[f], pending.data()});
            }
            std::vector<int> next;
            for (int r = 0; r < n; ++r) {
                int c = pending[r];
                Vec x = endpoints.row(r).transpose();
                double residual = state.beta * logs.row(r).sum() + priors[c].log_density(x) -
                                  log_reference(x, c);
                if (residual > threshold[c]) {
                    candidate.row(c) = endpoints.row(r);
                    for (int j = 0; j < F; ++j) {
                        proposed[j].row(c) = eta[j].row(r);
                        proposed_logs(c, j) = logs(r, j);
                    }
                } else {
                    if (independent_attempt) {
                        // At this same slice height, refresh the component at the incumbent.
                        initialize_ellipse(c);
                    } else {
                        if (angles[c] < 0)
                            lower[c] = angles[c];
                        else
                            upper[c] = angles[c];
                        if (lower[c] >= upper[c])
                            throw std::runtime_error("slice bracket collapsed");
                        angles[c] = lower[c] + uniform(rngs[c]) * (upper[c] - lower[c]);
                    }
                    next.push_back(c);
                }
            }
            independent_attempt = false;
            pending = std::move(next);
            ++scorer.proposal_order[2];
        }
    } else {
        const Mat change = candidate - current;
        for (int j = 0; j < F; ++j) {
            int f = factors[j];
            proposed[j] = state.predictors[f] + change * design[f].transpose();
            proposed_logs.col(j) = scorer.changed(f, state.predictors[f], proposed[j],
                                                  state.loglik.col(f), counters);
            ratio += state.beta * (proposed_logs.col(j) - state.loglik.col(f));
        }
    }
    for (int c = 0; c < C; ++c) {
        if (!slice_dim && !(std::log(uniform(rngs[c])) < std::min(ratio[c], 0.)))
            continue;
        accept(c, candidate.row(c), current.row(c));
        for (int j = 0; j < F; ++j) {
            int f = factors[j];
            state.predictors[f].row(c) = proposed[j].row(c);
            state.loglik(c, f) = proposed_logs(c, j);
        }
    }
}
void level_update(const Model& model, Scorer& scorer, State& state, std::vector<RNG>& rngs,
                  int term, int g, const Vec& scales, const std::vector<int>& methods,
                  const Guide& guide, const Guide& independent, Scorer::Account counters,
                  std::vector<Mat>& values, const std::vector<Mat>& old_factors,
                  const LevelPrior& priors, KernelStats& stats, const LevelObserver& observer,
                  const LocalTransport* transport, bool reversible = false) {
    const auto& t = model.terms[term];
    const auto before = scorer.cost.factor_rows;
    scorer.proposal_order[1] = g;
    scorer.proposal_order[2] = 0;
    const int blocks = t.local_blocks.size();
    // A palindrome of reversible block kernels is reversible for the joint prior.
    const int steps = reversible ? 2 * blocks - 1 : blocks;
    for (int step = 0; step < steps; ++step) {
        const int b = step < blocks ? step : 2 * blocks - 2 - step;
        const auto& block = t.local_blocks[b];
        std::vector<LocalPrior> conditional;
        if (!priors.blocks.empty())
            for (int c = 0; c < state.chains(); ++c)
                conditional.push_back(priors.blocks[b][c].conditional(values[c], g, block));
        block_update(model, scorer, state, rngs, term, g, block, scales, methods, guide,
                     independent, counters, values, old_factors,
                     priors.blocks.empty() ? priors.joint : conditional, stats, transport, b);
        ++scorer.proposal_order[2];
    }
    if (reversible && blocks > 1) {
        stats.accepted.col(g) *= double(blocks) / steps;
        stats.squared_jump.col(g) *= double(blocks) / steps;
    }
    if (observer)
        observer(term, g, methods[g], scorer.cost.factor_rows - before);
}

// log joint collapsed prior minus the sum of its one-level marginals.
// Constants cancel between endpoints. Whitening avoids large log determinants.
double batch_residual(const Mat& values, const LocalPrior& prior) {
    const Mat white = prior.factor.triangularView<Eigen::Lower>().solve(values.transpose());
    Mat gram = Mat::Identity(values.rows(), values.rows());
    gram.noalias() += white.transpose() * white;
    const Mat root = cholesky(gram);
    return -(prior.df + values.cols() + values.rows() - 1) * root.diagonal().array().log().sum()
        + .5 * (prior.df + values.cols()) * white.colwise().squaredNorm().array().log1p().sum();
}

} // namespace

// Partially collapsed Gibbs: draw auxiliaries, discard covariance during all level
// moves, then restore it conditional on the updated effects and held auxiliaries.
KernelStats collapsed_update(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, int term, const Vec &scales,
                             const std::vector<int> &methods, const Guide &guide,
                             const Guide &independent, Stage stage,
                             const LevelObserver &observer, const LocalTransport* transport) {
    const auto &t = model.terms[term];
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    const auto counters = scorer.account("term:" + t.name, stage);
    const double df = t.covariance.df + G - 1;
    const auto before = scorer.cost.factor_rows;
    std::vector<Mat> values, old_factors;
    std::vector<Vec> aux;
    std::vector<ScatterScan> scatter_scans;
    for (int c = 0; c < C; ++c) {
        values.push_back(term_values(state, t, c));
        old_factors.push_back(
            t.covariance.factor(state.covariance_coordinates.row(c)
                                  .segment(t.covariance_offset, t.covariance_dimension())
                                  .transpose()));
        aux.push_back(hw_auxiliary(rngs[c], old_factors.back(), t.covariance.df, t.covariance.scale));
        scatter_scans.emplace_back(values.back(), aux.back(), t.covariance.df);
    }
    KernelStats stats;
    stats.accepted = Mat::Zero(C, G);
    stats.squared_jump = Mat::Zero(C, G);
    for (int g = 0; g < G; ++g) {
        std::vector<LocalPrior> priors;
        for (int c = 0; c < C; ++c) {
            Mat L = scatter_scans[c].factor(g);
            priors.push_back({L, df * precision(L), df, Vec::Zero(d)});
        }
        level_update(model, scorer, state, rngs, term, g, scales, methods, guide, independent,
                     counters, values, old_factors, LevelPrior(t, std::move(priors)), stats, observer, transport);
        for (int c = 0; c < C; ++c)
            scatter_scans[c].advance(values[c].row(g).transpose());
    }
    for (int c = 0; c < C; ++c) {
        set_term_values(state, t, c, values[c]);
        Mat factor = hw_conditional_factor(rngs[c], values[c], aux[c], t.covariance.df);
        state.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            pack_covariance(factor).transpose();
    }
    stats.rows = scorer.cost.factor_rows - before;
    return stats;
}

struct LevelExecutor::Impl {
    Scorer& shared;
    int cores;
    std::vector<std::unique_ptr<Scorer>> workers;
    std::vector<std::vector<RNG>> rngs;
    std::vector<LocalHMCWork> hmc;
    std::vector<std::vector<uint64_t>> seeds;
    std::vector<ProposalTape> proposals;
    std::vector<uint64_t> rows;
    Impl(Scorer& scorer, int chains, int threads) : shared(scorer), cores(threads) {
        const auto& plan = *shared.plan;
        const int levels = plan.max_levels;
        cores = plan.native ? std::min(cores, std::max(1, levels)) : 1;
        for (int w = 0; w < cores; ++w)
            workers.emplace_back(new Scorer(shared, Scorer::LevelWorker{w}));
        rngs.assign(cores, std::vector<RNG>(chains));
        hmc.resize(cores);
        seeds.assign(levels, std::vector<uint64_t>(chains));
        rows.resize(levels);
    }
    std::vector<RNG>& seed(int worker, int level, int chains) {
        auto& streams = rngs[worker];
        for (int c = 0; c < chains; ++c) streams[c].seed(seeds[level][c]);
        return streams;
    }
    void collect() {
        for (auto& worker : workers) shared.collect(*worker);
    }
};
LevelExecutor::LevelExecutor(Scorer& scorer, int chains, int cores)
    : impl(new Impl(scorer, chains, cores)) {}
LevelExecutor::~LevelExecutor() = default;
KernelStats LevelExecutor::local_hmc(State& state, std::vector<RNG>& rngs, int term,
                                const LocalHMCTerm& charts, Stage stage, Mat* expected_jump) {
    auto& work = *impl;
    const auto& model = work.shared.model;
    const auto& t = model.terms[term];
    const int C = state.chains(), G = t.levels();
    const auto before = work.shared.cost.factor_rows;
    std::vector<Mat> precision_by_chain;
    for (int c = 0; c < C; ++c) {
        precision_by_chain.push_back(precision(t.covariance.factor(state.covariance_coordinates.row(c)
            .segment(t.covariance_offset, t.covariance_dimension()).transpose())));
        for (int g = 0; g < G; ++g) work.seeds[g][c] = rngs[c]();
    }
    KernelStats stats;
    stats.accepted = stats.squared_jump = Mat::Zero(C, G);
    try {
        parallel_tasks(work.cores, G, [&](int w, int j) {
            const int g = work.shared.plan->order[term][j];
            local_hmc_level(model, *work.workers[w], state, work.seed(w, g, C), term, g, charts,
                            precision_by_chain, stats, stage, expected_jump, work.hmc[w]);
        });
    } catch (...) { work.collect(); throw; }
    work.collect();
    stats.rows = work.shared.cost.factor_rows - before;
    return stats;
}
KernelStats LevelExecutor::update(State& state, std::vector<RNG>& rngs, int term,
                                  const Vec& scales, const std::vector<int>& methods,
                                  const Guide& guide, const Guide& independent,
                                  Stage stage, const LevelObserver& observer,
                                  const LocalTransport* transport, int collapsed_batch) {
    auto& work = *impl;
    auto& scorer = work.shared;
    const auto& model = scorer.model;
    const auto& t = model.terms[term];
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    const int batch_size = collapsed_batch ? collapsed_batch : G;
    const auto before = scorer.cost.factor_rows;
    const bool recording = bool(scorer.observer);
    if (recording && work.proposals.empty()) work.proposals.resize(work.rows.size());
    if (!recording && !work.proposals.empty()) {
        for (auto& worker : work.workers) worker->observer = {};
        work.proposals.clear();
    }
    std::vector<Mat> values, factors;
    std::vector<Vec> aux;
    std::vector<LocalPrior> priors;
    std::vector<ScatterScan> scans;
    for (int c = 0; c < C; ++c) {
        values.push_back(term_values(state, t, c));
        factors.push_back(t.covariance.factor(state.covariance_coordinates.row(c)
            .segment(t.covariance_offset, t.covariance_dimension()).transpose()));
        if (t.covariance.conjugate())
            aux.push_back(hw_auxiliary(rngs[c], factors.back(), t.covariance.df, t.covariance.scale));
        if (collapsed_batch) scans.emplace_back(values.back(), aux.back(), t.covariance.df);
        else priors.push_back({factors.back(), precision(factors.back()), 0, Vec::Zero(d)});
        // Seeds are consumed in model order, independent of execution order.
        for (int g = 0; g < G; ++g) work.seeds[g][c] = rngs[c]();
    }
    KernelStats stats;
    stats.accepted = Mat::Zero(C, G);
    stats.squared_jump = Mat::Zero(C, G);
    try {
        for (int first = 0; first < G; first += batch_size) {
            const int count = std::min(batch_size, G - first);
            std::vector<Mat> saved, predictors;
            std::vector<int> batch_factors;
            Mat logs;
            Vec residual;
            if (collapsed_batch) {
                priors.clear();
                const double df = t.covariance.df + G - count;
                for (int c = 0; c < C; ++c) {
                    Mat root = scans[c].factor(first, count);
                    priors.push_back({root, df * precision(root), df, Vec::Zero(d)});
                }
            }
            if (collapsed_batch && count > 1) {
                residual.resize(C);
                for (int c = 0; c < C; ++c) {
                    saved.push_back(values[c].middleRows(first, count));
                    residual[c] = batch_residual(saved.back(), priors[c]);
                }
                for (int g = first; g < first + count; ++g)
                    for (int f : t.level_factors[g]) {
                        batch_factors.push_back(f);
                        predictors.push_back(state.predictors[f]);
                    }
                logs.resize(C, batch_factors.size());
                for (int j = 0; j < int(batch_factors.size()); ++j)
                    logs.col(j) = state.loglik.col(batch_factors[j]);
            }
            const LevelPrior level_prior(t, std::move(priors));
            std::atomic<int> next{0};
            const int threads = std::min(work.cores, count);
            parallel_for(threads, threads, [&](int w) {
                auto& local = *work.workers[w];
                const auto counters = local.account("term:" + t.name, stage);
                for (int task = next.fetch_add(1, std::memory_order_relaxed); task < count;
                     task = next.fetch_add(1, std::memory_order_relaxed)) {
                    const int g = collapsed_batch ? first + task : work.shared.plan->order[term][task];
                    if (recording) {
                        auto& tape = work.proposals[g];
                        tape.keys.clear();
                        tape.values.clear();
                        local.proposal_order = scorer.proposal_order;
                        local.observer = [&local, &tape](int f, const Mat& x, const Mat& y, const Vec& a, const Vec& b) {
                            tape.append(local.proposal_order, f, x, y, a, b);
                        };
                    }
                    const auto start = local.cost.factor_rows;
                    level_update(model, local, state, work.seed(w, g, C), term, g, scales, methods,
                                 guide, independent, counters, values, factors, level_prior, stats, {},
                                 transport, collapsed_batch && count > 1);
                    if (observer) work.rows[g] = local.cost.factor_rows - start;
                }
            });
            if (collapsed_batch)
                for (int c = 0; c < C; ++c) {
                    if (count > 1) {
                        ++stats.batch_attempted;
                        const double ratio = batch_residual(values[c].middleRows(first, count),
                                                            level_prior.joint[c]) - residual[c];
                        if (std::log(uniform(rngs[c])) < ratio) ++stats.batch_accepted;
                        else {
                            values[c].middleRows(first, count) = saved[c];
                            stats.accepted.row(c).segment(first, count).setZero();
                            stats.squared_jump.row(c).segment(first, count).setZero();
                            for (int j = 0; j < int(batch_factors.size()); ++j) {
                                state.predictors[batch_factors[j]].row(c) = predictors[j].row(c);
                                state.loglik(c, batch_factors[j]) = logs(c, j);
                            }
                        }
                    }
                    for (int g = first; g < first + count; ++g)
                        scans[c].advance(values[c].row(g).transpose());
                }
        }
    } catch (...) { work.collect(); throw; }
    work.collect();
    if (observer)
        for (int g = 0; g < G; ++g) observer(term, g, methods[g], work.rows[g]);
    if (recording) {
        Mat x(1, model.response_count()), y(1, model.response_count());
        Vec a(1), b(1);
        for (int g = 0; g < G; ++g) {
            const auto& tape = work.proposals[g];
            for (int i = 0; i < int(tape.keys.size()); ++i) {
                scorer.proposal_order = {tape.keys[i][0], tape.keys[i][1], tape.keys[i][2]};
                tape.replay(i, i + 1, x, y, a, b, scorer.observer);
            }
        }
    }
    for (int c = 0; c < C; ++c) {
        set_term_values(state, t, c, values[c]);
        if (!t.covariance.conjugate()) continue; // Conditional sweeps refresh in update_covariances.
        Mat factor = hw_conditional_factor(rngs[c], values[c], aux[c], t.covariance.df);
        state.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            pack_covariance(factor).transpose();
    }
    stats.rows = scorer.cost.factor_rows - before;
    return stats;
}

namespace {
// A common map of one complete block reduces to a Gaussian observation
// of the sample mean with covariance Sigma/G.
void common_center(const FixedBlock& b, const Mat& H, const Mat& L, Mat& effects,
                   State& state, int c, RNG& rng, double correlation) {
    const int d = H.rows(), p = H.cols();
    auto beta = state.fixed.row(c).segment(b.offset, p);
    const Vec current = beta.transpose();
    const Vec initial = H * current;
    effects.rowwise() += initial.transpose();
    Mat joint = Mat::Zero(d+p, d+p);
    joint.topLeftCorner(d,d) = L / std::sqrt(double(effects.rows()));
    joint.topRightCorner(d,p) = H * b.prior_cholesky;
    joint.bottomRightCorner(p,p) = b.prior_cholesky;
    const Mat root = gram_factor(joint.transpose());
    Vec mean = b.prior_mean;
    const Vec observation = effects.colwise().mean().transpose();
    mean += root.bottomLeftCorner(p,d) * root.topLeftCorner(d,d)
        .triangularView<Eigen::Lower>().solve(Vec(observation - H * mean));
    const Mat factor = root.bottomRightCorner(p,p);
    const Vec draw = mean + correlation * (current - mean) +
        std::sqrt(1 - correlation * correlation) * (factor * k_normal(rng,p));
    beta = draw.transpose();
    const Vec change = H * draw;
    effects.rowwise() -= change.transpose();
}

// Condition in increments. Retaining the full prior residual accounts for
// correlations with coefficients outside the move.
void recenter(const Model& model, const Centering& a, State& state, int c, RNG& rng, double correlation) {
    const auto& t = model.terms[a.term];
    const int d = t.dimension(), p = a.columns.size(), q = a.prior_white.rows();
    Mat L = t.covariance.factor(state.covariance_coordinates.row(c)
        .segment(t.covariance_offset, t.covariance_dimension()).transpose());
    Mat effects = term_values(state, t, c);
    if (!q) {
        common_center(model.fixed[a.blocks.front()], a.maps.front(), L, effects, state, c, rng, correlation);
    } else {
        Mat reduced;
        if (a.projection.size()) reduced.noalias() = a.projection.transpose() * effects;
        const auto& y = a.projection.size() ? reduced : effects;
        const auto& maps = a.projection.size() ? a.projected_maps : a.maps;
        Mat A(q + y.rows()*d, p);
        Vec z(A.rows());
        A.topRows(q) = a.prior_white;
        int offset = 0;
        for (int index : a.blocks) {
            const auto& b = model.fixed[index];
            auto beta = state.fixed.row(c).segment(b.offset, b.dimension());
            z.segment(offset,b.dimension()) = b.prior_cholesky.triangularView<Eigen::Lower>()
                .solve(b.prior_mean - beta.transpose());
            offset += b.dimension();
        }
        for (int i = 0; i < y.rows(); ++i) {
            A.middleRows(q + i*d, d) = L.triangularView<Eigen::Lower>().solve(maps[i]);
            z.segment(q + i*d, d) = L.triangularView<Eigen::Lower>().solve(y.row(i).transpose());
        }
        Eigen::HouseholderQR<Eigen::Ref<Mat>> qr(A);
        qr.householderQ().adjoint().applyThisOnTheLeft(z);
        const Vec delta = A.topRows(p).triangularView<Eigen::Upper>().solve(
            (1 - correlation) * z.head(p) + std::sqrt(1 - correlation * correlation) * k_normal(rng,p));
        for (int j = 0; j < p; ++j) state.fixed(c,a.columns[j]) += delta[j];
        if (a.maps.size() == 1) {
            const Vec change = a.maps.front() * delta;
            effects.rowwise() -= change.transpose();
        } else {
            for (int g = 0; g < t.levels(); ++g)
                effects.row(g).noalias() -= (a.maps[g] * delta).transpose();
        }
        for (const auto& x : a.changes)
            state.predictors[x.factor](c,x.channel) += x.weight * delta[x.column];
    }
    if (t.observed.size()) {
        const auto& b = model.fixed[t.observed_fixed];
        effects.rightCols(b.dimension()) = t.observed.rowwise() - state.fixed.row(c).segment(b.offset,b.dimension());
    }
    set_term_values(state, t, c, effects);
}

void shift_effects(const Model& model, State& state, int c, RNG& rng) {
    for (const auto& shift : model.shifts) {
        const auto& a = model.terms[shift.positive];
        const auto& b = model.terms[shift.negative];
        Mat x = term_values(state, a, c), y = term_values(state, b, c);
        Mat La = a.covariance.factor(state.covariance_coordinates.row(c)
                                       .segment(a.covariance_offset, a.covariance_dimension())
                                       .transpose()),
            Lb = b.covariance.factor(state.covariance_coordinates.row(c)
                                       .segment(b.covariance_offset, b.covariance_dimension())
                                       .transpose());
        Vec wa = precision(La) * shift.positive_direction,
            wb = precision(Lb) * shift.negative_direction;
        double p = a.levels() * shift.positive_direction.dot(wa) +
                   b.levels() * shift.negative_direction.dot(wb);
        double natural = -x.colwise().sum().dot(wa) + y.colwise().sum().dot(wb);
        double delta = natural / p + normal(rng) / std::sqrt(p);
        x.rowwise() += delta * shift.positive_direction.transpose();
        y.rowwise() -= delta * shift.negative_direction.transpose();
        set_term_values(state, a, c, x);
        set_term_values(state, b, c, y);
    }
}
} // namespace

void centered_updates(const Model &model, State &state, std::vector<RNG> &rngs, int cores, double correlation) {
    parallel_for(cores, state.chains(), [&](int c) {
        for (const auto& a : model.centering) recenter(model, a, state, c, rngs[c], correlation);
    });
}

void invariant_updates(const Model &model, State &state, std::vector<RNG> &rngs, int cores) {
    parallel_for(cores, state.chains(), [&](int c) { shift_effects(model, state, c, rngs[c]); });
}

void gibbs_sweeps(const Model &model, State &state, std::vector<RNG> &rngs, int scans,
                  bool include_invariant, int cores) {
    parallel_for(cores, state.chains(), [&](int c) {
        for (int scan = 0; scan < scans; ++scan) {
            for (const auto& a : model.centering) recenter(model, a, state, c, rngs[c], 0);
            if (include_invariant) shift_effects(model, state, c, rngs[c]);
            update_covariances(model, state, c, rngs[c], 1, 0);
        }
    });
}

Mat density_components(const Model &model, const State &state) {
    Mat out = Mat::Zero(state.chains(), 4);
    out.col(3) = state.loglik.rowwise().sum();
    for (int c = 0; c < state.chains(); ++c) {
        for (const auto &b : model.fixed) {
            Vec white = b.prior_cholesky.triangularView<Eigen::Lower>().solve(
                state.fixed.row(c).segment(b.offset, b.dimension()).transpose() - b.prior_mean);
            out(c, 0) += -.5 * b.dimension() * std::log(2 * pi) -
                         b.prior_cholesky.diagonal().array().log().sum() - .5 * white.squaredNorm();
        }
        for (const auto &t : model.terms) {
            Vec packed = state.covariance_coordinates.row(c)
                             .segment(t.covariance_offset, t.covariance_dimension())
                             .transpose();
            Mat L = t.covariance.factor(packed),
                w = L.triangularView<Eigen::Lower>().solve(term_values(state, t, c).transpose());
            out(c, 1) += -.5 * t.levels() * t.dimension() * std::log(2 * pi) -
                         t.levels() * L.diagonal().array().log().sum() - .5 * w.squaredNorm();
            out(c, 2) += t.covariance.log_density(packed, L);
        }
    }
    return out;
}
} // namespace byom
