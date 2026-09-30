#include "byom/kernels.hpp"
#include "byom/guides.hpp"
#include <Eigen/QR>
#include <cmath>
#include <limits>
#include <numeric>

namespace byom {
namespace {
double logadd(double a, double b) {
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}
Vec k_normal(RNG &rng, int n) {
    std::normal_distribution<double> dist;
    Vec x(n);
    for (int i = 0; i < n; ++i)
        x[i] = dist(rng);
    return x;
}
Mat chol(const Mat &x) {
    Eigen::LLT<Mat> fit(0.5 * (x + x.transpose()));
    if (fit.info() != Eigen::Success)
        throw std::runtime_error("positive definite factorization failed");
    return fit.matrixL();
}
Mat precision(const Mat &L) {
    Mat inv = L.triangularView<Eigen::Lower>().solve(Mat::Identity(L.rows(), L.cols()));
    return inv.transpose() * inv;
}
Mat gram_factor(const Mat &rows) {
    const double magnitude = rows.cwiseAbs().maxCoeff();
    if (!rows.allFinite() || !(magnitude > 0))
        throw std::runtime_error("invalid covariance Gram factor");
    const int d = rows.cols();
    Eigen::HouseholderQR<Mat> qr(rows / magnitude);
    Mat upper = qr.matrixQR().topRows(d).template triangularView<Eigen::Upper>();
    for (int j = 0; j < d; ++j) {
        if (upper(j, j) == 0 || !std::isfinite(upper(j, j)))
            throw std::runtime_error("singular covariance Gram factor");
        if (upper(j, j) < 0)
            upper.row(j) *= -1;
    }
    return upper.transpose() * magnitude;
}
} // namespace

Mat unpack_covariance(const Vec &packed, int d) {
    if (packed.size() != d * (d + 1) / 2 || !packed.allFinite())
        throw std::runtime_error("invalid packed covariance");
    Mat L = Mat::Zero(d, d);
    int k = d;
    for (int i = 0; i < d; ++i) {
        double log_rem = 0;
        const double scale = std::exp(packed[i]);
        for (int j = 0; j < i; ++j) {
            const double eta = packed[k++];
            L(i, j) = scale * std::exp(log_rem) * std::tanh(eta);
            log_rem += std::log(2.) - logadd(eta, -eta);
        }
        L(i, i) = scale * std::exp(log_rem);
    }
    if (!L.allFinite() || (L.diagonal().array() <= 0).any())
        throw std::runtime_error("packed covariance numerically singular");
    return L;
}
Vec pack_covariance(const Mat &L) {
    const int d = L.rows();
    Vec packed(d * (d + 1) / 2);
    int k = d;
    if (d != L.cols() || !L.allFinite() || (L.diagonal().array() <= 0).any())
        throw std::runtime_error("invalid covariance factor");
    for (int i = 0; i < d; ++i) {
        double scale = 0;
        for (int j = 0; j <= i; ++j)
            scale = std::hypot(scale, L(i, j));
        packed[i] = std::log(scale);
        for (int j = 0; j < i; ++j) {
            double tail = 0;
            for (int l = j + 1; l <= i; ++l)
                tail = std::hypot(tail, L(i, l));
            packed[k++] = std::asinh(L(i, j) / tail);
        }
    }
    if (!packed.allFinite())
        throw std::runtime_error("covariance cannot be packed");
    return packed;
}
// QR and a reverse Bartlett factor avoid forming two ill-conditioned Gram matrices.
Mat inverse_wishart_factor(RNG &rng, double degrees, const Mat &rows) {
    const int d = rows.cols();
    if (d < 1 || rows.rows() < d || !(degrees > d - 1))
        throw std::runtime_error("invalid inverse Wishart dimensions");
    Mat L = gram_factor(rows), B = Mat::Zero(d, d);
    std::normal_distribution<double> normal_dist;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j)
            B(i, j) = normal_dist(rng);
        B(i, i) = std::sqrt(std::gamma_distribution<double>((degrees - d + 1 + i) / 2., 2.)(rng));
    }
    Mat out = B.transpose().triangularView<Eigen::Upper>().solve(L.transpose()).transpose();
    if (!out.allFinite() || (out.diagonal().array() <= 0).any())
        throw std::runtime_error("invalid inverse Wishart draw");
    return out;
}
Vec hw_auxiliary(RNG &rng, const Mat &L, double degrees, const Vec &scale) {
    const int d = L.rows();
    Mat inv = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    Vec aux(d);
    for (int j = 0; j < d; ++j) {
        double rate = degrees * inv.col(j).squaredNorm() + 1 / (scale[j] * scale[j]);
        aux[j] = 1 / std::gamma_distribution<double>((degrees + d) / 2., 1 / rate)(rng);
    }
    if (!aux.allFinite() || (aux.array() <= 0).any())
        throw std::runtime_error("invalid Huang-Wand auxiliary draw");
    return aux;
}
Mat hw_conditional_factor(RNG &rng, const Mat &effects, const Vec &auxiliary, double degrees) {
    const int d = effects.cols();
    Mat rows = Mat::Zero(d + effects.rows(), d);
    rows.topRows(d).diagonal() = (2 * degrees / auxiliary.array()).sqrt().matrix();
    rows.bottomRows(effects.rows()) = effects;
    return inverse_wishart_factor(rng, degrees + d - 1 + effects.rows(), rows);
}
Mat hw_prior_factor(RNG &rng, int d, double degrees, const Vec &scale) {
    Mat rows = Mat::Zero(d, d);
    for (int j = 0; j < d; ++j) {
        double inverse_aux = std::gamma_distribution<double>(.5, scale[j] * scale[j])(rng);
        rows(j, j) = std::sqrt(2 * degrees * inverse_aux);
    }
    return inverse_wishart_factor(rng, degrees + d - 1, rows);
}
Mat leave_one_out_factor(const Mat &effects, int level, const Vec &auxiliary, double degrees) {
    const int d = effects.cols(), n = effects.rows();
    Mat rows = Mat::Zero(d + n - 1, d);
    rows.topRows(d).diagonal() = (2 * degrees / auxiliary.array()).sqrt().matrix();
    if (level > 0)
        rows.middleRows(d, level) = effects.topRows(level);
    if (level + 1 < n)
        rows.bottomRows(n - level - 1) = effects.bottomRows(n - level - 1);
    return gram_factor(rows);
}
double hw_log_density(const Vec &packed, int d, double degrees, const Vec &scale) {
    Mat L = unpack_covariance(packed, d), corr = L;
    for (int i = 0; i < d; ++i)
        corr.row(i) /= std::exp(packed[i]);
    Mat inv = corr.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    double ld = 2 * packed.head(d).sum(), jac = 0, lr = 0;
    int k = d;
    for (int i = 1; i < d; ++i)
        for (int j = 0; j < i; ++j) {
            double l = 2 * (std::log(2.) - logadd(packed[k], -packed[k]));
            ++k;
            ld += l;
            jac += .5 * (d - j) * l;
        }
    double ishape = .5 * (degrees + d), covdf = degrees + d - 1,
           multi = .25 * d * (d - 1) * std::log(pi);
    for (int j = 0; j < d; ++j)
        multi += std::lgamma(.5 * covdf - .5 * j);
    double constant = .5 * d * covdf * std::log(degrees) - multi + d * std::log(2.);
    for (int j = 0; j < d; ++j) {
        lr += logadd(std::log(degrees) + std::log(inv.col(j).squaredNorm()) - 2 * packed[j],
                     -2 * std::log(scale[j]));
        constant += -std::log(scale[j]) - std::lgamma(.5) + std::lgamma(ishape);
    }
    return constant - .5 * (degrees + 2 * d) * ld - ishape * lr + (d + 1) * packed.head(d).sum() +
           jac;
}

namespace {
void verify_structural_cache(const Model &model, const State &state) {
    const auto rebuilt = model.predictors(state.fixed, state.effects);
    double error = 0, scale = 1;
    for (int f = 0; f < model.factor_count(); ++f) {
        error = std::max(error, (rebuilt[f] - state.predictors[f]).cwiseAbs().maxCoeff());
        scale = std::max(scale, std::max(rebuilt[f].cwiseAbs().maxCoeff(),
                                         state.predictors[f].cwiseAbs().maxCoeff()));
    }
    if (error > 256 * std::numeric_limits<double>::epsilon() * scale)
        throw std::runtime_error("structural move changed likelihood predictors");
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
std::vector<Mat> selected_design(const std::vector<Mat> &design, const std::vector<int> &factors) {
    std::vector<Mat> out;
    for (int f : factors)
        out.push_back(design[f]);
    return out;
}
Mat predictor_row(const State &state, int chain, const std::vector<int> &factors, int p) {
    Mat out(factors.size(), p);
    for (int j = 0; j < int(factors.size()); ++j)
        out.row(j) = state.predictors[factors[j]].row(chain);
    return out;
}
Vec gaussian_draw(RNG &rng, const Mat &precision_matrix, const Vec &natural) {
    Mat L = chol(precision_matrix);
    const int d = natural.size();
    for (int i = 0; i < d; ++i) {
        const double scale = L.row(i).cwiseAbs().maxCoeff();
        const double ratio = std::pow(L(i, i) / scale, 2) / (L.row(i) / scale).squaredNorm();
        if (!std::isfinite(ratio) || ratio <= 256 * std::numeric_limits<double>::epsilon() * d)
            throw std::runtime_error("near singular structural precision");
    }
    Vec mean = L.transpose().triangularView<Eigen::Upper>().solve(
        L.triangularView<Eigen::Lower>().solve(natural));
    Vec out = mean + L.transpose().triangularView<Eigen::Upper>().solve(k_normal(rng, d));
    if (!out.allFinite())
        throw std::runtime_error("nonfinite Gaussian conditional");
    return out;
}
double collapsed_prior(const Vec &x, const Mat &scatter, double df) {
    Vec w = scatter.triangularView<Eigen::Lower>().solve(x);
    return -.5 * (df + x.size()) * std::log1p(w.squaredNorm());
}
double student_reference(const Vec &x, const Conditional &q) {
    Vec white = q.precision_chol.transpose() * (x - q.mean);
    double radius = white.squaredNorm();
    if (!std::isfinite(radius))
        throw std::runtime_error("nonfinite Student radius");
    return -.5 * (5 + x.size()) * std::log1p(radius / 5.);
}
} // namespace

State initialize(const Model &model, Scorer &scorer, std::vector<RNG> &rngs, int maximum_attempts) {
    const int C = rngs.size(), F = model.factor_count(), P = model.response_count();
    State out;
    out.fixed.resize(C, model.fixed_dimension);
    out.effects.resize(C, model.effect_dimension);
    out.covariance.resize(C, model.covariance_dimension);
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
        trial.covariance.resize(n, model.covariance_dimension);
        for (int r = 0; r < n; ++r) {
            RNG &rng = rngs[pending[r]];
            for (const auto &b : model.fixed)
                trial.fixed.row(r).segment(b.offset, b.dimension()) =
                    (b.prior_mean + b.prior_cholesky * k_normal(rng, b.dimension())).transpose();
            for (const auto &t : model.terms) {
                Mat L = hw_prior_factor(rng, t.dimension(), t.df, t.scale);
                trial.covariance.row(r).segment(t.covariance_offset, t.covariance_dimension()) =
                    pack_covariance(L).transpose();
                for (int g = 0; g < t.levels(); ++g)
                    trial.effects.row(r).segment(t.effect_offset + g * t.dimension(),
                                                 t.dimension()) =
                        (L * k_normal(rng, t.dimension())).transpose();
            }
        }
        trial.predictors = model.predictors(trial.fixed, trial.effects);
        trial.loglik = scorer.panel(trial.predictors, "initialization", "initialization");
        std::vector<int> next;
        for (int r = 0; r < n; ++r) {
            int c = pending[r];
            if (!trial.loglik.row(r).allFinite()) {
                next.push_back(c);
                continue;
            }
            out.fixed.row(c) = trial.fixed.row(r);
            out.effects.row(c) = trial.effects.row(r);
            out.covariance.row(c) = trial.covariance.row(r);
            out.loglik.row(c) = trial.loglik.row(r);
            for (int f = 0; f < F; ++f)
                out.predictors[f].row(c) = trial.predictors[f].row(r);
        }
        pending = std::move(next);
    }
    return out;
}

void update_covariances(const Model &model, State &state, std::vector<RNG> &rngs, int scans) {
    for (const auto &t : model.terms)
        for (int c = 0; c < state.chains(); ++c) {
            Mat L = unpack_covariance(state.covariance.row(c)
                                          .segment(t.covariance_offset, t.covariance_dimension())
                                          .transpose(),
                                      t.dimension());
            Mat u = term_values(state, t, c);
            for (int s = 0; s < scans; ++s) {
                Vec aux = hw_auxiliary(rngs[c], L, t.df, t.scale);
                L = hw_conditional_factor(rngs[c], u, aux, t.df);
            }
            state.covariance.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
                pack_covariance(L).transpose();
        }
}

KernelStats fixed_update(const Model &model, Scorer &scorer, State &state, std::vector<RNG> &rngs,
                         int block, double scale, const Guide &guide, const std::string &stage) {
    const auto &b = model.fixed.at(block);
    const int C = state.chains(), d = b.dimension();
    auto before = scorer.cost.factor_rows;
    Mat current = state.fixed.middleCols(b.offset, d), candidate(C, d);
    Vec ratio(C);
    Mat P = precision(b.prior_cholesky);
    auto designs = selected_design(b.design, b.affected);
    for (int c = 0; c < C; ++c) {
        Vec x = current.row(c).transpose();
        Candidate proposal =
            guide.candidate(rngs[c], x, scale, P, b.prior_mean, designs, b.affected,
                            predictor_row(state, c, b.affected, model.response_count()));
        candidate.row(c) = proposal.value.transpose();
        Vec old_white = b.prior_cholesky.triangularView<Eigen::Lower>().solve(x - b.prior_mean),
            new_white = b.prior_cholesky.triangularView<Eigen::Lower>().solve(proposal.value -
                                                                              b.prior_mean);
        ratio[c] =
            proposal.log_correction + .5 * (old_white.squaredNorm() - new_white.squaredNorm());
    }
    const Mat change = candidate - current;
    std::vector<Mat> predictors;
    Mat logs(C, b.affected.size());
    for (int j = 0; j < int(b.affected.size()); ++j) {
        int f = b.affected[j];
        predictors.push_back(state.predictors[f] + change * b.design[f].transpose());
        logs.col(j) = scorer.changed(f, state.predictors[f], predictors.back(), state.loglik.col(f),
                                     "fixed:" + b.name, stage);
        ratio += logs.col(j) - state.loglik.col(f);
    }
    KernelStats stats;
    stats.accepted = Mat::Zero(C, 1);
    stats.squared_jump = Mat::Zero(C, 1);
    for (int c = 0; c < C; ++c) {
        if (std::isnan(ratio[c]))
            throw std::runtime_error("fixed endpoint correction is NaN");
        if (std::log(uniform(rngs[c])) >= std::min(0., ratio[c]))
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

// Partially collapsed Gibbs: draw auxiliaries, discard covariance during all level
// moves, then restore it conditional on the updated effects and held auxiliaries.
KernelStats collapsed_update(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, int term, const Vec &scales,
                             const std::vector<int> &slice_dimensions, const Guide &guide,
                             const std::string &stage, const LevelObserver &observer) {
    const auto &t = model.terms.at(term);
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    const double df = t.df + G - 1;
    if (scales.size() != G || (!slice_dimensions.empty() && int(slice_dimensions.size()) != G))
        throw std::runtime_error("collapsed per-level controls have wrong dimensions");
    const auto before = scorer.cost.factor_rows;
    std::vector<Mat> values, old_factors;
    std::vector<Vec> aux;
    for (int c = 0; c < C; ++c) {
        values.push_back(term_values(state, t, c));
        old_factors.push_back(
            unpack_covariance(state.covariance.row(c)
                                  .segment(t.covariance_offset, t.covariance_dimension())
                                  .transpose(),
                              d));
        aux.push_back(hw_auxiliary(rngs[c], old_factors.back(), t.df, t.scale));
    }
    KernelStats stats;
    stats.accepted = Mat::Zero(C, G);
    stats.squared_jump = Mat::Zero(C, G);
    for (int g = 0; g < G; ++g) {
        const auto &factors = t.level_factors[g];
        auto designs = selected_design(t.design, factors);
        const int F = factors.size(),
                  slice_dim = slice_dimensions.empty() ? 0 : slice_dimensions[g];
        if (slice_dim < 0 || slice_dim > d)
            throw std::runtime_error("invalid slice dimension");
        auto level_rows = scorer.cost.factor_rows;
        Mat current(C, d), candidate(C, d);
        Vec ratio(C);
        std::vector<Mat> scatters;
        std::vector<Conditional> conditionals;
        for (int c = 0; c < C; ++c) {
            current.row(c) = values[c].row(g);
            Vec x = current.row(c).transpose();
            scatters.push_back(leave_one_out_factor(values[c], g, aux[c], t.df));
            Mat prior_precision = df * precision(scatters.back());
            Mat eta = predictor_row(state, c, factors, model.response_count());
            if (slice_dim) {
                conditionals.push_back(
                    guide.conditional(x, prior_precision, Vec::Zero(d), designs, factors, eta));
            } else {
                Candidate prop = guide.candidate(rngs[c], x, scales[g], prior_precision,
                                                 Vec::Zero(d), designs, factors, eta);
                candidate.row(c) = prop.value.transpose();
                ratio[c] = prop.log_correction + collapsed_prior(prop.value, scatters.back(), df) -
                           collapsed_prior(x, scatters.back(), df);
            }
        }
        std::vector<Mat> proposed(F);
        Mat proposed_logs(C, F);
        if (slice_dim) {
            Mat centered = Mat::Zero(C, d), directions = Mat::Zero(C, d);
            Vec angles(C), lower(C), upper(C), threshold(C);
            std::vector<int> pending(C);
            std::iota(pending.begin(), pending.end(), 0);
            for (int c = 0; c < C; ++c) {
                Vec x = current.row(c).transpose(),
                    white = conditionals[c].precision_chol.transpose() * (x - conditionals[c].mean);
                double gp = gamma(rngs[c], .5 * (5 + d), 2. / (5 + white.squaredNorm()));
                if (!(gp > 0) || !std::isfinite(gp))
                    throw std::runtime_error("invalid slice precision");
                std::vector<int> coordinates(d);
                std::iota(coordinates.begin(), coordinates.end(), 0);
                std::shuffle(coordinates.begin(), coordinates.end(), rngs[c]);
                for (int k = 0; k < slice_dim; ++k) {
                    int j = coordinates[k];
                    centered(c, j) = white[j];
                    directions(c, j) = normal(rngs[c]) / std::sqrt(gp);
                }
                double ll = 0;
                for (int f : factors)
                    ll += state.loglik(c, f);
                threshold[c] = ll + collapsed_prior(x, scatters[c], df) -
                               student_reference(x, conditionals[c]) + std::log(uniform(rngs[c]));
                angles[c] = 2 * pi * uniform(rngs[c]);
                lower[c] = angles[c] - 2 * pi;
                upper[c] = angles[c];
            }
            for (int j = 0; j < F; ++j) {
                proposed[j] = state.predictors[factors[j]];
                proposed_logs.col(j) = state.loglik.col(factors[j]);
            }
            while (!pending.empty()) {
                const int n = pending.size();
                Mat endpoints(n, d), delta(n, d), logs(n, F);
                std::vector<Mat> eta(F);
                for (int r = 0; r < n; ++r) {
                    int c = pending[r];
                    Vec change = (-2 * std::pow(std::sin(.5 * angles[c]), 2) * centered.row(c) +
                                  std::sin(angles[c]) * directions.row(c))
                                     .transpose();
                    delta.row(r) = conditionals[c]
                                       .precision_chol.transpose()
                                       .triangularView<Eigen::Upper>()
                                       .solve(change)
                                       .transpose();
                    endpoints.row(r) = current.row(c) + delta.row(r);
                }
                for (int j = 0; j < F; ++j) {
                    int f = factors[j];
                    Mat old(n, model.response_count());
                    Vec old_logs(n);
                    for (int r = 0; r < n; ++r) {
                        old.row(r) = state.predictors[f].row(pending[r]);
                        old_logs[r] = state.loglik(pending[r], f);
                    }
                    eta[j] = old + delta * t.design[f].transpose();
                    logs.col(j) = scorer.changed(f, old, eta[j], old_logs, "term:" + t.name, stage);
                }
                std::vector<int> next;
                for (int r = 0; r < n; ++r) {
                    int c = pending[r];
                    Vec x = endpoints.row(r).transpose();
                    double residual = logs.row(r).sum() + collapsed_prior(x, scatters[c], df) -
                                      student_reference(x, conditionals[c]);
                    if (std::isnan(residual))
                        throw std::runtime_error("slice correction is NaN");
                    if (residual > threshold[c]) {
                        candidate.row(c) = endpoints.row(r);
                        for (int j = 0; j < F; ++j) {
                            proposed[j].row(c) = eta[j].row(r);
                            proposed_logs(c, j) = logs(r, j);
                        }
                    } else {
                        if (angles[c] < 0)
                            lower[c] = angles[c];
                        else
                            upper[c] = angles[c];
                        if (lower[c] >= upper[c])
                            throw std::runtime_error("slice bracket collapsed");
                        angles[c] = lower[c] + uniform(rngs[c]) * (upper[c] - lower[c]);
                        next.push_back(c);
                    }
                }
                pending = std::move(next);
            }
        } else {
            const Mat change = candidate - current;
            for (int j = 0; j < F; ++j) {
                int f = factors[j];
                proposed[j] = state.predictors[f] + change * t.design[f].transpose();
                proposed_logs.col(j) = scorer.changed(f, state.predictors[f], proposed[j],
                                                      state.loglik.col(f), "term:" + t.name, stage);
                ratio += proposed_logs.col(j) - state.loglik.col(f);
            }
        }
        for (int c = 0; c < C; ++c) {
            if (!slice_dim && std::isnan(ratio[c]))
                throw std::runtime_error("collapsed endpoint correction is NaN");
            if (!slice_dim && std::log(uniform(rngs[c])) >= std::min(0., ratio[c]))
                continue;
            stats.accepted(c, g) = 1;
            values[c].row(g) = candidate.row(c);
            Vec white = old_factors[c].triangularView<Eigen::Lower>().solve(
                (candidate.row(c) - current.row(c)).transpose());
            stats.squared_jump(c, g) = white.squaredNorm() / d;
            for (int j = 0; j < F; ++j) {
                int f = factors[j];
                state.predictors[f].row(c) = proposed[j].row(c);
                state.loglik(c, f) = proposed_logs(c, j);
            }
        }
        if (observer)
            observer(term, g, slice_dim, scorer.cost.factor_rows - level_rows);
    }
    for (int c = 0; c < C; ++c) {
        set_term_values(state, t, c, values[c]);
        Mat factor = hw_conditional_factor(rngs[c], values[c], aux[c], t.df);
        state.covariance.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            pack_covariance(factor).transpose();
    }
    stats.rows = scorer.cost.factor_rows - before;
    return stats;
}

void centered_updates(const Model &model, State &state, std::vector<RNG> &rngs) {
    for (const auto &a : model.associations) {
        const auto &b = model.fixed[a.fixed];
        const auto &t = model.terms[a.term];
        Mat prior_precision = precision(b.prior_cholesky);
        Vec prior_natural = prior_precision * b.prior_mean;
        for (int c = 0; c < state.chains(); ++c) {
            Mat L = unpack_covariance(state.covariance.row(c)
                                          .segment(t.covariance_offset, t.covariance_dimension())
                                          .transpose(),
                                      t.dimension()),
                P = precision(L), effects = term_values(state, t, c);
            Vec beta = state.fixed.row(c).segment(b.offset, b.dimension()).transpose();
            Mat alpha(t.levels(), t.dimension()), Q = prior_precision;
            Vec natural = prior_natural;
            for (int g = 0; g < t.levels(); ++g) {
                const Mat &H = a.map(g);
                alpha.row(g) = (effects.row(g).transpose() + H * beta).transpose();
                Q += H.transpose() * P * H;
                natural += H.transpose() * P * alpha.row(g).transpose();
            }
            Vec draw = gaussian_draw(rngs[c], Q, natural);
            state.fixed.row(c).segment(b.offset, b.dimension()) = draw.transpose();
            for (int g = 0; g < t.levels(); ++g)
                effects.row(g) = alpha.row(g) - (a.map(g) * draw).transpose();
            set_term_values(state, t, c, effects);
        }
    }
    if (!model.associations.empty())
        verify_structural_cache(model, state);
}

void invariant_updates(const Model &model, State &state, std::vector<RNG> &rngs) {
    for (const auto &shift : model.shifts) {
        const auto &a = model.terms[shift.positive];
        const auto &b = model.terms[shift.negative];
        for (int c = 0; c < state.chains(); ++c) {
            Mat x = term_values(state, a, c), y = term_values(state, b, c);
            Mat La = unpack_covariance(state.covariance.row(c)
                                           .segment(a.covariance_offset, a.covariance_dimension())
                                           .transpose(),
                                       a.dimension()),
                Lb = unpack_covariance(state.covariance.row(c)
                                           .segment(b.covariance_offset, b.covariance_dimension())
                                           .transpose(),
                                       b.dimension());
            Vec wa = precision(La) * shift.positive_direction,
                wb = precision(Lb) * shift.negative_direction;
            double p = a.levels() * shift.positive_direction.dot(wa) +
                       b.levels() * shift.negative_direction.dot(wb);
            if (!(p > 0) || !std::isfinite(p))
                throw std::runtime_error("invalid invariant shift precision");
            double natural = -x.colwise().sum().dot(wa) + y.colwise().sum().dot(wb);
            double delta = natural / p + normal(rngs[c]) / std::sqrt(p);
            x.rowwise() += delta * shift.positive_direction.transpose();
            y.rowwise() -= delta * shift.negative_direction.transpose();
            set_term_values(state, a, c, x);
            set_term_values(state, b, c, y);
        }
    }
    if (!model.shifts.empty())
        verify_structural_cache(model, state);
}

void structural_updates(const Model &model, State &state, std::vector<RNG> &rngs) {
    centered_updates(model, state, rngs);
    invariant_updates(model, state, rngs);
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
            Vec packed = state.covariance.row(c)
                             .segment(t.covariance_offset, t.covariance_dimension())
                             .transpose();
            Mat L = unpack_covariance(packed, t.dimension()),
                w = L.triangularView<Eigen::Lower>().solve(term_values(state, t, c).transpose());
            out(c, 1) += -.5 * t.levels() * t.dimension() * std::log(2 * pi) -
                         t.levels() * L.diagonal().array().log().sum() - .5 * w.squaredNorm();
            out(c, 2) += hw_log_density(packed, t.dimension(), t.df, t.scale);
        }
    }
    return out;
}
} // namespace byom
