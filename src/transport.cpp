#include <byom/parallel.hpp>
#include "byom/guides.hpp"
#include "byom/kernels.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

namespace byom {
namespace {
double logadd(double a, double b) {
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}
Mat effects_for(const State &state, const RandomTerm &term, int c) {
    Mat x(term.levels(), term.dimension());
    for (int g = 0; g < term.levels(); ++g)
        x.row(g) = state.effects.row(c).segment(term.effect_offset + g * term.dimension(),
                                                term.dimension());
    return x;
}
struct GaussianConditional {
    std::vector<Mat> precision_chol;
    Mat mean;
};
GaussianConditional conditional(const Mat &natural, const std::vector<Mat> &curvature,
                                const Mat &factor) {
    Mat inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(factor.rows(), factor.cols()));
    GaussianConditional out;
    out.mean.resize(natural.rows(), natural.cols());
    out.precision_chol.reserve(natural.rows());
    for (int g = 0; g < natural.rows(); ++g) {
        Mat white = cholesky(Mat::Identity(factor.rows(), factor.cols()) +
                             factor.transpose() * curvature[g] * factor);
        Eigen::HouseholderQR<Mat> qr(white.transpose() * inverse);
        Mat upper = qr.matrixQR().triangularView<Eigen::Upper>();
        for (int j = 0; j < upper.rows(); ++j)
            upper.row(j) *= std::copysign(1., upper(j, j));
        Mat L = upper.transpose();
        Vec n = natural.row(g).transpose();
        out.mean.row(g) = L.transpose()
                              .triangularView<Eigen::Upper>()
                              .solve(L.triangularView<Eigen::Lower>().solve(n))
                              .transpose();
        out.precision_chol.push_back(std::move(L));
    }
    return out;
}
Mat conditioned_effects(const Mat &current, const GaussianConditional &old,
                        const GaussianConditional &next) {
    Mat out(current.rows(), current.cols());
    for (int g = 0; g < current.rows(); ++g) {
        Vec residual =
            old.precision_chol[g].transpose() * (current.row(g) - old.mean.row(g)).transpose();
        out.row(g) = next.mean.row(g) + next.precision_chol[g]
                                            .transpose()
                                            .triangularView<Eigen::Upper>()
                                            .solve(residual)
                                            .transpose();
    }
    return out;
}
// The actual affine carry is corrected against the true Gaussian hierarchy.
double carried_prior_change(const RandomTerm& term, const Vec& old_packed, const Vec& next_packed,
                            const Mat& old_factor, const Mat& next_factor,
                            const Mat& current, const Mat& candidate,
                            const GaussianConditional& old, const GaussianConditional& next) {
    double ratio = hw_log_density(next_packed, term.dimension(), term.df, term.scale) -
                   hw_log_density(old_packed, term.dimension(), term.df, term.scale) +
                   term.levels() * (old_factor.diagonal().array().log().sum() -
                                    next_factor.diagonal().array().log().sum());
    for (int g = 0; g < term.levels(); ++g) {
        const Vec a = old_factor.triangularView<Eigen::Lower>().solve(current.row(g).transpose()),
                  b = next_factor.triangularView<Eigen::Lower>().solve(candidate.row(g).transpose());
        ratio += .5 * (a.squaredNorm() - b.squaredNorm()) +
                 old.precision_chol[g].diagonal().array().log().sum() -
                 next.precision_chol[g].diagonal().array().log().sum();
    }
    return ratio;
}
template<class Density>
std::pair<double, std::uint64_t> slice_scale(RNG &rng, double current, double start,
                                             const Density &density) {
    std::uint64_t evaluations = 0;
    auto value = [&](double x) {
        ++evaluations;
        const double result = density(x);
        return std::isfinite(result) ? result : neg_inf;
    };
    double height = start + std::log(uniform(rng)), left = current - uniform(rng), right = left + 1;
    int lb = std::uniform_int_distribution<int>(0, 31)(rng), rb = 31 - lb;
    while (lb > 0 && value(left) > height) {
        left -= 1;
        --lb;
    }
    while (rb > 0 && value(right) > height) {
        right += 1;
        --rb;
    }
    while (true) {
        double x = left + uniform(rng) * (right - left);
        if (value(x) >= height)
            return {x, evaluations};
        if (x < current)
            left = x;
        else
            right = x;
    }
}
// Commit one coherent endpoint, including its exact factor caches.
KernelStats finish_transport(Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, const RandomTerm &t,
                             const std::vector<Mat> &candidate, const Mat &covariance,
                             const Vec &correction, const Vec &target_change, const Vec &invalid,
                             const std::string &kernel, const std::string &stage, bool scalar) {
    const int C = state.chains(), F = t.affected.size();
    std::vector<Mat> proposed(F);
    for (int j = 0; j < F; ++j) {
        int f = t.affected[j], g = t.membership[f];
        proposed[j] = state.predictors[f];
        for (int c = 0; c < C; ++c)
            proposed[j].row(c) +=
                (t.design[f] * (candidate[c].row(g).transpose() -
                                state.effects.row(c)
                                    .segment(t.effect_offset + g * t.dimension(), t.dimension())
                                    .transpose()))
                    .transpose();
    }
    std::vector<int> valid;
    for (int c = 0; c < C; ++c)
        if (!invalid[c])
            valid.push_back(c);
    Mat logs = scorer.changed_panel(t.affected, state, proposed, valid, kernel, stage);
    KernelStats out;
    out.accepted = Mat::Zero(C, 1);
    out.squared_jump = Mat::Zero(C, 2);
    out.invalid = invalid;
    out.energy_defect = correction;
    out.residual_change = Vec::Constant(C, std::numeric_limits<double>::quiet_NaN());
    for (int c = 0; c < C; ++c) {
        if (invalid[c]) {
            out.energy_defect[c] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double ratio = target_change[c];
        for (int j = 0; j < F; ++j)
            ratio += logs(c, j) - state.loglik(c, t.affected[j]);
        out.residual_change[c] = ratio - correction[c];
        if (!(std::log(uniform(rngs[c])) < std::min(ratio, 0.)))
            continue;
        out.accepted(c, 0) = 1;
        Vec old = state.covariance.row(c)
                      .segment(t.covariance_offset, t.covariance_dimension())
                      .transpose(),
            next = covariance.row(c).transpose();
        out.squared_jump(c, 0) = (next.head(t.dimension()) - old.head(t.dimension())).squaredNorm();
        if (!scalar)
            out.squared_jump(c, 1) = (next.tail(next.size() - t.dimension()).array().tanh() -
                                      old.tail(old.size() - t.dimension()).array().tanh())
                                         .square()
                                         .sum();
        state.covariance.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            covariance.row(c);
        for (int g = 0; g < t.levels(); ++g)
            state.effects.row(c).segment(t.effect_offset + g * t.dimension(), t.dimension()) =
                candidate[c].row(g);
        for (int j = 0; j < F; ++j) {
            int f = t.affected[j];
            state.predictors[f].row(c) = proposed[j].row(c);
            state.loglik(c, f) = logs(c, j);
        }
    }
    return out;
}
template<bool Gradient>
std::pair<double, Vec> collapsed_reference(const Vec &packed, const Mat &natural,
                                          const std::vector<Mat> &curvature,
                                          const Vec &prior_scale, double degrees) {
    const int d = natural.cols();
    Mat factor = unpack_covariance(packed, d);
    Mat inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    Vec log_rate(d);
    Mat scaled_inverse, derivative;
    if constexpr (Gradient) scaled_inverse = inverse;
    for (int j = 0; j < d; ++j) {
        log_rate[j] = logadd(std::log(degrees) + 2 * std::log(inverse.col(j).stableNorm()),
                             -2 * std::log(prior_scale[j]));
        if constexpr (Gradient)
            scaled_inverse.col(j) *=
                std::exp(.5 * (std::log(degrees + d) + std::log(degrees) - log_rate[j]));
    }
    double value = -(degrees + 2 * d) * factor.diagonal().array().log().sum() -
                   .5 * (degrees + d) * log_rate.sum();
    if constexpr (Gradient)
        derivative = inverse.transpose() * (scaled_inverse * scaled_inverse.transpose() -
                                            (degrees + 2 * d) * Mat::Identity(d, d));
    for (int g = 0; g < natural.rows(); ++g) {
        Mat weighted = curvature[g] * factor,
            marginal = Mat::Identity(d, d) + factor.transpose() * weighted,
            chol = cholesky(marginal);
        Mat inv = precision(chol);
        Vec linear = factor.transpose() * natural.row(g).transpose(), mean = inv * linear;
        value -= chol.diagonal().array().log().sum();
        value += .5 * linear.dot(mean);
        if constexpr (Gradient)
            derivative += natural.row(g).transpose() * mean.transpose() -
                          weighted * (inv + mean * mean.transpose());
    }
    value += d * std::log(2.) + (d + 1) * packed.head(d).sum();
    Mat product;
    Vec gradient;
    if constexpr (Gradient) {
        product = derivative.cwiseProduct(factor);
        gradient.resize(packed.size());
        gradient.head(d) = product.rowwise().sum().array() + d + 1;
    }
    int k = d;
    for (int i = 1; i < d; ++i) {
        double prefix = 0;
        for (int j = 0; j < i; ++j) {
            const double eta = packed[k], log_sech = std::log(2.) - logadd(eta, -eta);
            value += (d - j) * log_sech;
            if constexpr (Gradient) {
                const double part = std::tanh(eta),
                    downstream = product.row(i).segment(j + 1, d - j - 1).sum();
                gradient[k] = derivative(i, j) * std::exp(packed[i] + prefix + 2 * log_sech) -
                              part * downstream - (d - j) * part;
                prefix += log_sech;
            }
            ++k;
        }
    }
    return {value, std::move(gradient)};
}
} // namespace

TransportGeometry transport_geometry(const RandomTerm &term, const Guide &guide) {
    TransportGeometry out;
    const auto &chart = guide.first_chart();
    const int d = term.dimension();
    for (const auto &factors : term.level_factors) {
        Mat H = Mat::Zero(d, d);
        for (int f : factors)
            H += term.design[f].transpose() * chart.precisions[f] * term.design[f];
        Eigen::SelfAdjointEigenSolver<Mat> eig(symmetric(H));
        Mat noise = eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
        out.curvature.push_back(noise * noise.transpose());
    }
    return out;
}
// Slice the covariance marginal of the frozen quadratic likelihood guide.
// Correct the affine carry with its Jacobian and the true hierarchy density.
KernelStats scalar_transport(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, int term, const Guide &guide,
                             const TransportGeometry &geometry, const Vec &probabilities,
                             const std::string &stage, int cores) {
    const auto &t = model.terms[term];
    const auto &chart = guide.first_chart();
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    auto before = scorer.cost.factor_rows;
    std::vector<Mat> candidate(C);
    Mat covariance = state.covariance.middleCols(t.covariance_offset, t.covariance_dimension());
    std::vector<std::uint64_t> cheap(C, 0);
    Vec invalid = Vec::Zero(C), target_change = Vec::Zero(C);
    parallel_for(cores, C, [&](int c) {
        RNG &rng = rngs[c];
        const Mat current = effects_for(state, t, c);
        candidate[c] = current;
        Mat natural = Mat::Zero(G, d);
        for (int g = 0; g < G; ++g)
            for (int f : t.level_factors[g]) {
                const Vec complement = state.predictors[f].row(c).transpose() -
                    t.design[f] * current.row(g).transpose() - chart.anchors[f];
                natural.row(g) += (t.design[f].transpose() *
                    (chart.gradients[f] - chart.precisions[f] * complement)).transpose();
            }
        Vec packed = covariance.row(c).transpose();
        const Mat oldfactor = unpack_covariance(packed, d);
        const int coordinate = probabilities.size() == 0
            ? std::uniform_int_distribution<int>(0, d - 1)(rng)
            : std::discrete_distribution<int>(probabilities.data(), probabilities.data() + d)(rng);
        const double start = collapsed_reference<false>(packed, natural, geometry.curvature, t.scale, t.df).first;
        cheap[c] = 1;
        if (!std::isfinite(start)) {
            invalid[c] = 1;
            return;
        }
        const double current_scale = packed[coordinate];
        double endpoint = start;
        auto density = [&](double value) {
            packed[coordinate] = value;
            endpoint = collapsed_reference<false>(packed, natural, geometry.curvature, t.scale, t.df).first;
            return endpoint;
        };
        const auto result = slice_scale(rng, current_scale, start, density);
        cheap[c] += result.second;
        packed[coordinate] = result.first;
        const Mat newfactor = unpack_covariance(packed, d);
        const auto old = conditional(natural, geometry.curvature, oldfactor),
                   next = conditional(natural, geometry.curvature, newfactor);
        Mat transported = conditioned_effects(current, old, next);
        const double target = carried_prior_change(t, covariance.row(c).transpose(), packed,
            oldfactor, newfactor, current, transported, old, next) + start - endpoint;
        if (!transported.allFinite() || !std::isfinite(target) || !newfactor.allFinite() ||
            (newfactor.diagonal().array() <= 0).any()) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = packed.transpose();
        target_change[c] = target;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
        Vec::Zero(C), target_change, invalid, "surrogate_scale:" + t.name, stage, true);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = std::accumulate(cheap.begin(), cheap.end(), std::uint64_t(0));
    return out;
}

std::pair<double, Vec> collapsed_value_gradient(const Vec &packed, const Mat &natural,
                                                const std::vector<Mat> &curvature,
                                                const Vec &prior_scale, double degrees) {
    return collapsed_reference<true>(packed, natural, curvature, prior_scale, degrees);
}

// Three fixed leapfrog steps act on the collapsed Gaussian surrogate. The
// endpoint correction uses the true hierarchy, kinetic energy and carry Jacobian.
KernelStats hamiltonian_transport(const Model &model, Scorer &scorer, State &state,
                                  std::vector<RNG> &rngs, int term, const Guide &guide,
                                  const TransportGeometry &geometry, double step_size, const std::string &stage, int cores) {
    const auto &t = model.terms[term];
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    auto before = scorer.cost.factor_rows;
    const auto &chart = guide.first_chart();
    std::vector<Mat> candidate(C);
    Mat covariance = state.covariance.middleCols(t.covariance_offset, t.covariance_dimension());
    Vec invalid = Vec::Zero(C),
        correction = Vec::Constant(C, std::numeric_limits<double>::quiet_NaN()),
        target_change = Vec::Zero(C);
    std::vector<std::uint64_t> evaluations(C, 0);
    parallel_for(cores, C, [&](int c) {
        Mat current = effects_for(state, t, c);
        candidate[c] = current;
        Vec packed = covariance.row(c).transpose(),
            momentum = normal_vector(rngs[c], packed.size());
        Mat oldfactor = unpack_covariance(packed, d), natural = Mat::Zero(G, d);
        for (int g = 0; g < G; ++g)
            for (int f : t.level_factors[g]) {
                Vec complement = state.predictors[f].row(c).transpose() -
                                 t.design[f] * current.row(g).transpose() - chart.anchors[f];
                natural.row(g) += (t.design[f].transpose() *
                                   (chart.gradients[f] - chart.precisions[f] * complement))
                                      .transpose();
            }
        auto evaluate = [&](const Vec &x) {
            ++evaluations[c];
            return collapsed_value_gradient(x, natural, geometry.curvature, t.scale, t.df);
        };
        auto initial = evaluate(packed);
        Vec position = packed, velocity = momentum + .5 * step_size * initial.second;
        double value = initial.first;
        Vec gradient;
        for (int step = 0; step < 3; ++step) {
            position += step_size * velocity;
            auto next = evaluate(position);
            value = next.first;
            gradient = next.second;
            if (step < 2)
                velocity += step_size * gradient;
        }
        velocity += .5 * step_size * gradient;
        velocity = -velocity;
        Mat nextfactor = unpack_covariance(position, d);
        const auto old = conditional(natural, geometry.curvature, oldfactor),
                   next = conditional(natural, geometry.curvature, nextfactor);
        Mat transported = conditioned_effects(current, old, next);
        const double kinetic = .5 * (momentum.squaredNorm() - velocity.squaredNorm()),
                     energy = value - initial.first + kinetic,
                     target = carried_prior_change(t, packed, position, oldfactor, nextfactor,
                                                    current, transported, old, next) + kinetic;
        if (!transported.allFinite() || !std::isfinite(energy) || !std::isfinite(target)) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = position.transpose();
        correction[c] = energy;
        target_change[c] = target;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
                                       correction, target_change, invalid,
                                       "surrogate_hamiltonian:" + t.name, stage, false);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = std::accumulate(evaluations.begin(), evaluations.end(), std::uint64_t(0));
    return out;
}
} // namespace byom
