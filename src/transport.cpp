#include <byom/parallel.hpp>
#include "byom/guides.hpp"
#include "byom/kernels.hpp"
#include <Eigen/Eigenvalues>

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
    Mat P = precision(factor);
    GaussianConditional out;
    out.mean.resize(natural.rows(), natural.cols());
    out.precision_chol.reserve(natural.rows());
    for (int g = 0; g < natural.rows(); ++g) {
        Mat L = cholesky(P + curvature[g]);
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
                             const Vec &correction, const Vec &quadratic_change, const Vec &invalid,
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
        double residual = -quadratic_change[c];
        for (int j = 0; j < F; ++j)
            residual += logs(c, j) - state.loglik(c, t.affected[j]);
        out.residual_change[c] = residual;
        double ratio = correction[c] + residual;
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
// Transporting Gaussian conditional residuals leaves only the likelihood residual correction.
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
    Vec invalid = Vec::Zero(C), quadratic_change = Vec::Zero(C);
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
        auto density = [&](double value) {
            packed[coordinate] = value;
            return collapsed_reference<false>(packed, natural, geometry.curvature, t.scale, t.df).first;
        };
        const auto result = slice_scale(rng, current_scale, start, density);
        cheap[c] += result.second;
        packed[coordinate] = result.first;
        const Mat newfactor = unpack_covariance(packed, d);
        Mat transported = conditioned_effects(current,
            conditional(natural, geometry.curvature, oldfactor),
            conditional(natural, geometry.curvature, newfactor));
        double quadratic = 0;
        for (int g = 0; g < G; ++g) {
            const Vec delta = (transported.row(g) - current.row(g)).transpose(),
                      sum = (transported.row(g) + current.row(g)).transpose();
            quadratic += delta.dot(natural.row(g).transpose() - .5 * geometry.curvature[g] * sum);
        }
        if (!transported.allFinite() || !std::isfinite(quadratic) || !newfactor.allFinite() ||
            (newfactor.diagonal().array() <= 0).any()) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = packed.transpose();
        quadratic_change[c] = quadratic;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
        Vec::Zero(C), quadratic_change, invalid, "surrogate_scale:" + t.name, stage, true);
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
// endpoint correction includes its energy defect and the true-minus-surrogate change.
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
        quadratic_change = Vec::Zero(C);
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
        Mat nextfactor = unpack_covariance(position, d),
            transported = conditioned_effects(
                current, conditional(natural, geometry.curvature, oldfactor),
                conditional(natural, geometry.curvature, nextfactor));
        double energy = value - initial.first -
                        .5 * (velocity.squaredNorm() - momentum.squaredNorm()),
               quadratic = 0;
        for (int g = 0; g < G; ++g) {
            Vec delta = (transported.row(g) - current.row(g)).transpose(),
                sum = (transported.row(g) + current.row(g)).transpose();
            quadratic +=
                delta.dot(natural.row(g).transpose() - .5 * geometry.curvature[g] * sum);
        }
        if (!transported.allFinite() || !std::isfinite(energy) || !std::isfinite(quadratic)) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = position.transpose();
        correction[c] = energy;
        quadratic_change[c] = quadratic;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
                                       correction, quadratic_change, invalid,
                                       "surrogate_hamiltonian:" + t.name, stage, false);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = std::accumulate(evaluations.begin(), evaluations.end(), std::uint64_t(0));
    return out;
}
} // namespace byom
