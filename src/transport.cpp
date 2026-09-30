#include "byom/guides.hpp"
#include "byom/kernels.hpp"
#include <Eigen/Eigenvalues>

namespace byom {
namespace {
double logadd(double a, double b) {
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}
Mat precision(const Mat &L) {
    Mat inverse = L.triangularView<Eigen::Lower>().solve(Mat::Identity(L.rows(), L.cols()));
    return inverse.transpose() * inverse;
}
Mat effects_for(const State &state, const RandomTerm &term, int c) {
    Mat x(term.levels(), term.dimension());
    for (int g = 0; g < term.levels(); ++g)
        x.row(g) = state.effects.row(c).segment(term.effect_offset + g * term.dimension(),
                                                term.dimension());
    return x;
}
struct Geometry {
    std::vector<Mat> curvature, noise;
};
Geometry level_geometry(const RandomTerm &term, const Guide &guide) {
    Geometry out;
    const auto &chart = guide.first_chart();
    const int d = term.dimension();
    for (const auto &factors : term.level_factors) {
        Mat H = Mat::Zero(d, d);
        for (int f : factors)
            H += term.design[f].transpose() * chart.precisions[f] * term.design[f];
        Eigen::SelfAdjointEigenSolver<Mat> eig(symmetric(H));
        if (eig.info() != Eigen::Success)
            throw std::runtime_error("transport curvature eigensolve failed");
        Mat noise = eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
        out.noise.push_back(noise);
        out.curvature.push_back(noise * noise.transpose());
    }
    return out;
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
    Mat out = current;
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
struct ScalarReference {
    Mat q, v, y;
    double log_calibration, log_prior_scale, prior_power;
    double operator()(double log_scale) const {
        double value = log_scale - prior_power * logadd(0., 2 * log_scale - log_prior_scale),
               lr = log_scale - log_calibration;
        for (int g = 0; g < q.rows(); ++g) {
            bool changing = (v.row(g).array() != 0).any();
            double shift = changing ? std::max(0., lr) : 0.;
            Vec w = q.row(g).transpose() * std::exp(-shift) +
                    v.row(g).transpose() * std::exp(changing ? lr - shift : 0.);
            double norm = w.stableNorm();
            Vec direction = Vec::Zero(w.size());
            if (norm > 0)
                direction = w / norm;
            double determinant = logadd(0., 2 * (std::log(norm) + shift));
            double parallel = y.row(g).dot(direction);
            Vec residual = y.row(g).transpose() - parallel * direction;
            double damped = parallel * std::exp(-.5 * determinant);
            value -= .5 * (determinant + residual.squaredNorm() + damped * damped);
        }
        return value;
    }
};
ScalarReference scalar_reference(const Geometry &geometry, const Mat &observation,
                                 const Mat &factor, const Mat &correlation, int coordinate,
                                 double calibration, double degrees) {
    const int d = factor.rows(), G = observation.rows();
    Vec basis = Vec::Zero(d);
    basis[coordinate] = 1;
    Vec row = correlation.row(coordinate).transpose();
    double rownorm = row.stableNorm();
    Vec unit = row / rownorm, householder = unit + basis;
    householder /= householder.stableNorm();
    Mat reflect = Mat::Identity(d, d) - 2 * householder * householder.transpose(),
        perpendicular(d, d - 1);
    for (int j = 0, k = 0; j < d; ++j)
        if (j != coordinate)
            perpendicular.col(k++) = reflect.col(j);
    Mat without = factor;
    without.row(coordinate).setZero();
    ScalarReference out;
    out.q.resize(G, d);
    out.v.resize(G, d);
    out.y.resize(G, d);
    for (int g = 0; g < G; ++g) {
        const Mat &noise = geometry.noise[g];
        Mat product = noise.transpose() * without, projected = product * perpendicular,
            base = cholesky(Mat::Identity(d, d) + projected * projected.transpose());
        out.q.row(g) = base.triangularView<Eigen::Lower>().solve(product * unit).transpose();
        out.v.row(g) = base.triangularView<Eigen::Lower>()
                           .solve(calibration * rownorm * noise.row(coordinate).transpose())
                           .transpose();
        out.y.row(g) =
            base.triangularView<Eigen::Lower>().solve(observation.row(g).transpose()).transpose();
    }
    Vec inverse_column = correlation.triangularView<Eigen::Lower>().solve(basis);
    out.log_calibration = std::log(calibration);
    out.log_prior_scale =
        std::log(degrees) + 2 * std::log(inverse_column.stableNorm()) + 2 * out.log_calibration;
    out.prior_power = .5 * (degrees + d);
    if (!out.q.allFinite() || !out.v.allFinite() || !out.y.allFinite() ||
        !std::isfinite(out.log_prior_scale))
        throw std::runtime_error("nonfinite scalar transport reference");
    return out;
}
std::pair<double, std::uint64_t> slice_scale(RNG &rng, double current,
                                             const ScalarReference &reference) {
    std::uint64_t evaluations = 0;
    auto value = [&](double x) {
        ++evaluations;
        double y = reference(x);
        if (std::isnan(y) || y == std::numeric_limits<double>::infinity())
            throw std::runtime_error("invalid scalar reference density");
        return y;
    };
    double start = value(current);
    if (!std::isfinite(start))
        throw std::runtime_error("nonfinite incumbent scalar density");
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
KernelStats finish_transport(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, const RandomTerm &t,
                             const std::vector<Mat> &candidate, const Mat &covariance,
                             const Vec &correction, const Vec &quadratic_change, const Vec &invalid,
                             const std::string &kernel, const std::string &stage, bool scalar) {
    const int C = state.chains(), F = t.affected.size();
    std::vector<Mat> proposed(F);
    Mat logs(C, F);
    Vec rejected = invalid;
    const int P = model.response_count();
    for (int j = 0; j < F; ++j) {
        int f = t.affected[j], g = t.membership[f];
        proposed[j] = state.predictors[f];
        logs.col(j) = state.loglik.col(f);
        for (int c = 0; c < C; ++c)
            proposed[j].row(c) +=
                (t.design[f] * (candidate[c].row(g).transpose() -
                                state.effects.row(c)
                                    .segment(t.effect_offset + g * t.dimension(), t.dimension())
                                    .transpose()))
                    .transpose();
        for (int c = 0; c < C; ++c)
            if (!proposed[j].row(c).allFinite())
                rejected[c] = 1;
    }
    std::vector<int> valid;
    for (int c = 0; c < C; ++c)
        if (!rejected[c])
            valid.push_back(c);
    for (int j = 0; j < F; ++j) {
        int f = t.affected[j];
        Mat old(valid.size(), P), next(valid.size(), P);
        Vec oldll(valid.size());
        for (int r = 0; r < int(valid.size()); ++r) {
            old.row(r) = state.predictors[f].row(valid[r]);
            next.row(r) = proposed[j].row(valid[r]);
            oldll[r] = state.loglik(valid[r], f);
        }
        if (!valid.empty()) {
            Vec scored = scorer.changed(f, old, next, oldll, kernel, stage);
            for (int r = 0; r < int(valid.size()); ++r)
                logs(valid[r], j) = scored[r];
        }
    }
    KernelStats out;
    out.accepted = Mat::Zero(C, 1);
    out.squared_jump = Mat::Zero(C, 2);
    out.invalid = rejected;
    out.energy_defect = correction;
    out.residual_change = Vec::Constant(C, std::numeric_limits<double>::quiet_NaN());
    for (int c = 0; c < C; ++c) {
        if (rejected[c]) {
            out.energy_defect[c] = std::numeric_limits<double>::quiet_NaN();
            continue;
        }
        double residual = -quadratic_change[c];
        for (int j = 0; j < F; ++j)
            residual += logs(c, j) - state.loglik(c, t.affected[j]);
        out.residual_change[c] = residual;
        double ratio = correction[c] + residual;
        if (std::isnan(ratio))
            throw std::runtime_error("transport endpoint ratio is NaN");
        if (std::log(uniform(rngs[c])) >= std::min(0., ratio))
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
} // namespace

// The scalar slice is reversible for the held Gaussian-data marginal. Its
// density and the effect transport Jacobian cancel, leaving only the true likelihood ratio.
KernelStats scalar_transport(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, int term, const Guide &guide,
                             const Vec &probabilities, const std::string &stage) {
    const auto &t = model.terms.at(term);
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    if (probabilities.size() != 0 &&
        (probabilities.size() != d || !probabilities.allFinite() ||
         (probabilities.array() <= 0).any() || std::abs(probabilities.sum() - 1) > 1e-12))
        throw std::runtime_error("invalid scale selection probabilities");
    auto before = scorer.cost.factor_rows;
    Geometry geometry = level_geometry(t, guide);
    std::vector<Mat> candidate;
    Mat covariance = state.covariance.middleCols(t.covariance_offset, t.covariance_dimension());
    std::uint64_t cheap = 0;
    for (int c = 0; c < C; ++c) {
        RNG &rng = rngs[c];
        Mat current = effects_for(state, t, c), observation(G, d), natural(G, d);
        for (int g = 0; g < G; ++g) {
            observation.row(g) =
                (geometry.noise[g].transpose() * current.row(g).transpose() + normal_vector(rng, d))
                    .transpose();
            natural.row(g) = (geometry.noise[g] * observation.row(g).transpose()).transpose();
        }
        Vec packed = covariance.row(c).transpose();
        Mat oldfactor = unpack_covariance(packed, d), corr = oldfactor;
        for (int i = 0; i < d; ++i)
            corr.row(i) /= std::exp(packed[i]);
        int coordinate = probabilities.size() == 0
                             ? std::uniform_int_distribution<int>(0, d - 1)(rng)
                             : std::discrete_distribution<int>(probabilities.data(),
                                                               probabilities.data() + d)(rng);
        ScalarReference reference = scalar_reference(geometry, observation, oldfactor, corr,
                                                     coordinate, t.scale[coordinate], t.df);
        auto result = slice_scale(rng, packed[coordinate], reference);
        cheap += result.second;
        packed[coordinate] = result.first;
        Mat newfactor = unpack_covariance(packed, d);
        candidate.push_back(
            conditioned_effects(current, conditional(natural, geometry.curvature, oldfactor),
                                conditional(natural, geometry.curvature, newfactor)));
        if (!candidate.back().allFinite())
            throw std::runtime_error("nonfinite scale transport");
        covariance.row(c) = packed.transpose();
    }
    KernelStats out =
        finish_transport(model, scorer, state, rngs, t, candidate, covariance, Vec::Zero(C),
                         Vec::Zero(C), Vec::Zero(C), "surrogate_scale:" + t.name, stage, true);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = cheap;
    return out;
}

std::pair<double, Vec> collapsed_value_gradient(const Vec &packed, const Mat &natural,
                                                const std::vector<Mat> &curvature,
                                                const Vec &prior_scale, double degrees) {
    const int d = natural.cols();
    Mat factor = unpack_covariance(packed, d),
        inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    Vec log_rate(d);
    Mat scaled_inverse = inverse;
    for (int j = 0; j < d; ++j) {
        log_rate[j] = logadd(std::log(degrees) + 2 * std::log(inverse.col(j).stableNorm()),
                             -2 * std::log(prior_scale[j]));
        scaled_inverse.col(j) *=
            std::exp(.5 * (std::log(degrees + d) + std::log(degrees) - log_rate[j]));
    }
    double value = -(degrees + 2 * d) * factor.diagonal().array().log().sum() -
                   .5 * (degrees + d) * log_rate.sum();
    Mat derivative = inverse.transpose() * (scaled_inverse * scaled_inverse.transpose() -
                                            (degrees + 2 * d) * Mat::Identity(d, d));
    for (int g = 0; g < natural.rows(); ++g) {
        Mat weighted = curvature[g] * factor,
            marginal = Mat::Identity(d, d) + factor.transpose() * weighted,
            chol = cholesky(marginal);
        Mat inv = precision(chol);
        Vec linear = factor.transpose() * natural.row(g).transpose(), mean = inv * linear;
        value -= chol.diagonal().array().log().sum();
        value += .5 * linear.dot(mean);
        derivative += natural.row(g).transpose() * mean.transpose() -
                      weighted * (inv + mean * mean.transpose());
    }
    value += d * std::log(2.) + (d + 1) * packed.head(d).sum();
    Mat product = derivative.cwiseProduct(factor);
    Vec gradient(packed.size());
    gradient.head(d) = product.rowwise().sum().array() + d + 1;
    int k = d;
    for (int i = 1; i < d; ++i) {
        double prefix = 0;
        for (int j = 0; j < i; ++j) {
            double eta = packed[k], part = std::tanh(eta),
                   log_sech = std::log(2.) - logadd(eta, -eta);
            value += (d - j) * log_sech;
            double downstream = product.row(i).segment(j + 1, d - j - 1).sum();
            gradient[k] = derivative(i, j) * std::exp(packed[i] + prefix + 2 * log_sech) -
                          part * downstream - (d - j) * part;
            prefix += log_sech;
            ++k;
        }
    }
    if (!std::isfinite(value) || !gradient.allFinite())
        throw std::runtime_error("nonfinite Hamiltonian Gaussian marginal");
    return {value, gradient};
}

// Three fixed leapfrog steps act on the collapsed Gaussian surrogate. The
// endpoint correction includes its energy defect and the true-minus-surrogate change.
KernelStats hamiltonian_transport(const Model &model, Scorer &scorer, State &state,
                                  std::vector<RNG> &rngs, int term, const Guide &guide,
                                  double step_size, const std::string &stage) {
    if (!(step_size > 0) || !std::isfinite(step_size))
        throw std::runtime_error("invalid Hamiltonian step size");
    const auto &t = model.terms.at(term);
    const int C = state.chains(), d = t.dimension(), G = t.levels();
    auto before = scorer.cost.factor_rows;
    auto geometry = level_geometry(t, guide);
    const auto &chart = guide.first_chart();
    std::vector<Mat> candidate;
    Mat covariance = state.covariance.middleCols(t.covariance_offset, t.covariance_dimension());
    Vec invalid = Vec::Zero(C),
        correction = Vec::Constant(C, std::numeric_limits<double>::quiet_NaN()),
        quadratic_change = Vec::Zero(C);
    std::uint64_t evaluations = 0;
    for (int c = 0; c < C; ++c) {
        Mat current = effects_for(state, t, c);
        candidate.push_back(current);
        try {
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
                ++evaluations;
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
            if (!velocity.allFinite())
                throw std::runtime_error("nonfinite Hamiltonian momentum");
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
            if (!transported.allFinite() || !std::isfinite(energy) || !std::isfinite(quadratic))
                throw std::runtime_error("nonfinite Hamiltonian endpoint");
            candidate.back() = std::move(transported);
            covariance.row(c) = position.transpose();
            correction[c] = energy;
            quadratic_change[c] = quadratic;
        } catch (const std::runtime_error &) {
            invalid[c] = 1;
        }
    }
    KernelStats out = finish_transport(model, scorer, state, rngs, t, candidate, covariance,
                                       correction, quadratic_change, invalid,
                                       "surrogate_hamiltonian:" + t.name, stage, false);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = evaluations;
    return out;
}
} // namespace byom
