#include "byom/kernels.hpp"
#include "scatter.hpp"
#include <array>

namespace byom {
using detail::gram_factor;
namespace {
double logadd(double a, double b) {
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}
double log_gamma(RNG& rng, double a) {
    if (a >= 1) return std::log(gamma(rng, a));
    const double g = gamma(rng, a + 1);
    return std::log(g) + std::log(uniform(rng)) / a;
}
double draw_log_scale(RNG& rng, double df) {
    double x = std::log(std::abs(normal(rng)));
    if (std::isfinite(df)) x += .5 * (std::log(df / 2) - log_gamma(rng, df / 2));
    return x;
}
double scale_constant(double df) {
    return std::isinf(df) ? .5 * std::log(2 / pi) :
        std::log(2.) + std::lgamma((df + 1) / 2) - std::lgamma(df / 2) - .5 * std::log(df * pi);
}
double scale_density(double df, double x, double *gradient = nullptr) {
    if (std::isinf(df)) {
        const double square = std::exp(2 * x);
        if (gradient) *gradient = 1 - square;
        return x - .5 * square;
    }
    const double z = 2 * x - std::log(df);
    if (gradient) *gradient = 1 - (df + 1) / (1 + std::exp(-z));
    return x - .5 * (df + 1) * logadd(0., z);
}
} // namespace

// Custom models use standard normal coordinates or log standardized positive values.
Vec CovarianceModel::draw(RNG& rng) const {
    Vec x(width);
    int i = 0;
    for (const auto& p : parameters)
        for (size_t j = 0; j < p.active.size(); ++j)
            x[i++] = p.df ? draw_log_scale(rng, p.df) : normal(rng);
    return x;
}

double CovarianceModel::density(const Vec& x, Vec* gradient) const {
    double value = constant;
    if (gradient) gradient->resize(width);
    int i = 0;
    for (const auto& p : parameters)
        for (size_t j = 0; j < p.active.size(); ++j, ++i) {
            if (p.df) value += scale_density(p.df, x[i], gradient ? &(*gradient)[i] : nullptr);
            else {
                value -= .5 * x[i] * x[i];
                if (gradient) (*gradient)[i] = -x[i];
            }
        }
    return value;
}

void unpack_covariance(const Vec &packed, int d, Mat &L) {
    L.setZero(d, d);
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
}
Vec pack_covariance(const Mat &L) {
    const int d = L.rows();
    Vec packed(d * (d + 1) / 2);
    int k = d;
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
    return packed;
}
// QR and a reverse Bartlett factor avoid forming two ill-conditioned Gram matrices.
Mat inverse_wishart_factor(RNG &rng, double degrees, const Mat &rows) {
    const int d = rows.cols();
    Mat L = gram_factor(rows), B = Mat::Zero(d, d);
    std::normal_distribution<double> normal_dist;
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j)
            B(i, j) = normal_dist(rng);
        B(i, i) = std::sqrt(std::gamma_distribution<double>((degrees - d + 1 + i) / 2., 2.)(rng));
    }
    Mat out = B.transpose().triangularView<Eigen::Upper>().solve(L.transpose()).transpose();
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
double Covariance::scale_change(const Vec &packed, int j, double delta) const {
    if (!conjugate()) {
        const double x = packed[j] - log_scale[j];
        return scale_density(df, x + delta) - scale_density(df, x);
    }
    // At fixed correlation and standardized effects the Gaussian determinants cancel
    // the effect Jacobian. Only the j-dependent part of the packed HW prior remains.
    const int d = scale.size();
    const Mat L = unpack_covariance(packed, d);
    const Vec inverse_column = L.triangularView<Eigen::Lower>().solve(Vec::Unit(d, j));
    const double a = std::log(df) + 2 * std::log(inverse_column.stableNorm());
    const double b = -2 * std::log(scale[j]);
    return -(df+d-1)*delta - .5*(df+d)*(logadd(a-2*delta,b)-logadd(a,b));
}

namespace {
double hw_constant(int d, double degrees, const Vec& scale) {
    const double shape = .5 * (degrees + d), covdf = degrees + d - 1;
    double multi = .25 * d * (d - 1) * std::log(pi);
    for (int j = 0; j < d; ++j)
        multi += std::lgamma(.5 * covdf - .5 * j);
    double value = .5 * d * covdf * std::log(degrees) - multi + d * std::log(2.);
    for (int j = 0; j < d; ++j)
        value += -std::log(scale[j]) - std::lgamma(.5) + std::lgamma(shape);
    return value;
}

double hw_density(const Vec& packed, Mat corr, double degrees, const Vec& log_scale, double constant) {
    const int d = corr.rows();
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
    const double ishape = .5 * (degrees + d);
    for (int j = 0; j < d; ++j)
        lr += logadd(std::log(degrees) + std::log(inv.col(j).squaredNorm()) - 2 * packed[j],
                     -2 * log_scale[j]);
    return constant - .5 * (degrees + 2 * d) * ld - ishape * lr + (d + 1) * packed.head(d).sum() +
           jac;
}

} // namespace

double hw_log_density(const Vec &packed, int d, double degrees, const Vec &scale) {
    return hw_density(packed, unpack_covariance(packed, d), degrees, scale.array().log().matrix(),
                      hw_constant(d, degrees, scale));
}

void Covariance::compile(int d) {
    if (custom()) {
        model.compile(d);
        scale.resize(0);
        model.constant = 0;
        for (const auto& p : model.parameters)
            model.constant += p.active.size() * (p.df ? scale_constant(p.df) : -.5 * std::log(2 * pi));
        return;
    }
    if (scale.size() != d || !scale.allFinite() || (scale.array() <= 0).any() ||
        !(df > 0) || (conjugate() ? !std::isfinite(df) : !(eta > 0 && std::isfinite(eta))))
        throw std::invalid_argument("invalid covariance prior");
    if (conjugate()) {
        log_scale = scale.unaryExpr([](double x) { return std::log(x); });
        constant = hw_constant(d, df, scale);
        return;
    }
    log_scale = scale.array().log();
    constant = d * scale_constant(df);
    // Each partial correlation in column j has (rho + 1)/2 ~ Beta(a, a).
    for (int j = 0; j < d - 1; ++j) {
        const double a = eta + .5 * (d - j - 2);
        constant -= (d - j - 1) * (std::lgamma(.5) + std::lgamma(a) - std::lgamma(a + .5));
    }
}

Vec Covariance::draw(RNG &rng, Mat *lower) const {
    if (custom()) {
        Vec x = model.draw(rng);
        Mat L = factor(x);
        if (!L.allFinite()) throw std::domain_error("prior draw produced an invalid covariance matrix");
        if (lower) *lower = std::move(L);
        return x;
    }
    const int d = scale.size();
    if (conjugate()) {
        Mat L = hw_prior_factor(rng, d, df, scale);
        Vec x = pack_covariance(L);
        if (lower) *lower = std::move(L);
        return x;
    }
    Vec x(size());
    int k = d;
    for (int i = 0; i < d; ++i) {
        x[i] = log_scale[i] + draw_log_scale(rng, df);
        for (int j = 0; j < i; ++j) {
            const double a = eta + .5 * (d - j - 2), left = log_gamma(rng, a);
            x[k++] = .5 * (left - log_gamma(rng, a));
        }
    }
    if (lower) *lower = factor(x);
    return x;
}

// Density with respect to the free coordinates, including all Jacobians.
double Covariance::log_density(const Vec& x, const Mat& lower) const {
    if (custom()) return model.density(x);
    return conjugate() ? hw_density(x, lower, df, log_scale, constant) : lkj_density(x);
}

double Covariance::lkj_density(const Vec &x, Vec *gradient) const {
    const int d = scale.size();
    double value = constant;
    if (gradient) gradient->resize(x.size());
    int k = d;
    for (int i = 0; i < d; ++i) {
        value += scale_density(df, x[i] - log_scale[i], gradient ? &(*gradient)[i] : nullptr);
        for (int j = 0; j < i; ++j, ++k) {
            const double power = 2 * eta + d - j - 2;
            value += power * (std::log(2.) - logadd(x[k], -x[k]));
            if (gradient) (*gradient)[k] = -power * std::tanh(x[k]);
        }
    }
    return value;
}

// Accumulate (dL/dx)' derivative without materializing the Jacobian.
// Each partial rescales the remaining entries in its Cholesky row.
void Covariance::pullback(const Vec &x, const Mat &L, const Mat &derivative, Vec &gradient) const {
    const int d = L.rows();
    int k = x.size();
    for (int i = d - 1; i >= 0; --i) {
        double tail = L(i, i) * derivative(i, i), length = L(i, i);
        for (int j = i - 1; j >= 0; --j) {
            --k;
            const double radius = std::hypot(length, L(i, j));
            gradient[k] += derivative(i, j) * length * (length / radius) - std::tanh(x[k]) * tail;
            tail += L(i, j) * derivative(i, j);
            length = radius;
        }
        gradient[i] += tail;
    }
}

double Covariance::prior_score(const Vec& x, Mat& lower, std::vector<Mat>& values, Vec& gradient) const {
    if (custom()) {
        lower = model.factor(x, values);
        return model.density(x, &gradient);
    }
    const int d = scale.size();
    if (!conjugate()) {
        unpack_covariance(x, d, lower);
        return lkj_density(x, &gradient);
    }
    // With no levels the reference is the Huang-Wand prior. Its Jacobian
    // already includes the d log(2) term in the normalizing constant.
    auto score = reference<true>(x, Mat(0, d), {}, 0, &lower);
    gradient = std::move(score.second);
    return score.first + (constant - d * std::log(2.));
}

void Covariance::add_gradient(const Vec& x, const Mat& factor, const std::vector<Mat>& values,
                              const Mat& derivative, Vec& gradient) const {
    if (!custom()) return pullback(x, factor, derivative, gradient);
    // Reverse Cholesky on symmetric perturbations (Murray, 2016).
    Mat P = factor.transpose() * derivative;
    P.triangularView<Eigen::StrictlyUpper>().setZero();
    P.diagonal() *= .5;
    const auto upper = factor.transpose().triangularView<Eigen::Upper>();
    upper.solveInPlace(P);
    factor.triangularView<Eigen::Lower>().solveInPlace<Eigen::OnTheRight>(P);
    model.reverse(values, symmetric(P), gradient);
}

// Right translations L -> L R preserve dL / prod_i L_ii^(d-i), i zero-based.
// Express the conditional density and its directional derivative in that
// measure, so a drift and a momentum kick each preserve the same volume.
void Covariance::lkj_update(RNG &rng, Vec &x, const Mat &effects) const {
    const int n = effects.rows(), d = effects.cols(), q = x.size();
    const double power = d + 2 * (d == 1 ? 1. : eta) - 2;
    Eigen::PermutationMatrix<Eigen::Dynamic> order(d);
    order.setIdentity();
    std::shuffle(order.indices().data(), order.indices().data() + d, rng);
    // Permute the prior and sufficient statistic once per trajectory.
    const Vec prior = order * log_scale;
    const Mat data = order * (n > d && !effects.isZero(0.) ? gram_factor(effects) : Mat(effects.transpose()));
    Mat L = gram_factor((order * factor(x)).transpose()), grad(d, d), P = Mat::Zero(d, d);
    for (int i = 0; i < d; ++i)
        for (int j = 0; j <= i; ++j) P(i, j) = normal(rng);
    auto evaluate = [&]() {
        Mat W = L.triangularView<Eigen::Lower>().solve(data);
        double value = -.5 * W.squaredNorm();
        grad.noalias() = W * W.transpose();
        for (int i = 0; i < d; ++i) {
            const double square = L.row(i).head(i + 1).squaredNorm(), log_sd = .5 * std::log(square);
            const double exponent = power + d - 2 * i - n;
            double g;
            value += scale_density(df, log_sd - prior[i], &g) - (power + 1) * log_sd +
                     exponent * std::log(L(i, i));
            grad(i, i) += exponent;
            grad.topLeftCorner(i + 1, i + 1).selfadjointView<Eigen::Lower>().rankUpdate(
                L.row(i).head(i + 1).transpose(), (g - 1 - power) / square);
        }
        return value;
    };
    const double initial = evaluate() - .5 * P.squaredNorm();
    // Scale the leapfrog step by the fourth root of dimension and the
    // conditional precision. Randomize duration independently of the state.
    const double root = std::sqrt(std::sqrt(double(q)));
    const double step = (.85 + .5 * uniform(rng)) / (root * std::sqrt(n + power));
    const int steps = 1 + int(1.4 * root);
    double value;
    Mat A(d, d);
    auto kick = [&](double h) {
        for (int i = 0; i < d; ++i) P.col(i).tail(d - i) += h * grad.col(i).tail(d - i);
    };
    kick(.5 * step);
    for (int i = 0; i < steps; ++i) {
        // Symmetric diagonal scaling and a Cayley step on the strict triangle.
        const Vec stretch = (.5 * step * P.diagonal().array()).exp();
        L *= stretch.asDiagonal();
        A = -.5 * step * P;
        A.triangularView<Eigen::UnitLower>().solveInPlace<Eigen::OnTheRight>(L);
        L += (L * P.triangularView<Eigen::StrictlyLower>()) * (.5 * step);
        L *= stretch.asDiagonal();
        value = evaluate();
        if (!std::isfinite(value)) return;
        kick(i + 1 == steps ? .5 * step : step);
    }
    if (std::log(uniform(rng)) < value - .5 * P.squaredNorm() - initial)
        x = pack_covariance(gram_factor((order.inverse() * L).transpose()));
}

namespace {
Mat overrelax_covariance(RNG& rng, const Mat& current, const Mat& effects, const Vec& aux, double df,
                         double rho) {
    const int d = current.rows();
    Mat rows = Mat::Zero(d + effects.rows(), d);
    rows.topRows(d).diagonal() = (2 * df / aux.array()).sqrt().matrix();
    rows.bottomRows(effects.rows()) = effects;
    const Mat L = detail::gram_factor(rows);
    Mat B = current.triangularView<Eigen::Lower>().solve(L);
    const double fresh = std::sqrt(1 - rho * rho);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j)
            B(i, j) = rho * B(i, j) + fresh * normal(rng);
        // Reverse the incumbent's rank among exchangeable Bartlett diagonals.
        std::array<double, 8> values;
        values[0] = B(i, i);
        int rank = 0;
        for (size_t j = 1; j < values.size(); ++j) {
            values[j] = std::sqrt(gamma(rng, .5 * (df + effects.rows() + i), 2));
            rank += values[j] < values[0];
        }
        auto selected = values.end() - 1 - rank;
        std::nth_element(values.begin(), selected, values.end());
        B(i, i) = *selected;
    }
    return B.transpose().triangularView<Eigen::Upper>().solve(L.transpose()).transpose();
}
} // namespace

Vec Covariance::update(RNG &rng, const Vec &current, const Mat &effects, int scans, double correlation) const {
    if (conjugate()) {
        Mat L = factor(current);
        for (int s = 0; s < scans; ++s) {
            const Vec aux = hw_auxiliary(rng, L, df, scale);
            L = correlation ? overrelax_covariance(rng, L, effects, aux, df, correlation)
                            : hw_conditional_factor(rng, effects, aux, df);
        }
        return pack_covariance(L);
    }
    if (custom()) return model.update(rng, current, effects, scans);
    Vec x = current;
    for (int s = 0; s < scans; ++s) lkj_update(rng, x, effects);
    return x;
}

Mat observed_first(const Mat &factor, int r) {
    Mat rows(factor.rows(), factor.cols());
    rows.leftCols(r) = factor.bottomRows(r).transpose();
    rows.rightCols(factor.rows() - r) = factor.topRows(factor.rows() - r).transpose();
    return gram_factor(rows);
}

// Log density after integrating out the latent levels in the quadratic guide.
// Only differences matter. Keep the conjugate calculation in factor space.
template<bool Gradient>
std::pair<double, Vec> Covariance::reference(const Vec &packed, const Mat &natural,
                                            const std::vector<Mat> &curvature, int observed, Mat* lower) const {
    const int d = natural.cols();
    std::vector<Mat> values;
    Mat scratch;
    Mat& factor = lower ? *lower : scratch;
    factor = custom() ? model.factor(packed, values) : this->factor(packed);
    if (custom() && !factor.allFinite()) return {neg_inf, {}};
    Mat derivative;
    Vec gradient;
    double value;
    if (!conjugate()) {
        Vec* grad = Gradient ? &gradient : nullptr;
        value = custom() ? model.density(packed, grad) : lkj_density(packed, grad);
        if constexpr (Gradient) derivative = Mat::Zero(d, d);
    } else {
        const double degrees = df;
        Mat inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
        Vec log_rate(d);
        Mat scaled_inverse;
        if constexpr (Gradient) scaled_inverse = inverse;
        for (int j = 0; j < d; ++j) {
            log_rate[j] = logadd(std::log(degrees) + 2 * std::log(inverse.col(j).stableNorm()),
                                 -2 * std::log(scale[j]));
            if constexpr (Gradient)
                scaled_inverse.col(j) *=
                    std::exp(.5 * (std::log(degrees + d) + std::log(degrees) - log_rate[j]));
        }
        value = -(degrees + 2 * d) * factor.diagonal().array().log().sum() -
                .5 * (degrees + d) * log_rate.sum();
        if constexpr (Gradient)
            derivative = inverse.transpose() * (scaled_inverse * scaled_inverse.transpose() -
                                                (degrees + 2 * d) * Mat::Identity(d, d));
    }
    if (observed) {
        // The final columns contain measured deviations. Integrate only the
        // latent coordinates and differentiate via their expected scatter.
        const int k = d - observed, n = natural.rows();
        const Mat Q = precision(factor);
        const auto z = natural.rightCols(observed);
        Mat means, scatter;
        if constexpr (Gradient) {
            means = natural;
            scatter = Mat::Zero(d, d);
        }
        value -= n * factor.diagonal().array().log().sum() +
                 .5 * (z * Q.bottomRightCorner(observed, observed)).cwiseProduct(z).sum();
        for (int g = 0; g < n; ++g) {
            Mat L = cholesky(Q.topLeftCorner(k, k) + curvature[g].topLeftCorner(k, k));
            Vec h = natural.row(g).head(k).transpose() - Q.topRightCorner(k, observed) * z.row(g).transpose();
            Vec u = L.triangularView<Eigen::Lower>().solve(h);
            value += .5 * u.squaredNorm() - L.diagonal().array().log().sum();
            if constexpr (Gradient) {
                means.row(g).head(k) = L.transpose().triangularView<Eigen::Upper>().solve(u).transpose();
                scatter.topLeftCorner(k, k) += precision(L);
            }
        }
        if constexpr (Gradient) {
            scatter.noalias() += means.transpose() * means;
            derivative += Q * (scatter * Q - n * Mat::Identity(d, d)) * factor;
        }
    } else for (int g = 0; g < natural.rows(); ++g) {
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
    if (!conjugate()) {
        if constexpr (Gradient) add_gradient(packed, factor, values, derivative, gradient);
        return {value, std::move(gradient)};
    }
    value += d * std::log(2.) + (d + 1) * packed.head(d).sum();
    Mat product;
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

template std::pair<double, Vec> Covariance::reference<true>(const Vec &, const Mat &, const std::vector<Mat> &, int, Mat*) const;
template std::pair<double, Vec> Covariance::reference<false>(const Vec &, const Mat &, const std::vector<Mat> &, int, Mat*) const;

} // namespace byom
