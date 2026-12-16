#include <byom/moments.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/tools/minima.hpp>

namespace byom {
namespace {
constexpr double log_two_pi = 1.83787706640934548356;
constexpr double root_two = 1.41421356237309504880;
using Quadrature = boost::math::quadrature::gauss_kronrod<double, 31>;

SignedLogValue signed_log(double value) {
    return value == 0 ? SignedLogValue{} : SignedLogValue{std::log(std::abs(value)), value > 0 ? 1 : -1};
}

double log_one_minus_exp(double x) {
    return x < -0.69314718055994530942 ? std::log1p(-std::exp(x)) : std::log(-std::expm1(x));
}

SignedLogValue affine_mean(SignedLogValue mean, const LinkTransform& transform) {
    if (transform.scale == 0 || mean.sign == 0) return signed_log(transform.offset);
    mean.log_abs += std::log(std::abs(transform.scale));
    if (transform.scale < 0) mean.sign = -mean.sign;
    SignedLogValue offset = signed_log(transform.offset);
    if (offset.sign == 0) return mean;
    if (offset.log_abs > mean.log_abs) std::swap(offset, mean);
    const double difference = offset.log_abs - mean.log_abs;
    if (offset.sign == mean.sign) mean.log_abs += std::log1p(std::exp(difference));
    else if (difference == 0) return {};
    else mean.log_abs += log_one_minus_exp(difference);
    return mean;
}

// log(Phi(-x)): use erfc until its tail becomes small, then the decreasing
// terms of the normal-tail asymptotic series. This is special-function
// evaluation, not an approximation to the Gaussian moment identity.
double log_normal_survival(double x) {
    if (x < 26) return std::log(0.5 * std::erfc(x / root_two));
    const double inverse_square = (1 / x) / x;
    double sum = 1, term = 1;
    for (int k = 1; k <= 32; ++k) {
        term *= -(2 * k - 1) * inverse_square;
        sum += term;
        if (std::abs(term) <= std::numeric_limits<double>::epsilon() * sum) break;
    }
    return -(0.5 * x) * x - std::log(x) - 0.5 * log_two_pi + std::log(sum);
}

double log_normal_cdf(double x) {
    return x <= 0 ? log_normal_survival(-x)
                  : std::log1p(-0.5 * std::erfc(x / root_two));
}

// log |Phi(a + delta) - Phi(a)| without subtracting rounded-to-one CDFs.
double log_normal_interval(double a, double delta) {
    const double width = std::abs(delta);
    if (width == 0) return neg_inf;
    if (width * (1 + std::abs(a)) < 0.01) {
        // Integrating on [0,1] also retains intervals whose endpoints round to
        // the same double. The rescaled integrand varies by at most about 1%.
        auto density_ratio = [=](double t) {
            const double shift = delta * t;
            return std::exp(-a * shift - 0.5 * shift * shift);
        };
        const double integral = boost::math::quadrature::gauss<double, 15>::integrate(density_ratio, 0, 1);
        return std::log(width) - (0.5 * a) * a - 0.5 * log_two_pi + std::log(integral);
    }
    double lower = a, upper = a + delta;
    if (lower > upper) std::swap(lower, upper);
    if (lower < 0 && upper > 0)
        return std::log(0.5 * (std::erf(upper / root_two) - std::erf(lower / root_two)));
    if (upper <= 0) { const double old_lower = lower; lower = -upper; upper = -old_lower; }
    const double lower_tail = log_normal_survival(lower);
    const double upper_tail = log_normal_survival(upper);
    return lower_tail + log_one_minus_exp(upper_tail - lower_tail);
}

// Integrate the derivative d Phi_2(a,b;rho)/d rho, starting at rho=0.
// rho=sin(theta) removes the square-root endpoint singularity (Plackett,
// Biometrika 41, 1954, pp.351-360). Computing this difference directly avoids
// catastrophic cancellation in Phi_2 - Phi(a)Phi(b).
SignedLogValue probit_covariance(double a, double b, double angle) {
    if (angle == 0) return {};
    const int sign = angle > 0 ? 1 : -1;
    const double correlation = std::sin(angle);
    auto exponent = [=](double theta) {
        const double rho = std::sin(theta), cosine = std::cos(theta);
        const double minus = rho > 0 ? cosine * cosine / (1 + rho) : 1 - rho;
        const double plus = rho < 0 ? cosine * cosine / (1 - rho) : 1 + rho;
        const double difference = a - b, sum = a + b;
        const double left = difference == 0 ? 0 : (difference / minus) * difference;
        const double right = sum == 0 ? 0 : (sum / plus) * sum;
        return -0.25 * (left + right);
    };
    double peak = std::max(exponent(0), exponent(angle));
    if (a != 0 && b != 0) {
        const double aa = std::abs(a), bb = std::abs(b);
        const double critical = std::copysign(std::min(aa, bb) / std::max(aa, bb), a * b);
        if (critical * sign > 0 && std::abs(critical) < std::abs(correlation))
            peak = std::max(peak, exponent(std::asin(critical)));
    }
    if (!std::isfinite(peak)) return {};
    auto integrand = [&](double u) { return std::exp(exponent(angle * u) - peak); };
    const double integral = Quadrature::integrate(integrand, 0, 1, 20, 1e-12);
    return {peak + std::log(std::abs(angle)) + std::log(integral) - log_two_pi, sign};
}

// A shared Gauss-Hermite rule for smooth integrands under a standard normal.
const Mat& normal_rule() {
    static const Mat nodes_weights = [] {
        Mat jacobi = Mat::Zero(24, 24);
        for (int i = 1; i < jacobi.rows(); ++i) jacobi(i, i - 1) = std::sqrt(double(i));
        Eigen::SelfAdjointEigenSolver<Mat> rule(jacobi);
        Mat result(jacobi.rows(), 2);
        result.col(0) = rule.eigenvalues();
        result.col(1) = rule.eigenvectors().row(0).transpose().array().square();
        return result;
    }();
    return nodes_weights;
}

// Split around sharp transitions so wide Gaussians cannot hide the link
// between quadrature nodes. Beyond ten SDs the normal mass is below 2e-23.
template<class F>
double normal_expectation(F f, double mean, double sd, double other_mean = 0, double other_sd = 0,
                          double lower = -10, double upper = 10) {
    if (sd == 0) return f(0);
    if (sd <= 0.65 && std::abs(other_sd) <= 0.65 && lower == -10 && upper == 10) {
        const auto& rule = normal_rule();
        double result = 0;
        for (int i = 0; i < rule.rows(); ++i) result += rule(i, 1) * f(rule(i, 0));
        return result;
    }
    double knots[13] = {lower, 0, upper};
    int n = 3;
    auto split = [&](double m, double s) {
        if (std::abs(s) <= 1) return;
        for (double x : {-36., -8., 0., 8., 36.}) {
            const double z = (x - m) / s;
            if (z > lower && z < upper) knots[n++] = z;
        }
    };
    split(mean, sd);
    split(other_mean, other_sd);
    std::sort(knots, knots + n);
    auto weighted = [&](double z) { return std::exp(-0.5 * z * z) * f(z); };
    double sum = 0;
    for (int i = 1; i < n; ++i)
        if (knots[i] > knots[i - 1])
            sum += boost::math::quadrature::gauss<double, 30>::integrate(weighted, knots[i - 1], knots[i]);
    return sum / std::sqrt(2 * pi);
}

// log E[sigmoid(X) sigmoid(width - X)]. The mean, derivative and a
// shifted difference all reduce to this integral. Tilt the Gaussian
// toward the transition when it lies in a tail of the distribution.
double log_logistic_integral(double mean, double variance, double width) {
    if (mean > width / 2) mean = width - mean;
    const double sd = std::sqrt(variance);
    const double tilt = mean >= 0 ? 0 : mean <= -variance ? 1 : -mean / variance;
    const double center = tilt == 1 ? mean + variance : tilt == 0 ? mean : 0;
    auto integrand = [=](double z) {
        const double x = center + sd * z;
        const double weight = std::exp(x > 0 ? -tilt * x : (1 - tilt) * x);
        const double factor = std::isinf(width) ? 1 : logistic(width - x);
        return weight * factor / (1 + std::exp(-std::abs(x)));
    };
    return tilt * (mean + 0.5 * tilt * variance) +
        std::log(normal_expectation(integrand, center, sd, center - width, sd));
}

double log_logistic_mean(double mean, double variance) {
    if (variance == 0) return std::min(0., mean) - std::log1p(std::exp(-std::abs(mean)));
    if (mean == 0) return -std::log(2.);
    const double tail = log_logistic_integral(-std::abs(mean), variance, std::numeric_limits<double>::infinity());
    return mean > 0 ? log_one_minus_exp(tail) : tail;
}

// Absolute shift of a logistic-normal mean, without subtracting two
// nearly equal probabilities. The two endpoints are mean and mean + shift.
double log_logistic_difference(double mean, double variance, double shift) {
    const double width = std::abs(shift);
    if (variance == 0)
        return log_one_minus_exp(-width) + log_logistic_mean(mean + std::max(shift, 0.), 0)
               + log_logistic_mean(-mean - std::min(shift, 0.), 0);
    return log_one_minus_exp(-width) + log_logistic_integral(mean + std::max(shift, 0.), variance, width);
}

SignedLogValue logit_covariance(double mx, double vx, Link first, double my, double vy, double c) {
    const int sign = c > 0 ? 1 : -1;
    const double sy = std::sqrt(vy);
    // Stein's identity for X and Gaussian exponential tilting for exp(X).
    if (first == Link::Identity)
        return {std::log(std::abs(c)) + log_logistic_integral(my, vy, 0), sign};
    if (first == Link::Exp)
        return {std::fma(0.5, vx, mx) + log_logistic_difference(my, vy, c), sign};

    // Condition X on Y = my + sy Z. Center both links before integrating
    // so small covariances survive subtraction of the marginal means.
    const double slope = c / sy;
    const double residual = std::max(0., std::fma(-c / vy, c, vx));
    const double denom = std::sqrt(1 + residual);
    const double tail = log_logistic_mean(-std::abs(my), vy);
    const double y0 = std::copysign(log_one_minus_exp(tail) - tail, my);
    const double z0 = vy < std::numeric_limits<double>::epsilon() ? 0 : (y0 - my) / sy;
    const double x0 = mx + slope * z0;
    // At z0 both centered factors change sign. Their product therefore
    // has one sign throughout, even for extremely small covariances.
    auto log_product = [&](double z) {
        const double shift = slope * (z - z0);
        const double dx = first == Link::Probit
            ? log_normal_interval(x0 / denom, shift / denom)
            : log_logistic_difference(x0, residual, shift);
        return dx + log_logistic_difference(y0, 0, sy * (z - z0));
    };
    if (std::abs(my) <= 4 * (1 + sy) && std::abs(mx) <= 4 * denom) {
        auto product = [&](double z) { return std::exp(log_product(z)); };
        return {std::log(normal_expectation(product, my, sy, mx / denom, slope / denom)), sign};
    }

    // In a saturated tail the product can peak many SDs from zero. On
    // either side of its root the integrand is log-concave. Recenter the
    // Gaussian rule at each peak and keep its magnitude on the log scale.
    auto cost = [&](double z) { return 0.5 * z * z - log_product(z); };
    const double limit = std::sqrt(2 * std::min(cost(-1.), cost(1.)) + 100);
    auto side = [&](double a, double b) {
        if (a >= b) return neg_inf;
        const auto optimum = boost::math::tools::brent_find_minima(cost, a, b, 26);
        const double mode = optimum.first, peak = optimum.second;
        auto scaled = [&](double u) { return std::exp(peak - cost(mode + u) + 0.5 * u * u); };
        return std::log(normal_expectation(scaled, my + sy * mode, sy,
                                          (mx + slope * mode) / denom, slope / denom,
                                          std::max(a - mode, -10.), std::min(b - mode, 10.))) - peak;
    };
    const double left = side(-limit, std::min(z0, limit));
    const double right = side(std::max(z0, -limit), limit);
    return {std::max(left, right) + std::log1p(std::exp(-std::abs(left - right))), sign};
}

SignedLogValue pair_covariance(double mean1, double variance1, Link first,
                               double mean2, double variance2, Link second, double c) {
    if (c == 0) return {};
    if (first > second || (first == Link::Logit && second == Link::Logit && variance1 > variance2)) {
        std::swap(mean1, mean2); std::swap(variance1, variance2); std::swap(first, second);
    }
    if (second == Link::Logit) return logit_covariance(mean1, variance1, first, mean2, variance2, c);
    const int sign = c > 0 ? 1 : -1;
    const double log_c = std::log(std::abs(c));
    if (first == Link::Identity) {
        if (second == Link::Identity) return {log_c, sign};
        if (second == Link::Exp) return {log_c + std::fma(0.5, variance2, mean2), sign};
        const double denominator = std::sqrt(1 + variance2), z = mean2 / denominator;
        return {log_c - std::log(denominator) - (0.5 * z) * z - 0.5 * log_two_pi, sign};
    }
    if (first == Link::Exp) {
        const double log_exp_mean = std::fma(0.5, variance1, mean1);
        if (second == Link::Exp) {
            const double adjustment = c > 0 ? c + log_one_minus_exp(-c) : std::log(-std::expm1(c));
            return {log_exp_mean + std::fma(0.5, variance2, mean2) + adjustment, sign};
        }
        const double denominator = std::sqrt(1 + variance2);
        return {log_exp_mean + log_normal_interval(mean2 / denominator, c / denominator), sign};
    }
    // atan2(c, sqrt((1+v_i)(1+v_j)-c^2)) retains the small gap from
    // perfect correlation when adding one to a large variance rounds away.
    const double scale = std::max({1.0, variance1, variance2, std::abs(c)});
    const double vi = variance1 / scale, vj = variance2 / scale;
    const double cross = c / scale, inverse = 1 / scale, square = cross * cross;
    const double determinant = std::max(0.0, std::fma(vi, vj, -square) + std::fma(-cross, cross, square));
    const double angle = std::atan2(cross, std::sqrt(determinant + inverse * (vi + vj + inverse)));
    return probit_covariance(mean1 / std::sqrt(1 + variance1), mean2 / std::sqrt(1 + variance2), angle);
}
} // namespace

SignedLogValue gaussian_mean(double mean, double variance, const LinkTransform& transform) {
    SignedLogValue linked_mean;
    switch (transform.link) {
        case Link::Identity: linked_mean = signed_log(mean); break;
        case Link::Exp: linked_mean = {std::fma(0.5, variance, mean), 1}; break;
        case Link::Probit:
        case Link::Logit: {
            const bool complement = transform.offset == -transform.scale;
            const double m = complement ? -mean : mean;
            linked_mean = {transform.link == Link::Probit ? log_normal_cdf(m / std::sqrt(1 + variance))
                                                          : log_logistic_mean(m, variance), 1};
            if (complement) return affine_mean(linked_mean, {transform.link, 0, transform.offset});
            break;
        }
    }
    return affine_mean(linked_mean, transform);
}

SignedLogValue gaussian_covariance(double mean1, double variance1, const LinkTransform& transform1,
                                   double mean2, double variance2, const LinkTransform& transform2,
                                   double covariance) {
    if (transform1.scale == 0 || transform2.scale == 0) return {};
    SignedLogValue value = pair_covariance(mean1, variance1, transform1.link,
                                          mean2, variance2, transform2.link, covariance);
    if (value.sign != 0) {
        value.log_abs += std::log(std::abs(transform1.scale)) + std::log(std::abs(transform2.scale));
        if ((transform1.scale < 0) != (transform2.scale < 0)) value.sign = -value.sign;
    }
    return value;
}

} // namespace byom
