#include <byom/moments.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>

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
    auto integrand = [&](double theta) { return std::exp(exponent(sign * theta) - peak); };
    const double integral = Quadrature::integrate(integrand, 0, std::abs(angle), 20, 1e-12);
    return {peak + std::log(integral) - log_two_pi, sign};
}

SignedLogValue pair_covariance(double mean1, double variance1, Link first,
                               double mean2, double variance2, Link second, double c) {
    if (c == 0) return {};
    if (first > second) {
        std::swap(mean1, mean2); std::swap(variance1, variance2); std::swap(first, second);
    }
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
        case Link::Probit: linked_mean = {log_normal_cdf(mean / std::sqrt(1 + variance)), 1}; break;
        case Link::Logit: break;
    }
    return transform.link == Link::Probit && transform.scale != 0
            && transform.offset == -transform.scale
        ? affine_mean({log_normal_cdf(-mean / std::sqrt(1 + variance)), 1}, {Link::Probit, 0, transform.offset})
        : affine_mean(linked_mean, transform);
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
