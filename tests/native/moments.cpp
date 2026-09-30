#include <byom/moments.hpp>
#include <iostream>

using namespace byom;

static void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
static void close(double actual, double expected, double tolerance = 2e-12) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > tolerance * std::max(1.0, std::abs(expected)))
        throw std::runtime_error("Gaussian moment differs from independent integral");
}

int main() {
    // Independent integration over two standard normals. The Jacobi matrix
    // constructs a 64-node Gauss-Hermite rule without using moment formulas.
    Mat jacobi = Mat::Zero(64, 64);
    for (int i = 1; i < 64; ++i)
        jacobi(i, i - 1) = jacobi(i - 1, i) = std::sqrt(double(i));
    Eigen::SelfAdjointEigenSolver<Mat> eigen(jacobi);
    Vec nodes = eigen.eigenvalues(), weights = eigen.eigenvectors().row(0).array().square();
    Vec mean(2);
    mean << 0.3, -0.6;
    Mat covariance(2, 2);
    for (double cross : {-0.42, 0.42}) {
        covariance << 0.7, cross, cross, 1.3;
        Mat lower = cholesky(covariance);
        for (Link first : {Link::Identity, Link::Exp, Link::Probit})
            for (Link second : {Link::Identity, Link::Exp, Link::Probit}) {
                std::vector<LinkTransform> links{{first, -0.4, 1.3}, {second, 0.7, -0.8}};
                Vec integrated_mean = Vec::Zero(2);
                Mat integrated_second = Mat::Zero(2, 2);
                for (int i = 0; i < 64; ++i)
                    for (int j = 0; j < 64; ++j) {
                        Vec z(2);
                        z << nodes[i], nodes[j];
                        Vec value = mean + lower * z;
                        for (int k = 0; k < 2; ++k)
                            value[k] = links[k].apply(value[k]);
                        integrated_mean += weights[i] * weights[j] * value;
                        integrated_second += weights[i] * weights[j] * value * value.transpose();
                    }
                Mat integrated_covariance =
                    integrated_second - integrated_mean * integrated_mean.transpose();
                for (int i = 0; i < 2; ++i) {
                    auto moment = gaussian_mean(mean[i], covariance(i, i), links[i]);
                    close(moment.value(), integrated_mean[i]);
                    close(moment.log_abs, std::log(std::abs(integrated_mean[i])));
                    for (int j = 0; j < 2; ++j)
                        close(gaussian_covariance(mean[i], covariance(i, i), links[i], mean[j],
                                                  covariance(j, j), links[j], covariance(i, j))
                                  .value(),
                              integrated_covariance(i, j));
                }
            }
    }

    // Shared, perfectly anticorrelated latent effects and exact constants.
    close(gaussian_covariance(0, 1, {Link::Probit}, 0, 1, {Link::Probit}, 1).value(), 1.0 / 12);
    close(gaussian_covariance(0, 1, {Link::Probit}, 0, 1, {Link::Probit}, -1).value(), -1.0 / 12);
    close(gaussian_mean(1000, 0, {Link::Exp, 3, 0}).value(), 3);
    close(gaussian_mean(-1000, 0, {Link::Probit, -2, 4}).value(), -2);
    close(
        gaussian_covariance(1000, 0, {Link::Exp, 3, 0}, -1000, 0, {Link::Probit, -2, 4}, 0).value(),
        0);
    check(LinkTransform{Link::Exp, 3, 0}.apply(1000) == 3,
          "zero-scale mapping must avoid 0 * infinity");

    // Signed logarithms retain usable magnitudes after raw moments overflow.
    auto tail = gaussian_mean(0, 2000, {Link::Exp});
    check(std::isinf(tail.value()) && tail.sign == 1 && tail.log_abs == 1000,
          "overflow must preserve signed log mean");
    auto scaled_tail = gaussian_mean(0, 2000, {Link::Exp, 0, 1e-200});
    close(scaled_tail.log_abs, 1000 + std::log(1e-200));
    check(std::isfinite(scaled_tail.value()), "log scaling failed");
    close(gaussian_covariance(0, 2000, {Link::Exp}, 0, 2000, {Link::Exp}, 0).value(), 0);
    auto negative_tail = gaussian_mean(0, 2000, {Link::Exp, 0, -1});
    check(std::isinf(negative_tail.value()) && negative_tail.sign == -1 &&
              negative_tail.log_abs == 1000,
          "negative overflow must preserve signed log magnitude");
    auto weighted = gaussian_covariance(400, 1, {Link::Exp, 0, -1}, 400, 1, {Link::Exp}, 1);
    check(weighted.sign == -1 && std::isinf(weighted.value()) && std::isfinite(weighted.log_abs),
          "scalar covariance lost signed overflow metadata");
    // Each weight exp(-400) is representable; apply both before materializing.
    weighted.log_abs -= 800;
    close(weighted.value(), -std::exp(1.0) * std::expm1(1.0));
    close(gaussian_mean(1e-12, 0, {Link::Exp, -1, 1}).log_abs, std::log(std::expm1(1e-12)));
    auto cancellation = gaussian_mean(40, 0, {Link::Probit, 1, -1});
    close(cancellation.log_abs, -804.608442013753788, 2e-14);
    check(cancellation.value() == 0 && cancellation.sign == 1, "probit log-tail lost");

    // E[exp(X)] overflows and both probit CDFs round to one, but covariance
    // remains ordinary-sized. Reference: R's log-tail pnorm.
    close(gaussian_covariance(800, 1, {Link::Exp}, 40 * std::sqrt(2.0), 1, {Link::Probit}, .2)
              .value(),
          0.016376719013781019);
    close(gaussian_covariance(800, 1, {Link::Exp}, -40 * std::sqrt(2.0), 1, {Link::Probit}, .2)
              .value(),
          4.657259894178166);
    close(gaussian_covariance(0, 1e16, {Link::Probit}, 0, 1e16, {Link::Probit}, -1e16).value(),
          -std::atan2(1e16, std::sqrt(2e16 + 1)) / (2 * pi), 2e-15);
    close(gaussian_covariance(0, 1e-20, {Link::Exp}, 0, 1e-20, {Link::Exp}, 1e-20).value() / 1e-20,
          1, 1e-13);
    close(gaussian_covariance(0, 1e-20, {Link::Exp}, 0, 1e-20, {Link::Probit}, 1e-20).value() /
              (1e-20 / std::sqrt(2 * pi)),
          1, 1e-13);
    std::cout << "native transformed Gaussian moments passed\n";
}
