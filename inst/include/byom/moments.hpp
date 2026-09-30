#pragma once
#include "mapping.hpp"

namespace byom {

struct SignedLogValue {
    double log_abs = neg_inf;
    int sign = 0;
    double value() const { return sign == 0 ? 0.0 : sign * std::exp(log_abs); }
};

// Trusted scalar primitives: the caller supplies finite Gaussian parameters,
// nonnegative variances, a valid covariance and validated identity/exp/probit
// links. Model/query boundaries check these once, not for every moment pair.
// Signed-log results retain tails and permit weighting before materializing an
// overflowing value. Probit pairs evaluate the bivariate normal identity by
// deterministic quadrature; no participant simulation is used.
SignedLogValue gaussian_mean(double mean, double variance, const LinkTransform& transform);
SignedLogValue gaussian_covariance(double mean1, double variance1, const LinkTransform& transform1,
                                   double mean2, double variance2, const LinkTransform& transform2,
                                   double covariance);

} // namespace byom
