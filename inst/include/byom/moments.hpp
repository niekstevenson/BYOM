#pragma once
#include "mapping.hpp"

namespace byom {

struct SignedLogValue {
    double log_abs = neg_inf;
    int sign = 0;
    double value() const { return sign == 0 ? 0.0 : sign * std::exp(log_abs); }
};

// Trusted scalar primitives: the caller supplies finite Gaussian parameters,
// nonnegative variances, a valid covariance and validated links.
// Signed-log results retain tails and permit weighting before materializing an
// overflowing value. Probit pairs and logit moments use deterministic quadrature.
SignedLogValue gaussian_mean(double mean, double variance, const LinkTransform& transform);
SignedLogValue gaussian_covariance(double mean1, double variance1, const LinkTransform& transform1,
                                   double mean2, double variance2, const LinkTransform& transform2,
                                   double covariance);

} // namespace byom
