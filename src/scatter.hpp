#pragma once
#include <byom/core.hpp>
#include <Eigen/QR>
#include <cmath>

namespace byom::detail {
inline double hw_inverse_auxiliary(RNG& rng, int d, double df, double scale, double precision) {
    const double rate = df * precision + 1 / (scale * scale);
    return gamma(rng, .5 * (df + d), 1 / rate);
}

inline Mat gram_factor(const Mat &rows) {
    const double magnitude = rows.cwiseAbs().maxCoeff();
    const int d = rows.cols();
    Eigen::HouseholderQR<Mat> qr(rows / magnitude);
    Mat upper = qr.matrixQR().topRows(d).template triangularView<Eigen::Upper>();
    for (int j = 0; j < d; ++j) {
        if (upper(j, j) < 0)
            upper.row(j) *= -1;
    }
    return upper.transpose() * magnitude;
}
// Square-root prefixes contain updated levels; suffixes retain untouched levels.
// Splitting the diagonal prior keeps both factors nonsingular and avoids downdates.
inline void add_outer_product(Mat &lower, Vec value) {
    for (int j = 0; j < lower.cols(); ++j) {
        const double radius = std::hypot(lower(j, j), value[j]),
                     cosine = lower(j, j) / radius, sine = value[j] / radius;
        lower(j, j) = radius;
        for (int i = j + 1; i < lower.rows(); ++i) {
            const double previous = lower(i, j);
            lower(i, j) = cosine * previous + sine * value[i];
            value[i] = cosine * value[i] - sine * previous;
        }
    }
}
struct ScatterScan {
    Mat prefix;
    std::vector<Mat> suffix;
    ScatterScan(const Mat &effects, const Vec &auxiliary, double degrees)
        : prefix(Mat::Zero(effects.cols(), effects.cols())), suffix(effects.rows() + 1) {
        prefix.diagonal() = (degrees / auxiliary.array()).sqrt().matrix();
        suffix.back() = prefix;
        for (int g = effects.rows() - 1; g >= 0; --g) {
            suffix[g] = suffix[g + 1];
            add_outer_product(suffix[g], effects.row(g).transpose());
        }
    }
    Mat factor(int level, int count = 1) const {
        const int d = prefix.rows();
        Mat rows(2 * d, d);
        rows.topRows(d) = prefix.transpose();
        rows.bottomRows(d) = suffix[level + count].transpose();
        return gram_factor(rows);
    }
    void advance(const Vec &value) { add_outer_product(prefix, value); }
};
} // namespace byom::detail
