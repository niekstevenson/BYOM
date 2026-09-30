#pragma once
#include <byom/core.hpp>
#include <array>

namespace benchmark {
using byom::Mat;
using byom::Vec;

// Navarro & Fuss (2009) Wiener series with analytic Gaussian drift variability.
// Numerically matches the sz=st=0 path of hddm-wfpt 0.1.7 pdf.pxi.
// Provenance and distribution license: see HDDM_LICENSE.txt in this directory.
inline double wiener_density(double signed_rt, double v, double sv, double a,
                             double z, double t0, double error) {
    if (signed_rt > 0) { v = -v; z = 1 - z; }
    double time = std::abs(signed_rt) - t0;
    if (!(time > 0)) return 0;
    double tt = time / (a * a);
    if (!(tt > 0) || !std::isfinite(tt)) return 0;
    double kl = 1 / (byom::pi * std::sqrt(tt));
    if (byom::pi * tt * error < 1)
        kl = std::max(kl, std::sqrt(-2 * std::log(byom::pi * tt * error) / (byom::pi * byom::pi * tt)));
    double ks = 2;
    if (2 * std::sqrt(2 * byom::pi * tt) * error < 1)
        ks = std::max(std::sqrt(tt) + 1, 2 + std::sqrt(-2 * tt * std::log(2 * std::sqrt(2 * byom::pi * tt) * error)));
    double density = 0;
    if (ks < kl) {
        int kappa = static_cast<int>(std::ceil(ks));
        int lower = static_cast<int>(-std::floor((kappa - 1) / 2.0));
        int upper = static_cast<int>(std::ceil((kappa - 1) / 2.0));
        for (int k = lower; k <= upper; ++k) {
            double displacement = z + 2 * k;
            density += displacement * std::exp(-displacement * displacement / 2 / tt);
        }
        density /= std::sqrt(2 * byom::pi * std::pow(tt, 3));
    } else {
        int kappa = static_cast<int>(std::ceil(kl));
        for (int k = 1; k <= kappa; ++k)
            density += k * std::exp(-double(k) * k * byom::pi * byom::pi * tt / 2) * std::sin(k * byom::pi * z);
        density *= byom::pi;
    }
    double exponent = (std::pow(a * z * sv, 2) - 2 * a * v * z - v * v * time) / (2 * sv * sv * time + 2);
    return std::exp(std::log(density) + exponent) / std::sqrt(sv * sv * time + 1) / (a * a);
}

struct DDM {
    std::array<Vec, 2> rt;
    double error = 1e-6;
    Vec operator()(const Mat& rows) const {
        constexpr double floor = -23.025850929940457;
        Vec result = Vec::Zero(rows.rows());
        for (int n = 0; n < rows.rows(); ++n) {
            std::array<std::array<double, 5>, 2> native;
            bool finite = true;
            for (int c = 0; c < 2; ++c) {
                double sign = 2 * c - 1;
                native[c] = {std::exp(rows(n, 0) + sign * rows(n, 1)),
                             std::exp(rows(n, 2) + sign * rows(n, 3)),
                             std::exp(rows(n, 4) + sign * rows(n, 5)),
                             0.5 * std::erfc(-rows(n, 6) / std::sqrt(2.0)),
                             std::exp(rows(n, 7))};
                for (double value : native[c]) finite = finite && std::isfinite(value);
            }
            for (int c = 0; c < 2; ++c) {
                auto [v, a, t0, z, sv] = native[c];
                bool valid = finite && v > 0 && a > 0 && t0 >= 0 && t0 < rt[c].cwiseAbs().minCoeff()
                                    && z > 0 && z < 1 && sv > 0;
                if (!valid) { result[n] += rt[c].size() * floor; continue; }
                for (int trial = 0; trial < rt[c].size(); ++trial) {
                    double logp = std::log(wiener_density(rt[c][trial], v, sv, a, z, t0, error));
                    result[n] += std::isfinite(logp) ? std::max(logp, floor) : floor;
                }
            }
            if (!std::isfinite(result[n])) result[n] = (rt[0].size() + rt[1].size()) * floor;
        }
        return result;
    }
};

inline double log_normal_cdf(double x) {
    if (std::isnan(x)) return x;
    if (x == -std::numeric_limits<double>::infinity()) return x;
    if (x > 0) return std::log1p(-0.5 * std::erfc(x / std::sqrt(2.0)));
    if (x >= -10) return std::log(0.5 * std::erfc(-x / std::sqrt(2.0)));
    // Alternating Mills-ratio expansion. Stop before terms grow; at x=-10
    // the least term is below double precision, and tails only get easier.
    double inv_square = 1 / (x * x), term = 1, sum = 1;
    for (int k = 1;; ++k) {
        double next = term * -(2 * k - 1) * inv_square;
        if (std::abs(next) >= std::abs(term)) break;
        double updated = sum + next;
        if (updated == sum) break;
        sum = updated; term = next;
    }
    return -0.5 * x * x - 0.5 * std::log(2 * byom::pi) - std::log(-x) + std::log(sum);
}
inline double log_add(double a, double b) {
    if (a == byom::neg_inf) return b;
    if (b == byom::neg_inf) return a;
    return std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
}
struct LNR {
    Vec rt, multiplicity;
    byom::IVec winner;
    std::array<Mat, 2> design;
    Vec operator()(const Mat& rows) const {
        Vec result = Vec::Zero(rows.rows());
        double contaminant = std::log(.01) - std::log(1.5 - .25) - std::log(2.0);
        for (int n = 0; n < rows.rows(); ++n) {
            if (!rows.row(n).allFinite()) { result[n] = byom::neg_inf; continue; }
            for (int trial = 0; trial < rt.size(); ++trial) {
                double logp = 0;
                bool valid = true;
                for (int accumulator = 0; accumulator < 2; ++accumulator) {
                    double location = rows.row(n).head(7).dot(design[accumulator].row(trial).head(7));
                    double log_scale = rows.row(n).segment(7, 3).dot(design[accumulator].row(trial).segment(7, 3));
                    double log_shift = rows.row(n).segment(10, 3).dot(design[accumulator].row(trial).segment(10, 3));
                    double scale = std::exp(log_scale), shift = std::exp(log_shift);
                    valid = valid && std::isfinite(location) && std::isfinite(scale) && scale > 0
                                  && std::isfinite(shift) && shift >= .05;
                    double term;
                    if (rt[trial] > shift) {
                        double log_time = std::log(rt[trial] - shift);
                        double z = (log_time - location) / scale;
                        term = winner[trial] == accumulator
                            ? -log_time - log_scale - 0.5 * std::log(2 * byom::pi) - 0.5 * z * z
                            : log_normal_cdf(-z);
                    } else term = winner[trial] == accumulator ? byom::neg_inf : 0;
                    logp += std::isfinite(term) ? term : byom::neg_inf;
                }
                if (!valid) { result[n] = byom::neg_inf; break; }
                double contamination = rt[trial] >= .25 && rt[trial] <= 1.5 ? contaminant : byom::neg_inf;
                result[n] += multiplicity[trial] * log_add(std::log1p(-.01) + logp, contamination);
            }
        }
        return result;
    }
};
} // namespace benchmark
