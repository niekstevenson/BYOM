#include "local_hmc.hpp"
#include <array>

namespace byom {
namespace {
constexpr int grid = 9;
constexpr double quantiles[grid] = {.002, .03, .12, .29, .5, .71, .88, .97, .998};

int cell(const Vec& knots, double value) {
    return std::clamp(int(std::upper_bound(knots.data(), knots.data() + knots.size(), value) - knots.data()) -
                          1,
                      0, int(knots.size()) - 2);
}
double fraction(const Vec& knots, int i, double value) {
    return std::clamp((value - knots[i]) / (knots[i + 1] - knots[i]), 0., 1.);
}
double median(Vec x) {
    const auto mid = x.data() + x.size() / 2;
    std::nth_element(x.data(), mid, x.data() + x.size());
    return *mid;
}
Mat roughness() {
    Mat penalty = 1e-5 * Mat::Identity(grid * grid, grid * grid);
    for (int a = 0; a < grid; ++a)
        for (int b = 0; b < grid; ++b)
            for (int step : {1, grid}) {
                if ((step == 1 ? a : b) + 2 >= grid)
                    continue;
                const int i = a + grid * b;
                Vec row = Vec::Zero(grid * grid);
                row[i] = row[i + 2 * step] = 1;
                row[i + step] = -2;
                penalty.noalias() += row * row.transpose();
            }
    return penalty;
}
} // namespace

Vec ResidualForce::gradient(const Vec& z) const {
    Vec g = Vec::Zero(z.size());
    for (const auto& patch : patches) {
        const int i = patch.first, j = patch.second;
        const auto& a = knots[i];
        const auto& b = knots[j];
        const auto& v = patch.value;
        const int ix = cell(a, z[i]), iy = cell(b, z[j]);
        const double f = fraction(a, ix, z[i]), s = fraction(b, iy, z[j]);
        if (z[i] > a[0] && z[i] < a[a.size() - 1])
            g[i] += ((1 - s) * (v(ix + 1, iy) - v(ix, iy)) + s * (v(ix + 1, iy + 1) - v(ix, iy + 1))) /
                    (a[ix + 1] - a[ix]);
        if (z[j] > b[0] && z[j] < b[b.size() - 1])
            g[j] += ((1 - f) * (v(ix, iy + 1) - v(ix, iy)) + f * (v(ix + 1, iy + 1) - v(ix + 1, iy))) /
                    (b[iy + 1] - b[iy]);
    }
    return g;
}

ResidualForce fit_residual_force(const Mat& x, const Vec& center, Vec y) {
    const int n = x.rows(), d = x.cols(), p = d + std::min(d, 4);
    ResidualForce out;
    out.center = center;
    y.array() -= median(y);
    const double mad = 1.4826 * median(y.cwiseAbs()) + 1e-8;
    const Vec weight = (1 + (y.array() / (3 * mad)).square()).sqrt().inverse();
    Vec bounded = (y.array() / (mad + y.array().abs())).matrix();
    bounded.array() -= bounded.mean();
    const Mat covariance = x.transpose() * x / n;
    const Mat L =
        cholesky(covariance + 1e-9 * covariance.diagonal().cwiseMax(1e-8).asDiagonal().toDenseMatrix());
    const Mat inv = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    Mat z = x * inv.transpose();
    const Mat curvature = z.transpose() * bounded.asDiagonal() * z / n;
    const Vec tilt = z.transpose() * bounded / n;
    Eigen::SelfAdjointEigenSolver<Mat> eig(symmetric(curvature * curvature + tilt * tilt.transpose()));
    out.axes.resize(p, d);
    out.axes.topRows(d) = covariance.diagonal().array().max(1e-12).rsqrt().matrix().asDiagonal();
    out.axes.bottomRows(p - d) = eig.eigenvectors().rightCols(p - d).transpose() * inv;
    z = x * out.axes.transpose();
    Eigen::MatrixXi bin(n, p), nearest(n, p);
    Mat blend(n, p);
    for (int j = 0; j < p; ++j) {
        Vec sorted = z.col(j);
        std::sort(sorted.data(), sorted.data() + n);
        auto& knots = out.knots.emplace_back(grid);
        for (int k = 0; k < grid; ++k) {
            knots[k] = sorted[int(quantiles[k] * (n - 1))];
            if (k)
                knots[k] = std::max(knots[k], knots[k - 1] + 1e-8);
        }
        for (int t = 0; t < n; ++t) {
            bin(t, j) = cell(knots, z(t, j));
            blend(t, j) = fraction(knots, bin(t, j), z(t, j));
            nearest(t, j) = bin(t, j) + (blend(t, j) > .5);
        }
    }
    static const Mat penalty = roughness();
    for (int pass = 0; pass < 8; ++pass) {
        double best = -1;
        int i = 0, j = 1;
        for (int a = 0; a < p; ++a)
            for (int b = a + 1; b < p; ++b) {
                std::array<double, grid * grid> count{}, sum{};
                for (int t = 0; t < n; ++t) {
                    const int k = nearest(t, a) + grid * nearest(t, b);
                    count[k] += weight[t];
                    sum[k] += weight[t] * y[t];
                }
                double gain = 0;
                for (int k = 0; k < grid * grid; ++k)
                    gain += sum[k] * sum[k] / (count[k] + n / (4. * grid * grid));
                if (gain > best) {
                    best = gain;
                    i = a;
                    j = b;
                }
            }
        Mat gram = penalty * (std::sqrt(n) / (grid * grid));
        Vec rhs = Vec::Zero(grid * grid);
        auto basis = [&](int t) {
            const int k = bin(t, i) + grid * bin(t, j);
            const double a = blend(t, i), b = blend(t, j);
            return std::pair{std::array<int, 4>{k, k + 1, k + grid, k + grid + 1},
                             std::array<double, 4>{(1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b}};
        };
        for (int t = 0; t < n; ++t) {
            auto [index, w] = basis(t);
            for (int a = 0; a < 4; ++a) {
                const double coeff = weight[t] * w[a];
                rhs[index[a]] += coeff * y[t];
                for (int b = 0; b < 4; ++b)
                    gram(index[a], index[b]) += coeff * w[b];
            }
        }
        const Vec coef = gram.llt().solve(rhs);
        out.patches.push_back({i, j, Eigen::Map<const Mat>(coef.data(), grid, grid)});
        for (int t = 0; t < n; ++t) {
            auto [index, w] = basis(t);
            for (int a = 0; a < 4; ++a)
                y[t] -= w[a] * coef[index[a]];
        }
    }
    return out;
}
} // namespace byom
