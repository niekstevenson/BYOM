#include "local_hmc.h"

namespace byom {
namespace {
void features(const Vec& w, Vec& f) {
    const int d = w.size();
    f[0] = 1;
    f.segment(1, d) = w;
    int l = d + 1;
    for (int i = 0; i < d; i++) {
        f[l++] = (w[i] * w[i] - 1) * std::sqrt(.5);
        f.segment(l, i) = w.head(i) * w[i];
        l += i;
    }
}

Mat positive_part(const Mat& M) {
    Eigen::SelfAdjointEigenSolver<Mat> eig(symmetric(M));
    return eig.eigenvectors() * eig.eigenvalues().cwiseMax(0).asDiagonal() * eig.eigenvectors().transpose();
}
} // namespace

// Whiten, then remove a quadratic dependence in one coordinate at a time.
// The score transforms by the transpose of the inverse Jacobian.
bool ScoreChart::fit(Mat x, Mat y) {
    const int n = x.rows(), d = x.cols();
    if ((x.rowwise() - x.colwise().mean()).squaredNorm() == 0) return false;
    auto whiten = [&](Mat& x, Mat& y, Vec& center, Mat& back) {
        center = x.colwise().mean();
        x.rowwise() -= center.transpose();
        Mat V = x.transpose() * x / n;
        V.diagonal().array() += 1e-7 * V.trace() / d;
        back = cholesky(V);
        x = back.triangularView<Eigen::Lower>().solve(x.transpose()).transpose().eval();
        y = y * back;
    };
    for (int l = 0; l < 3; l++) {
        Bend b;
        whiten(x, y, b.center, b.back);
        Mat U = Eigen::SelfAdjointEigenSolver<Mat>(y.transpose() * y).eigenvectors();
        x = x * U;
        y = y * U;
        b.back = b.back * U;
        b.forward = b.back.inverse();
        double best = (y + x).squaredNorm() / n * .93;
        Mat bx, by;
        for (int k = 0; k < d; k++) {
            Mat Z = x.array().colwise() * y.col(k).array();
            Z.col(k).setZero();
            Mat A = Z.transpose() * Z;
            A.diagonal().array() += .5 * n;
            Mat C = -Z.transpose() * (y + x);
            C.col(k).setZero();
            Eigen::SelfAdjointEigenSolver<Mat> es(A);
            Mat R = es.eigenvectors();
            Vec vals = es.eigenvalues();
            Mat D = R.transpose() * (C + C.transpose()) * R;
            for (int j = 0; j < d; j++)
                D.col(j).array() /= (vals.array() + vals[j]);
            Mat M = R * D * R.transpose();
            M.col(k).setZero();
            M.row(k).setZero();
            Mat dx = x * M;
            Mat tx = x, ty = y;
            tx.col(k).array() -= .5 * (x.array() * dx.array()).rowwise().sum();
            ty.array() += dx.array().colwise() * y.col(k).array();
            Mat copy = tx, grad = ty, L;
            Vec z;
            whiten(copy, grad, z, L);
            double score = (copy + grad).squaredNorm() / n;
            if (score < best) {
                best = score;
                b.k = k;
                b.M = M;
                bx = tx;
                by = ty;
            }
        }
        if (!b.M.size()) {
            x = (x * b.back.transpose()).rowwise() + b.center.transpose();
            y = y * b.forward;
            break;
        }
        x.swap(bx);
        y.swap(by);
        bends.push_back(std::move(b));
    }

    mu = x.colwise().mean();
    x.rowwise() -= mu.transpose();
    Mat V = x.transpose() * x / n;
    V.diagonal().array() += V.trace() * 1e-5 / d;
    Mat L = cholesky(V);
    R = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
    Mat W = x * R.transpose(), Y = y * L;
    Mat Z(n, 1 + d + d * (d + 1) / 2);
    Vec f(Z.cols());
    for (int i = 0; i < n; i++) {
        features(W.row(i), f);
        Z.row(i) = f.transpose();
    }
    Mat A = Z.transpose() * Z;
    A.diagonal().segment(1, d).array() += n * .006;
    A.diagonal().tail(Z.cols() - 1 - d).array() += n * .20;
    B = (A.ldlt().solve(Z.transpose() * Y)).transpose();
    if (!B.allFinite()) return false;
    Mat P = positive_part(-B.middleCols(1, d));
    Y.rowwise() -= Y.colwise().mean().eval();
    P += .15 * positive_part(Y.transpose() * Y / n - P);
    H = R.transpose() * P * R;
    g = R.transpose() * B.col(0);
    B.col(0).setZero();
    B.middleCols(1, d) += P;
    prepare();
    return H.allFinite() && g.allFinite();
}

// The inverse map and its Jacobian at the chart centre are fixed.
void ScoreChart::prepare() {
    origin = mu;
    jacobian.setIdentity(mu.size(), mu.size());
    for (auto it = bends.rbegin(); it != bends.rend(); ++it) {
        const auto& b = *it;
        Vec grad = b.M * origin;
        jacobian.row(b.k) += (grad.transpose() * jacobian).eval();
        jacobian = b.back * jacobian;
        origin[b.k] += .5 * origin.dot(grad);
        origin = b.center + b.back * origin;
    }
}

// The shear and its inverse have constant Jacobian. Each kick is a translation
// in momentum, so the fitted force need not be an exact log-density gradient.
const Vec& ScoreProposal::propose(const ScoreChart& chart, const Vec& cur, const Vec& mean,
                                  const Mat& P, RNG& rng, double T, double& ratio) {
    const int d = cur.size();
    const auto& bends = chart.bends;
    start = cur;
    for (const auto& b : bends) {
        start -= b.center;
        tmp.noalias() = b.forward * start;
        start.swap(tmp);
        tmp.noalias() = b.M * start;
        start[b.k] -= .5 * start.dot(tmp);
    }
    chol.compute(chart.H + chart.jacobian.transpose() * P * chart.jacobian);
    auto U = chol.matrixU();
    tmp = chart.origin - mean;
    a.noalias() = P * tmp;
    offset.noalias() = chart.jacobian.transpose() * a;
    offset = chart.g - offset;
    chol.matrixL().solveInPlace(offset);
    z = U * (start - chart.mu) - offset;
    p.resize(d);
    for (int i = 0; i < d; ++i) p[i] = normal(rng);
    constexpr int steps = 6;
    double dt = T * (.55 + .9 * uniform(rng)) / steps, cs = cos(dt), sn = sin(dt);
    ratio = .5 * p.squaredNorm();
    slope.resize(d, bends.size());
    feat.resize(chart.B.cols());
    // Apply the same momentum bound on both sides of every kick for reversibility.
    constexpr double limit = 2000;
    for (int j = 0; j <= steps; j++) {
        if (!(p.squaredNorm() <= limit)) {
            ratio = -INFINITY;
            return cur;
        }
        delta = z + offset;
        U.solveInPlace(delta);
        x = chart.mu + delta;
        for (int i = int(bends.size()) - 1; i >= 0; i--) {
            auto& b = bends[i];
            slope.col(i).noalias() = b.M * x;
            x[b.k] += .5 * x.dot(slope.col(i));
            tmp.noalias() = b.back * x;
            x = b.center + tmp;
        }
        tmp = x - mean;
        a.noalias() = P * tmp;
        for (int i = 0; i < int(bends.size()); i++) {
            auto& b = bends[i];
            tmp.noalias() = b.back.transpose() * a;
            a = tmp + slope.col(i) * tmp[b.k];
        }
        y.noalias() = chart.R * delta;
        features(y, feat);
        force.noalias() = chart.B * feat;
        tmp.noalias() = chart.R.transpose() * force;
        a = chart.g + tmp - a;
        a.noalias() -= chart.H * delta;
        chol.matrixL().solveInPlace(a);
        p += (dt * (j == 0 || j == steps ? .5 : 1)) * (z + a);
        if (!(p.squaredNorm() <= limit)) {
            ratio = -INFINITY;
            return cur;
        }
        if (j != steps) {
            tmp = cs * z + sn * p;
            p = cs * p - sn * z;
            z.swap(tmp);
        }
    }
    if (!x.allFinite()) {
        ratio = -INFINITY;
        return cur;
    }
    tmp = .5 * (x + cur) - mean;
    a.noalias() = P * tmp;
    ratio -= .5 * p.squaredNorm() + (x - cur).dot(a);
    return x;
}
} // namespace byom
