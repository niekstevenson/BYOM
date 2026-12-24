#include "exploration.h"

namespace byom {
namespace {
using Direction = GradientTransport::Direction;

struct Panel {
    Mat mu;
    std::vector<Mat> S, P, b;
    int C, N;
    Panel(const GaussianBlock& block, const MapTraining& bank, const std::vector<int>& indices) {
        C = bank.states.front()->fixed.rows();
        N = indices.size() * C;
        mu.resize(N, block.d);
        for (int j : indices) {
            const auto& x = *bank.states[j];
            for (int c = 0; c < C; c++) {
                mu.row(S.size()) = block.location(x, c);
                Mat L = block.root(x, c);
                S.emplace_back(L * L.transpose());
                P.emplace_back(precision(L));
                b.emplace_back(block.effects(x, c));
            }
        }
    }
};

// Find a coordinate where population and average level positions move
// together, and regress away its score using the other coordinates.
void fit_curve(GradientTransport& fit, const Panel& p, const std::vector<Mat>& g) {
    const int d = p.mu.cols(), N = p.N, F = g.size();
    double width = 0;
    Mat precision = Mat::Zero(d, d), avg = p.mu;
    for (int i = 0; i < N; i++) {
        precision += p.P[i] / N;
        avg.row(i) += p.b[i].rowwise().mean().transpose();
    }
    avg.rowwise() -= avg.colwise().mean().eval();
    Mat mu = p.mu.rowwise() - p.mu.colwise().mean();
    double best = 0;
    for (int j = 0; j < d; j++) {
        double a = mu.col(j).squaredNorm(), b = avg.col(j).squaredNorm();
        if (!(a * b > 0)) continue;
        double overlap = std::pow(mu.col(j).dot(avg.col(j)), 2) / (a * b);
        Mat x(N, F);
        for (int i = 0; i < N; i++)
            x.row(i) = p.b[i].row(j).array() + p.mu(i, j);
        Vec anchor = x.colwise().mean().transpose();
        x.rowwise() -= anchor.transpose();
        for (double k : {0., 1., -1.}) {
            Mat T(d, F);
            double loss = fit.precision(j, j);
            for (int f = 0; f < F; f++) {
                Mat A = g[f];
                Vec y = A.col(j);
                A.col(j).setZero();
                A.array().colwise() *= (k * x.col(f).array()).exp();
                Mat H = A.transpose() * A / N + .1 * precision;
                H.diagonal().array() += .01;
                T.col(f) = -H.ldlt().solve(A.transpose() * y / N);
                T(j, f) = 0;
                loss += (A * T.col(f) + y).squaredNorm() / N;
            }
            const double score = overlap * std::sqrt(std::min(a, b) / (N * loss));
            if (score > best) {
                best = score;
                fit.pivot = j;
                fit.curvature = k;
                fit.center = anchor;
                fit.slope = T;
                width = 1. / std::sqrt(loss);
            }
        }
    }

    if (fit.pivot < 0) return;
    Mat shift = Mat::Zero(d, d + 1), scale = shift;
    shift(fit.pivot, 0) = width;
    scale(fit.pivot, fit.pivot + 1) = .3;
    fit.directions.push_back({shift, 0, 0, 0, true});
    fit.directions.push_back({scale, 0, 0, 0, true});
}

struct Move {
    Vec shift;
    Mat effects, covariance;
    double ratio = neg_inf;
};

// Cayley(-z) is the inverse of Cayley(z). The Gaussian residual Jacobian
// cancels its density change. On symmetric covariance matrices the
// congruence Jacobian is |det(T)|^(d+1), included in the HW ratio below.
Move propose(const GaussianBlock& block, const GradientTransport& fit, const Direction& f, double z,
             const Vec& mu, const Mat& S, const Mat& P, const Mat& b) {
    const int d = block.d;
    const auto& hw = block.t.covariance;
    Mat A = .5 * z * f.generator.rightCols(d), I = Mat::Identity(d, d);
    Mat T = (I - A).partialPivLu().solve(I + A);
    Mat U = (I + A).partialPivLu().solve(I - A);
    Move out;
    out.shift = z * f.generator.col(0);
    out.covariance = T * S * T.transpose();
    out.effects = T * b;
    double ratio = -(hw.df + d - 1) * std::log(std::abs(T.determinant()));
    Mat W = P * U;
    for (int k = 0; k < d; k++) {
        double r = 1. / (hw.scale[k] * hw.scale[k]);
        ratio -= .5 * (hw.df + d) * std::log((hw.df * W.col(k).dot(U.col(k)) + r) / (hw.df * P(k, k) + r));
    }
    if (f.curved) {
        // Only the pivot is translated or scaled. Its integrated slope is
        // antisymmetric, leaves the pivot untouched and has unit Jacobian.
        const int j = fit.pivot;
        Mat delta = fit.slope;
        for (int l = 0; l < block.levels; l++) {
            double h = out.shift[j] + out.effects(j, l) - b(j, l);
            double k = fit.curvature;
            delta.col(l) *=
                k == 0 ? h : std::exp(k * (mu[j] + b(j, l) - fit.center[l])) * std::expm1(k * h) / k;
        }
        Vec extra = delta.rowwise().mean();
        out.shift += extra;
        delta.colwise() -= extra;
        ratio -= (delta.array() * (P * (b + .5 * delta)).array()).sum();
        out.effects += delta;
    }
    ratio -= out.shift.dot(fit.precision * (mu - block.mean + .5 * out.shift));
    // A curved extrapolation can overflow the likelihood's parameter links.
    // Discard the pair if either direction's prior/Jacobian ratio would overflow.
    if (std::abs(ratio) <= std::log(std::numeric_limits<double>::max())) out.ratio = ratio;
    return out;
}

Vec summary(const Vec& mu, const Mat& S) {
    int d = mu.size(), k = d;
    Vec x(d + d * (d + 1) / 2);
    x.head(d) = mu;
    for (int j = 0; j < d; j++)
        for (int h = 0; h <= j; h++)
            x[k++] = S(j, h);
    return x;
}

// The score of an infinitesimal affine change has d location and d²
// deformation entries. Rank directions by standardized movement in the
// population summaries, emphasizing those that differ between chains.
Vec fit_directions(const GaussianBlock& block, GradientTransport& fit, const Panel& p,
                   const std::vector<Mat>& g, Vec& variance) {
    const auto& hw = block.t.covariance;
    const int F = block.levels, d = block.d, C = p.C;
    const Mat& Q = fit.precision;
    const int n = p.N, q = d * (d + 1), r = d + d * (d + 1) / 2;
    Mat S = Mat::Zero(d, d), features(n, r);
    Mat H = Mat::Zero(q, q), D(F, q), total(n, q);
    for (int i = 0; i < n; i++) {
        S += p.S[i] / n;
        features.row(i) = summary(p.mu.row(i), p.S[i]);
        const auto& P = p.P[i];
        Mat score(d, d + 1);
        score.col(0) = -Q * (p.mu.row(i).transpose() - block.mean);
        for (int k = 0; k < d; k++)
            score.col(k + 1) =
                (hw.df + d) * hw.df * P.col(k) / (hw.df * P(k, k) + 1. / std::pow(hw.scale[k], 2));
        score.rightCols(d).diagonal().array() -= hw.df + d - 1;
        for (int l = 0; l < F; l++) {
            D.row(l).head(d) = g[l].row(i);
            for (int h = 0; h < d; h++)
                D.row(l).segment((1 + h) * d, d) = p.b[i](h, l) * g[l].row(i);
        }
        H.noalias() += D.transpose() * D;
        total.row(i) = D.colwise().sum() + Eigen::Map<Vec>(score.data(), q).transpose();
    }
    H = (H + total.transpose() * total) * (.5 / n);
    H.topLeftCorner(d, d) += .5 * Q;
    for (int k = 0; k < d; k++)
        for (int j = 0; j < d; j++)
            H.block(d * (k + 1), d * (j + 1), d, d).diagonal().array() += S(k, j) / S.diagonal().array();
    Mat J(r, q);
    for (int k = 0; k < q; k++) {
        Mat basis = Mat::Zero(d, d + 1);
        basis.data()[k] = 1;
        Mat M = basis.rightCols(d) * S;
        J.col(k) = summary(basis.col(0), M + M.transpose());
    }
    features.rowwise() -= features.colwise().mean().eval();
    variance = features.array().square().colwise().mean().transpose().max(1e-24);
    Mat avg = Mat::Zero(C, r);
    for (int i = 0; i < n; i++)
        avg.row(i % C) += features.row(i) * (double(C) / n);
    Vec slow = avg.array().square().colwise().mean().transpose() / variance.array();
    Vec w = (slow.array() + double(C) / n) / variance.array();
    // Rank by population movement per unit of squared posterior score.
    Mat B = J.transpose() * w.asDiagonal() * J;
    if (!H.allFinite() || !B.allFinite()) return {};
    Eigen::GeneralizedSelfAdjointEigenSolver<Mat> eig(B, H);
    if (eig.info() != Eigen::Success) return {};
    int K = std::ceil(std::sqrt(d));
    for (int k = 1; k <= K; k++)
        fit.directions.push_back({Eigen::Map<const Mat>(eig.eigenvectors().col(q - k).data(), d, d + 1)});

    return w;
}

Mat movement_metric(const GaussianBlock& block, const MapTraining& bank, const Panel& p,
                    const Vec& variance) {
    const int n = p.N, C = p.C, r = variance.size();
    // Relative to the movement of adjacent training states.
    // During refitting, the rolling window also contains the held-out states.
    const auto& history = bank.activated ? bank.states : bank.recent;
    int count = std::min<int>(history.size(), n / C);
    Mat M = Mat::Zero(r, r);
    for (int i = history.size() - count + 1; i < int(history.size()); i++) {
        const auto& a = *history[i - 1];
        const auto& b = *history[i];
        for (int c = 0; c < C; c++) {
            Mat l = block.root(a, c), u = block.root(b, c);
            Vec z =
                summary(block.location(a, c) - block.location(b, c), l * l.transpose() - u * u.transpose());
            M.noalias() += z * z.transpose() / C;
        }
    }
    M.diagonal() += M.diagonal().eval() + 2 * variance;
    return precision(cholesky(M / (2 * std::max(1, count))));
}

std::vector<Mat> predictors(const RandomTerm& t, const State& s, const Mat& delta) {
    std::vector<Mat> rows;
    rows.reserve(t.affected.size());
    for (int f : t.affected)
        rows.emplace_back(s.predictors[f] + delta.middleCols(t.membership[f] * t.dimension(), t.dimension()) *
                                                t.design[f].transpose());
    return rows;
}

void store_delta(Mat& rows, int i, const Move& move, const Mat& b) {
    auto delta = (move.effects - b).colwise() + move.shift;
    for (int l = 0; l < b.cols(); l++)
        rows.row(i).segment(l * b.rows(), b.rows()) = delta.col(l);
}

// Batch the pilot over widths and directions. Return expected squared movement
// per time block so that two fitted transports can use exactly the same replay.
Mat replay(Scorer& sc, const MapTraining& bank, const std::vector<int>& snapshots,
           const GaussianBlock& block, const Panel& p, const GradientTransport& fit,
           const Vec& w, const Mat& M = {}, Vec* gains = nullptr) {
    const auto& t = block.t;
    const auto& flows = fit.directions;
    const int C = p.C, n = p.N, nt = gains ? std::min(4, n / C) * C : n;
    const int sizes = gains ? 3 : 1, trials = flows.size() * sizes;
    Mat weights = Mat::Zero(nt / C, trials);
    if (gains) gains->setZero(trials);
    // Keep scratch proportional to the model size for trial-level likelihoods.
    const auto& m = sc.model;
    const int batch = std::max(1, std::min(trials, (1 << 20) / nt / m.factor_count() / m.response_count()));
    Mat fixed(nt, m.fixed_dimension), effects(nt, m.effect_dimension), logs(nt, m.factor_count());
    std::vector<int> ids(nt);
    for (int i = 0; i < nt; i += C) {
        int a = (2 * (i / C) + 1) * (n / C) / (2 * (nt / C)), h = snapshots[a];
        const auto& s = *bank.states[h];
        fixed.middleRows(i, C) = s.fixed;
        effects.middleRows(i, C) = s.effects;
        logs.middleRows(i, C) = bank.logs[h];
        for (int c = 0; c < C; c++)
            ids[i + c] = a * C + c;
    }
    auto base = m.predictors(fixed, effects);
    for (int first = 0; first < trials; first += batch) {
        int count = std::min(batch, trials - first), rows = count * nt;
        State u;
        u.fixed.resize(rows, 0);
        u.loglik = logs.replicate(count, 1);
        u.predictors.resize(m.factor_count());
        for (int f : t.affected)
            u.predictors[f] = base[f].replicate(count, 1);
        Mat delta = Mat::Zero(rows, block.d * block.levels);
        Vec prior(rows), jump(rows), rel(rows);
        std::vector<int> active;
        for (int i = 0; i < rows; i++) {
            int at = i % nt, k = first + i / nt, a = ids[at];
            double z = gains ? std::ldexp(1., k % sizes) : flows[k].step * (.5 + (at + .5) / nt);
            if ((at % C + at / C) % 2) z = -z;
            auto move = propose(block, fit, flows[k / sizes], z, p.mu.row(a), p.S[a], p.P[a], p.b[a]);
            if (!std::isfinite(move.ratio)) continue;
            store_delta(delta, i, move, p.b[a]);
            active.push_back(i);
            Vec dx = summary(move.shift, move.covariance - p.S[a]);
            prior[i] = move.ratio;
            jump[i] = w.dot(dx.array().square().matrix());
            if (gains) rel[i] = dx.dot(M * dx);
        }
        Mat ll = sc.changed_panel(t.affected, u, predictors(t, u, delta), active, "transport pilot",
                                  Stage::joint_calibration);
        for (int i : active) {
            double lr = prior[i];
            for (int j = 0; j < ll.cols(); j++)
                lr += ll(i, j) - u.loglik(i, t.affected[j]);
            if (!std::isfinite(lr)) continue;
            double prob = std::exp(std::min(0., lr)) / C;
            weights((i % nt) / C, first + i / nt) += prob * jump[i];
            if (gains) (*gains)[first + i / nt] += prob * rel[i] * C / nt;
        }
    }
    return weights;
}

Vec calibrate(Scorer& sc, const MapTraining& bank, const GradientTraining& data,
              const GaussianBlock& block, GradientTransport& fit, int steps) {
    const auto& g = data.scores[block.a.term];
    Panel p(block, bank, data.snapshots);
    fit.precision =
        precision(cholesky(block.a.map(0) * block.fixed.prior_covariance * block.a.map(0).transpose()));
    fit.inverse = block.a.map(0).inverse();
    Vec variance, w = fit_directions(block, fit, p, g, variance);
    if (!w.size()) return {};
    fit_curve(fit, p, g);
    Mat M = movement_metric(block, bank, p, variance);
    auto& flows = fit.directions;
    Vec gains;
    const int sizes = 3;
    Vec weights = replay(sc, bank, data.snapshots, block, p, fit, w, M, &gains).colwise().mean();
    Vec gain(flows.size());
    double weight = 0;
    for (int i = 0; i < int(flows.size()); i++) {
        Eigen::Index k;
        auto& f = flows[i];
        f.weight = weights.segment(i * sizes, sizes).maxCoeff(&k);
        f.step = std::ldexp(1., k);
        gain[i] = gains[i * sizes + k];
        weight += f.weight;
    }
    if (!(weight > 0) || !std::isfinite(weight) || !gain.allFinite()) return {};
    double speed = 0;
    for (int i = 0; i < int(flows.size()); i++) {
        flows[i].weight /= weight;
        speed += flows[i].weight * gain[i];
    }
    fit.frequency = speed * steps / (1 + speed * steps);
    for (int i = 0; i < int(flows.size()); i++)
        if (flows[i].curved) {
            double r = steps * flows[i].weight * gain[i];
            flows[i].additional = std::max(0., r / (1 + r) - fit.frequency * flows[i].weight);
        }
    return w;
}

void apply(Scorer& sc, State& s, GradientTransport& fit, std::vector<RNG>& streams, int selected, Stage stage) {
    GaussianBlock block(sc.model, fit.association);
    const auto& t = block.t;
    int C = s.chains();
    std::vector<Move> moves(C);
    Mat delta = Mat::Zero(C, block.d * block.levels);
    std::vector<int> active;
    for (int c = 0; c < C; c++) {
        double r = uniform(streams[c]);
        int h = 0;
        while (h + 1 < int(fit.directions.size()) && r > fit.directions[h].weight)
            r -= fit.directions[h++].weight;
        const auto& f = fit.directions[selected >= 0 ? selected : h];
        double z = f.step * (.5 + uniform(streams[c]));
        if (uniform(streams[c]) < .5) z = -z;
        Mat L = block.root(s, c), b = block.effects(s, c);
        auto& move = moves[c];
        move = propose(block, fit, f, z, block.location(s, c), L * L.transpose(), precision(L), b);
        if (!std::isfinite(move.ratio)) continue;
        store_delta(delta, c, move, b);
        active.push_back(c);
    }
    fit.attempts += C;
    auto rows = predictors(t, s, delta);
    Mat ll = sc.changed_panel(t.affected, s, rows, active, "gradient transport", stage);
    for (int c = 0; c < C; ++c) {
        const double log_u = std::log(uniform(streams[c]));
        const auto& move = moves[c];
        if (!std::isfinite(move.ratio)) continue;
        double ratio = move.ratio;
        for (int j = 0; j < ll.cols(); j++)
            ratio += ll(c, j) - s.loglik(c, t.affected[j]);
        if (!(log_u < ratio)) continue;
        Eigen::LLT<Mat> root(move.covariance);
        if (root.info() != Eigen::Success) continue;
        fit.accepted++;
        s.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            pack_covariance(root.matrixL());
        s.fixed.row(c).segment(block.fixed.offset, block.d) += (fit.inverse * move.shift).transpose();
        s.effects.row(c).segment(t.effect_offset, move.effects.size()) =
            Eigen::Map<const Vec>(move.effects.data(), move.effects.size());
        for (int j = 0; j < ll.cols(); j++) {
            int f = t.affected[j];
            s.predictors[f].row(c) = rows[j].row(c);
            s.loglik(c, f) = ll(c, j);
        }
    }
}
} // namespace

void calibrate_transport(Scorer& sc, SamplerRun& run, const GradientTraining& training, uint64_t seed) {
    const auto& m = sc.model;
    std::vector<bool> fitted(m.terms.size());
    for (int i = 0; i < int(m.associations.size()); i++) {
        const auto& a = m.associations[i];
        const auto& t = m.terms[a.term];
        if (fitted[a.term] || training.scores[a.term].empty() || !joint_mapping(a, t)) continue;
        GradientTransport fit;
        fit.association = i;
        calibrate(sc, run.training, training, GaussianBlock(m, i), fit, run.local_hmc.steps);
        if (!(fit.frequency > 0)) continue;
        fit.streams = make_rngs(seed + 922 + 2 * i, run.state.chains() + 1);
        fit.auxiliary = make_rngs(seed + 923 + 2 * i, run.state.chains() + 1);
        run.gradient_transport.push_back(std::move(fit));
        fitted[a.term] = true;
    }
}

double refit_transport(Scorer& sc, GradientTransport& current, const MapTraining& bank,
                       const MapTraining& held, const GradientTraining& data, int steps) {
    GaussianBlock block(sc.model, current.association);
    GradientTransport candidate;
    candidate.association = current.association;
    Vec w = calibrate(sc, bank, data, block, candidate, steps);
    if (!(candidate.frequency > 0)) return NAN;
    const auto indices = replay_indices(held.states.size(), 8);
    Panel p(block, held, indices);
    auto movement = [&](const GradientTransport& fit) -> Vec {
        Vec rates(fit.directions.size());
        for (int j = 0; j < rates.size(); ++j) {
            const auto& f = fit.directions[j];
            rates[j] = fit.frequency * f.weight + f.additional;
        }
        // Each direction costs one likelihood panel. Compare per attempted panel.
        return replay(sc, held, indices, block, p, fit, w) * (rates / rates.sum());
    };
    const double gain = paired_gain(movement(candidate).array().log1p() - movement(current).array().log1p());
    if (gain > 0) {
        candidate.streams.swap(current.streams);
        candidate.auxiliary.swap(current.auxiliary);
        current = std::move(candidate);
    }
    return gain;
}

void move_transport(Scorer& sc, State& s, GradientTransport& fit, Stage stage) {
    if (uniform(fit.streams.back()) < fit.frequency) apply(sc, s, fit, fit.streams, -1, stage);
    for (int k = 0; k < int(fit.directions.size()); k++)
        if (fit.directions[k].additional && uniform(fit.auxiliary.back()) < fit.directions[k].additional)
            apply(sc, s, fit, fit.auxiliary, k, stage);
}
} // namespace byom
