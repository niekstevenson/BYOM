#include "exploration.h"
#include "scatter.h"

namespace byom {
namespace {
// In the learned basis, the selected coordinates come last. Fix the leading
// rows of L and z, and move the remaining means, Cholesky rows and residuals.
struct Block : GaussianBlock {
    const JointHMC& h;
    int k, r, width;

    Block(const Model& m, const JointHMC& h)
        : GaussianBlock(m, h.association), h(h), k(h.rank), r(d - k), width(k * (d + 1) - k * (k - 1) / 2) {}

    // Given the Huang-Wand scales, S S' is the inverse-Wishart scale in
    // this basis. D = L^-1 S is the reverse Bartlett factor of the precision.
    Mat scale_factor(const Vec& scale) const {
        return detail::gram_factor((h.transform * scale.cwiseSqrt().asDiagonal()).transpose());
    }
};

std::vector<Mat> scores(Scorer& sc, const State& s, const RandomTerm& t, const std::vector<Mat>& rows,
                        const std::vector<int>& chains, Stage stage) {
    std::vector<Mat> gradient;
    sc.changed_panel(t.affected, s, rows, chains, "joint HMC gradient", stage, &gradient);
    std::vector<Mat> out(chains.size(), Mat::Zero(t.dimension(), t.levels()));
    for (int j = 0; j < int(t.affected.size()); ++j) {
        const int f = t.affected[j];
        const auto& cols = sc.model.factors[f].columns;
        const Mat& design = t.design[f];
        for (int c = 0; c < int(chains.size()); ++c) {
            auto g = out[c].col(t.membership[f]);
            if (cols.empty())
                g.noalias() += design.transpose() * gradient[j].row(c).transpose();
            else
                for (int l = 0; l < int(cols.size()); ++l)
                    g += gradient[j](c, l) * design.row(cols[l]).transpose();
        }
    }
    return out;
}

// Evaluate all chains and perturbations in a single batch per factor.
std::vector<Mat> differences(Scorer& sc, const RandomTerm& t, const std::vector<Mat>& rows,
                             const std::vector<int>& chains, const Mat& basis, Stage stage) {
    constexpr double eps = 1.e-4;
    const int k = basis.cols(), m = chains.size(), stride = k + 1, n = m * stride;
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    State tmp;
    tmp.fixed.resize(n, 0);
    std::vector<Mat> out(m, Mat::Zero(k, t.levels()));
    // Keep scratch bounded for models with a factor per observation.
    const int width = std::max(1, (1 << 20) / n / sc.model.response_count());
    std::vector<Mat> inputs;
    std::vector<int> factors;
    for (int first = 0; first < int(t.affected.size()); first += width) {
        const int count = std::min(width, int(t.affected.size()) - first);
        factors.assign(t.affected.begin() + first, t.affected.begin() + first + count);
        inputs.resize(count);
        for (int j = 0; j < count; ++j) {
            const Mat& x = rows[first + j];
            auto& a = inputs[j];
            a.resize(n, x.cols());
            Mat u = eps * basis.transpose() * t.design[factors[j]].transpose();
            for (int i = 0; i < m; ++i) {
                a.row(i * stride) = x.row(chains[i]);
                a.middleRows(i * stride + 1, k) = u.rowwise() + x.row(chains[i]);
            }
        }
        Mat ll = sc.changed_panel(factors, tmp, inputs, ids, "joint HMC differences", stage);
        for (int j = 0; j < count; ++j) {
            const int f = factors[j];
            for (int i = 0; i < m; ++i) {
                const double base = ll(i * stride, j);
                out[i].col(t.membership[f]).array() +=
                    (ll.col(j).segment(i * stride + 1, k).array() - base) / eps;
            }
        }
    }
    return out;
}

struct Trajectory {
    const Block& b;
    Mat L, z, start, delta, S, D;
    Vec mean, q, p;
    double dt, initial;

    Trajectory(const Block& b, const State& s, int c, RNG& rng, Vec& previous) : b(b) {
        const auto& h = b.h;
        const auto& hw = b.t.covariance;
        const Mat C = b.root(s, c);
        L = detail::gram_factor((h.transform * C).transpose());
        S = b.scale_factor(2 * hw.df / hw_auxiliary(rng, C, hw.df, hw.scale).array());
        D = L.triangularView<Eigen::Lower>().solve(S);
        mean = h.transform * b.location(s, c);
        q.resize(b.width);
        for (int i = b.r, j = 0; i < b.d; ++i) {
            q[j++] = mean[i];
            q.segment(j, i) = D.row(i).head(i);
            j += i;
            q[j++] = std::log(D(i, i));
        }
        start = h.transform * b.effects(s, c);
        z = L.triangularView<Eigen::Lower>().solve(start);
        start.colwise() += mean;
        dt = h.step * (.76 + .4 * uniform(rng));
        p = normal_vector(rng, b.width + b.k * b.levels);
        if (previous.size()) {
            constexpr double rho = .975;
            p = rho * previous + std::sqrt(1 - rho * rho) * p;
        }
        previous = -p; // Momentum reversal on rejection.
        initial = energy();
    }

    // Off-diagonals are standard normal. D_ii^2 follows chi-square(df+i)
    // for zero-based i. The power includes the log-diagonal Jacobian.
    double prior(Vec* force) const {
        const auto& h = b.h;
        const Vec diff = h.fixed_map * mean - b.fixed.prior_mean;
        const Vec gm = h.precision * diff;
        double lp = -.5 * (diff.dot(gm) + D.bottomRows(b.k).squaredNorm());
        for (int i = b.r, j = 0; i < b.d; ++i) {
            const double power = b.t.covariance.df + i;
            lp += power * std::log(D(i, i));
            if (force) {
                (*force)[j] -= h.fixed_map.col(i).dot(gm);
                force->segment(j + 1, i + 1) -= D.row(i).head(i + 1).transpose();
                (*force)[j + i + 1] = (*force)[j + i + 1] * D(i, i) + power;
            }
            j += i + 2;
        }
        return lp;
    }
    double energy() const {
        return prior(nullptr) - .5 * (p.squaredNorm() + z.bottomRows(b.k).squaredNorm());
    }
    void kick(const Mat& gradient) {
        Mat g;
        if (b.h.numerical)
            g = gradient;
        else
            g = b.h.inverse.rightCols(b.k).transpose() * gradient;
        Vec force(b.width);
        const Mat Y = D.triangularView<Eigen::Lower>().solve(z);
        // dL = -L dD D^-1. The same likelihood slope drives all three blocks.
        const Mat gD = -L.bottomRightCorner(b.k, b.k).transpose() * g;
        for (int i = b.r, j = 0; i < b.d; ++i) {
            force[j] = g.row(i - b.r).sum();
            force.segment(j + 1, i + 1).noalias() = Y.topRows(i + 1) * gD.row(i - b.r).transpose();
            j += i + 2;
        }
        prior(&force);
        p.head(b.width).noalias() += dt * b.h.metric.transpose() * force;
        Eigen::Map<Mat> v(p.data() + b.width, b.k, b.levels);
        v.noalias() -= (dt * b.h.rotation) * gD;
    }
    bool drift(double fraction) {
        const double step = dt * fraction, angle = step * b.h.rotation;
        q.noalias() += step * b.h.metric * p.head(b.width);
        for (int i = b.r, j = 0; i < b.d; ++i) {
            mean[i] = q[j++];
            D.row(i).head(i) = q.segment(j, i);
            j += i;
            D(i, i) = std::exp(q[j++]);
        }
        // Only the last k rows of L can change.
        L.bottomRows(b.k) =
            D.transpose().triangularView<Eigen::Upper>().solve(S.bottomRows(b.k).transpose()).transpose();
        // Integrate the Gaussian residuals and their momenta exactly.
        Eigen::Map<Mat> v(p.data() + b.width, b.k, b.levels);
        auto u = z.bottomRows(b.k);
        Mat next = std::cos(angle) * u + std::sin(angle) * v;
        v = std::cos(angle) * v - std::sin(angle) * u;
        u = next;
        delta.noalias() = b.h.inverse.rightCols(b.k) *
                          (((L.bottomRows(b.k) * z).colwise() + mean.tail(b.k)) - start.bottomRows(b.k));
        return delta.allFinite() && (L.diagonal().array() > 0).all();
    }
    void commit(State& s, int c, const std::vector<Mat>& rows, const Mat& ll) const {
        s.fixed.row(c).segment(b.fixed.offset, b.d) = b.h.fixed_map * mean;
        const Mat effects = b.h.inverse * (L * z);
        s.effects.row(c).segment(b.t.effect_offset, b.levels * b.d) =
            Eigen::Map<const Vec>(effects.data(), effects.size());
        s.covariance_coordinates.row(c).segment(b.t.covariance_offset, b.t.covariance_dimension()) =
            pack_covariance(detail::gram_factor((b.h.inverse * L).transpose()));
        for (int j = 0; j < int(b.t.affected.size()); ++j) {
            const int f = b.t.affected[j];
            s.loglik(c, f) = ll(c, j);
            s.predictors[f].row(c) = rows[j].row(c);
        }
    }
};

} // namespace

double joint_hmc(Scorer& sc, State& s, std::vector<RNG>& rng, JointHMC& h, Stage stage) {
    const Block b(sc.model, h);
    const auto& t = b.t;

    std::vector<Trajectory> paths;
    std::vector<int> chains;
    paths.reserve(s.chains());
    for (int c = 0; c < s.chains(); ++c) {
        paths.emplace_back(b, s, c, rng[c], h.momentum[c]);
        chains.push_back(c);
    }
    h.attempts += s.chains();
    std::vector<Mat> rows(t.affected.size());
    // A midpoint kick between two half steps is reversible even with numerical slopes.
    for (int half = 0; half < 2; ++half) {
        chains.erase(std::remove_if(chains.begin(), chains.end(), [&](int c) { return !paths[c].drift(.5); }),
                     chains.end());
        if (chains.empty()) return 0;
        for (int j = 0; j < int(t.affected.size()); ++j) {
            const int f = t.affected[j];
            rows[j] = s.predictors[f];
            for (int c : chains)
                rows[j].row(c).noalias() += (t.design[f] * paths[c].delta.col(t.membership[f])).transpose();
        }
        if (half == 1) break;
        auto gradients = h.numerical ? differences(sc, t, rows, chains, h.inverse.rightCols(b.k), stage)
                                     : scores(sc, s, t, rows, chains, stage);
        for (int i = 0; i < int(chains.size()); ++i) paths[chains[i]].kick(gradients[i]);
    }
    const Mat ll = sc.changed_panel(t.affected, s, rows, chains, "joint HMC endpoint", stage);
    double probability = 0;
    for (int c : chains) {
        const auto& path = paths[c];
        double ratio = path.energy() - path.initial;
        for (int j = 0; j < int(t.affected.size()); ++j) ratio += ll(c, j) - s.loglik(c, t.affected[j]);
        if (!std::isfinite(ratio)) continue;
        probability += std::exp(std::min(0., ratio));
        // Neal's persistent signed uniform. On acceptance the reverse
        // threshold is u / exp(ratio). A random translation preserves uniformity.
        const bool persistent = stage != Stage::joint_calibration;
        double logu = std::log(persistent ? std::abs(h.threshold[c]) : uniform(rng[c]));
        if (logu < ratio) {
            if (persistent) h.threshold[c] = std::copysign(std::exp(logu - ratio), h.threshold[c]);
            path.commit(s, c, rows, ll);
            h.momentum[c] = path.p;
            ++h.accepted;
        }
        if (persistent) {
            h.threshold[c] += .11 + .05 * uniform(rng[c]);
            if (h.threshold[c] > 1) h.threshold[c] -= 2;
        }
    }
    return probability / s.chains();
}

namespace {
// Rank each endpoint by the share of variation between split chains. A slow
// covariance contributes to both endpoints even if its means mix well.
Vec disagreement(const TransportHistory& history, const RandomTerm& t, const FixedBlock& b, const Mat& map) {
    const int d = t.dimension(), C = history.front()->fixed.rows(), half = history.size() / 2;
    const int width = d + t.covariance_dimension();
    Mat means = Mat::Zero(2 * C, width);
    Vec squares = Vec::Zero(width), x(width);
    for (int i = 0; i < 2 * half; ++i) {
        const auto& s = *history[i];
        for (int c = 0; c < C; ++c) {
            x.head(d) = map * s.fixed.row(c).segment(b.offset, d).transpose();
            Mat L =
                unpack_covariance(s.covariance_coordinates.row(c).segment(t.covariance_offset, width - d), d);
            for (int j = 0, l = d; j < d; ++j)
                for (int k = 0; k <= j; ++k) x[l++] = L.row(j).dot(L.row(k));
            means.row(c + C * (i / half)) += x.transpose();
            squares.array() += x.array().square();
        }
    }
    means /= half;
    const Vec center = means.colwise().mean();
    means.rowwise() -= center.transpose();
    Vec w = Vec::Zero(d);
    for (int i = 0, idx = d; i < d; ++i) {
        auto weight = [&](int j) {
            const double total = squares[j] / half - 2 * C * center[j] * center[j];
            return total > 0 ? std::pow(std::min(1., means.col(j).squaredNorm() / total), 2) : 0.;
        };
        w[i] += 2 * weight(i);
        for (int j = 0; j <= i; ++j) {
            const double q = weight(idx++);
            w[i] += q;
            w[j] += q;
        }
    }
    return w;
}

// Cluster correlated score directions so that an identified linear
// combination can move together with its weakly identified complement.
std::vector<int> select_block(const Mat& fisher, const Vec& w) {
    std::vector<std::vector<int>> groups;
    for (int j = 0; j < w.size(); ++j) groups.push_back({j});
    const Vec scale = fisher.diagonal().cwiseMax(1e-30).cwiseSqrt().cwiseInverse();
    const Mat corr = scale.asDiagonal() * fisher.cwiseAbs() * scale.asDiagonal();
    while (groups.size() > 2) {
        double best = .5;
        int a = -1, b = -1;
        for (int i = 0; i < int(groups.size()); ++i)
            for (int j = 0; j < i; ++j) {
                double r = 0;
                for (int u : groups[i])
                    for (int v : groups[j]) r += corr(u, v);
                r /= groups[i].size() * groups[j].size();
                if (r > best) {
                    best = r;
                    a = j;
                    b = i;
                }
            }
        if (a < 0) break;
        groups[a].insert(groups[a].end(), groups[b].begin(), groups[b].end());
        groups.erase(groups.begin() + b);
    }
    auto weight = [&](const auto& g) {
        double total = 0;
        for (int i : g) total += w[i];
        return total / std::sqrt(double(g.size()));
    };
    std::sort(groups.begin(), groups.end(),
              [&](const auto& x, const auto& y) { return weight(x) > weight(y); });
    auto result = groups[0];
    if (groups.size() > 1) result.insert(result.end(), groups[1].begin(), groups[1].end());
    std::sort(result.begin(), result.end());
    return result;
}

bool fit_metric(const Model& m, const TransportHistory& history, JointHMC& h, const Vec& weights,
                const GradientTraining& data) {
    const auto& a = m.associations[h.association];
    const auto& t = m.terms[a.term];
    const auto& scores = data.scores[a.term];
    const int C = history.front()->fixed.rows(), d = t.dimension(), N = history.size();
    // Thin the numerical panel for the dense metric. The shared transport
    // still uses every slope, and native derivatives need no thinning.
    const int n = data.snapshots.size();
    const int samples = h.numerical ? std::min(n, (32 + C - 1) / C) : n;
    auto snapshot = [&](int i) { return (2 * i + 1) * n / (2 * samples); };
    auto slopes = [&](int l, int c) {
        Mat g(d, t.levels());
        for (int j = 0; j < t.levels(); j++) g.col(j) = scores[j].row(snapshot(l) * C + c);
        return g;
    };
    Mat fisher = Mat::Zero(d, d), P = Mat::Zero(d, d);
    for (int l = 0; l < samples; l++)
        for (int c = 0; c < C; c++) {
            const Mat g = slopes(l, c);
            fisher.noalias() += g * g.transpose();
        }
    fisher /= samples * C * t.levels();
    if (!fisher.allFinite() || fisher.isZero(0)) return false;
    for (const auto& s : history)
        for (int c = 0; c < C; ++c)
            P += precision(unpack_covariance(
                s->covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()), d));
    P /= N * C;
    h.block = select_block(fisher, weights);
    const auto& full = h.block;
    const int k0 = full.size();
    Mat subset = Mat::Zero(k0, d);
    for (int i = 0; i < k0; i++) subset(i, full[i]) = 1;
    Mat prior = subset * P * subset.transpose();
    Eigen::GeneralizedSelfAdjointEigenSolver<Mat> eig(subset * fisher * subset.transpose(), prior);
    if (eig.info() != Eigen::Success) return false;
    // Restrict the joint proposal to weakly informed combinations.
    h.rank = int(std::ceil(std::sqrt(double(k0))));
    const Block b(m, h);
    const int k = b.k;
    h.transform = Mat::Zero(d, d);
    for (int i = 0, j = 0; i < d; i++)
        if (!std::binary_search(full.begin(), full.end(), i)) h.transform(j++, i) = 1;
    h.transform.bottomRows(k0) = eig.eigenvectors().rowwise().reverse().transpose() * prior * subset;
    h.inverse = h.transform.inverse();
    h.fixed_map = a.map(0).partialPivLu().solve(h.inverse);
    h.precision = precision(b.fixed.prior_cholesky);
    h.rotation = .5 / std::sqrt(1 + eig.eigenvalues()[k - 1]) / std::pow(double(t.levels()), 1. / 6);
    // Expected conditional scale for training only. Actual trajectories
    // draw the auxiliary scales afresh from their full conditional.
    const auto& hw = t.covariance;
    Mat H = Mat::Zero(b.width, b.width);
    Mat J(b.width, b.levels), L, S, D;
    for (int l = 0; l < samples; l++) {
        const auto& s = *history[data.snapshots[snapshot(l)]];
        for (int c = 0; c < C; c++) {
            const Mat root = b.root(s, c);
            L = detail::gram_factor((h.transform * root).transpose());
            S = b.scale_factor((hw.df + d) / (precision(root).diagonal().array() +
                                              (hw.df * hw.scale.array().square()).inverse()));
            D = L.triangularView<Eigen::Lower>().solve(S);
            Mat Y = S.triangularView<Eigen::Lower>().solve(h.transform * b.effects(s, c));
            const Mat g = h.inverse.rightCols(k).transpose() * slopes(l, c);
            const Mat gD = -L.bottomRightCorner(k, k).transpose() * g;
            for (int u = b.r, j = 0; u < d; ++u) {
                J.row(j++) = g.row(u - b.r);
                for (int v = 0; v <= u; ++v) J.row(j++) = gD.row(u - b.r).cwiseProduct(Y.row(v));
                J.row(j - 1) *= D(u, u);
            }
            H.noalias() += J * J.transpose();
        }
    }
    H /= samples * C;
    // Add the known prior information for the means and Bartlett rows.
    const Mat F = h.fixed_map.transpose() * h.precision * h.fixed_map;
    for (int u = b.r, j = 0; u < d; j += u + 2, ++u) {
        for (int v = b.r, l = 0; v < d; l += v + 2, ++v) H(j, l) += F(u, v);
        H.diagonal().segment(j + 1, u).array() += 1;
        H(j + u + 1, j + u + 1) += 2 * (t.covariance.df + u);
    }
    Eigen::LLT<Mat> factor(H);
    if (factor.info() != Eigen::Success) return false;
    h.metric = factor.matrixU().solve(Mat::Identity(b.width, b.width));
    return h.metric.allFinite();
}

} // namespace

// A small panel of discarded states trains both population proposals.
GradientTraining numerical_scores(Scorer& sc, const TransportHistory& history, int term) {
    const Model& m = sc.model;
    const auto& t = m.terms[term];
    const int C = history.front()->fixed.rows(), N = history.size(), d = t.dimension();
    const int n = std::min(N, (64 + C - 1) / C);
    GradientTraining data;
    data.snapshots = replay_indices(N, n);
    data.scores.resize(m.terms.size());
    auto& out = data.scores[term];
    out.resize(t.levels(), Mat(n * C, d));
    std::vector<int> chains(C);
    std::iota(chains.begin(), chains.end(), 0);
    for (int i = 0; i < n; i++) {
        const auto& x = *history[data.snapshots[i]];
        auto full = m.predictors(x.fixed, x.effects);
        std::vector<Mat> rows;
        for (int f : t.affected) rows.push_back(std::move(full[f]));
        const auto g = differences(sc, t, rows, chains, Mat::Identity(d, d), Stage::joint_calibration);
        for (int c = 0; c < C; c++)
            for (int l = 0; l < t.levels(); l++) out[l].row(i * C + c) = g[c].col(l);
    }
    for (const auto& g : out)
        if (!g.allFinite()) return {};
    return data;
}

void JointHMC::restart() {
    attempts = accepted = 0;
    momentum.assign(streams.size(), Vec());
    threshold.resize(streams.size());
    for (int c = 0; c < threshold.size(); ++c) threshold[c] = 2 * uniform(streams[c]) - 1;
}

void calibrate_joint_hmc(Scorer& sc, SamplerRun& run, const GradientTraining& training,
                         const SamplerOptions& o) {
    const auto& m = sc.model;
    const auto& history = run.training.states;
    if (history.size() < 4 || !m.derived.empty()) return;
    JointHMC h;
    Vec weights;
    for (int i = 0; i < int(m.associations.size()); ++i) {
        const auto& a = m.associations[i];
        const auto& t = m.terms[a.term];
        if (!joint_mapping(a, t)) continue;
        const int d = t.dimension();
        const int n = std::min<int>(64, history.size() * run.state.chains());
        if ((training.scores.empty() || training.scores[a.term].empty()) && d * (d + 1) > 8 * n) continue;
        Vec w = disagreement(history, t, m.fixed[a.fixed], a.map(0));
        if (w.maxCoeff() > (weights.size() ? weights.maxCoeff() : 0.)) {
            h.association = i;
            weights = std::move(w);
        }
    }
    if (h.association < 0) return;
    const int term = m.associations[h.association].term;
    h.numerical = training.scores.empty() || training.scores[term].empty();
    GradientTraining numerical;
    if (h.numerical) {
        numerical = numerical_scores(sc, history, term);
        if (numerical.scores.empty()) return;
        calibrate_transport(sc, run, numerical, o.seed);
    }
    if (!fit_metric(m, history, h, weights, h.numerical ? numerical : training)) return;
    const int C = run.state.chains();
    auto rng = make_rngs(o.seed + 93056, C);
    h.momentum.resize(C);
    h.step = .45;
    State pilot = run.state;
    for (int i = 0; i < 8; i++) {
        const double acceptance = joint_hmc(sc, pilot, rng, h, Stage::joint_calibration);
        h.step *= std::exp(1.6 * (acceptance - .85) / std::sqrt(1 + i));
    }
    if (!h.accepted) return;
    h.streams = make_rngs(o.seed + 467351, C);
    h.restart();
    run.joint = std::move(h);
}
} // namespace byom
