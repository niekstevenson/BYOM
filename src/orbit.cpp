#include "orbit.hpp"
#include "scatter.hpp"
#include <byom/parallel.hpp>

namespace byom {
namespace {
Mat population_offset(const Model& m, const Mat& fixed, int term, int level) {
    Mat result = Mat::Zero(fixed.rows(), m.terms[term].dimension());
    for (const auto& a : m.associations)
        if (a.term == term) {
            const auto& b = m.fixed[a.fixed];
            result.noalias() += fixed.middleCols(b.offset, b.dimension()) * a.map(level).transpose();
        }
    return result;
}
} // namespace

OrbitTuning fit_orbits(const Model& m, const std::deque<TransportState>& history, int cores) {
    OrbitTuning result;
    if (history.size() < 2)
        return result;
    const int C = history.front().fixed.rows(), N = C * history.size();
    for (int term = 0; term < int(m.terms.size()); ++term) {
        const auto& t = m.terms[term];
        const int d = t.dimension();
        result.charts.emplace_back(t.levels());
        std::vector<Mat> prior(N);
        Mat regularizer = Mat::Zero(d, d);
        for (int i = 0; i < N; ++i) {
            const Mat L = unpack_covariance(history[i / C]
                                                .covariance.row(i % C)
                                                .segment(t.covariance_offset, t.covariance_dimension())
                                                .transpose(),
                                            d);
            prior[i] = precision(L);
            regularizer.noalias() += L * L.transpose();
        }
        parallel_for(cores, t.levels(), [&](int g) {
            Mat x(N, d), score(N, d);
            for (int i = 0; i < int(history.size()); ++i) {
                const auto u = history[i].effects.middleCols(t.effect_offset + g * d, d);
                x.middleRows(i * C, C) = u + population_offset(m, history[i].fixed, term, g);
                for (int c = 0; c < C; ++c)
                    score.row(i * C + c).noalias() = u.row(c) * prior[i * C + c];
            }
            const Vec center = x.colwise().mean(), gradient = score.colwise().mean();
            x.rowwise() -= center.transpose();
            // Integration by parts gives E[likelihood score] and its linear projection.
            // One prior observation regularizes directions absent from a short pilot.
            const Mat L = cholesky((x.transpose() * x + regularizer / N) / (N + 1.));
            const Mat inv = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
            const Mat cross = (score.rowwise() - gradient.transpose()).transpose() * x / N;
            Eigen::SelfAdjointEigenSolver<Mat> eig(
                symmetric(Mat::Identity(d, d) - L.transpose() * cross * inv.transpose()));
            auto& q = result.charts[term][g];
            const Mat root =
                eig.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal() * eig.eigenvectors().transpose() * inv;
            q.curvature = root.transpose() * root;
            q.linear = gradient + q.curvature * center;
        });
    }
    return result;
}

void orbit_level(const Model& m, Scorer& scorer, State& state, std::vector<RNG>& rngs, int term, int g,
                 const OrbitChart& q, const std::vector<Mat>& prior, KernelStats& stats,
                 const std::string& stage) {
    const auto& t = m.terms[term];
    const int C = state.chains(), d = t.dimension();
    auto effects = state.effects.middleCols(t.effect_offset + g * d, d);
    const Mat offset = population_offset(m, state.fixed, term, g);
    for (const auto& block : t.local_blocks) {
        const int p = block.dimension();
        const auto& factors = block.level_factors[g];
        const auto& design = block.design.empty() ? t.design : block.design;
        Mat H(p, p);
        for (int j = 0; j < p; ++j)
            for (int k = 0; k < p; ++k)
                H(j, k) = q.curvature(block.columns[j], block.columns[k]);
        Mat deltas(3 * C, p), weights = Mat::Zero(C, 4);
        for (int c = 0; c < C; ++c) {
            const Vec u = effects.row(c).transpose(), a = u + offset.row(c).transpose();
            const Vec slope = q.linear - q.curvature * a;
            const Vec gradient = slope - prior[c] * u;
            Mat P(p, p);
            Vec v(p);
            for (int j = 0; j < p; ++j) {
                const int col = block.columns[j];
                v[j] = gradient[col];
                for (int k = 0; k < p; ++k)
                    P(j, k) = prior[c](col, block.columns[k]);
            }
            Eigen::LLT<Mat> root(P + H);
            // Draw the other three points conditional on the incumbent of an exchangeable quartet.
            // Their residuals about a shared random center sum to zero.
            const double eta = .25 * uniform(rngs[c]);
            const Vec anchor = (1 - eta) * root.solve(v) +
                               std::sqrt(eta * (1 - eta)) * root.matrixU().solve(normal_vector(rngs[c], p));
            Mat noise(p, 3);
            for (int k = 0; k < 3; ++k)
                noise.col(k) = normal_vector(rngs[c], p);
            const Vec average = noise.rowwise().mean();
            noise.colwise() -= average;
            auto delta = deltas.middleRows(3 * c, 3);
            delta = std::sqrt((1 - eta) * 4 / 3.) * root.matrixU().solve(noise).transpose();
            delta.rowwise() += (4. / 3. * anchor).transpose();
            for (int k = 0; k < 3; ++k) {
                double linear = 0;
                for (int j = 0; j < p; ++j)
                    linear += delta(k, j) * slope[block.columns[j]];
                weights(c, k + 1) = .5 * (delta.row(k) * H).dot(delta.row(k)) - linear;
            }
        }
        std::vector<Mat> predictors;
        Mat logs(3 * C, factors.size());
        for (int j = 0; j < int(factors.size()); ++j) {
            const int f = factors[j];
            predictors.push_back(deltas * design[f].transpose());
            for (int c = 0; c < C; ++c)
                predictors.back().middleRows(3 * c, 3).rowwise() += state.predictors[f].row(c);
            logs.col(j) = scorer.score(f, predictors.back(), "conditional orbit", stage);
            for (int c = 0; c < C; ++c)
                weights.row(c).tail(3).array() +=
                    logs.col(j).segment(3 * c, 3).transpose().array() - state.loglik(c, f);
        }
        for (int c = 0; c < C; ++c) {
            const Vec mass = (weights.row(c).array() - logsumexp(weights.row(c).transpose())).exp();
            // Shift a uniform point on the incumbent arc by half a turn around the weighted orbit.
            double phase = std::fmod(mass[0] * uniform(rngs[c]) + .5 + .25 * (uniform(rngs[c]) - .5), 1.);
            int k = 0;
            while (k < 3 && (phase -= mass[k]) > 0)
                ++k;
            if (!k)
                continue;
            const int row = 3 * c + k - 1;
            Vec jump = Vec::Zero(d);
            for (int j = 0; j < p; ++j) {
                jump[block.columns[j]] = deltas(row, j);
                effects(c, block.columns[j]) += deltas(row, j);
            }
            stats.accepted(c, g) += 1. / t.local_blocks.size();
            stats.squared_jump(c, g) += jump.dot(prior[c] * jump) / d;
            for (int j = 0; j < int(factors.size()); ++j) {
                state.predictors[factors[j]].row(c) = predictors[j].row(row);
                state.loglik(c, factors[j]) = logs(row, j);
            }
        }
    }
}

Mat overrelax_covariance(RNG& rng, const Mat& current, const Mat& effects, const Vec& aux, double df,
                         double rho) {
    const int d = current.rows();
    Mat rows = Mat::Zero(d + effects.rows(), d);
    rows.topRows(d).diagonal() = (2 * df / aux.array()).sqrt().matrix();
    rows.bottomRows(effects.rows()) = effects;
    const Mat L = detail::gram_factor(rows);
    Mat B = current.triangularView<Eigen::Lower>().solve(L);
    const double fresh = std::sqrt(1 - rho * rho);
    for (int i = 0; i < d; ++i) {
        for (int j = 0; j < i; ++j)
            B(i, j) = rho * B(i, j) + fresh * normal(rng);
        // Reverse the incumbent's rank among exchangeable Bartlett diagonals.
        std::array<double, 8> values;
        values[0] = B(i, i);
        int rank = 0;
        for (size_t j = 1; j < values.size(); ++j) {
            values[j] = std::sqrt(gamma(rng, .5 * (df + effects.rows() + i), 2));
            rank += values[j] < values[0];
        }
        auto selected = values.end() - 1 - rank;
        std::nth_element(values.begin(), selected, values.end());
        B(i, i) = *selected;
    }
    return B.transpose().triangularView<Eigen::Upper>().solve(L.transpose()).transpose();
}
void orbit_sweep(const Model& m, State& state, std::vector<RNG>& rngs, LevelExecutor& levels,
                 const OrbitTuning& guide, int cores, const std::string& stage,
                 std::vector<KernelStats>& stats) {
    for (int t = 0; t < int(m.terms.size()); ++t)
        stats[t] = levels.orbit(state, rngs, t, guide.charts[t], stage);
    centered_updates(m, state, rngs, cores, -.75);
    update_covariances(m, state, rngs, 1, cores, -.75);
}

namespace {
Mat individuals(const Model& m, const TransportState& state) {
    Mat x = state.effects;
    for (const auto& a : m.associations) {
        const auto& term = m.terms[a.term];
        const auto& b = m.fixed[a.fixed];
        const auto fixed = state.fixed.middleCols(b.offset, b.dimension());
        for (int g = 0; g < term.levels(); ++g)
            x.middleCols(term.effect_offset + g * term.dimension(), term.dimension()).noalias() +=
                fixed * a.map(g).transpose();
    }
    return x;
}
Mat orbit_features(const Model& m, const TransportState& state) {
    const int C = state.fixed.rows();
    Mat x(C, m.fixed_dimension + m.covariance_dimension + m.effect_dimension);
    x.leftCols(m.fixed_dimension) = state.fixed;
    for (int t = 0; t < int(m.terms.size()); ++t) {
        const auto& term = m.terms[t];
        for (int c = 0; c < C; ++c) {
            const Mat L = unpack_covariance(state.covariance.row(c)
                                                .segment(term.covariance_offset, term.covariance_dimension())
                                                .transpose(),
                                            term.dimension());
            const Mat V = L * L.transpose();
            int col = m.fixed_dimension + term.covariance_offset;
            for (int a = 0; a < V.rows(); ++a)
                for (int b = 0; b <= a; ++b)
                    x(c, col++) = V(a, b);
        }
    }
    x.rightCols(m.effect_dimension) = individuals(m, state);
    return x;
}
} // namespace

// Replay both charts on the same held-out states and random numbers. Equal training
// counts isolate the benefit of covering a longer part of the discarded trajectory.
Vec orbit_training_gain(Scorer& scorer, const MapTraining& bank, int cores) {
    const auto& m = scorer.model;
    const auto& history = bank.states;
    const int n = history.size(), early = n / 2, late = 3 * n / 4;
    auto chart = [&](int span) {
        std::deque<TransportState> subset;
        for (int j = 0; j < early; ++j)
            subset.push_back(history[(2 * j + 1) * span / (2 * early)]);
        return fit_orbits(m, subset, cores);
    };
    const auto old = chart(early), current = chart(late);
    const int C = history.front().fixed.rows();
    LevelExecutor levels(scorer, C, cores);
    Vec mean = Vec::Zero(m.effect_dimension), squares = mean;
    for (int i = 0; i < late; ++i) {
        const Mat x = individuals(m, history[i]);
        const Vec block_mean = x.colwise().mean(), delta = block_mean - mean;
        squares += (x.rowwise() - block_mean.transpose()).colwise().squaredNorm().transpose() +
                   (double(C) * i / (i + 1)) * delta.cwiseProduct(delta);
        mean += delta / (i + 1.);
    }
    const Vec scale = (squares / (C * late - 1.)).cwiseMax(1e-16);
    Vec gain(4);
    for (int k = 0; k < gain.size(); ++k) {
        const int i = late + (2 * k + 1) * (n - late) / (2 * gain.size());
        const auto& h = history[i];
        State start;
        start.fixed = h.fixed;
        start.effects = h.effects;
        start.covariance = h.covariance;
        start.predictors = m.predictors(h.fixed, h.effects);
        start.loglik = bank.logs[i];
        auto movement = [&](const OrbitTuning& q) {
            State s = start;
            auto rng = make_rngs(k + 1, C);
            for (int t = 0; t < int(m.terms.size()); ++t)
                levels.orbit(s, rng, t, q.charts[t], "orbit review");
            return .5 *
                   ((s.effects - h.effects).array().square().rowwise() / scale.transpose().array()).mean();
        };
        // One independent posterior jump has expected standardized half-squared length one.
        gain[k] = std::log1p(movement(current)) - std::log1p(movement(old));
    }
    return gain;
}

// Compare a frozen orbit against the already paid final adaptation trajectory from a common state.
// Long-lag displacements detect directions whose one-step jump is quickly reversed.
void calibrate_orbits(const Model& m, Scorer& sc, SamplerRun& run, const SamplerOptions& o) {
    if (m.terms.empty() || run.adapt_learning.stable_windows >= 2 || run.training.reviews.empty())
        return;
    const Vec& review = run.training.reviews.back();
    if (std::log(std::max(1., review[1])) <= review[4])
        return;
    const auto& history = run.transport_history;
    const int n = std::min({int(std::sqrt(o.iterations)), int(history.size()) - 1, run.adapt_completed});
    if (n < 2)
        return;
    const int first = history.size() - n - 1, C = run.state.chains();
    const auto& bank = run.training.states;
    const int trained = std::min(int(bank.size()), (run.adapt_completed - n) / run.training.stride);
    if (trained < 2)
        return;
    run.orbit = fit_orbits(m, {bank.begin(), bank.begin() + trained}, o.cores);
    const auto& start = history[first];
    State test;
    test.fixed = start.fixed;
    test.covariance = start.covariance;
    test.effects = start.effects;
    test.predictors = m.predictors(test.fixed, test.effects);
    const auto before = sc.cost.factor_rows;
    const int sweep = run.adapt_completed - n;
    if (sweep > 0 && sweep % run.training.stride == 0 &&
        sweep / run.training.stride <= int(run.training.logs.size()))
        test.loglik = run.training.logs[sweep / run.training.stride - 1];
    else
        test.loglik = sc.panel(test.predictors, "orbit reference", "orbit calibration");
    LevelExecutor levels(sc, C, o.cores);
    auto rngs = run.rngs;
    std::vector<KernelStats> stats(m.terms.size());
    std::vector<Mat> stock{orbit_features(m, start)}, orbit{stock[0]};
    for (int i = 1; i <= n; ++i) {
        orbit_sweep(m, test, rngs, levels, run.orbit, o.cores, "orbit calibration", stats);
        stock.push_back(orbit_features(m, history[first + i]));
        orbit.push_back(orbit_features(m, TransportState(test)));
    }
    const double regular = sc.stage_cost.at("adaptation").factor_rows / double(run.adapt_completed);
    const double alternative = (sc.cost.factor_rows - before) / double(n);
    const double upstream = double(sc.cost.factor_rows) / o.iterations;
    const int width = stock.front().cols();
    Mat chain_mean = Mat::Zero(C, width);
    Vec scale = Vec::Zero(width);
    for (const Mat& x : stock)
        chain_mean += x;
    chain_mean /= n + 1.;
    const Vec mean = chain_mean.colwise().mean();
    for (const Mat& x : stock)
        scale += (x.rowwise() - mean.transpose()).colwise().squaredNorm();
    scale /= C * (n + 1.);
    Mat jump[2] = {Mat::Zero(C, width), Mat::Zero(C, width)};
    for (int lag = 1; lag <= n / 2; lag *= 2) {
        for (int i = lag; i <= n; ++i) {
            jump[0].array() += (stock[i] - stock[i - lag]).array().square() / (lag * (n - lag + 1.));
            jump[1].array() += (orbit[i] - orbit[i - lag]).array().square() / (lag * (n - lag + 1.));
        }
    }
    const Vec prior = (jump[0] + jump[1]).colwise().mean().transpose() * .5 + scale / std::sqrt(n);
    for (Mat& j : jump)
        j.rowwise() += (prior / n).transpose();
    const auto& checks = run.adapt_learning.history;
    if (checks.empty())
        return;
    const double r = std::max(1., checks.back()[1]), limit = 1 - std::max(1. / n, 1 / (r * r));
    // Compare the slow-coordinate cost of mixtures, pairing all alternatives within chain.
    // Choose the least change supported by one standard error across independent chains.
    int trials = std::max(2, int(std::sqrt(n)));
    Mat loss = Mat::Zero(C, trials + 1);
    for (int k = 0; k <= trials; ++k) {
        double f = limit * k / trials;
        for (int c = 0; c < C; ++c) {
            Vec rate = (scale.array() /
                        ((1 - f) * jump[0].row(c) + f * jump[1].row(c)).transpose().array().max(1e-300))
                           .matrix();
            for (auto span : {std::pair<int, int>{0, m.fixed_dimension},
                              {m.fixed_dimension, m.covariance_dimension},
                              {m.fixed_dimension + m.covariance_dimension, m.effect_dimension}})
                if (span.second)
                    loss(c, k) += std::log(std::max(1e-300, rate.segment(span.first, span.second).mean()));
            loss(c, k) = loss(c, k) / ((m.fixed_dimension > 0) + (m.covariance_dimension > 0) +
                                       (m.effect_dimension > 0)) +
                         std::log(upstream + (1 - f) * regular + f * alternative);
        }
    }
    Eigen::Index best;
    loss.colwise().mean().minCoeff(&best);
    for (int k = 0; k <= best; ++k) {
        Vec diff = loss.col(k) - loss.col(best);
        double se = C > 1 ? std::sqrt((diff.array() - diff.mean()).square().sum() / (C * (C - 1.))) : 0.;
        if (diff.mean() <= se) {
            run.orbit.frequency = limit * k / trials;
            break;
        }
    }
    if (run.orbit.frequency)
        run.orbit.charts = fit_orbits(m, bank, o.cores).charts;
    else
        run.orbit.charts.clear();
}
} // namespace byom
