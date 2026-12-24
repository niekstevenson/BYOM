#include "exploration.h"
#include <byom/parallel.hpp>

namespace byom {
Mat population_offset(const Model& m, const Mat& fixed, int term, int level) {
    Mat result = Mat::Zero(fixed.rows(), m.terms[term].dimension());
    for (const auto& a : m.associations)
        if (a.term == term) {
            const auto& b = m.fixed[a.fixed];
            result.noalias() += fixed.middleCols(b.offset, b.dimension()) * a.map(level).transpose();
        }
    return result;
}

namespace {
LocalHMCTuning fit_local_hmc(const Model& m, const MapTraining& bank, int cores) {
    const auto& history = bank.states;
    LocalHMCTuning result;
    const int count = history.size(), C = history.front()->fixed.rows(), N = C * count;
    for (int term = 0; term < int(m.terms.size()); ++term) {
        const auto& t = m.terms[term];
        const int d = t.dimension();
        auto& ref = result.charts.emplace_back();
        ref.levels.resize(t.levels());
        std::vector<Mat> prior(N);
        Mat regularizer = Mat::Zero(d, d);
        for (int i = 0; i < N; ++i) {
            const Mat L = t.covariance.factor(history[i / C]->covariance_coordinates.row(i % C)
                                                .segment(t.covariance_offset, t.covariance_dimension())
                                                .transpose());
            prior[i] = precision(L);
            regularizer.noalias() += L * L.transpose();
        }
        parallel_for(cores, t.levels(), [&](int g) {
            Mat x(N, d), score(N, d);
            auto& q = ref.levels[g];
            for (int i = 0; i < count; ++i) {
                const auto u = history[i]->effects.middleCols(t.effect_offset + g * d, d);
                const Mat offset = population_offset(m, history[i]->fixed, term, g);
                x.middleRows(i * C, C) = u + offset;
                for (int c = 0; c < C; ++c) {
                    score.row(i * C + c).noalias() = u.row(c) * prior[i * C + c];
                }
            }
            const Vec center = x.colwise().mean(), gradient = score.colwise().mean();
            x.rowwise() -= center.transpose();
            // Integration by parts gives E[likelihood score] and its linear
            // projection. One prior observation regularizes directions absent from a
            // short pilot.
            const Mat L = cholesky((x.transpose() * x + regularizer / N) / (N + 1.));
            const Mat inv = L.triangularView<Eigen::Lower>().solve(Mat::Identity(d, d));
            const Mat cross = (score.rowwise() - gradient.transpose()).transpose() * x / N;
            Eigen::SelfAdjointEigenSolver<Mat> eig(
                symmetric(Mat::Identity(d, d) - L.transpose() * cross * inv.transpose()));
            const Mat root =
                eig.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal() * eig.eigenvectors().transpose() * inv;
            q.curvature = root.transpose() * root;
            q.linear = gradient + q.curvature * center;
            Vec loglik = Vec::Zero(N);
            for (int i = 0; i < count; ++i)
                for (int f : t.level_factors[g])
                    loglik.segment(i * C, C) += bank.logs[i].col(f);
            if (loglik.allFinite())
                q.force = fit_residual_force(
                    x, center,
                    loglik + .5 * ((x * q.curvature).array() * x.array()).rowwise().sum().matrix() -
                        x * gradient);
        });
    }
    return result;
}
} // namespace

void local_hmc_level(const Model& m, Scorer& scorer, State& state, std::vector<RNG>& rngs, int term, int g,
                     const LocalHMCTerm& ref, const std::vector<Mat>& prior, KernelStats& stats,
                     Stage stage, Mat* expected_jump, LocalHMCWork& work) {
    const auto& t = m.terms[term];
    const int C = state.chains(), d = t.dimension();
    const auto& q = ref.levels[g];
    const auto counters = scorer.account("local HMC", stage);
    auto effects = state.effects.middleCols(t.effect_offset + g * d, d);
    const Mat offset = population_offset(m, state.fixed, term, g);
    for (const auto& block : t.local_blocks) {
        const int p = block.dimension();
        const auto& factors = block.level_factors[g];
        const auto& design = block.design.empty() ? t.design : block.design;
        Mat subH, subAxes;
        if (p < d) {
            subH = q.curvature(block.columns, block.columns);
            if (q.force.axes.rows()) subAxes = q.force.axes(Eigen::all, block.columns);
        }
        const Mat& H = p == d ? q.curvature : subH;
        const Mat& axes = p == d ? q.force.axes : subAxes;
        Mat& deltas = work.deltas;
        Vec& ratio = work.ratio;
        deltas.resize(C, p);
        ratio.resize(C);
        const auto begin = q.duration_cdf.data();
        auto duration = [&](RNG& rng) {
            return std::lower_bound(begin, begin + q.duration_cdf.size(), uniform(rng)) - begin;
        };
        for (int c = 0; c < C; ++c) {
            const Vec u = effects.row(c).transpose(), a = u + offset.row(c).transpose();
            if (!ref.scores.empty()) {
                const double time = std::ldexp(1.68, -duration(rngs[c]));
                const Vec& next = work.score.propose(ref.scores[g], a, offset.row(c), prior[c],
                                                      rngs[c], time, ratio[c]);
                deltas.row(c) = (next - a).transpose();
                continue;
            }
            const Vec prior_score = prior[c] * u, gradient = q.linear - q.curvature * a - prior_score;
            Mat subP;
            Vec subG, subPrior;
            if (p < d) {
                subP = prior[c](block.columns, block.columns);
                subG = gradient(block.columns);
                subPrior = prior_score(block.columns);
            }
            const Mat& P = p == d ? prior[c] : subP;
            const Vec& g = p == d ? gradient : subG;
            const Vec& gu = p == d ? prior_score : subPrior;
            Eigen::LLT<Mat> root(P + H);
            // Whiten the conditional Gaussian. Its Hamiltonian flow is an exact rotation.
            const Vec start = -root.matrixL().solve(g);
            Vec z = start, momentum = normal_vector(rngs[c], p);
            const int halvings = duration(rngs[c]);
            const double initial = momentum.squaredNorm();
            const double time = std::ldexp(pi * (.30 + .68 * uniform(rngs[c])), -halvings);
            if (q.force.patches.empty()) {
                const Vec next = std::cos(time) * z + std::sin(time) * momentum;
                momentum = std::cos(time) * momentum - std::sin(time) * z;
                z = next;
            } else {
                const Mat projection = root.matrixL().solve(axes.transpose()).transpose();
                const Vec origin = q.force.axes * (a - q.force.center) - projection * start;
                auto kick = [&](double step) {
                    work.position.noalias() = projection * z;
                    work.position += origin;
                    q.force.gradient(work.position, work.force);
                    work.acceleration.noalias() = projection.transpose() * work.force;
                    momentum += step * work.acceleration;
                };
                const int steps = 8;
                const double dt = time / steps, cs = std::cos(dt), sn = std::sin(dt);
                kick(.5 * dt);
                for (int k = 1; k <= steps; ++k) {
                    work.next = cs * z + sn * momentum;
                    momentum = cs * momentum - sn * z;
                    z.swap(work.next);
                    kick((k == steps ? .5 : 1.) * dt);
                }
            }
            const Vec dx = root.matrixU().solve(z - start);
            deltas.row(c) = dx.transpose();
            ratio[c] = .5 * (initial - momentum.squaredNorm()) - dx.dot(gu + .5 * P * dx);
        }
        auto& predictors = work.predictors;
        auto& logs = work.logs;
        predictors.resize(factors.size());
        logs.resize(C, factors.size());
        for (int j = 0; j < int(factors.size()); ++j) {
            const int f = factors[j];
            predictors[j] = state.predictors[f] + deltas * design[f].transpose();
            logs.col(j) = scorer.score(f, predictors[j], counters, {&state.predictors[f]});
            ratio += state.beta * (logs.col(j) - state.loglik.col(f));
        }
        if (expected_jump) {
            // Integrate over the MH uniform when scoring durations on discarded states.
            for (int c = 0; c < C; ++c) {
                if (!(ratio[c] > -std::numeric_limits<double>::infinity()))
                    continue;
                const double probability = std::exp(std::min(0., ratio[c]));
                for (int j = 0; j < p; ++j)
                    (*expected_jump)(c, g * d + block.columns[j]) += probability * deltas(c, j) * deltas(c, j);
            }
            // A single-block replay needs the jump only. Later blocks need the accepted state.
            if (t.local_blocks.size() == 1) return;
        }
        for (int c = 0; c < C; ++c) {
            if (!(std::log(uniform(rngs[c])) < ratio[c]))
                continue;
            auto& jump = work.jump;
            jump.setZero(d);
            for (int j = 0; j < p; ++j) {
                jump[block.columns[j]] = deltas(c, j);
                effects(c, block.columns[j]) += deltas(c, j);
            }
            stats.accepted(c, g) += 1. / t.local_blocks.size();
            stats.squared_jump(c, g) += jump.dot(prior[c] * jump) / d;
            for (int j = 0; j < int(factors.size()); ++j) {
                state.predictors[factors[j]].row(c) = predictors[j].row(c);
                state.loglik(c, factors[j]) = logs(c, j);
            }
        }
    }
}

void local_hmc_sweep(const Model& m, State& state, std::vector<RNG>& rngs, LevelExecutor& levels,
                     const LocalHMCTuning& guide, int cores, Stage stage,
                     std::vector<KernelStats>& stats, int steps, PosteriorMeans* sums) {
    for (int j = 0; j < steps; ++j) {
        for (size_t t = 0; t < m.terms.size(); ++t) {
            auto step = levels.local_hmc(state, rngs, t, guide.charts[t], stage);
            if (j == 0) stats[t] = std::move(step);
            else {
                stats[t].accepted += step.accepted;
                stats[t].squared_jump += step.squared_jump;
                stats[t].rows += step.rows;
            }
        }
        centered_updates(m, state, rngs, cores, -.75);
        update_covariances(m, state, rngs, 1, cores, -.75);
        // The last state contributes after any mode move and replica exchange.
        if (sums && j + 1 < steps) sums->add(m, state, 1. / steps);
    }
}

namespace {
// Replay each term from the same state. Only split terms need a writable
// copy because later blocks condition on earlier acceptances.
struct LocalReplay {
    const Model& model;
    LevelExecutor& levels;
    State start, scratch;
    Mat jump;

    LocalReplay(const Model& m, LevelExecutor& executor, const MapTraining& bank, int index)
        : model(m), levels(executor) {
        const auto& h = *bank.states[index];
        start = {h.fixed, h.effects, h.covariance_coordinates, m.predictors(h.fixed, h.effects), bank.logs[index]};
    }

    template<class Score>
    void evaluate(const LocalHMCTuning& tuning, uint64_t seed, Stage stage, Score score) {
        auto rng = make_rngs(seed, start.chains());
        for (int t = 0; t < int(model.terms.size()); ++t) {
            const auto& term = model.terms[t];
            const bool split = term.local_blocks.size() > 1;
            if (split) scratch = start;
            jump.setZero(start.chains(), term.dimension() * term.levels());
            levels.local_hmc(split ? scratch : start, rng, t, tuning.charts[t], stage, &jump);
            score(term.effect_offset, jump);
        }
    }
};

template<class T>
Mat individuals(const Model& m, const T& state) {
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
template<class T>
Mat local_hmc_features(const Model& m, const T& state) {
    const int C = state.fixed.rows();
    int width = 0;
    for (const auto &term : m.terms) width += term.covariance_entries();
    Mat x(C, m.fixed_dimension + width + m.effect_dimension);
    int offset = m.fixed_dimension;
    x.leftCols(m.fixed_dimension) = state.fixed;
    for (int t = 0; t < int(m.terms.size()); ++t) {
        const auto& term = m.terms[t];
        for (int c = 0; c < C; ++c) {
            const Mat L = term.covariance.factor(state.covariance_coordinates.row(c)
                                                .segment(term.covariance_offset, term.covariance_dimension())
                                                .transpose());
            const Mat V = L * L.transpose();
            int col = offset;
            for (int a = 0; a < V.rows(); ++a)
                for (int b = 0; b <= a; ++b)
                    x(c, col++) = V(a, b);
        }
        offset += term.covariance_entries();
    }
    x.rightCols(m.effect_dimension) = individuals(m, state);
    return x;
}

template<class Features>
Vec feature_variance(const TransportHistory& history, int width, Features features) {
    const int C = history.front()->fixed.rows();
    Vec mean = Vec::Zero(width), squares = mean;
    int n = 0;
    for (const auto& h : history) {
        const Mat x = features(*h);
        const Vec block = x.colwise().mean(), delta = block - mean;
        squares += (x.rowwise() - block.transpose()).colwise().squaredNorm().transpose() +
                   (double(C) * n / (n + 1)) * delta.cwiseProduct(delta);
        mean += delta / (++n);
    }
    return squares / (C * n - 1.);
}

// A half turn can be useful on most individuals and miss a narrow ridge on a few.
// Replay dyadic durations on the same discarded states and random innovations.
Vec learn_durations(const Model& m, LevelExecutor& levels, const MapTraining& bank, LocalHMCTuning& tuning,
                     uint64_t seed, int cores, bool compare) {
    Vec gain(compare ? m.effect_dimension : 0);
    constexpr int choices = 5, repeats = 4;
    const auto indices = replay_indices(bank.states.size(), 8);
    const int epochs = indices.size(), C = bank.states.front()->fixed.rows();
    const int contexts = epochs * C;
    std::array<Mat, choices> rates;
    for (auto& r : rates)
        r = Mat::Zero(contexts, m.effect_dimension);
    for (int j = 0; j < epochs; ++j) {
        LocalReplay replay(m, levels, bank, indices[j]);
        for (int k = 0; k < choices; ++k) {
            for (auto& term : tuning.charts)
                for (auto& level : term.levels) {
                    level.duration_cdf.setOnes();
                    level.duration_cdf.head(k).setZero();
                }
            for (int rep = 0; rep < repeats; ++rep)
                replay.evaluate(tuning, seed + j * repeats + rep, Stage::trajectory_calibration,
                    [&](int off, const Mat& jump) { rates[k].block(j * C, off, C, jump.cols()) += jump / repeats; });
        }
    }
    for (int i = 0; i < int(m.terms.size()); ++i) {
        const auto& term = m.terms[i];
        parallel_for(cores, term.levels(), [&](int level) {
            const int d = term.dimension(), offset = term.effect_offset + d * level;
            Vec pseudo = Vec::Zero(d);
            for (const Mat& h : rates)
                pseudo += h.middleCols(offset, d).colwise().mean().transpose() / choices;
            pseudo = (pseudo / (contexts * repeats)).cwiseMax(1e-100);
            Vec weight = Vec::Constant(choices, 1. / choices), next(choices);
            Mat total(contexts, d);
            auto mixture = [&] {
                total.rowwise() = pseudo.transpose();
                for (int k = 0; k < choices; ++k)
                    total.noalias() += weight[k] * rates[k].middleCols(offset, d);
            };
            // Maximize mean log movement with one uniform pseudo-context.
            for (int step = 0; step < 100; ++step) {
                mixture();
                for (int k = 0; k < choices; ++k) {
                    const auto candidate = rates[k].middleCols(offset, d).rowwise() + pseudo.transpose();
                    next[k] = (1. / choices + weight[k] * (candidate.array() / total.array()).sum() / d) /
                              (1 + contexts);
                }
                const double change = (next - weight).norm();
                weight.swap(next);
                if (change < 1e-7) break;
            }
            if (compare) {
                mixture();
                gain.segment(offset, d) = total.array().log().colwise().mean().transpose();
            }
            auto& cdf = tuning.charts[i].levels[level].duration_cdf;
            std::partial_sum(weight.data(), weight.data() + choices - 1, cdf.data());
        });
    }
    return gain;
}

// Compare at the same discarded states and integrate out the acceptance draw.
// Keep a score chart only for a reproducible improvement across levels.
void select_charts(const Model& m, LevelExecutor& levels, LocalHMCTuning& base, const MapTraining& bank,
                   const GradientTraining& data, uint64_t seed, int cores) {
    const int chains = bank.states.front()->fixed.rows();
    base = fit_local_hmc(m, bank, cores);
    Vec reference = learn_durations(m, levels, bank, base, seed, cores, !data.scores.empty());
    if (data.scores.empty()) return;
    LocalHMCTuning alternative = base;
    bool fitted = false;
    for (int i = 0; i < int(data.scores.size()); ++i) {
        if (data.scores[i].empty() || m.terms[i].local_blocks.size() != 1) continue;
        const auto& t = m.terms[i];
        auto& candidate = alternative.charts[i].scores;
        candidate.resize(t.levels());
        std::vector<int> valid(t.levels());
        parallel_for(cores, t.levels(), [&](int g) {
            const auto& scores = data.scores[i][g];
            Mat x(scores.rows(), t.dimension());
            for (int j = 0; j < int(data.snapshots.size()); ++j) {
                const auto& state = *bank.states[data.snapshots[j]];
                x.middleRows(j * chains, chains) = population_offset(m, state.fixed, i, g) +
                    state.effects.middleCols(t.effect_offset + g * t.dimension(), t.dimension());
            }
            valid[g] = candidate[g].fit(std::move(x), scores);
        });
        if (std::count(valid.begin(), valid.end(), 0)) candidate.clear();
        else fitted = true;
    }
    if (!fitted) return;
    Vec gain = learn_durations(m, levels, bank, alternative, seed, cores, true) - reference;
    for (int i = 0; i < int(data.scores.size()); ++i) {
        auto& term = alternative.charts[i];
        if (term.scores.empty()) continue;
        const auto& t = m.terms[i];
        Vec paired = Eigen::Map<const Mat>(gain.data() + t.effect_offset, t.dimension(), t.levels())
                         .colwise().mean().transpose();
        const double se = (paired.array() - paired.mean()).matrix().norm() /
                          std::sqrt(double(t.levels()) * std::max(1, t.levels() - 1));
        if (paired.mean() > se) {
            for (auto& q : term.levels) {
                q.curvature.resize(0, 0);
                q.linear.resize(0);
                q.force = {};
            }
            base.charts[i] = std::move(term);
        }
    }
}
} // namespace

// Use common random numbers and integrate over the acceptance decision.
double refit_local_hmc(Scorer& sc, LocalHMCTuning& current, const MapTraining& bank,
                       const MapTraining& held, const GradientTraining& data, uint64_t seed, int cores) {
    const auto& m = sc.model;
    const int C = bank.states.front()->fixed.rows();
    LevelExecutor levels(sc, C, cores);
    LocalHMCTuning candidate;
    select_charts(m, levels, candidate, bank, data, seed, cores);
    const Vec scale = feature_variance(bank.states, m.effect_dimension, [&](const auto& h) {
        return individuals(m, h);
    }).cwiseMax(1e-16);
    const auto indices = replay_indices(held.states.size(), 8);
    Vec diff(indices.size());
    for (int k = 0; k < diff.size(); ++k) {
        LocalReplay replay(m, levels, held, indices[k]);
        auto movement = [&](const LocalHMCTuning& q) {
            double total = 0;
            replay.evaluate(q, (seed ^ 0xf56dbf7bULL) + k, Stage::hmc_review, [&](int off, const Mat& jump) {
                total += (jump.colwise().mean().transpose().array() / scale.segment(off, jump.cols()).array())
                             .log1p().sum();
            });
            return total / m.effect_dimension;
        };
        diff[k] = movement(candidate) - movement(current);
    }
    const double gain = paired_gain(diff);
    if (gain > 0) current.charts = std::move(candidate.charts);
    return gain;
}

// Both fitted kernels start from the final discarded state. A separate random
// stream keeps the choice independent of future production innovations.
void calibrate_local_hmc(const Model& m, Scorer& sc, SamplerRun& run, const SamplerOptions& o,
                         const FrozenSweep& regular_sweep, const GradientTraining& data) {
    const auto& bank = run.training.states;
    const int C = run.state.chains();
    const int n = std::min(int(std::sqrt(double(bank.size()) * C)), run.adapt_completed);
    if (n < 2 || bank.size() < 2)
        return;
    LevelExecutor levels(sc, C, o.cores);
    select_charts(m, levels, run.local_hmc, run.training, data, o.seed ^ 0x94d049bb133111ebULL, o.cores);
    State a = run.state, b = a;
    auto r1 = make_rngs(o.seed ^ 0xb34599c7ULL, C), r2 = r1;
    std::vector<KernelStats> stats(m.terms.size());
    std::vector<Mat> stock{local_hmc_features(m, a)}, local_hmc{stock[0]};
    const auto before = sc.cost.factor_rows;
    for (int i = 0; i < n; ++i) {
        regular_sweep(sc, a, r1, levels, i, Stage::hmc_calibration);
        stock.push_back(local_hmc_features(m, a));
    }
    const auto after = sc.cost.factor_rows;
    const double regular = (after - before) / double(n);
    MapTraining pilot_states;
    int pilot_sweep = 0;
    auto step = [&] {
        local_hmc_sweep(m, b, r2, levels, run.local_hmc, o.cores, Stage::hmc_calibration, stats);
        if (data.scores.empty()) pilot_states.append(b, ++pilot_sweep, int(bank.size()));
    };
    step();
    const double unit = sc.cost.factor_rows - after;
    // Compare complete transitions that spend about the same number of likelihood rows.
    run.local_hmc.steps = std::max(1L, std::lround(regular / unit));
    for (int i = 0; i < n; ++i) {
        for (int j = (i == 0); j < run.local_hmc.steps; ++j)
            step();
        local_hmc.push_back(local_hmc_features(m, b));
    }
    const double alternative = unit * run.local_hmc.steps;
    const int width = stock.front().cols();
    const int covariance_width = width - m.fixed_dimension - m.effect_dimension;
    const Vec scale = feature_variance(bank, width, [&](const auto& h) { return local_hmc_features(m, h); });
    Mat jump[2] = {Mat::Zero(C, width), Mat::Zero(C, width)};
    for (int lag = 1; lag <= n / 2; lag *= 2) {
        for (int i = lag; i <= n; ++i) {
            jump[0].array() += (stock[i] - stock[i - lag]).array().square() / (lag * (n - lag + 1.));
            jump[1].array() += (local_hmc[i] - local_hmc[i - lag]).array().square() / (lag * (n - lag + 1.));
        }
    }
    const Vec prior = (jump[0] + jump[1]).colwise().mean().transpose() * .5 + scale / std::sqrt(n);
    for (Mat& j : jump)
        j.rowwise() += (prior / n).transpose();
    // Keep at least one ordinary transition per pilot-length interval.
    const double limit = 1 - 1. / n;
    // Compare the slow-coordinate cost of mixtures, pairing all alternatives
    // within chain. Choose the least change supported by one standard error
    // across independent chains.
    int trials = std::max(2, int(std::sqrt(n)));
    Mat loss = Mat::Zero(C, trials + 1);
    for (int k = 0; k <= trials; ++k) {
        double f = limit * k / trials;
        for (int c = 0; c < C; ++c) {
            Vec rate = (scale.array() /
                        ((1 - f) * jump[0].row(c) + f * jump[1].row(c)).transpose().array().max(1e-300))
                           .matrix();
            for (auto span : {std::pair<int, int>{0, m.fixed_dimension},
                              {m.fixed_dimension, covariance_width},
                              {m.fixed_dimension + covariance_width, m.effect_dimension}})
                if (span.second)
                    loss(c, k) += std::log(std::max(1e-300, rate.segment(span.first, span.second).mean()));
            loss(c, k) = loss(c, k) / ((m.fixed_dimension > 0) + (covariance_width > 0) +
                                       (m.effect_dimension > 0)) +
                         std::log((1 - f) * regular + f * alternative);
        }
    }
    Eigen::Index best;
    loss.colwise().mean().minCoeff(&best);
    for (int k = 0; k <= best; ++k) {
        Vec diff = loss.col(k) - loss.col(best);
        double se = C > 1 ? std::sqrt((diff.array() - diff.mean()).square().sum() / (C * (C - 1.))) : 0.;
        if (diff.mean() <= se) {
            run.local_hmc.frequency = limit * k / trials;
            break;
        }
    }
    if (!run.local_hmc.frequency) {
        run.local_hmc.charts.clear();
        return;
    }
    if (!data.scores.empty()) return;
    // The pilot reached later population states and paid for their site likelihoods.
    // Include them in the final force while preserving the calibrated durations.
    for (auto& h : pilot_states.states) run.training.states.push_back(std::move(h));
    for (auto& l : pilot_states.logs) run.training.logs.push_back(std::move(l));
    auto updated = fit_local_hmc(m, run.training, o.cores);
    for (size_t t = 0; t < updated.charts.size(); ++t)
        for (size_t g = 0; g < updated.charts[t].levels.size(); ++g)
            updated.charts[t].levels[g].duration_cdf = run.local_hmc.charts[t].levels[g].duration_cdf;
    run.local_hmc.charts = std::move(updated.charts);
}
} // namespace byom
