#include "directional.hpp"
#include "scatter.hpp"
#include <byom/diagnostics.hpp>
#include <numeric>

namespace byom {
void prepare_direction(const Model &m, DirectionalMove &r) {
    if (r.association < 0) return;
    const auto &a = m.associations[r.association];
    const auto &t = m.terms[a.term];
    const auto &b = m.fixed[a.fixed];
    const int d = t.dimension();
    r.to = Mat::Zero(d, d);
    r.from = r.to;
    int j = 0;
    for (int k = 0; k < d; ++k)
        if (k != r.pivot) {
            r.to(j, k) = r.from(k, j) = 1;
            r.to(j++, r.pivot) = -r.effects[k];
        }
    r.to(d - 1, r.pivot) = 1;
    r.from.col(d - 1) = r.effects;
    r.precision = b.prior_covariance.llt().solve(r.mean);
    r.mean_design.resize(b.affected.size(), m.response_count());
    r.row_design.resize(t.affected.size(), m.response_count());
    for (size_t j = 0; j < b.affected.size(); ++j)
        r.mean_design.row(j) = (b.design[b.affected[j]] * r.mean).transpose();
    for (size_t j = 0; j < t.affected.size(); ++j)
        r.row_design.row(j) = (t.design[t.affected[j]] * r.effects).transpose();
}

namespace {
// Conditional inverse-Wishart regression in coordinates (contrasts, pivot).
// Redraw the last row, preserving each level's standardized conditional residual.
Vec redraw(const RandomTerm &t, const DirectionalMove &r, RNG &rng, const Mat &L, Mat &next) {
    const int n = t.dimension() - 1;
    Mat A = detail::gram_factor((r.to * L).transpose());
    const Mat C = A.topLeftCorner(n, n);
    const Vec beta = C.transpose().triangularView<Eigen::Upper>().solve(A.row(n).head(n).transpose());
    const Vec aux = hw_auxiliary(rng, L, t.covariance.df, t.covariance.scale);
    const Vec scale = (2 * t.covariance.df / aux.array()).sqrt();
    const Mat P = detail::gram_factor((r.to * scale.asDiagonal()).transpose());
    const Mat B = P.topLeftCorner(n, n);
    const Vec center = P.row(n).head(n).transpose();
    const double sd = A(n, n), retain = .2;
    const double next_sd =
        uniform(rng) < 1 - retain * retain ? P(n, n) / std::sqrt(gamma(rng, .5 * (t.covariance.df + n), 2)) : sd;
    Vec z = retain / sd * (B.transpose() * beta - center) +
            std::sqrt(1 - retain * retain) * normal_vector(rng, n);
    Vec regression = B.transpose().triangularView<Eigen::Upper>().solve(center + next_sd * z);
    A.row(n).head(n) = regression.transpose() * C;
    A(n, n) = next_sd;
    next = detail::gram_factor((r.from * A).transpose());
    Vec change = r.to.topRows(n).transpose() * (regression - (next_sd / sd) * beta);
    change[r.pivot] += next_sd / sd - 1;
    return change;
}

// In calibration return the expected squared jump. In sampling, commit accepted chains only.
double propose(const Model &m, Scorer &sc, State &s, std::vector<RNG> &rng, const DirectionalMove &r,
               bool row, double width, Stage stage, bool pilot = false) {
    const auto &a = m.associations[r.association];
    const auto &t = m.terms[a.term];
    const auto &b = m.fixed[a.fixed];
    const auto &factors = row ? t.affected : b.affected;
    const auto &design = row ? r.row_design : r.mean_design;
    const int C = s.chains(), d = t.dimension(), G = t.levels();
    Mat shifts(C, row ? G : 1), packed(C, row ? t.covariance_dimension() : 0);
    Vec ratio = Vec::Zero(C), jump(C);
    for (int c = 0; c < C; ++c) {
        if (row) {
            const Mat L = t.covariance.factor(
                s.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()).transpose());
            Mat next;
            const Vec change = redraw(t, r, rng[c], L, next);
            packed.row(c) = pack_covariance(next).transpose();
            for (int g = 0; g < G; ++g)
                shifts(c, g) = s.effects.row(c).segment(t.effect_offset + g * d, d).dot(change);
            if (pilot) jump[c] = std::log(next.row(r.pivot).norm() / L.row(r.pivot).norm());
        } else {
            const double step = normal(rng[c]) * width;
            shifts(c, 0) = jump[c] = step;
            const Vec centered = s.fixed.row(c).segment(b.offset, b.dimension()).transpose() - b.prior_mean;
            ratio[c] = -step * (r.precision.dot(centered) + .5 * step * r.precision.dot(r.mean));
        }
    }
    std::vector<Mat> values;
    values.reserve(factors.size());
    for (size_t j = 0; j < factors.size(); ++j) {
        int f = factors[j], g = row ? t.membership[f] : 0;
        values.emplace_back(s.predictors[f] + shifts.col(g) * design.row(j));
    }
    std::vector<int> chains(C);
    std::iota(chains.begin(), chains.end(), 0);
    Mat logs = sc.changed_panel(factors, s, values, chains,
                                row ? "directional_covariance" : "directional_mean", stage);
    for (size_t j = 0; j < factors.size(); ++j)
        ratio += s.beta * (logs.col(j) - s.loglik.col(factors[j]));
    double gain = 0;
    for (int c = 0; c < C; ++c) {
        if (pilot) {
            if (std::isfinite(ratio[c]) && std::isfinite(jump[c]))
                gain += std::exp(std::min(0., ratio[c])) * jump[c] * jump[c];
        } else if (std::log(uniform(rng[c])) < ratio[c]) {
            if (row) {
                s.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()) = packed.row(c);
                for (int g = 0; g < G; ++g)
                    s.effects.row(c).segment(t.effect_offset + g * d, d) +=
                        shifts(c, g) * r.effects.transpose();
            } else
                s.fixed.row(c).segment(b.offset, b.dimension()) += shifts(c, 0) * r.mean.transpose();
            for (size_t j = 0; j < factors.size(); ++j) {
                s.predictors[factors[j]].row(c) = values[j].row(c);
                s.loglik(c, factors[j]) = logs(c, j);
            }
        }
    }
    return gain / C;
}

struct Pair {
    int association, pivot, partner;
    double slope, prior_slope, sd, drift, spread, coherence, persistent, priority;
};

// Estimate how much of the separation of chain means exceeds their Monte Carlo
// variance, estimated from contiguous batch means. Requiring replication in both
// halves avoids spending a global update on a single transient excursion.
Vec excess_separation(const std::vector<Mat> &means, int batches) {
    const int d = means.front().cols();
    Vec support = Vec::Ones(d);
    for (int half = 0; half < 2; ++half) {
        Mat centers(means.size(), d);
        Vec noise = Vec::Zero(d);
        for (int c = 0; c < int(means.size()); ++c) {
            Mat blocks = means[c].middleRows(half * batches, batches);
            centers.row(c) = blocks.colwise().mean();
            blocks.rowwise() -= centers.row(c);
            noise += blocks.colwise().squaredNorm().transpose();
        }
        noise /= double(means.size() * batches * (batches - 1));
        centers.rowwise() -= centers.colwise().mean().eval();
        Vec between = centers.colwise().squaredNorm().transpose() / (means.size() - 1);
        for (int j = 0; j < d; ++j)
            support[j] = std::min(support[j], between[j] > 0 ? std::max(0., 1 - noise[j] / between[j]) : 0.);
    }
    return support;
}

std::vector<Pair> candidates(const Model &m, const SamplerRun &run) {
    const auto &h = run.training.recent;
    const int n = h.size(), C = run.state.chains(), lag = std::max(1, int(std::sqrt(n)));
    std::vector<Pair> pairs;
    for (int i = 0; i < int(m.associations.size()); ++i) {
        const auto &a = m.associations[i];
        const auto &t = m.terms[a.term];
        const auto &b = m.fixed[a.fixed];
        const int d = t.dimension(), batches = std::max(2, int(std::sqrt(n / 2)));
        if (d < 2 || a.maps.size() != 1 || b.dimension() != d || !a.map(0).fullPivLu().isInvertible())
            continue;
        Mat pooled = Mat::Zero(d, d), low = Mat::Ones(d, d), high = -low;
        Vec overall = Vec::Zero(d), sums = overall, drift = overall, spread = overall;
        std::vector<Mat> means;
        for (int c = 0; c < C; ++c) {
            Mat x(n, d), sd(n, d);
            for (int j = 0; j < n; ++j) {
                x.row(j) = h[j]->fixed.row(c).segment(b.offset, d) * a.map(0).transpose();
                for (int g = 0; g < t.levels(); ++g)
                    x.row(j) += h[j]->effects.row(c).segment(t.effect_offset + g * d, d) / t.levels();
                const Mat L = t.covariance.factor(
                    h[j]->covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()).transpose());
                sd.row(j) = L.rowwise().norm().array().log().transpose();
            }
            Mat blocks(2 * batches, 2 * d);
            for (int j = 0; j < 2 * batches; ++j) {
                int begin = j * n / (2 * batches), count = (j + 1) * n / (2 * batches) - begin;
                blocks.row(j) << x.middleRows(begin, count).colwise().mean(),
                    sd.middleRows(begin, count).colwise().mean();
            }
            means.emplace_back(std::move(blocks));
            overall += x.colwise().sum().transpose();
            sums += x.colwise().squaredNorm().transpose();
            drift += (x.bottomRows(n - lag) - x.topRows(n - lag)).colwise().squaredNorm().transpose();
            spread += (sd.bottomRows(n - lag) - sd.topRows(n - lag)).colwise().squaredNorm().transpose();
            for (int half = 0; half < 2; ++half) {
                Mat y = x.middleRows(half * n / 2, (half + 1) * n / 2 - half * n / 2);
                y.rowwise() -= y.colwise().mean().eval();
                Mat cov = y.transpose() * y;
                pooled += cov;
                const Vec inv =
                    cov.diagonal().unaryExpr([](double v) { return v > 0 ? 1 / std::sqrt(v) : 0.; });
                const Mat rho = inv.asDiagonal() * cov * inv.asDiagonal();
                low = low.cwiseMin(rho);
                high = high.cwiseMax(rho);
            }
        }
        pooled /= double(C * (n - 2));
        overall /= double(C * n);
        const Vec variance = sums / (C * n) - overall.array().square().matrix();
        drift /= double(C * (n - lag) * lag);
        spread /= double(C * (n - lag) * lag);
        const Vec support = C > 1 ? excess_separation(means, batches) : Vec::Ones(2 * d);
        const Mat prior = a.map(0) * b.prior_covariance * a.map(0).transpose();
        for (int j = 0; j < d; ++j)
            for (int k = 0; k < d; ++k)
                if (j != k && drift[j] > 0 && spread[j] > 0) {
                    const double corr = std::max({0., low(j, k), -high(j, k)});
                    const double persistent = std::max(support[j], support[d + j]);
                    if (!(corr * persistent > 0 && pooled(j, j) > 0)) continue;
                    const double slope = pooled(k, j) / pooled(j, j);
                    pairs.push_back({i, j, k, slope,
                                     std::copysign(std::sqrt(prior(k, k) / prior(j, j)), slope),
                                     std::sqrt(pooled(j, j)), drift[j], spread[j], corr, persistent,
                                     corr * corr * persistent * variance[j] / drift[j]});
                }
    }
    std::stable_sort(pairs.begin(), pairs.end(), [](auto &a, auto &b) { return a.priority > b.priority; });
    return pairs;
}
} // namespace

void learn_direction(const Model &m, Scorer &sc, SamplerRun &run) {
    auto &fit = run.directional;
    fit.start = run.adapt_completed;
    const int n = run.training.recent.size(), C = run.state.chains();
    if (n < 8 || m.associations.empty()) return;
    const auto pairs = candidates(m, run);
    if (pairs.empty()) return;
    const int samples = std::min(n * C, 32);
    State pilot;
    pilot.fixed.resize(samples, m.fixed_dimension);
    pilot.effects.resize(samples, m.effect_dimension);
    pilot.covariance_coordinates.resize(samples, m.covariance_dimension);
    for (int j = 0; j < samples; ++j) {
        const auto &h = *run.training.recent[int((j + .5) * n / samples)];
        const int c = j % C;
        pilot.fixed.row(j) = h.fixed.row(c);
        pilot.effects.row(j) = h.effects.row(c);
        pilot.covariance_coordinates.row(j) = h.covariance_coordinates.row(c);
    }
    pilot.predictors = m.predictors(pilot.fixed, pilot.effects);
    pilot.loglik = sc.panel(pilot.predictors, "directional_reference", Stage::direction_calibration);
    auto pilot_rng = run.windows.rng;
    const auto seed = pilot_rng();
    const double sweep_cost = sc.stage_cost(Stage::adaptation).factor_rows / double(C * run.adapt_completed);
    double best = 0;
    for (int i = 0; i < std::min(2, int(pairs.size())); ++i) {
        const auto &pair = pairs[i];
        const auto &a = m.associations[pair.association];
        const auto &t = m.terms[a.term];
        const auto &b = m.fixed[a.fixed];
        for (double slope : {pair.prior_slope, pair.slope}) {
            DirectionalMove p;
            p.association = pair.association;
            p.pivot = pair.pivot;
            p.start = fit.start;
            p.coherence = std::min(1., pair.coherence);
            p.effects = Vec::Unit(t.dimension(), p.pivot);
            p.effects[pair.partner] = slope;
            p.mean = a.map(0).fullPivLu().solve(p.effects);
            prepare_direction(m, p);
            double gain = 0;
            for (double multiplier : {.125, .5, 1.5, 3.}) {
                auto rng = make_rngs(seed, samples);
                double width = multiplier * pair.sd;
                double trial = propose(m, sc, pilot, rng, p, false, width, Stage::direction_calibration, true);
                if (trial > gain) {
                    gain = trial;
                    p.width = width;
                }
            }
            auto rng = make_rngs(seed + 1, samples);
            const double row_gain = t.covariance.conjugate()
                ? propose(m, sc, pilot, rng, p, true, 0, Stage::direction_calibration, true) : 0.;
            // Added jump relative to ordinary movement, net of the added likelihood rows.
            auto evidence = [&](double jump, double base, int factors) {
                return std::max(0., std::log1p(jump / base) - std::log1p(factors / sweep_cost));
            };
            const double mean = evidence(gain, pair.drift, b.affected.size());
            const double row = evidence(row_gain, pair.spread, t.affected.size());
            if (row == 0 && t.covariance.conjugate()) continue;
            const double trust = p.coherence * p.coherence * pair.persistent;
            if (trust * (mean + row) > best) {
                best = trust * (mean + row);
                p.mean_frequency = trust * (-std::expm1(-mean));
                p.row_frequency = trust * (-std::expm1(-row));
                fit = std::move(p);
            }
        }
    }
}

void directional_update(const Model &m, Scorer &sc, State &s, std::vector<RNG> &rng, const DirectionalMove &r,
                        int index, Stage stage) {
    if (sweep_due(index, r.mean_frequency)) propose(m, sc, s, rng, r, false, r.width, stage);
    if (sweep_due(index, r.row_frequency)) propose(m, sc, s, rng, r, true, 0, stage);
}

void score_direction(const Model &m, SamplerRun &run, double rows, int cores) {
    auto &r = run.directional;
    const int elapsed = run.adapt_completed - r.start;
    r.window_rows += rows;
    if (elapsed % direction_window) return;
    const auto &t = m.terms[m.associations[r.association].term];
    const int d = t.dimension(), q = t.covariance_entries(), C = run.state.chains();
    std::vector<Mat> trace;
    for (auto it = run.training.recent.end() - direction_window; it != run.training.recent.end(); ++it) {
        const auto& state = **it;
        Mat x(C, m.fixed_dimension + t.levels() * d + q);
        x.leftCols(m.fixed_dimension) = state.fixed;
        x.middleCols(m.fixed_dimension, t.levels() * d) =
            state.effects.middleCols(t.effect_offset, t.levels() * d);
        for (int c = 0; c < C; ++c) {
            const Mat L =
                t.covariance.factor(state.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()).transpose());
            const Mat V = L * L.transpose();
            int col = x.cols() - q;
            for (int j = 0; j < d; ++j)
                for (int k = 0; k <= j; ++k)
                    x(c, col++) = V(j, k);
        }
        trace.push_back(std::move(x));
    }
    const Vec ess = bulk_ess(trace, cores);
    // Harmonic ESS within each family, equal weight for means, covariance and individuals.
    auto score = [](const Eigen::Ref<const Vec> &e) { return -std::log(e.cwiseInverse().mean()); };
    double rate = (score(ess.head(m.fixed_dimension)) + score(ess.tail(q)) +
                   score(ess.segment(m.fixed_dimension, t.levels() * d))) /
                      3 -
                  std::log(r.window_rows);
    if (elapsed / direction_window % 2)
        r.reference = rate;
    else if (std::isfinite(rate - r.reference)) {
        const double difference = rate - r.reference;
        r.log_gain += direction_trial_on(elapsed - 1) ? difference : -difference;
        ++r.pairs;
    }
    r.window_rows = 0;
}
} // namespace byom
