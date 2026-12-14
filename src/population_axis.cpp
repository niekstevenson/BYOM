#include "population_axis.hpp"
#include <algorithm>
#include <numeric>

namespace byom {
namespace {
std::vector<int> affected(const std::vector<int> &factors, const std::vector<Mat> &design, int j) {
    std::vector<int> out;
    for (int f : factors)
        if (!design[f].col(j).isZero(0)) out.push_back(f);
    return out;
}

// A pilot evaluates the same proposal as production and reads the expected squared
// jump from its acceptance probability. The saved pilot states never change.
Vec propose(const Model &m, Scorer &scorer, State &state, const PopulationAxis &axis, const Vec &delta,
            const std::vector<int> &chains, std::vector<RNG> *rng) {
    const int j = axis.column, C = state.chains();
    const auto &design = axis.scale ? m.terms[axis.block].design : m.fixed[axis.block].design;
    Vec ratio = Vec::Zero(C), multiplier = Vec::Zero(C);
    std::vector<int> valid;
    for (int c : chains) {
        if (axis.scale) {
            const auto &t = m.terms[axis.block];
            const auto packed =
                state.covariance.row(c).segment(t.covariance_offset, t.covariance_dimension());
            multiplier[c] = std::exp(delta[c]);
            const double sd = std::exp(packed[j] + delta[c]);
            ratio[c] = sd > 0 && std::isfinite(sd) && multiplier[c] > 0 && std::isfinite(multiplier[c])
                           ? t.covariance.scale_change(packed, j, delta[c])
                           : neg_inf;
        } else {
            const auto &b = m.fixed[axis.block];
            ratio[c] =
                -delta[c] *
                (axis.precision_column.dot(
                     state.fixed.row(c).segment(b.offset, b.dimension()).transpose() - b.prior_mean) +
                 .5 * axis.precision_column[j] * delta[c]);
        }
        if (std::isfinite(ratio[c])) valid.push_back(c);
    }
    std::vector<Mat> values;
    values.reserve(axis.factors.size());
    for (int f : axis.factors) {
        values.emplace_back(state.predictors[f]);
        for (int c : valid) {
            double shift = delta[c];
            if (axis.scale) {
                const auto &t = m.terms[axis.block];
                const double old =
                    state.effects(c, t.effect_offset + t.membership[f] * t.dimension() + j);
                shift = multiplier[c] * old - old;
            }
            values.back().row(c) += shift * design[f].col(j).transpose();
        }
    }
    auto logs = scorer.changed_panel(axis.factors, state, values, valid,
                                     axis.scale ? "population_axis_scale" : "population_axis_mean",
                                     rng ? "production" : "axis_calibration");
    for (int c : valid) {
        for (size_t k = 0; k < axis.factors.size(); ++k)
            ratio[c] += state.beta * (logs(c, k) - state.loglik(c, axis.factors[k]));
        if (!rng) continue;
        if (!(std::log(uniform((*rng)[c])) < ratio[c])) continue;
        if (axis.scale) {
            const auto &t = m.terms[axis.block];
            state.covariance(c, t.covariance_offset + j) += delta[c];
            for (int g = 0; g < t.levels(); ++g) {
                auto &b = state.effects(c, t.effect_offset + g * t.dimension() + j);
                b *= multiplier[c];
            }
        } else
            state.fixed(c, m.fixed[axis.block].offset + j) += delta[c];
        for (size_t k = 0; k < axis.factors.size(); ++k) {
            int f = axis.factors[k];
            state.predictors[f].row(c) = values[k].row(c);
            state.loglik(c, f) = logs(c, k);
        }
    }
    return ratio;
}

// One feature per axis: fitted location for a mean, log empirical spread for a scale.
// Both change by the proposed step in full-rank nested designs.
Mat features(const Model &m, const TransportState &s, const std::vector<PopulationAxis> &axes,
             const Mat &projection) {
    Mat location = s.fixed;
    if (projection.size())
        location = s.fixed * projection.leftCols(m.fixed_dimension).transpose() +
                   s.effects * projection.rightCols(m.effect_dimension).transpose();
    Mat x(s.fixed.rows(), axes.size());
    for (size_t k = 0; k < axes.size(); ++k) {
        const auto &a = axes[k];
        if (!a.scale) {
            x.col(k) = location.col(m.fixed[a.block].offset + a.column);
            continue;
        }
        const auto &t = m.terms[a.block];
        for (int c = 0; c < x.rows(); ++c) {
            double mean = 0, ss = 0;
            for (int g = 0; g < t.levels(); ++g) {
                const double b = s.effects(c, t.effect_offset + g * t.dimension() + a.column);
                const double diff = b - mean;
                mean += diff / (g + 1);
                ss += diff * (b - mean);
            }
            x(c, k) = ss > 0 ? .5 * std::log(ss / t.levels())
                             : s.covariance(c, t.covariance_offset + a.column);
        }
    }
    return x;
}
Vec axis_shares(const Vec &background, const Vec &gain, double sweep_cost, const Vec &cost) {
    const int K = gain.size();
    // Compare one ordinary sweep with that sweep plus a scalar proposal.
    // Optimize the geometric mean of feature movement per likelihood row.
    // Multiplicative weights are row shares; divide by costs to get sweep shares.
    // All alternatives share the background sweep. Only one feature gains per arm.
    const Vec scale = background.cwiseMax(gain).unaryExpr([](double x) { return x > 0 ? x : 1.; });
    const Vec base = background.cwiseQuotient(scale), extra = gain.cwiseQuotient(scale);
    Vec costs = Vec::Constant(K + 1, sweep_cost);
    costs.head(K) += cost;
    Vec shares = Vec::Constant(K + 1, 1. / (K + 1));
    for (int step = 0; step < 128; ++step) {
        const Vec sweeps = shares.cwiseQuotient(costs);
        const Vec rate = base * sweeps.sum() + extra.cwiseProduct(sweeps.head(K));
        const Vec inv = rate.unaryExpr([](double x) { return x > 0 ? 1 / x : 0.; });
        Vec next = sweeps * base.dot(inv);
        next.head(K).array() += sweeps.head(K).array() * extra.array() * inv.array();
        const double sum = next.sum();
        if (!sum) break;
        next /= sum;
        const double change = (next - shares).lpNorm<1>();
        shares.swap(next);
        if (change < 1e-6) break;
    }
    shares.array() /= costs.array();
    shares /= shares.sum();
    return shares.head(K);
}

} // namespace

std::vector<PopulationAxis> population_axes(const Model &m) {
    std::vector<PopulationAxis> out;
    if (m.terms.empty()) return out;
    for (int i = 0; i < int(m.fixed.size()); ++i) {
        const auto &b = m.fixed[i];
        const Mat Q = b.prior_covariance.llt().solve(Mat::Identity(b.dimension(), b.dimension()));
        for (int j = 0; j < b.dimension(); ++j) {
            auto factors = affected(b.affected, b.design, j);
            if (factors.empty()) continue;
            out.push_back({i, j, false, std::move(factors), Q.col(j)});
        }
    }
    for (int i = 0; i < int(m.terms.size()); ++i) {
        const auto &t = m.terms[i];
        // The joint rescaling requires an independent log SD at fixed correlation.
        if (t.covariance.custom()) continue;
        for (int j = 0; j < t.dimension(); ++j) {
            auto factors = affected(t.affected, t.design, j);
            if (!factors.empty())
                out.push_back({i, j, true, std::move(factors), {}});
        }
    }
    return out;
}

void calibrate_population_axes(const Model &m, Scorer &scorer, SamplerRun &run,
                               const std::vector<PopulationAxis> &axes, const Mat &location) {
    const auto &history = run.transport_history;
    const int n = history.size(), K = axes.size(), C = run.state.chains();
    if (n < 2 || !K) return;
    double budget = 0;
    for (const auto &t : run.transport) {
        for (const std::string &prefix : {std::string("adaptation_coordinate_"),
                                          std::string("warmup_coordinate_")}) {
            const auto calls = t.diagnostics.find(prefix + "updates");
            if (calls == t.diagnostics.end()) continue;
            budget += t.frequency * t.diagnostics.at(prefix + "likelihood_rows") / (C * calls->second);
            break;
        }
    }
    if (!(budget > 0)) return;
    const auto adapt = scorer.stage_cost.find("adaptation");
    const bool use_adapt = adapt != scorer.stage_cost.end() && adapt->second.factor_rows > 0;
    const auto &stage = use_adapt ? adapt->second : scorer.stage_cost.at("warmup");
    const int sweeps = use_adapt ? run.adapt_completed : run.warmup_completed;
    const double total = stage.factor_rows / (double(C) * sweeps);
    const int samples = std::min(n * C, 32);
    State pilot;
    pilot.fixed.resize(samples, m.fixed_dimension);
    pilot.effects.resize(samples, m.effect_dimension);
    pilot.covariance.resize(samples, m.covariance_dimension);
    for (int r = 0; r < samples; ++r) {
        const int c = C <= samples ? r % C : int((r + .5) * C / samples);
        const int i = int((r + .5) * n / samples);
        pilot.fixed.row(r) = history[i].fixed.row(c);
        pilot.effects.row(r) = history[i].effects.row(c);
        pilot.covariance.row(r) = history[i].covariance.row(c);
    }
    pilot.predictors = m.predictors(pilot.fixed, pilot.effects);
    pilot.loglik = scorer.panel(pilot.predictors, "population_axis_reference", "axis_calibration");
    Vec background = Vec::Zero(K);
    Mat last = features(m, history[0], axes, location);
    for (int i = 1; i < n; ++i) {
        Mat x = features(m, history[i], axes, location);
        background += (x - last).array().square().colwise().mean().transpose().matrix();
        last.swap(x);
    }
    background /= n - 1;
    std::vector<int> rows(samples);
    std::iota(rows.begin(), rows.end(), 0);
    Vec unit(samples), gain = Vec::Zero(K), cost(K);
    for (int c = 0; c < samples; ++c) unit[c] = std::sqrt(3.) * (2 * uniform(run.windows.rng) - 1);
    auto &fit = run.axes;
    fit.width.resize(K);
    fit.names.clear();
    for (int j = 0; j < K; ++j) {
        const auto &a = axes[j];
        fit.names.push_back(
            a.scale
                ? "log_sd:" + m.terms[a.block].name + ":" + m.terms[a.block].coefficient_names[a.column]
                : "mean:" + m.fixed[a.block].name + ":" + m.fixed[a.block].coefficient_names[a.column]);
        const int col =
            a.scale ? m.terms[a.block].covariance_offset + a.column : m.fixed[a.block].offset + a.column;
        const Vec values = a.scale ? Vec(pilot.covariance.col(col)) : Vec(pilot.fixed.col(col));
        double precision = a.scale ? m.terms[a.block].levels() : a.precision_column[a.column];
        if (!a.scale) {
            const auto &design = m.fixed[a.block].design;
            const auto &chart = run.guidance.guide.first_chart();
            for (int f : a.factors) {
                const auto direction = design[f].col(a.column);
                precision += direction.dot(chart.precisions[f] * direction);
            }
        }
        const double guide_width = 1 / std::sqrt(precision);
        const double low = .5 * guide_width;
        const double high = std::max(6 * guide_width,
                                     2.4 * std::sqrt((values.array() - values.mean()).square().mean()));
        fit.width[j] = low;
        cost[j] = a.factors.size();
        const double projection2 = !a.scale && location.size() ? std::pow(location(col, col), 2) : 1.;
        for (int k = 5; k >= 0; --k) {
            const double width = low * std::pow(high / low, k / 5.);
            const Vec delta = unit * width;
            // Even accepting every proposal cannot beat this jump bound. All
            // remaining widths are smaller and use the same pilot directions.
            double bound = 0;
            for (double step : delta) bound += step * step;
            if (bound * projection2 / samples < gain[j] || projection2 == 0) break;
            const auto before = scorer.cost.factor_rows;
            const Vec ratio = propose(m, scorer, pilot, a, delta, rows, nullptr);
            double score = 0;
            for (int c = 0; c < samples; ++c)
                if (std::isfinite(ratio[c]))
                    score += delta[c] * delta[c] * std::exp(std::min(0., ratio[c]));
            score = score * projection2 / samples;
            if (score > 0 && score >= gain[j]) {
                gain[j] = score;
                fit.width[j] = width;
                cost[j] = (scorer.cost.factor_rows - before) / double(samples);
            }
        }
    }
    Vec shares = axis_shares(background, gain, total, cost);
    // Debit the scan budget. Both kernels retain some of that budget even when
    // a complete scan is infrequent or a scalar touches many factors.
    const double retained = budget / (budget + shares.dot(cost));
    for (auto &t : run.transport) t.frequency *= retained;
    fit.cumulative = shares * retained;
    std::partial_sum(fit.cumulative.data(), fit.cumulative.data() + K, fit.cumulative.data());
}

void update_population_axis(const Model &m, Scorer &scorer, State &state, std::vector<RNG> &rng,
                            const std::vector<PopulationAxis> &axes, const AxisTuning &tuning,
                            int sweep) {
    if (!tuning.cumulative.size()) return;
    const double frequency = tuning.cumulative.tail(1)[0];
    if (!sweep_due(sweep, frequency)) return;
    const int C = state.chains(), K = axes.size();
    Vec delta(C);
    std::vector<int> selected(C), chains;
    for (int c = 0; c < C; ++c) {
        const double u = uniform(rng[c]) * frequency;
        const auto first = tuning.cumulative.data();
        selected[c] = std::upper_bound(first, first + K, u) - first;
        if (selected[c] < K)
            delta[c] = tuning.width[selected[c]] * std::sqrt(3.) * (2 * uniform(rng[c]) - 1);
    }
    for (int c = 0; c < C; ++c) {
        const int j = selected[c];
        if (j == K) continue;
        chains.clear();
        for (int k = c; k < C; ++k)
            if (selected[k] == j) {
                chains.push_back(k);
                selected[k] = K;
            }
        propose(m, scorer, state, axes[j], delta, chains, &rng);
    }
}
} // namespace byom
