#include "exploration.hpp"
#include <byom/parallel.hpp>

namespace byom {
namespace {
constexpr int temperatures = 4;

State& replica(Tempering& ladder, State& cold, int j) { return j ? ladder.hot[j - 1].state : cold; }

void tune_spacing(Tempering& ladder, State& cold) {
    const int n = ladder.hot.size();
    Vec barrier = Vec::Zero(n + 1), beta(n + 1);
    beta[0] = 1;
    for (int j = 0; j < n; ++j) {
        barrier[j + 1] = barrier[j] + 1 - (ladder.accepted[j] + .5) / (ladder.attempts[j] + 1);
        beta[j + 1] = ladder.hot[j].state.beta;
    }
    // Interpolate the cumulative rejection rate at equally spaced quantiles.
    for (int j = 1, k = 0; j < n; ++j) {
        double at = barrier[n] * j / n;
        while (barrier[k + 1] < at) ++k;
        replica(ladder, cold, j).beta =
            beta[k] + (beta[k + 1] - beta[k]) * (at - barrier[k]) / (barrier[k + 1] - barrier[k]);
    }
    ladder.accepted.setZero();
    ladder.attempts.setZero();
}

void exchange_replicas(Tempering& ladder, State& cold, int sweep) {
    for (int j = sweep % 2; j < int(ladder.hot.size()); j += 2) {
        State& a = replica(ladder, cold, j);
        State& b = replica(ladder, cold, j + 1);
        ladder.attempts[j] += cold.chains();
        for (int c = 0; c < cold.chains(); ++c) {
            const double ratio = (a.beta - b.beta) * (b.loglik.row(c).sum() - a.loglik.row(c).sum());
            if (!(std::log(uniform(ladder.exchange[c])) < ratio)) continue;
            ++ladder.accepted[j];
            a.fixed.row(c).swap(b.fixed.row(c));
            a.effects.row(c).swap(b.effects.row(c));
            a.covariance_coordinates.row(c).swap(b.covariance_coordinates.row(c));
            a.loglik.row(c).swap(b.loglik.row(c));
            for (size_t f = 0; f < a.predictors.size(); ++f)
                a.predictors[f].row(c).swap(b.predictors[f].row(c));
        }
    }
}

} // namespace

ReplicaExchange::ReplicaExchange(Scorer& sc, const SamplerOptions& o, bool native_chains) {
    // Reuse the scratch ranges already reserved for parallel chains.
    const int slots = native_chains ? std::min({temperatures, o.cores, o.chains}) : 1;
    for (int w = 0; w < slots; ++w)
        workers.emplace_back(sc, o.chains, o.cores, native_chains ? w * o.cores : -1);
}

SweepStats ReplicaExchange::step(Scorer& sc, SamplerRun& run, std::vector<RNG>& rng, const FrozenSweep& sweep,
                                 int index, bool train) {
    auto& ladder = run.tempering;
    std::array<int, temperatures> active{};
    int count = 1;
    for (int j = 1; j < temperatures; ++j)
        if (train || uniform(ladder.exchange.back()) < 1. / temperatures) active[count++] = j;
    const int slots = std::min(count, int(workers.size()));
    SweepStats stats;
    parallel_for(slots, slots, [&](int slot) {
        auto& w = workers[slot];
        for (int i = slot; i < count; i += slots) {
            if (i == 0) {
                stats = sweep(w.score, run.state, rng, w.levels, index);
                move_modes(w.score, run.state, rng, run.modes);
            } else {
                auto& r = ladder.hot[active[i] - 1];
                sweep(w.score, r.state, r.rngs, w.levels, r.sweeps++);
            }
        }
    });
    for (int w = 0; w < slots; ++w) sc.collect(workers[w].score);
    exchange_replicas(ladder, run.state, index);
    return stats;
}

void ReplicaExchange::calibrate(Scorer& sc, SamplerRun& run, const SamplerOptions& o,
                                const FrozenSweep& sweep) {
    const auto& bank = run.training;
    const int C = o.chains, N = bank.states.size(), n = std::max(64, int(4 * std::sqrt(N)));
    // The scale of log L, unlike the number of sites, reflects the amount
    // of information that must cross each adjacent temperature gap.
    Mat ll(N, C);
    for (int i = 0; i < N; ++i) ll.row(i) = bank.logs[i].rowwise().sum();
    double sd = std::sqrt((ll.rowwise() - ll.colwise().mean()).squaredNorm() / ((N - 1) * C));
    constexpr int hot = temperatures - 1;
    auto& trial = run.tempering;
    trial.exchange = make_rngs(o.seed + 104729, C + 1);
    trial.attempts = trial.accepted = Vec::Zero(hot);
    const double spacing = std::min(-std::log(.55) / hot, 1.5 / sd);
    Scorer pilot(sc, o.cores);
    for (int j = 1; j <= hot; ++j) {
        auto& r = trial.hot.emplace_back();
        // Start each ladder in regions represented by different discarded chains.
        const int at = (2 * j - 1) * N / (2 * hot);
        const auto& h = *bank.states[at];
        State& state = r.state;
        state.fixed.resizeLike(h.fixed);
        state.effects.resizeLike(h.effects);
        state.covariance_coordinates.resizeLike(h.covariance_coordinates);
        state.loglik.resizeLike(bank.logs.front());
        for (int c = 0; c < C; ++c) {
            const int from = (c + j) % C;
            state.fixed.row(c) = h.fixed.row(from);
            state.effects.row(c) = h.effects.row(from);
            state.covariance_coordinates.row(c) = h.covariance_coordinates.row(from);
            state.loglik.row(c) = bank.logs[at].row(from);
        }
        state.predictors = sc.model.predictors(state.fixed, state.effects);
        r.state.beta = std::exp(-j * spacing);
        r.rngs = make_rngs(o.seed + 2009 * j, C);
    }
    auto rng = make_rngs(o.seed + 4091773, C);
    for (int i = 0; i < n; ++i) step(pilot, run, rng, sweep, i, true);
    tune_spacing(trial, run.state);
    for (auto& move : run.modes) move.attempts = move.accepted = 0;
    pilot.stage_cost(Stage::tempering_calibration) = pilot.stage_cost(Stage::production);
    pilot.stage_cost(Stage::production) = {};
    sc.collect(pilot);
}
} // namespace byom
