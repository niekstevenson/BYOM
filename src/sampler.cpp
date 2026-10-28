#include <byom/diagnostics.hpp>
#include <byom/sampler.hpp>
#include <byom/parallel.hpp>
#include "proposal_tape.hpp"
#include <filesystem>
#include <fstream>
#include <tbb/global_control.h>

namespace byom {
namespace {
uint64_t fingerprint(const Model &m, const SamplerOptions &o) {
    std::ostringstream bytes(std::ios::binary);
    Writer a(bytes);
    a(std::string("BYOM-17"), m.target_id, m.response_names, o.chains, o.warmup, o.adapt, o.refit_every, o.population_sweeps, o.early_stop,
      o.seed, o.store_predictors, o.collapsed_every, o.hierarchy_sweeps,
      o.transport_every, o.transport_acceptance);
    a(m.linear_offset);
    for (const auto &f : m.factors)
        a(f.name, f.evaluator, f.data_index, f.observations);
    for (const auto &b : m.fixed)
        a(b.name, b.coefficient_names, b.design, b.prior_mean, b.prior_covariance);
    for (const auto &t : m.terms)
        a(t.name, t.level_names, t.coefficient_names, t.membership, t.design, t.df, t.scale);
    for (const auto &x : m.associations)
        a(x.name, x.fixed, x.term, x.maps);
    for (const auto &x : m.shifts)
        a(x.name, x.positive, x.negative, x.positive_direction, x.negative_direction);
    return checksum(bytes.str());
}
std::vector<RNG> make_rngs(uint64_t seed, int members) {
    std::vector<RNG> out;
    out.reserve(members);
    for (int i = 0; i < members; ++i) {
        std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i), uint32_t(20260928)};
        out.emplace_back(seq);
    }
    return out;
}
double adapted(double old, double rate, double target, double gain) {
    return logistic(logit(std::clamp(old, 1e-12, 1 - 1e-12)) + gain * (rate - target));
}
void record(Movement &m, const KernelStats &s) {
    int n = s.accepted.cols();
    if (!m.accepted.size()) {
        m.accepted = Vec::Zero(n);
        m.attempted = Vec::Zero(n);
        m.squared_jump = Vec::Zero(n);
    }
    m.accepted += s.accepted.colwise().sum().transpose();
    m.attempted.array() += s.accepted.rows();
    m.squared_jump += s.squared_jump.colwise().sum().transpose();
}
void add_scale_history(const Model &m, SamplerRun &run) {
    int width = 0;
    for (const auto &t : m.terms)
        width += t.dimension();
    Mat row(run.state.chains(), width);
    int offset = 0;
    for (const auto &t : m.terms) {
        row.middleCols(offset, t.dimension()) =
            run.state.covariance.middleCols(t.covariance_offset, t.dimension());
        offset += t.dimension();
    }
    run.scale_history.push_back(std::move(row));
    if (run.scale_history.size() > 512)
        run.scale_history.pop_front();
}
void scale_probabilities(const Model &m, SamplerRun &run) {
    if (run.scale_history.empty())
        return;
    int offset = 0;
    for (size_t k = 0; k < m.terms.size(); ++k) {
        const auto &t = m.terms[k];
        Vec p = Vec::Constant(t.dimension(), 1.0 / t.dimension());
        if (run.scale_history.size() >= 6 && run.state.chains() >= 2) {
            std::vector<Mat> trace;
            for (const auto &x : run.scale_history)
                trace.push_back(x.middleCols(offset, t.dimension()));
            Vec ess = bulk_ess(trace);
            for (int j = 0; j < ess.size(); ++j)
                p[j] = 1 / std::max(ess[j], 1.0);
            p /= p.sum();
            p = (0.8 * p.array() + 0.2 / t.dimension()).matrix();
        }
        run.scale_probabilities[k] = p;
        offset += t.dimension();
    }
}
void transport_record(TransportTuning& t, const KernelStats& s, const std::string& stage,
                      bool coordinate) {
    const std::string key = stage + (coordinate ? "_coordinate_" : "_scalar_");
    t.diagnostics[key + "updates"] += 1;
    t.diagnostics[key + "attempted"] += s.accepted.size();
    t.diagnostics[key + "accepted"] += s.accepted.sum();
    t.diagnostics[key + "density_evaluations"] += s.cheap_evaluations;
    t.diagnostics[key + "likelihood_rows"] += s.rows;
    t.diagnostics[key + "squared_jump"] += s.squared_jump.sum();
    t.diagnostics[key + "invalid"] += s.invalid.sum();
    if (coordinate && stage != "production") {
        t.accepted += s.accepted.colwise().sum().transpose();
        t.attempts += s.accepted.rows();
    }
}
// Learn a small population metric; no matrix spans the individual effects.
void fit_transport_metrics(const Model& m, SamplerRun& run,
                           const std::vector<TransportGeometry>& geometry) {
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const auto& term = m.terms[i];
        const auto& g = geometry[i];
        auto& t = run.transport[i];
        const int p = g.columns.size(), q = term.covariance_dimension(), D = p + q;
        Mat reference = Mat::Identity(D, D) / term.levels();
        for (size_t b = 0; b < g.blocks.size(); ++b) {
            const auto& fixed = m.fixed[g.blocks[b]];
            reference.block(g.offsets[b], g.offsets[b], fixed.dimension(), fixed.dimension()) =
                fixed.prior_covariance / term.levels();
        }
        const int n = run.transport_history.size(), C = run.state.chains();
        Mat rows(std::max(n, 1) * C, D);
        for (int k = 0; k < std::max(n, 1); ++k) {
            const Mat& fixed = n ? run.transport_history[k].fixed : run.state.fixed;
            const Mat& covariance = n ? run.transport_history[k].covariance : run.state.covariance;
            for (int j = 0; j < p; ++j) rows.block(k * C, j, C, 1) = fixed.col(g.columns[j]);
            rows.block(k * C, p, C, q) = covariance.middleCols(term.covariance_offset, q);
        }
        t.root = rows.rows() > 1 ? fit_robust_student(rows, reference).scale_chol : cholesky(reference);
        if (!t.steps.size()) {
            t.steps = Vec::Ones(D);
            t.accepted = Vec::Zero(D);
        }
    }
}
// Refine only independence proposals selected for the next window.
void refresh_independence(const Model &m, Scorer &scorer, SamplerRun &run,
                          const std::string &stage) {
    auto uses_independence = [&](int t, int l) {
        const auto &record = run.local.terms[t];
        const int arm = m.terms[t].local_dimension() + 1;
        return record.methods[l] == arm;
    };
    std::vector<int> users(m.factors.size(), 0), selected;
    for (size_t t = 0; t < m.terms.size(); ++t)
        for (int l = 0; l < m.terms[t].levels(); ++l)
            if (uses_independence(t, l))
                for (int f : m.terms[t].level_factors[l])
                    ++users[f];
    Vec rows = Vec::Zero(m.factors.size());
    for (int f = 0; f < int(users.size()); ++f)
        if (users[f]) {
            selected.push_back(f);
            rows[f] = scorer.factor_cost[m.factors[f].name].factor_rows;
        }
    if (selected.empty())
        return;
    Guide fresh = fit_quadratic(scorer, run.state, run.independent_guide.components.size(),
                               stage, selected);
    for (int f : selected) {
        rows[f] = scorer.factor_cost[m.factors[f].name].factor_rows - rows[f];
        for (size_t c = 0; c < fresh.components.size(); ++c) {
            run.independent_guide.components[c].anchors[f] = std::move(fresh.components[c].anchors[f]);
            run.independent_guide.components[c].gradients[f] = std::move(fresh.components[c].gradients[f]);
            run.independent_guide.components[c].precisions[f] = std::move(fresh.components[c].precisions[f]);
        }
    }
    for (size_t t = 0; t < m.terms.size(); ++t)
        for (int l = 0; l < m.terms[t].levels(); ++l)
            if (uses_independence(t, l))
                for (int f : m.terms[t].level_factors[l])
                    run.local.terms[t].rows[l] += rows[f] / users[f];
    run.local.previous_rows += rows.sum();
}
struct SweepStats {
    std::vector<KernelStats> fixed, terms, coordinate, scalar;
    std::vector<std::vector<uint64_t>> level_rows;
    uint64_t rows = 0;
    Vec fixed_jump, other_jump;
};
// Fitted coefficient locations, unchanged by centered hierarchy updates.
Mat location_projection(const Model& m) {
    const int p = m.fixed_dimension;
    Mat gram = Mat::Zero(p, p), cross = Mat::Zero(p, m.effect_dimension);
    for (int f = 0; f < m.factor_count(); ++f) {
        Mat x(m.response_count(), p);
        for (const auto& b : m.fixed) x.middleCols(b.offset, b.dimension()) = b.design[f];
        gram.noalias() += x.transpose() * x;
        for (const auto& t : m.terms)
            if (t.membership[f] >= 0)
                cross.middleCols(t.effect_offset + t.membership[f] * t.dimension(), t.dimension()).noalias() +=
                    x.transpose() * t.design[f];
    }
    const auto decomposition = gram.completeOrthogonalDecomposition();
    Mat projection(p, p + m.effect_dimension);
    if (decomposition.rank() == p) projection.leftCols(p).setIdentity();
    else projection.leftCols(p) = decomposition.solve(gram);
    projection.rightCols(m.effect_dimension) = decomposition.solve(cross);
    return projection;
}
void update_fixed_allocation(const Model& m, FixedAllocation& a, const std::vector<bool>& associated) {
    if (!a.other_rows) return;
    const double gain = std::pow(++a.windows + 1., -.6);
    a.other_rate += gain * (a.other_jump / a.other_rows - a.other_rate);
    for (size_t i = 0; i < m.fixed.size(); ++i) {
        const auto& b = m.fixed[i];
        if (!associated[i] || !a.fixed_rows[i]) continue;
        auto rate = a.fixed_rate.segment(b.offset, b.dimension());
        rate += gain * (a.fixed_jump.segment(b.offset, b.dimension()) / a.fixed_rows[i] - rate);
        double probability = -1;
        for (int j = 0; j < b.dimension(); ++j) {
            const double other = a.other_rate[b.offset + j];
            if (rate[j] + other > 0)
                probability = std::max(probability, rate[j] / (rate[j] + other));
        }
        // Retain a block when it serves any coordinate; average noisy windows.
        if (probability >= 0) a.probability[i] += gain * (probability - a.probability[i]);
    }
    a.fixed_jump.setZero(); a.other_jump.setZero(); a.fixed_rows.setZero(); a.other_rows = 0;
}
using Methods = std::vector<std::vector<int>>;
SweepStats transition(const Model& m, Scorer& scorer, State& state, std::vector<RNG>& rngs,
                      const SamplerRun& tuning, const std::vector<std::vector<int>>& methods,
                      int index, const std::string& stage,
                      const std::vector<TransportGeometry>& geometry,
                      const std::vector<FixedGuide>& fixed_geometry, const SamplerOptions& o,
                      const std::vector<bool>& associated, LevelExecutor& levels,
                      const LocalTransport* local_transport, const Mat& location) {
    SweepStats out;
    out.fixed.resize(m.fixed.size());
    out.terms.resize(m.terms.size());
    out.coordinate.resize(m.terms.size());
    out.scalar.resize(m.terms.size());
    if (stage != "adaptation")
        for (const auto& t : m.terms) out.level_rows.emplace_back(t.levels(), 0);
    const auto before = scorer.cost.factor_rows;
    centered_updates(m, state, rngs, o.cores);
    const bool learning = stage != "production" && location.size();
    Mat location_before;
    auto fitted_location = [&]() -> Mat {
        return state.fixed * location.leftCols(m.fixed_dimension).transpose() +
               state.effects * location.rightCols(m.effect_dimension).transpose();
    };
    if (learning) out.fixed_jump = Vec::Zero(m.fixed_dimension);
    const int due = m.fixed.empty() ? -1 : index % m.fixed.size();
    int phase = 0;
    for (size_t i = 0; i < m.fixed.size(); ++i)
        if (!associated[i] || (int(i) == due &&
            std::floor((index / m.fixed.size() + 1) * tuning.fixed_allocation.probability[i]) >
            std::floor((index / m.fixed.size()) * tuning.fixed_allocation.probability[i]))) {
            const auto& b = m.fixed[i];
            Mat previous;
            if (learning) previous = state.fixed.middleCols(b.offset, b.dimension());
            scorer.proposal_order = {phase++, 0, 0};
            out.fixed[i] = fixed_update(m, scorer, state, rngs, i, tuning.fixed_scales[i], fixed_geometry[i], stage,
                                       m.terms.empty() ? local_transport : nullptr);
            if (learning)
                out.fixed_jump.segment(b.offset, b.dimension()) =
                    ((state.fixed.middleCols(b.offset, b.dimension()) - previous) *
                     location.block(b.offset, b.offset, b.dimension(), b.dimension()).transpose())
                        .array().square().colwise().sum().transpose();
        }
    if (learning) location_before = fitted_location();
    LevelObserver observe;
    if (stage != "adaptation")
        observe = [&](int term, int level, int, uint64_t rows) {
            out.level_rows[term][level] += rows;
        };
    for (size_t i = 0; i < m.terms.size(); ++i) {
        scorer.proposal_order = {phase++, 0, 0};
        if ((index + 1) % o.collapsed_every == 0)
            out.terms[i] = collapsed_update(m, scorer, state, rngs, i, tuning.term_scales[i],
                methods[i], tuning.guidance.guide, tuning.independent_guide, stage, observe, local_transport);
        else
            out.terms[i] = levels.update(state, rngs, i, tuning.term_scales[i],
                methods[i], tuning.guidance.guide, tuning.independent_guide, stage, observe, local_transport);
    }
    // Recenter population/effects and refresh covariance without changing predictors.
    gibbs_sweeps(m, state, rngs, o.hierarchy_sweeps, false, 1);
    if (!m.shifts.empty()) gibbs_sweeps(m, state, rngs, 8, true, o.cores);
    for (size_t i = 0; i < m.terms.size(); ++i) {
        if (index % o.transport_every == 0) {
            scorer.proposal_order = {phase++, 0, 0};
            out.coordinate[i] = coordinate_transport(m, scorer, state, rngs, i,
                tuning.guidance.guide, geometry[i], tuning.transport[i].root, tuning.transport[i].steps,
                stage, o.cores);
        }
        scorer.proposal_order = {phase++, 0, 0};
        Vec p = stage == "warmup" ? Vec::Constant(m.terms[i].dimension(), 1. / m.terms[i].dimension())
                                  : tuning.scale_probabilities[i];
        out.scalar[i] = scalar_transport(m, scorer, state, rngs, i, tuning.guidance.guide,
            geometry[i], p, stage, o.cores);
    }
    out.rows = scorer.cost.factor_rows - before;
    if (learning)
        out.other_jump = (fitted_location() - location_before)
                            .array().square().colwise().sum().transpose();
    return out;
}
void observe_sweep(const Model& m, SamplerRun& run, const SweepStats& stats,
                   const Methods& methods, int index, const std::string& stage,
                   bool adapt, const SamplerOptions& o) {
    const bool epoch = adapt && stage == "adaptation";
    const bool tune = adapt && !epoch;
    if (stats.fixed_jump.size()) {
        auto& allocation = run.fixed_allocation;
        allocation.fixed_jump += stats.fixed_jump;
        allocation.other_jump += stats.other_jump;
        allocation.other_rows += stats.rows;
        for (size_t i = 0; i < stats.fixed.size(); ++i) {
            allocation.fixed_rows[i] += stats.fixed[i].rows;
            allocation.other_rows -= stats.fixed[i].rows;
        }
    }
    for (size_t i = 0; i < m.fixed.size(); ++i) {
        if (!stats.fixed[i].accepted.size()) continue;
        const Mat& acceptance = stats.fixed[i].accepted;
        if (epoch && !(m.terms.empty() && !run.local_transport.empty())) {
            run.epoch.fixed(i,0) += acceptance.sum();
            run.epoch.fixed(i,1) += acceptance.size();
        }
        if (tune) run.fixed_scales[i] = adapted(run.fixed_scales[i], acceptance.mean(),
                                               .35, std::pow(index + 1., -.6));
        if (stage == "production") record(run.fixed_movement[m.fixed[i].name], stats.fixed[i]);
    }
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const Mat& acceptance = stats.terms[i].accepted;
        if (stage != "adaptation")
            for (int g = 0; g < m.terms[i].levels(); ++g)
                run.local.observe_level(i, g, methods[i][g], stats.level_rows[i][g]);
        if (tune) {
            Vec gains = run.local.scale_gain(i);
            for (int g = 0; g < m.terms[i].levels(); ++g)
                if (methods[i][g] == 0)
                    run.term_scales[i][g] = adapted(run.term_scales[i][g], acceptance.col(g).mean(), .35, gains[g]);
        }
        if (stage == "production") record(run.term_movement[m.terms[i].name], stats.terms[i]);
        if (index % o.transport_every == 0)
            transport_record(run.transport[i], stats.coordinate[i], stage, true);
        transport_record(run.transport[i], stats.scalar[i], stage, false);
    }
    if (adapt) ++run.windows.sweeps;
    if (tune) run.local.observe_sweep(m, run.state, stats.rows);
}
void update_epoch_tuning(SamplerRun& run, const SamplerOptions& o) {
    auto& epoch = run.epoch;
    constexpr double window_gain = 3;
    const double gain = window_gain * std::pow(run.windows.completed + 1., -.6);
    for (size_t i=0; i<run.fixed_scales.size(); ++i)
        if (epoch.fixed(i,1) > 0)
            run.fixed_scales[i] = adapted(run.fixed_scales[i], epoch.fixed(i,0)/epoch.fixed(i,1), .35, gain);
    for (auto& t : run.transport) {
        if (!t.attempts) continue;
        const double gain = 2 * std::pow(++t.windows, -.6);
        t.steps.array() *= (gain * (t.accepted.array() / t.attempts - o.transport_acceptance)).exp();
        t.accepted.setZero();
        t.attempts = 0;
    }
    epoch.fixed.setZero();
}
bool learning_stable(const Model& m, SamplerRun& run, PhaseLearning& phase,
                     int completed, bool initial, int cores) {
    const auto start = std::chrono::steady_clock::now();
    std::vector<double> values;
    for (double scale : run.fixed_scales) values.push_back(std::log(scale));
    for (const auto& t : run.transport) {
        for (int j = 0; j < t.steps.size(); ++j) {
            values.push_back(std::log(t.steps[j]));
            values.push_back(std::log(t.root(j,j)));
            for (int k = 0; k < j; ++k)
                values.push_back(t.root(j,k) / t.root.row(j).head(j + 1).norm());
        }
    }
    for (double p : run.fixed_allocation.probability) values.push_back(p);
    Vec tuning = Eigen::Map<Vec>(values.data(), values.size());
    double change = phase.tuning.size() ? (tuning - phase.tuning).cwiseAbs().maxCoeff()
                                      : std::numeric_limits<double>::infinity();
    phase.tuning = std::move(tuning);
    const int count = std::min(completed, int(run.transport_history.size()));
    if (count < 128) return false;
    const int width = m.fixed_dimension + m.effect_dimension + m.covariance_dimension;
    std::vector<Mat> trace(count, Mat(run.state.chains(), width));
    Mat lower = Mat::Constant(run.state.chains(), width, std::numeric_limits<double>::infinity()), upper = -lower;
    for (int i = 0; i < count; ++i) {
        const auto& state = run.transport_history[run.transport_history.size() - count + i];
        trace[i] << state.fixed, state.effects, state.covariance;
        lower = lower.cwiseMin(trace[i]);
        upper = upper.cwiseMax(trace[i]);
    }
    const Vec rhat = rank_rhat(trace, cores), ess = bulk_ess(trace, cores);
    const double minimum_ess = (upper.array() > lower.array()).all() ? ess.minCoeff() : 0;
    const double spread_ess = initial ? std::numeric_limits<double>::quiet_NaN()
                                      : folded_ess(trace, cores).minCoeff();
    int dimension = 1;
    for (const auto& b : m.fixed) dimension = std::max(dimension, b.dimension());
    for (const auto& t : m.terms) dimension = std::max(dimension, t.local_dimension());
    const bool stable = rhat.maxCoeff() < (initial ? 1.2 : 1.1) &&
        (initial ? minimum_ess : std::min(minimum_ess, spread_ess)) >=
            (initial ? 2 : 12) * (dimension + 1) && (initial || change < .15);
    phase.stable_windows = stable ? phase.stable_windows + 1 : 0;
    Vec event(6);
    event << completed, rhat.maxCoeff(), minimum_ess, spread_ess, change, phase.stable_windows;
    phase.history.push_back(std::move(event));
    phase.stopped = phase.stable_windows >= 2;
    phase.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return phase.stopped;
}
void copy_chain(State& to, int destination, const State& from, int source) {
    to.fixed.row(destination) = from.fixed.row(source);
    to.effects.row(destination) = from.effects.row(source);
    to.covariance.row(destination) = from.covariance.row(source);
    to.loglik.row(destination) = from.loglik.row(source);
    for (size_t f = 0; f < from.predictors.size(); ++f)
        to.predictors[f].row(destination) = from.predictors[f].row(source);
}
struct ChainExecutor {
    struct Step {
        State state;
        SweepStats stats;
        ProposalTape proposals;
    };
    struct Chain {
        Scorer scorer;
        State state;
        std::vector<RNG> rngs{1};
        std::vector<Step> steps;
        LevelExecutor levels;
        Chain(const Model& m, const std::vector<Likelihood>& callbacks, int cores, int first)
            : scorer(m, callbacks, cores, first), levels(scorer, 1, cores) {
            state.fixed.resize(1, m.fixed_dimension); state.effects.resize(1, m.effect_dimension);
            state.covariance.resize(1, m.covariance_dimension); state.loglik.resize(1, m.factor_count());
            state.predictors.assign(m.factor_count(), Mat(1, m.response_count()));
        }
    };
    const Model& model;
    Scorer& shared;
    int cores, slots, per_chain;
    std::vector<std::unique_ptr<Chain>> chains;
    const SamplerOptions& options;
    const std::vector<bool>& associated;
    const Mat& location;
    ChainExecutor(const Model& m, Scorer& scorer, const SamplerOptions& o, const std::vector<bool>& associated, const Mat& location)
        : model(m), shared(scorer), cores(o.cores), slots(std::min(o.chains, o.cores)),
          per_chain(o.cores), options(o), associated(associated), location(location) {
        // Each chain may borrow the full shared thread pool; only scratch is reserved.
        for (int c=0; c<o.chains; ++c) {
            chains.emplace_back(new Chain(m, shared.evaluators, per_chain, (c % slots) * per_chain));
        }
    }
    void charge() {
        for (auto& chain : chains) shared.collect(chain->scorer);
    }
    void advance(SamplerRun& run, const Methods& methods, int count,
                       int index, const std::string& stage,
                       const std::vector<TransportGeometry>& geometry, const std::vector<FixedGuide>& fixed_geometry,
                       const LocalTransport* local_transport) {
        try {
            parallel_for(cores, slots, [&](int slot) {
                // Chains sharing a scratch slot execute sequentially when chains > cores.
                for (int c=slot; c<int(chains.size()); c+=slots) {
                    auto& chain = *chains[c];
                    copy_chain(chain.state, 0, run.state, c); chain.rngs[0] = run.rngs[c];
                    chain.steps.resize(count);
                    for (int i=0; i<count; ++i) {
                        auto& step = chain.steps[i];
                        step.proposals.keys.clear(); step.proposals.values.clear();
                        chain.scorer.observer = shared.observer ? ProposalObserver([&chain, &step](int f, const Mat& x, const Mat& y, const Vec& a, const Vec& b) {
                            step.proposals.append(chain.scorer.proposal_order, f, x, y, a, b);
                        }) : ProposalObserver{};
                        step.stats = transition(model, chain.scorer, chain.state, chain.rngs, run, methods,
                                                index + i, stage, geometry, fixed_geometry, options, associated, chain.levels, local_transport, location);
                        if (i + 1 < count) {
                            step.state.fixed = chain.state.fixed;
                            step.state.effects = chain.state.effects;
                            step.state.covariance = chain.state.covariance;
                            step.state.loglik = chain.state.loglik;
                            if (stage == "warmup" || (stage == "production" && options.store_predictors))
                                step.state.predictors = chain.state.predictors;
                            else
                                step.state.predictors.clear();
                        }
                    }
                }
            });
        } catch (...) { charge(); throw; }
        charge();
        for (size_t c=0; c<chains.size(); ++c)
            run.rngs[c] = chains[c]->rngs[0];
    }
    SweepStats merge(SamplerRun& run, int sweep) {
        for (size_t c=0; c<chains.size(); ++c)
            copy_chain(run.state, c, sweep + 1 == int(chains[c]->steps.size())
                ? chains[c]->state : chains[c]->steps[sweep].state, 0);
        SweepStats out = chains[0]->steps[sweep].stats;
        auto join = [&](std::vector<KernelStats>& target, auto member) {
            for (size_t j = 0; j < target.size(); ++j) {
                auto& t = target[j];
                if (!t.accepted.size()) continue;
                for (auto field : {&KernelStats::accepted, &KernelStats::squared_jump}) {
                    auto& matrix = t.*field;
                    matrix.resize(chains.size(), matrix.cols());
                    for (size_t c = 0; c < chains.size(); ++c)
                        matrix.row(c) = (chains[c]->steps[sweep].stats.*member)[j].*field;
                }
                if (t.invalid.size()) {
                    t.invalid.resize(chains.size());
                    for (size_t c = 0; c < chains.size(); ++c)
                        t.invalid[c] = (chains[c]->steps[sweep].stats.*member)[j].invalid[0];
                }
                t.rows = t.cheap_evaluations = 0;
                for (const auto& chain : chains) {
                    t.rows += (chain->steps[sweep].stats.*member)[j].rows;
                    t.cheap_evaluations += (chain->steps[sweep].stats.*member)[j].cheap_evaluations;
                }
            }
        };
        join(out.fixed, &SweepStats::fixed);
        join(out.terms, &SweepStats::terms);
        join(out.coordinate, &SweepStats::coordinate);
        join(out.scalar, &SweepStats::scalar);
        out.rows = 0;
        out.fixed_jump.setZero(); out.other_jump.setZero();
        for (auto& r : out.level_rows) std::fill(r.begin(), r.end(), 0);
        for (const auto& chain : chains) {
            const auto& s = chain->steps[sweep].stats;
            out.rows += s.rows;
            out.fixed_jump += s.fixed_jump; out.other_jump += s.other_jump;
            for (size_t t = 0; t < out.level_rows.size(); ++t)
                for (size_t g = 0; g < out.level_rows[t].size(); ++g)
                    out.level_rows[t][g] += s.level_rows[t][g];
        }
        if (shared.observer) {
            std::vector<int> next(chains.size()), end(chains.size());
            for (size_t c = 0; c < chains.size(); ++c)
                end[c] = chains[c]->steps[sweep].proposals.keys.size();
            Mat x(1, model.response_count()), y(1, model.response_count());
            Vec a(1), b(1);
            // Reproduce the batched kernel's event order, independent of completion time.
            for (;;) {
                int first = -1;
                for (size_t c = 0; c < chains.size(); ++c)
                    if (next[c] < end[c] && (first < 0 || chains[c]->steps[sweep].proposals.keys[next[c]] <
                                                        chains[first]->steps[sweep].proposals.keys[next[first]]))
                        first = c;
                if (first < 0) break;
                const int begin = next[first]++;
                while (next[first] < end[first] &&
                       chains[first]->steps[sweep].proposals.keys[next[first]] == chains[first]->steps[sweep].proposals.keys[begin])
                    ++next[first];
                chains[first]->steps[sweep].proposals.replay(begin, next[first], x, y, a, b, shared.observer);
            }
        }
        return out;
    }
};

} // namespace
void save_checkpoint(const std::string &path, const SamplerRun &run) {
    std::ostringstream memory(std::ios::binary);
    Writer archive(memory);
    archive(run);
    std::string payload = memory.str();
    std::filesystem::path destination(path);
    if (destination.has_parent_path())
        std::filesystem::create_directories(destination.parent_path());
    auto temp = destination;
    temp += ".tmp";
    try {
        std::ofstream file(temp, std::ios::binary | std::ios::trunc);
        Writer header(file);
        header(std::string("BYOM-native-checkpoint-15"), uint32_t(0x01020304),
               uint64_t(payload.size()), checksum(payload));
        file.write(payload.data(), payload.size());
        file.flush();
        if (!file)
            throw std::runtime_error("checkpoint write failed");
        file.close();
        std::filesystem::rename(temp, destination);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        throw;
    }
}
SamplerRun load_checkpoint(const std::string &path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open checkpoint");
    Reader header(file, std::filesystem::file_size(path));
    std::string magic;
    uint32_t endian;
    uint64_t size, digest;
    header(magic, endian, size, digest);
    if (magic != "BYOM-native-checkpoint-15" || endian != 0x01020304)
        throw std::runtime_error("unsupported native checkpoint format");
    if (size > std::filesystem::file_size(path))
        throw std::runtime_error("invalid checkpoint payload size");
    std::string payload(size, '\0');
    file.read(payload.data(), size);
    if (!file || checksum(payload) != digest || file.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("checkpoint integrity check failed");
    std::istringstream memory(payload, std::ios::binary);
    Reader archive(memory, payload.size());
    SamplerRun result;
    archive(result);
    if (!archive.complete())
        throw std::runtime_error("checkpoint contains extra data");
    return result;
}
SamplerRun sample_mcmc(const Model &m, Scorer &scorer, const SamplerOptions &o,
                       const Progress &progress) {
    if (o.chains < 1 || o.iterations < 1 || o.warmup < 0 || o.adapt < 0 || o.refit_every < 0 || o.population_sweeps < -1 ||
        o.checkpoint_every < 1 || o.cores < 1 || o.collapsed_every < 1 ||
        o.hierarchy_sweeps < 0 || o.transport_every < 1)
        throw std::invalid_argument("invalid sampler counts");
    if (!m.terms.empty() && o.warmup < 8)
        throw std::invalid_argument("random effects require at least eight warmup sweeps");
    if (!(o.transport_acceptance > 0 && o.transport_acceptance < 1))
        throw std::invalid_argument("transport_acceptance must be between zero and one");
    if (!o.checkpoint.empty() && m.target_id.empty())
        throw std::invalid_argument("checkpointing requires target_id");
    if (o.resume && o.checkpoint.empty())
        throw std::invalid_argument("resume requires a checkpoint path");
    if (!o.resume && !o.checkpoint.empty() && std::filesystem::exists(o.checkpoint))
        throw std::invalid_argument("checkpoint exists; use resume=true");
    auto start = std::chrono::steady_clock::now();
    tbb::global_control parallel_limit(tbb::global_control::max_allowed_parallelism, o.cores);
    const bool native_chains = o.cores > 1 && o.chains > 1 &&
        std::all_of(scorer.evaluators.begin(), scorer.evaluators.end(),
                    [](const auto& p) { return bool(p.evaluate_worker); });
    const bool learn_length = o.early_stop && (m.fixed_dimension || m.effect_dimension);
    scorer.prepare(o.cores, native_chains ? o.cores * std::min(o.chains, o.cores) : o.cores);
    SamplerRun run;
    double prior_wall = 0;
    const uint64_t identity = fingerprint(m, o);
    if (o.resume) {
        run = load_checkpoint(o.checkpoint);
        if (run.fingerprint != identity)
            throw std::invalid_argument("checkpoint target or sampler settings differ");
        if (run.draws.fixed.size() > size_t(o.iterations) || run.warmup_completed > o.warmup || run.adapt_completed > o.adapt)
            throw std::invalid_argument("checkpoint exceeds requested horizon");
        if (run.state.fixed.cols() != m.fixed_dimension ||
            run.state.effects.cols() != m.effect_dimension ||
            run.state.covariance.cols() != m.covariance_dimension ||
            run.state.fixed.rows() != static_cast<int>(run.rngs.size()) ||
            run.state.effects.rows() != run.state.fixed.rows() ||
            run.state.covariance.rows() != run.state.fixed.rows())
            throw std::runtime_error("checkpoint coefficient dimensions differ");
        auto rebuilt = m.predictors(run.state.fixed, run.state.effects);
        if (rebuilt.size() != run.state.predictors.size())
            throw std::runtime_error("checkpoint predictor dimensions differ");
        for (size_t f = 0; f < rebuilt.size(); ++f) {
            const Mat &cached = run.state.predictors[f];
            if (rebuilt[f].rows() != cached.rows() || rebuilt[f].cols() != cached.cols() ||
                ((rebuilt[f] - cached).array().abs() > 1e-12 + 1e-12 * cached.array().abs()).any())
                throw std::runtime_error("checkpoint predictor cache differs");
        }
        scorer.cost = run.cost;
        scorer.factor_cost = run.factor_cost;
        scorer.kernel_cost = run.kernel_cost;
        scorer.stage_cost = run.stage_cost;
        scorer.evaluator_cost = run.evaluator_cost;
        Mat checked = scorer.initial_panel(run.state.predictors, "resume_check", "resume");
        if (checked.rows() != run.state.loglik.rows() ||
            checked.cols() != run.state.loglik.cols() ||
            (checked.array() != run.state.loglik.array()).any())
            throw std::runtime_error("checkpoint likelihood cache differs from supplied target");
        prior_wall = run.wall_seconds;
    } else {
        run.fingerprint = identity;
        run.windows.rng.seed(o.seed + 73184);
        run.stability = PopulationStability(o.seed);
        run.population_completed = o.population_sweeps == 0;
        run.rngs =
            make_rngs(o.seed, run.population_completed ? o.chains : population_size(m, o.chains));
        run.state = initialize(m, scorer, run.rngs);
        run.fixed_scales.assign(m.fixed.size(), 0.5);
        run.fixed_allocation.probability = Vec::Ones(m.fixed.size());
        run.fixed_allocation.fixed_rows = Vec::Zero(m.fixed.size());
        for (Vec* x : {&run.fixed_allocation.fixed_jump, &run.fixed_allocation.other_jump,
                       &run.fixed_allocation.fixed_rate, &run.fixed_allocation.other_rate})
            *x = Vec::Zero(m.fixed_dimension);
        run.transport.resize(m.terms.size());
        for (const auto &t : m.terms) {
            run.term_scales.push_back(Vec::Constant(t.levels(), 0.5));
            run.scale_probabilities.push_back(Vec::Constant(t.dimension(), 1.0 / t.dimension()));
        }
        run.epoch.fixed = Mat::Zero(m.fixed.size(), 2);
    }
    auto save = [&]() {
        run.cost = scorer.cost;
        run.factor_cost = scorer.factor_cost;
        run.kernel_cost = scorer.kernel_cost;
        run.stage_cost = scorer.stage_cost;
        run.evaluator_cost = scorer.evaluator_cost;
        run.wall_seconds =
            prior_wall +
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        if (!o.checkpoint.empty())
            save_checkpoint(o.checkpoint, run);
    };
    auto notify = [&](const std::string &stage, int iteration) {
        if (progress)
            progress(stage, iteration);
    };
    bool at_boundary = true;
    try {
        if (!run.population_completed) {
            save();
            while (o.population_sweeps < 0 ? !run.stability.stopped
                                           : run.population_sweeps < o.population_sweeps) {
                notify("construction", run.population_sweeps);
                at_boundary = false;
                auto stats = population_sweep(m, scorer, run.state, run.rngs, o.cores);
                ++run.population_sweeps;
                run.population_reference_fits += stats.reference_fits;
                for (const auto &b : stats.brackets)
                    for (int n : b.second)
                        run.population_brackets += n;
                if (o.population_sweeps < 0)
                    run.stability.observe(m, run.state, run.population_sweeps);
                at_boundary = true;
                if (run.population_sweeps % 25 == 0)
                    save();
            }
            if (run.guidance.guide.components.empty())
                run.guidance.guide = fit_quadratic(scorer, run.state, 4);
            auto reduced = reduce_population(m, run.state, run.rngs, run.guidance.guide, o.chains);
            run.state = std::move(reduced.state);
            run.rngs = std::move(reduced.rngs);
            run.population_completed = true;
            run.stability.comparison = {};
            for (auto& event : run.stability.history) event.bootstrap.resize(0);
            save();
        }
        if (!run.guides_ready) {
            Guide guide = run.guidance.guide.components.empty()
                              ? fit_quadratic(scorer, run.state, std::min(4, o.chains))
                              : run.guidance.guide;
            run.guidance = GuideController(guide, o.seed);
            run.local = LocalController(m, o.chains, o.seed);
            run.independent_guide = run.guidance.guide;
            run.independent_guide.components.resize(std::min(
                int(run.independent_guide.components.size()), o.chains));
            run.guides_ready = true;
            save();
        }
        std::vector<TransportGeometry> geometry;
        std::vector<FixedGuide> fixed_geometry;
        auto refresh_geometry = [&] {
            geometry.clear();
            fixed_geometry.clear();
            for (const auto& block : m.fixed)
                fixed_geometry.emplace_back(block, run.guidance.guide);
            for (int t = 0; t < int(m.terms.size()); ++t)
                geometry.push_back(transport_geometry(m, t, run.guidance.guide));
        };
        refresh_geometry();
        if (!run.transport.empty() && !run.transport[0].root.size())
            fit_transport_metrics(m, run, geometry);
        if (!run.production_started && !(m.terms.empty() && !run.local_transport.empty()))
            scorer.observer = [&](int f, const Mat &x, const Mat &y, const Vec &a, const Vec &b) {
                run.guidance.observe(f, x, y, a, b);
            };
        std::vector<bool> associated(m.fixed.size(), false);
        for (const auto& a : m.associations) associated[a.fixed] = true;
        Mat location;
        if (!run.production_started && !m.associations.empty()) location = location_projection(m);
        std::unique_ptr<ChainExecutor> executor;
        std::unique_ptr<LevelExecutor> levels;
        if (native_chains) executor.reset(new ChainExecutor(m, scorer, o, associated, location));
        else levels.reset(new LevelExecutor(scorer, o.chains, o.cores));
        Methods full;
        for (const auto& term : m.terms)
            full.emplace_back(term.levels(), term.local_dimension());
        auto advance = [&](int index, const std::string& stage, bool adapt, int count,
                           const auto& observe) {
            const Methods warmup = stage == "warmup" ? run.local.methods() : Methods{};
            const Methods& methods = stage == "warmup" ? warmup : full;
            const auto* map = run.local_transport.empty() ? nullptr : &run.local_transport;
            if (executor) executor->advance(run,methods,count,index,stage,geometry,fixed_geometry,map);
            for (int i=0; i<count; ++i) {
                auto stats = executor ? executor->merge(run,i)
                    : transition(m,scorer,run.state,run.rngs,run,methods,index+i,stage,geometry,fixed_geometry,o,associated,*levels,map,location);
                observe_sweep(m,run,stats,methods,index+i,stage,adapt,o);
                observe();
            }
        };
        while (run.warmup_completed < o.warmup && !run.warmup_learning.stopped) {
            notify("warmup", run.warmup_completed);
            at_boundary = false;
            advance(run.warmup_completed,"warmup",true,1,[&] {
                ++run.warmup_completed;
                if (!m.fixed.empty() || !m.terms.empty()) {
                    run.transport_history.emplace_back(run.state);
                    if (run.transport_history.size() > 512) run.transport_history.pop_front();
                }
                bool final = run.warmup_completed == o.warmup;
                if (run.windows.sweeps >= run.windows.length || final) {
                    update_fixed_allocation(m, run.fixed_allocation, associated);
                    update_epoch_tuning(run, o);
                    fit_transport_metrics(m, run, geometry);
                    if (learn_length && !final)
                        final = learning_stable(m, run, run.warmup_learning, run.warmup_completed,
                                                o.adapt > 0, o.cores);
                    run.local.update(run.windows.sweeps, final, o.cores);
                    run.windows.finish(final);
                    run.guidance.update(final && o.adapt == 0, o.cores);
                    refresh_geometry();
                    if (!final) refresh_independence(m, scorer, run, "warmup");
                }
                if (!m.terms.empty() && o.warmup >= 6 && o.chains >= 2) {
                    add_scale_history(m, run);
                    if (final) {
                        scale_probabilities(m, run);
                        run.scale_history.clear();
                    }
                }
            });
            at_boundary = true;
            if (run.warmup_completed % o.checkpoint_every == 0 || run.warmup_completed == o.warmup || run.warmup_learning.stopped)
                save();
        }
        if (!run.production_started) {
            run.warmup_learning.tuning.resize(0);
            run.independent_guide.components.clear();
            if (!m.fixed.empty() || !m.terms.empty()) {
                auto refit_map = [&] {
                    run.local_transport = LocalTransport(m, run.guidance.guide, run.transport_history, o.cores, o.collapsed_every);
                    // Fixed-only maps learn directly from coefficient draws.
                    if (m.terms.empty()) scorer.observer = {};
                };
                if (run.local_transport.empty() && run.transport_history.size() > 1) {
                    at_boundary = false;
                    refit_map();
                    if (m.terms.empty() && !o.refit_every && !learn_length) run.transport_history.clear();
                    at_boundary = true;
                    save();
                }
                auto refresh_adapt_guides = [&] {
                    if (m.terms.empty() && !run.local_transport.empty()) return;
                    run.guidance.update(run.adapt_completed == o.adapt || run.adapt_learning.stopped, o.cores);
                    refresh_geometry();
                };
                while (run.adapt_completed < o.adapt && !run.adapt_learning.stopped) {
                    notify("adaptation", run.adapt_completed);
                    at_boundary = false;
                    const int remaining = o.adapt - run.adapt_completed;
                    const int until_refit = o.refit_every
                        ? o.refit_every - run.adapt_completed % o.refit_every : remaining;
                    const int count = std::min({remaining, run.windows.length - run.windows.sweeps, until_refit,
                        o.checkpoint_every - run.adapt_completed % o.checkpoint_every});
                    advance(run.warmup_completed + run.adapt_completed, "adaptation", true, count, [&] {
                        ++run.adapt_completed;
                        if (!m.terms.empty() || o.refit_every || learn_length) {
                            run.transport_history.emplace_back(run.state);
                            if (run.transport_history.size() > 512) run.transport_history.pop_front();
                        }
                        if (o.chains >= 2) add_scale_history(m, run);
                        if (run.windows.sweeps >= run.windows.length) {
                            update_fixed_allocation(m, run.fixed_allocation, associated);
                            update_epoch_tuning(run, o);
                            fit_transport_metrics(m, run, geometry);
                            scale_probabilities(m, run);
                            if (learn_length && run.adapt_completed < o.adapt)
                                learning_stable(m, run, run.adapt_learning, run.adapt_completed, false, o.cores);
                            run.windows.finish(run.adapt_completed == o.adapt || run.adapt_learning.stopped);
                            refresh_adapt_guides();
                        }
                    });
                    if (o.refit_every && !run.adapt_learning.stopped && run.adapt_completed < o.adapt && run.adapt_completed % o.refit_every == 0)
                        refit_map();
                    at_boundary = true;
                    save();
                }
                at_boundary = false;
                if (run.windows.sweeps) {
                    update_fixed_allocation(m, run.fixed_allocation, associated);
                    update_epoch_tuning(run, o);
                    fit_transport_metrics(m, run, geometry);
                    run.windows.finish(true);
                    refresh_adapt_guides();
                }
                scale_probabilities(m, run);
                for (size_t t = 0; t < m.terms.size(); ++t)
                    std::fill(run.local.terms[t].methods.begin(), run.local.terms[t].methods.end(), m.terms[t].local_dimension());
            } else {
                run.local.update(0, true, o.cores);
            }
            scorer.observer = {};
            run.guidance.finish();
            run.scale_history.clear();
            run.transport_history.clear();
            run.adapt_learning.tuning.resize(0);
            location.resize(0, 0);
            run.production_started = true;
            at_boundary = true;
            save();
        }
        while (run.draws.fixed.size() < size_t(o.iterations)) {
            int index = run.warmup_completed + run.adapt_completed + run.draws.fixed.size();
            notify("production", run.draws.fixed.size());
            at_boundary = false;
            const int completed = run.draws.fixed.size();
            const int count = std::min({o.iterations - completed,
                o.checkpoint_every - completed % o.checkpoint_every,
                run.windows.length});
            advance(index,"production",false,count,[&] {
                run.draws.fixed.push_back(run.state.fixed);
                run.draws.effects.push_back(run.state.effects);
                run.draws.covariance.push_back(run.state.covariance);
                run.draws.loglik.push_back(run.state.loglik);
                if (o.store_predictors)
                    run.draws.predictors.push_back(run.state.predictors);
            });
            at_boundary = true;
            if (run.draws.fixed.size() % o.checkpoint_every == 0)
                save();
        }
        save();
        scorer.observer = {};
        return run;
    } catch (...) {
        scorer.observer = {};
        // An interrupted in-place transition is not a resumable chain state.
        // Keep the last complete checkpoint rather than publishing partial caches.
        if (at_boundary)
            save();
        throw;
    }
}
} // namespace byom
