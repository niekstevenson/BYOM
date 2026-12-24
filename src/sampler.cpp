#include <byom/diagnostics.hpp>
#include <byom/sampler.hpp>
#include <byom/parallel.hpp>
#include "proposal_tape.h"
#include "population_axis.h"
#include "directional.h"
#include "exploration.h"
#include "checkpoint.h"
#include <filesystem>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>

namespace byom {
void TransportCounts::add(const KernelStats& stats) {
    if (!stats.accepted.size()) return;
    ++updates;
    attempted += stats.accepted.size();
    accepted += stats.accepted.sum();
    density_evaluations += stats.cheap_evaluations;
    likelihood_rows += stats.rows;
    squared_jump += stats.squared_jump.sum();
    invalid += stats.invalid.sum();
}

namespace {
uint64_t fingerprint(const Model &m, const SamplerOptions &o, const Scorer& scorer) {
    Writer a;
    a(std::string("BYOM-22"), m.target_id, m.response_names, o.chains, o.warmup, o.adapt,
      o.seed, o.store_predictors, o.transport_acceptance, o.coordinate_acceptance, o.collapsed_batch,
      o.joint_hmc, o.gradients);
    if (o.gradients)
        for (const auto& fn : scorer.plan->evaluators) a(bool(fn.gradient));
    a(m.linear_offset);
    for (const auto& definition : m.derived) {
        a(definition.target, definition.natural, definition.sources);
        for (const auto& n : definition.expression.nodes) a(int(n.op), n.left, n.right, n.value);
        for (int j : definition.sources) if (definition.natural) {
            const auto& link = m.parameter_links[j];
            a(int(link.link), link.offset, link.scale);
        }
    }
    for (const auto &f : m.factors) {
        a(f.name, f.evaluator, f.data_index, f.observations);
        if (!f.columns.empty()) a(f.columns);
    }
    for (const auto &b : m.fixed)
        a(b.name, b.coefficient_names, b.design, b.prior_mean, b.prior_covariance);
    for (const auto &t : m.terms) {
        a(t.name, t.level_names, t.coefficient_names, t.membership, t.design, t.covariance.df, t.covariance.scale);
        if (t.observed.size()) a(t.observed, t.observed_fixed);
        if (t.covariance.custom()) a(t.covariance.family, t.covariance.model);
        else if (!t.covariance.conjugate()) a(t.covariance.eta);
    }
    for (const auto &x : m.associations)
        a(x.name, x.fixed, x.term, x.maps);
    for (const auto &x : m.shifts)
        a(x.name, x.positive, x.negative, x.positive_direction, x.negative_direction);
    return a.digest();
}
double adapted(double old, double rate, double target, double gain) {
    return logistic(logit(std::clamp(old, 1e-12, 1 - 1e-12)) + gain * (rate - target));
}
void record(Movement &m, const KernelStats &s, int steps = 1) {
    int n = s.accepted.cols();
    if (!m.accepted.size()) {
        m.accepted = Vec::Zero(n);
        m.attempted = Vec::Zero(n);
        m.squared_jump = Vec::Zero(n);
    }
    m.accepted += s.accepted.colwise().sum().transpose();
    m.attempted.array() += steps * s.accepted.rows();
    m.squared_jump += s.squared_jump.colwise().sum().transpose();
}
void scale_probabilities(const Model &m, SamplerRun &run, int phase_length) {
    const int count = std::min(phase_length, int(run.training.recent.size()));
    if (!count || run.state.chains() < 2) return;
    const int begin = run.training.recent.size() - count;
    for (size_t k = 0; k < m.terms.size(); ++k) {
        const auto &t = m.terms[k];
        const int width = t.covariance.slice_dimension();
        Vec p = Vec::Constant(width, 1.0 / width);
        if (count >= 6) {
            std::vector<Mat> trace;
            trace.reserve(count);
            for (int i = begin; i < int(run.training.recent.size()); ++i)
                trace.push_back(run.training.recent[i]->covariance_coordinates.middleCols(t.covariance_offset, width));
            Vec ess = bulk_ess(trace);
            for (int j = 0; j < ess.size(); ++j)
                p[j] = 1 / std::max(ess[j], 1.0);
            p /= p.sum();
            p = (0.8 * p.array() + 0.2 / width).matrix();
        }
        run.scale_probabilities[k] = p;
    }
}

Mat transport_history(const SamplerRun& run, const RandomTerm& term, const TransportGeometry& g) {
    const int n = run.training.recent.size(), C = run.state.chains();
    const int p = g.columns.size(), q = term.covariance_dimension();
    Mat rows(std::max(n, 1) * C, p + q);
    for (int k = 0; k < std::max(n, 1); ++k) {
        const Mat& fixed = n ? run.training.recent[k]->fixed : run.state.fixed;
        const Mat& covariance = n ? run.training.recent[k]->covariance_coordinates : run.state.covariance_coordinates;
        for (int j = 0; j < p; ++j) rows.block(k * C, j, C, 1) = fixed.col(g.columns[j]);
        rows.block(k * C, p, C, q) = covariance.middleCols(term.covariance_offset, q);
    }
    return rows;
}

std::vector<Mat> chain_trace(const Mat& rows, int chains) {
    std::vector<Mat> trace;
    trace.reserve(rows.rows() / chains);
    for (int k = 0; k < rows.rows(); k += chains)
        trace.push_back(rows.middleRows(k, chains));
    return trace;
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
        const int n = run.training.recent.size(), C = run.state.chains();
        const Mat rows = transport_history(run, term, g);
        t.root = rows.rows() > 1 ? fit_robust_student(rows, reference).scale_chol : cholesky(reference);
        if (n >= 8 && C > 1) {
            const double rhat = std::max(1., rank_rhat(chain_trace(rows, C)).maxCoeff());
            t.disagreement = 1 - 1 / (rhat * rhat);
        }
        if (!t.steps.size()) {
            t.steps = Vec::Ones(D);
            t.accepted = Vec::Zero(D);
            for (Vec* x : {&t.coordinate_jump, &t.other_jump, &t.coordinate_rate, &t.other_rate})
                *x = Vec::Zero(p + term.covariance_entries() + term.dimension());
        }
    }
}
// Refine only independence proposals selected for the next window.
void refresh_independence(const Model &m, Scorer &scorer, SamplerRun &run,
                          Stage stage) {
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
            rows[f] = scorer.factor_rows(f);
        }
    if (selected.empty())
        return;
    Guide fresh = fit_quadratic(scorer, run.state, run.independent_guide.components.size(),
                               stage, selected);
    for (int f : selected) {
        rows[f] = scorer.factor_rows(f) - rows[f];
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
double movement_share(const Eigen::Ref<const Vec>& rate, const Eigen::Ref<const Vec>& other) {
    double probability = -1;
    for (int j = 0; j < rate.size(); ++j)
        if (rate[j] + other[j] > 0)
            probability = std::max(probability, rate[j] / (rate[j] + other[j]));
    return probability;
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
        const double probability = movement_share(rate, a.other_rate.segment(b.offset, b.dimension()));
        // Retain a block when it serves any coordinate; average noisy windows.
        if (probability >= 0) a.probability[i] += gain * (probability - a.probability[i]);
    }
    a.fixed_jump.setZero(); a.other_jump.setZero(); a.fixed_rows.setZero(); a.other_rows = 0;
}
Mat transport_features(const Model& m, const State& state, int term,
                       const TransportGeometry& geometry, const Mat& location) {
    const auto& t = m.terms[term];
    const int p = geometry.columns.size(), d = t.dimension(), G = t.levels();
    Mat value(state.chains(), p + d + t.covariance_entries()), fixed;
    if (location.size())
        fixed = state.fixed * location.leftCols(m.fixed_dimension).transpose() +
                state.effects * location.rightCols(m.effect_dimension).transpose();
    else fixed = state.fixed;
    for (int j = 0; j < p; ++j) value.col(j) = fixed.col(geometry.columns[j]);
    for (int c = 0; c < state.chains(); ++c) {
        Mat coefficients(G, d);
        for (int g = 0; g < G; ++g)
            coefficients.row(g) = state.effects.row(c).segment(t.effect_offset + g * d, d);
        for (const auto& a : m.associations) {
            if (a.term != term) continue;
            const auto& b = m.fixed[a.fixed];
            for (int g = 0; g < G; ++g)
                coefficients.row(g) += (a.map(g) * state.fixed.row(c)
                    .segment(b.offset, b.dimension()).transpose()).transpose();
        }
        const Vec mean = coefficients.colwise().mean();
        coefficients.rowwise() -= mean.transpose();
        const Mat covariance = coefficients.transpose() * coefficients / G;
        value.row(c).segment(p, d) = mean.transpose();
        value.row(c).segment(p + d, d) = covariance.diagonal().transpose();
        int column = p + 2 * d;
        for (int i = 1; i < d; ++i)
            for (int j = 0; j < i; ++j) value(c, column++) = covariance(i, j);
    }
    return value;
}
constexpr int gibbs_steps = 4;
using Methods = std::vector<std::vector<int>>;
SweepStats transition(const Model& m, Scorer& scorer, State& state, std::vector<RNG>& rngs,
                      const SamplerRun& tuning, const std::vector<std::vector<int>>& methods,
                      int index, Stage stage,
                      const std::vector<TransportGeometry>& geometry,
                      const std::vector<FixedGuide>& fixed_geometry, const SamplerOptions& o,
                      const std::vector<bool>& associated, LevelExecutor& levels,
                      const LocalTransport* local_transport, const Mat& location,
                      const std::vector<PopulationAxis>& axes, PosteriorMeans* sums = nullptr) {
    SweepStats out;
    out.fixed.resize(m.fixed.size());
    out.terms.resize(m.terms.size());
    out.hamiltonian.resize(m.terms.size());
    out.coordinate.resize(m.terms.size());
    out.scalar.resize(m.terms.size());
    const auto before = scorer.cost.factor_rows;
    // Pilots and late adaptation use the sampling moves, charged to their own stage.
    const bool tuning_moves = stage == Stage::warmup || (stage == Stage::adaptation && !tuning.training.activated);
    if (!tuning_moves && tuning.local_hmc.frequency > 0) {
        const int pilot = tuning.sweep_origin();
        const int i = index - pilot;
        if (sweep_due(i, tuning.local_hmc.frequency)) {
            local_hmc_sweep(m, state, rngs, levels, tuning.local_hmc, o.cores, stage, out.terms,
                            tuning.local_hmc.steps, sums);
            out.rows = scorer.cost.factor_rows - before;
            return out;
        }
        // Advance the original schedule once per full sweep, including infrequent transports.
        index -= int(std::floor(i * tuning.local_hmc.frequency));
    }
    centered_updates(m, state, rngs, o.cores);
    std::vector<Mat> population_before;
    if (tuning_moves) {
        for (size_t i = 0; i < m.terms.size(); ++i) {
            population_before.push_back(transport_features(m, state, i, geometry[i], location));
            out.coordinate_jump.push_back(Vec::Zero(population_before.back().cols()));
        }
    }
    const bool learning = tuning_moves && location.size();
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
            sweep_due(index / m.fixed.size(), tuning.fixed_allocation.probability[i]))) {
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
    if (stage == Stage::warmup || stage == Stage::production) {
        for (const auto& t : m.terms) out.level_rows.emplace_back(t.levels(), 0);
        observe = [&](int term, int level, int, uint64_t rows) {
            out.level_rows[term][level] += rows;
        };
    }
    for (size_t i = 0; i < m.terms.size(); ++i) {
        scorer.proposal_order = {phase++, 0, 0};
        const bool compare = tuning_moves && m.terms[i].covariance.conjugate();
        Mat previous, individuals;
        if (compare) {
            previous = transport_features(m, state, i, geometry[i], location);
            individuals = state.effects.middleCols(m.terms[i].effect_offset, m.terms[i].levels() * m.terms[i].dimension());
        }
        const bool collapse = tuning.sweep_allocation[i].collapse(index);
        if (collapse && o.collapsed_batch == 1)
            out.terms[i] = collapsed_update(m, scorer, state, rngs, i, tuning.term_scales[i],
                methods[i], tuning.guidance.guide, tuning.independent_guide, stage, observe, local_transport);
        else
            out.terms[i] = levels.update(state, rngs, i, tuning.term_scales[i],
                methods[i], tuning.guidance.guide, tuning.independent_guide, stage, observe, local_transport,
                collapse ? o.collapsed_batch : 0);
        if (compare) {
            const auto& term = m.terms[i];
            const Mat change = transport_features(m, state, i, geometry[i], location) - previous;
            Vec jump = Vec::Zero(change.cols() + term.dimension());
            jump.head(change.cols()) = change.array().square().colwise().sum().transpose();
            for (int g = 0; g < term.levels(); ++g)
                jump.tail(term.dimension()) += (state.effects.middleCols(term.effect_offset + g * term.dimension(), term.dimension()) -
                    individuals.middleCols(g * term.dimension(), term.dimension()))
                    .array().square().colwise().sum().transpose().matrix() / term.levels();
            out.local_jump.push_back(std::move(jump));
        } else if (tuning_moves) out.local_jump.emplace_back();
    }
    // Recenter population/effects and refresh covariance without changing predictors.
    if (sums && !m.terms.empty()) {
        for (int j = 0; j < gibbs_steps; ++j) {
            gibbs_sweeps(m, state, rngs, 1, false, 1);
            sums->add(m, state, 1. / (gibbs_steps + 1));
        }
    } else gibbs_sweeps(m, state, rngs, gibbs_steps, false, 1);
    if (!m.shifts.empty()) gibbs_sweeps(m, state, rngs, 8, true, o.cores);
    for (size_t i = 0; i < m.terms.size(); ++i) {
        if (index % 2 == 0) {
            scorer.proposal_order = {phase++, 0, 0};
            out.hamiltonian[i] = hamiltonian_transport(m, scorer, state, rngs, i,
                tuning.guidance.guide, geometry[i], tuning.transport[i].step_size, stage, o.cores);
        }
        scorer.proposal_order = {phase++, 0, 0};
        out.scalar[i] = scalar_transport(m, scorer, state, rngs, i, tuning.guidance.guide,
            geometry[i], tuning.scale_probabilities[i], stage, o.cores);
    }
    out.background_rows = scorer.cost.factor_rows - before;
    if (tuning_moves)
        for (size_t i = 0; i < m.terms.size(); ++i)
            out.background_jump.push_back((transport_features(m, state, i, geometry[i], location) -
                population_before[i]).array().square().colwise().sum().transpose());
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const auto& transport = tuning.transport[i];
        if (sweep_due(index, transport.frequency)) {
            Mat previous;
            if (tuning_moves) previous = transport_features(m, state, i, geometry[i], location);
            scorer.proposal_order = {phase++, 0, 0};
            out.coordinate[i] = coordinate_transport(m, scorer, state, rngs, i,
                tuning.guidance.guide, geometry[i], transport.root, transport.steps, stage, o.cores,
                tuning.scans[i], tuning_moves ? 1 : coordinate_passes);
            if (tuning_moves) {
                const Mat change = transport_features(m, state, i, geometry[i], location) - previous;
                out.coordinate_jump[i] = change.array().square().colwise().sum().transpose();
            }
        }
    }
    const auto& direction = tuning.directional;
    if (direction.association >= 0 && (!tuning_moves ||
        (stage == Stage::adaptation && direction_trial_on(index - tuning.warmup_completed - direction.start)))) {
        scorer.proposal_order = {phase++, 0, 0};
        directional_update(m, scorer, state, rngs, direction, index, stage);
    }
    if (!tuning_moves) update_population_axis(m, scorer, state, rngs, axes, tuning.axes, index, stage);
    out.rows = scorer.cost.factor_rows - before;
    if (learning)
        out.other_jump = (fitted_location() - location_before)
                            .array().square().colwise().sum().transpose();
    return out;
}
void observe_sweep(const Model& m, SamplerRun& run, const SweepStats& stats,
                   const Methods& methods, int index, Stage stage, const SamplerOptions& o) {
    const bool production = stage == Stage::production;
    const bool warmup = stage == Stage::warmup;
    const int retained = index - run.warmup_completed - run.adapt_completed;
    const bool using_hmc = production && sweep_due(retained, run.local_hmc.frequency);
    const int sweep = production ? index - int(std::floor(retained * run.local_hmc.frequency)) : index;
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
        if (stage == Stage::adaptation && !(m.terms.empty() && !run.local_transport.empty())) {
            run.fixed_tuning(i,0) += acceptance.sum();
            run.fixed_tuning(i,1) += acceptance.size();
        }
        if (warmup) run.fixed_scales[i] = adapted(run.fixed_scales[i], acceptance.mean(),
                                               .35, std::pow(index + 1., -.6));
        if (production) record(run.fixed_movement[m.fixed[i].name], stats.fixed[i]);
    }
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const Mat& acceptance = stats.terms[i].accepted;
        auto& allocation = run.sweep_allocation[i];
        const int method = allocation.collapse(sweep);
        if (!production && m.terms[i].covariance.conjugate()) {
            if (!allocation.jump.size()) {
                allocation.jump = Mat::Zero(stats.local_jump[i].size(), 2);
                allocation.rate = allocation.jump;
            }
            allocation.jump.col(method) += stats.local_jump[i];
            allocation.rows[method] += stats.terms[i].rows;
            ++allocation.sweeps[method];
        } else if (production) {
            if (!using_hmc) ++allocation.production[method];
            allocation.batch_attempted += stats.terms[i].batch_attempted;
            allocation.batch_accepted += stats.terms[i].batch_accepted;
        }
        if (stage != Stage::adaptation && !using_hmc)
            for (int g = 0; g < m.terms[i].levels(); ++g)
                run.local.observe_level(i, g, methods[i][g], stats.level_rows[i][g]);
        if (warmup) {
            Vec gains = run.local.scale_gain(i);
            for (int g = 0; g < m.terms[i].levels(); ++g)
                if (methods[i][g] == 0)
                    run.term_scales[i][g] = adapted(run.term_scales[i][g], acceptance.col(g).mean(), .35, gains[g]);
        }
        if (production) record(run.term_movement[m.terms[i].name], stats.terms[i],
                                          using_hmc ? run.local_hmc.steps : 1);
        auto& transport = run.transport[i];
        if (stats.hamiltonian[i].accepted.size()) {
            const Mat& acceptance = stats.hamiltonian[i].accepted;
            if (stage == Stage::adaptation) {
                transport.hmc_accepted += acceptance.sum();
                transport.hmc_attempts += acceptance.size();
            }
            if (warmup)
                transport.step_size = std::clamp(transport.step_size * std::exp(
                    std::pow(double(++transport.hmc_updates), -.6) *
                    (acceptance.mean() - o.transport_acceptance)), 1e-5, .5);
        }
        if (!production) {
            transport.coordinate_jump += stats.coordinate_jump[i];
            transport.other_jump += stats.background_jump[i];
            transport.coordinate_rows += stats.coordinate[i].rows;
            transport.other_rows += stats.background_rows;
            transport.coordinate_sweeps += stats.coordinate[i].accepted.size() > 0;
            ++transport.allocation_sweeps;
        }
        const auto& coordinate = stats.coordinate[i].accepted;
        if (!production && coordinate.size()) {
            transport.accepted += coordinate.colwise().sum().transpose();
            transport.attempts += coordinate.rows();
        }
        auto& d = transport.diagnostics;
        auto& counts = warmup ? d.warmup : (production ? d.production : d.adaptation);
        counts.hamiltonian.add(stats.hamiltonian[i]);
        counts.coordinate.add(stats.coordinate[i]);
        counts.scalar.add(stats.scalar[i]);
    }
    if (!production) ++run.windows.sweeps;
    if (warmup) run.local.observe_sweep(m, run.state, stats.rows);
}
// Likelihood-budget share maximizing the geometric mean of directional movement.
// Shared feature scales cancel from the derivative.
double movement_budget(const Vec& first, const Vec& second, double upper=1) {
    double lower = 0;
    for (int k = 0; k < 48; ++k) {
        const double share = .5 * (lower + upper);
        double derivative = 0;
        for (int j = 0; j < first.size(); ++j)
            if (first[j] + second[j] > 0)
                derivative += (second[j] - first[j]) / ((1 - share) * first[j] + share * second[j]);
        if (derivative > 0) lower = share;
        else upper = share;
    }
    return .5 * (lower + upper);
}
double coordinate_frequency(const TransportTuning& t, double relative_cost, double disagreement) {
    const double limit = 1 / (1 + relative_cost);
    const double measured = movement_budget(t.other_rate, t.coordinate_rate, limit);
    const double share = std::min(limit, measured + disagreement * (1 - measured));
    return relative_cost * share / (1 - share);
}
// A visit to axis j moves parameter i by root(i,j) * step[j], apart
// from shared jitter and rejection. Prioritize moves that are large
// relative to typical sweep movement in low-ESS population parameters.
Vec scan_weights(const Mat& rows, int chains, const TransportTuning& t, int cores) {
    const int n = rows.rows() / chains, D = rows.cols();
    if (n < 6) return Vec::Ones(D);
    const Vec ess = bulk_ess(chain_trace(rows, chains), cores);
    const int pairs = (n - 1) * chains;
    Vec jump = (rows.bottomRows(pairs) - rows.topRows(pairs)).colwise().squaredNorm().transpose();
    for (int i = 0; i < D; ++i)
        if (jump[i] > 0) jump[i] = 1 / (jump[i] * std::max(1., ess[i]));
    Vec score = t.root.cwiseAbs2().transpose() * jump;
    score.array() *= t.steps.array().square();
    const double mean = score.mean();
    if (!(mean > 0 && std::isfinite(mean))) return Vec::Ones(D);
    // Shrink toward equal weights with one uniform scan.
    const double scans = t.diagnostics.adaptation.coordinate.updates;
    return (1 + scans * score.array() / mean).sqrt();
}

void set_scan_widths(SamplerRun& run, const Cost& adaptation) {
    Vec rows(run.transport.size());
    for (int i = 0; i < rows.size(); ++i) {
        run.scans[i].width = run.transport[i].steps.size();
        rows[i] = run.transport[i].diagnostics.adaptation.coordinate.likelihood_rows;
    }
    const double other_rows = adaptation.factor_rows - rows.sum();
    // Price the two production passes from single-pass training scans.
    rows *= coordinate_passes;
    const double scan_rows = rows.sum();
    if (scan_rows <= other_rows || other_rows <= 0) return;

    const double budget_ratio = other_rows / scan_rows;
    const double other_per_sweep = other_rows / run.adapt_completed;
    for (size_t i = 0; i < run.transport.size(); ++i) {
        const auto& t = run.transport[i];
        if (!rows[i] || !t.frequency) continue;
        const double relative_cost = other_per_sweep * (t.diagnostics.adaptation.coordinate.updates / rows[i]);
        const double earned = coordinate_frequency(t, relative_cost, 0);
        const double fraction = std::clamp(earned / t.frequency, budget_ratio, 1.);
        run.scans[i].width = std::max(1, int(std::lround(t.steps.size() * fraction)));
    }
}
void update_epoch_tuning(SamplerRun& run, const SamplerOptions& o) {
    for (auto& a : run.sweep_allocation) {
        if ((a.rows.array() > 0).all()) {
            const double gain = std::pow(++a.windows + 1., -.6);
            for (int k = 0; k < 2; ++k)
                a.rate.col(k) += gain * (a.jump.col(k) / a.rows[k] - a.rate.col(k));
            const double share = movement_budget(a.rate.col(0), a.rate.col(1));
            const Vec cost = a.rows.array() / a.sweeps.array();
            const double frequency = share * cost[0] / (share * cost[0] + (1 - share) * cost[1]);
            a.collapsed += gain * (frequency - a.collapsed);
        }
        a.jump.setZero(); a.rows.setZero(); a.sweeps.setZero();
    }
    auto& acceptance = run.fixed_tuning;
    constexpr double window_gain = 3;
    const double gain = window_gain * std::pow(run.windows.completed + 1., -.6);
    for (size_t i=0; i<run.fixed_scales.size(); ++i)
        if (acceptance(i,1) > 0)
            run.fixed_scales[i] = adapted(run.fixed_scales[i], acceptance(i,0)/acceptance(i,1), .35, gain);
    for (auto& t : run.transport) {
        if (t.hmc_attempts)
            t.step_size = std::clamp(t.step_size * std::exp(gain *
                (t.hmc_accepted / t.hmc_attempts - o.transport_acceptance)), 1e-5, .5);
        t.hmc_accepted = t.hmc_attempts = 0;
        if (t.attempts) {
            const double gain = 2 * std::pow(++t.windows, -.6);
            t.steps.array() *= (gain * (t.accepted.array() / t.attempts - o.coordinate_acceptance)).exp();
            t.accepted.setZero();
            t.attempts = 0;
        }
        if (t.coordinate_rows && t.other_rows) {
            const double gain = std::pow(++t.allocation_windows + 1., -.6);
            t.coordinate_rate += gain * (t.coordinate_jump / t.coordinate_rows - t.coordinate_rate);
            t.other_rate += gain * (t.other_jump / t.other_rows - t.other_rate);
            const double relative_cost = (t.other_rows / t.allocation_sweeps) /
                                         (coordinate_passes * t.coordinate_rows / t.coordinate_sweeps);
            const double frequency = coordinate_frequency(t, relative_cost, t.disagreement);
            t.frequency += gain * (frequency - t.frequency);
        }
        t.coordinate_jump.setZero(); t.other_jump.setZero();
        t.coordinate_rows = t.other_rows = 0;
        t.coordinate_sweeps = t.allocation_sweeps = 0;
    }
    acceptance.setZero();
}
constexpr int min_history = 128;

bool warmup_stable(const Model& m, SamplerRun& run, const SamplerOptions& o) {
    const auto start = std::chrono::steady_clock::now();
    auto& phase = run.warmup_learning;
    const bool initial = o.adapt > 0;
    std::vector<double> values;
    for (double scale : run.fixed_scales) values.push_back(std::log(scale));
    for (const auto& t : run.transport) {
        values.push_back(std::log(t.step_size));
        values.push_back(t.frequency);
        for (int j = 0; j < t.steps.size(); ++j) {
            values.push_back(std::log(t.steps[j]));
            values.push_back(std::log(t.root(j,j)));
            const double norm = t.root.row(j).head(j + 1).norm();
            for (int k = 0; k < j; ++k) values.push_back(t.root(j,k) / norm);
        }
    }
    for (double p : run.fixed_allocation.probability) values.push_back(p);
    for (const auto& a : run.sweep_allocation) values.push_back(a.collapsed);
    Vec tuning = Eigen::Map<Vec>(values.data(), values.size());
    double change = phase.tuning.size() ? (tuning - phase.tuning).cwiseAbs().maxCoeff()
                                      : std::numeric_limits<double>::infinity();
    phase.tuning = std::move(tuning);
    const int count = run.training.recent.size();
    if (count < min_history) return false;
    const int width = m.fixed_dimension + m.effect_dimension + m.covariance_dimension;
    std::vector<Mat> trace(count, Mat(run.state.chains(), width));
    Mat lower = Mat::Constant(run.state.chains(), width, std::numeric_limits<double>::infinity()), upper = -lower;
    for (int i = 0; i < count; ++i) {
        const auto& state = *run.training.recent[i];
        trace[i] << state.fixed, state.effects, state.covariance_coordinates;
        lower = lower.cwiseMin(trace[i]);
        upper = upper.cwiseMax(trace[i]);
    }
    Vec ess, folded;
    const Vec rhat = rank_rhat(trace, o.cores, &ess, initial ? nullptr : &folded);
    const double minimum_ess = (upper.array() > lower.array()).all() ? ess.minCoeff() : 0;
    const double spread_ess = initial ? std::numeric_limits<double>::quiet_NaN()
                                      : folded.minCoeff();
    int dimension = 1;
    for (const auto& b : m.fixed) dimension = std::max(dimension, b.dimension());
    for (const auto& t : m.terms) dimension = std::max(dimension, t.local_dimension());
    const bool stable = rhat.maxCoeff() < (initial ? 1.2 : 1.1) &&
        (initial ? minimum_ess : std::min(minimum_ess, spread_ess)) >=
            (initial ? 2 : 12) * (dimension + 1) && (initial || change < .15);
    phase.stable_windows = stable ? phase.stable_windows + 1 : 0;
    Vec event(6);
    event << run.warmup_completed, rhat.maxCoeff(), minimum_ess, spread_ess, change, phase.stable_windows;
    phase.history.push_back(std::move(event));
    phase.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return phase.stable_windows >= 2;
}
void copy_chain(State& to, int destination, const State& from, int source) {
    to.fixed.row(destination) = from.fixed.row(source);
    to.effects.row(destination) = from.effects.row(source);
    to.covariance_coordinates.row(destination) = from.covariance_coordinates.row(source);
    to.loglik.row(destination) = from.loglik.row(source);
    for (size_t f = 0; f < from.predictors.size(); ++f)
        to.predictors[f].row(destination) = from.predictors[f].row(source);
}
struct ChainExecutor {
    struct Step {
        State state;
        SweepStats stats;
    };
    struct Chain {
        Scorer scorer;
        State state;
        std::vector<RNG> rngs{1};
        std::vector<Step> steps;
        ProposalTape proposals;
        PosteriorMeans sums;
        LevelExecutor levels;
        Chain(const Scorer& parent, int cores, int group)
            : scorer(parent, cores, 0, group), levels(scorer, 1, cores) {
            const auto& m = parent.model;
            state.fixed.resize(1, m.fixed_dimension); state.effects.resize(1, m.effect_dimension);
            state.covariance_coordinates.resize(1, m.covariance_dimension); state.loglik.resize(1, m.factor_count());
            state.predictors.assign(m.factor_count(), Mat(1, m.response_count()));
        }
    };
    const Model& model;
    Scorer& shared;
    int cores, slots;
    std::vector<std::unique_ptr<Chain>> chains;
    const SamplerOptions& options;
    const std::vector<bool>& associated;
    const Mat& location;
    ChainExecutor(const Model& m, Scorer& scorer, const SamplerOptions& o, const std::vector<bool>& associated, const Mat& location)
        : model(m), shared(scorer), cores(o.cores), slots(std::min(o.chains, o.cores)),
          options(o), associated(associated), location(location) {
        for (int c = 0; c < o.chains; ++c)
            chains.emplace_back(new Chain(shared, cores, c));
    }
    void charge() {
        for (auto& chain : chains) shared.collect(chain->scorer);
    }
    void finish_learning() {
        for (auto& chain : chains) {
            chain->scorer.observer = {};
            chain->proposals = {};
            chain->steps.clear();
        }
    }
    void advance(SamplerRun& run, const Methods& methods, int count,
                       int index, Stage stage,
                       const std::vector<TransportGeometry>& geometry, const std::vector<FixedGuide>& fixed_geometry,
                       const LocalTransport* local_transport, const std::vector<PopulationAxis>& axes) {
        const bool average = stage == Stage::production && !model.terms.empty();
        const bool predictors = stage == Stage::production && options.store_predictors;
        try {
            parallel_for(cores, slots, [&](int slot) {
                for (int c=slot; c<int(chains.size()); c+=slots) {
                    auto& chain = *chains[c];
                    copy_chain(chain.state, 0, run.state, c); chain.rngs[0] = run.rngs[c];
                    if (shared.observer) {
                        chain.proposals.keys.clear();
                        chain.proposals.values.clear();
                        if (!chain.scorer.observer)
                            chain.scorer.observer = [&chain](int f, const Mat& x, const Mat& y, const Vec& a, const Vec& b) {
                                chain.proposals.append(chain.scorer.proposal_order, f, x, y, a, b);
                            };
                    } else chain.scorer.observer = {};
                    chain.steps.resize(count);
                    if (average) chain.sums.reset(model);
                    for (int i = 0; i < count; ++i) {
                        auto& step = chain.steps[i];
                        step.stats = transition(model, chain.scorer, chain.state, chain.rngs, run, methods,
                            index + i, stage, geometry, fixed_geometry, options, associated, chain.levels,
                            local_transport, location, axes, average ? &chain.sums : nullptr);
                        if (i + 1 < count) {
                            step.state.fixed = chain.state.fixed;
                            step.state.effects = chain.state.effects;
                            step.state.covariance_coordinates = chain.state.covariance_coordinates;
                            step.state.loglik = chain.state.loglik;
                            if (predictors)
                                step.state.predictors = chain.state.predictors;
                            else
                                step.state.predictors.clear();
                        }
                    }
                }
            });
        } catch (...) { charge(); throw; }
        charge();
        for (size_t c = 0; c < chains.size(); ++c) {
            auto& chain = *chains[c];
            run.rngs[c] = chain.rngs[0];
            if (average) {
                // Each worker accumulates its intermediate states without locks.
                const double weight = 1. / chains.size();
                run.sums.fixed += weight * chain.sums.fixed;
                run.sums.effects += weight * chain.sums.effects;
                for (size_t t = 0; t < model.terms.size(); ++t)
                    run.sums.covariance[t] += weight * chain.sums.covariance[t];
            }
        }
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
                t.rows = t.cheap_evaluations = t.batch_attempted = t.batch_accepted = 0;
                for (const auto& chain : chains) {
                    t.rows += (chain->steps[sweep].stats.*member)[j].rows;
                    t.cheap_evaluations += (chain->steps[sweep].stats.*member)[j].cheap_evaluations;
                    t.batch_attempted += (chain->steps[sweep].stats.*member)[j].batch_attempted;
                    t.batch_accepted += (chain->steps[sweep].stats.*member)[j].batch_accepted;
                }
            }
        };
        join(out.fixed, &SweepStats::fixed);
        join(out.terms, &SweepStats::terms);
        join(out.hamiltonian, &SweepStats::hamiltonian);
        join(out.coordinate, &SweepStats::coordinate);
        join(out.scalar, &SweepStats::scalar);
        out.rows = out.background_rows = 0;
        out.fixed_jump.setZero(); out.other_jump.setZero();
        for (auto* jumps : {&out.coordinate_jump, &out.background_jump, &out.local_jump})
            for (auto& jump : *jumps) jump.setZero();
        for (auto& r : out.level_rows) std::fill(r.begin(), r.end(), 0);
        for (const auto& chain : chains) {
            const auto& s = chain->steps[sweep].stats;
            out.rows += s.rows;
            out.background_rows += s.background_rows;
            out.fixed_jump += s.fixed_jump; out.other_jump += s.other_jump;
            for (size_t t = 0; t < out.coordinate_jump.size(); ++t) {
                out.coordinate_jump[t] += s.coordinate_jump[t];
                out.background_jump[t] += s.background_jump[t];
                out.local_jump[t] += s.local_jump[t];
            }
            for (size_t t = 0; t < out.level_rows.size(); ++t)
                for (size_t g = 0; g < out.level_rows[t].size(); ++g)
                    out.level_rows[t][g] += s.level_rows[t][g];
        }
        if (shared.observer) {
            std::vector<int> next(chains.size()), end(chains.size());
            for (size_t c = 0; c < chains.size(); ++c)
                end[c] = chains[c]->proposals.keys.size();
            Mat x(1, model.response_count()), y(1, model.response_count());
            Vec a(1), b(1);
            // Reproduce the batched kernel's event order, independent of completion time.
            for (;;) {
                int first = -1;
                for (size_t c = 0; c < chains.size(); ++c)
                    if (next[c] < end[c] && (first < 0 || chains[c]->proposals.keys[next[c]] <
                                                        chains[first]->proposals.keys[next[first]]))
                        first = c;
                if (first < 0) break;
                const int begin = next[first]++;
                while (next[first] < end[first] &&
                       chains[first]->proposals.keys[next[first]] == chains[first]->proposals.keys[begin])
                    ++next[first];
                chains[first]->proposals.replay(begin, next[first], x, y, a, b, shared.observer);
            }
        }
        return out;
    }
};

} // namespace
void PosteriorMeans::reset(const Model& m) {
    fixed.setZero(m.fixed_dimension);
    effects.setZero(m.effect_dimension);
    covariance.resize(m.terms.size());
    for (size_t j = 0; j < m.terms.size(); ++j) {
        const int d = m.terms[j].dimension();
        covariance[j].setZero(d, d);
    }
    intermediate = 0;
}

void PosteriorMeans::add(const Model& m, const State& state, double weight) {
    weight /= state.chains();
    fixed.noalias() += weight * state.fixed.colwise().sum().transpose();
    effects.noalias() += weight * state.effects.colwise().sum().transpose();
    for (size_t j = 0; j < m.terms.size(); ++j) {
        const auto& t = m.terms[j];
        for (int c = 0; c < state.chains(); ++c) {
            const Mat L = t.covariance.factor(state.covariance_coordinates.row(c)
                .segment(t.covariance_offset, t.covariance_dimension()).transpose());
            covariance[j].noalias() += weight * L * L.transpose();
        }
    }
}

namespace {
void validate_options(const Model& m, const SamplerOptions& o) {
    if (o.chains < 1 || o.iterations < 1 || o.warmup < 0 || o.adapt < 0 ||
        o.checkpoint_every < 1)
        throw std::invalid_argument("invalid sampler counts");
    if (o.max_iterations && *o.max_iterations < o.iterations)
        throw std::invalid_argument("max_iterations must be at least iterations");
    if (o.rhat && (!std::isfinite(*o.rhat) || *o.rhat <= 1 || o.chains < 2))
        throw std::invalid_argument("rhat requires a finite target above 1 and at least two chains");
    if (o.ess && (!std::isfinite(*o.ess) || *o.ess <= 0))
        throw std::invalid_argument("ess must be positive and finite");
    if (!m.terms.empty() && o.warmup < 8)
        throw std::invalid_argument("random effects require at least eight warmup sweeps");
    if (!(o.transport_acceptance > 0 && o.transport_acceptance < 1))
        throw std::invalid_argument("transport_acceptance must be between zero and one");
    if (!(o.coordinate_acceptance > 0 && o.coordinate_acceptance < 1))
        throw std::invalid_argument("coordinate_acceptance must be between zero and one");
    if (o.collapsed_batch < 1)
        throw std::invalid_argument("collapsed_batch must be positive");
    if (!o.checkpoint.empty() && o.log_likelihood != SamplerOptions::LogLikelihood::Factors)
        throw std::invalid_argument("checkpoints require factor log likelihoods");
    if (!o.checkpoint.empty() && m.target_id.empty())
        throw std::invalid_argument("checkpointing requires target_id");
    if (o.resume && o.checkpoint.empty())
        throw std::invalid_argument("resume requires a checkpoint path");
    if (!o.resume && !o.checkpoint.empty() && std::filesystem::exists(o.checkpoint))
        throw std::invalid_argument("checkpoint exists; use resume=true");
}

// Only SamplerRun survives a checkpoint. The execution plan is rebuilt for the
// current thread count, which can change when the fit is resumed.
struct Sampler {
    const Model& m;
    Scorer& scorer;
    const SamplerOptions& o;
    const Progress& progress;
    const bool learn_length = m.fixed_dimension || m.effect_dimension;
    const bool monitor = (o.rhat || o.ess) && learn_length;
    const int limit = monitor ? o.draw_limit() : o.iterations;
    const bool native_chains = o.cores > 1 && o.chains > 1 && scorer.plan->native;

    SamplerRun run;
    Checkpoint checkpoint{o.checkpoint};
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    double prior_wall = 0;
    bool at_boundary = true;

    std::vector<TransportGeometry> geometry;
    std::vector<FixedGuide> fixed_geometry;
    std::vector<PopulationAxis> axes;
    std::vector<bool> associated;
    Mat location;
    Methods full;
    std::unique_ptr<ChainExecutor> executor;
    std::unique_ptr<LevelExecutor> levels;
    std::unique_ptr<ReplicaExchange> exchange;
    FrozenSweep frozen_sweep = [this](Scorer& pilot, State& state, std::vector<RNG>& rng,
                                     LevelExecutor& trial, int i, Stage stage) {
        const auto* map = run.local_transport.empty() ? nullptr : &run.local_transport;
        return transition(m, pilot, state, rng, run, full, run.sweep_origin() + i,
                          stage, geometry, fixed_geometry, o, associated, trial, map, location, axes,
                          stage == Stage::production && &state == &run.state ? &run.sums : nullptr);
    };

    Sampler(const Model& model, Scorer& scores, const SamplerOptions& options, const Progress& callback)
        : m(model), scorer(scores), o(options), progress(callback), associated(m.fixed.size(), false) {}

    void initialize_run();
    void resume();
    void save(bool final = false);
    void construct();
    void prepare();
    void refresh_geometry();
    template<class Observe> void advance(int index, Stage stage, int count, Observe observe);
    void warmup();
    void adapt();
    void refit_map(const TransportHistory&);
    void tune_window();
    void finish_window(bool final);
    void review_training();
    void calibrate();
    void finish_sweep(int draw, Stage stage);
    void freeze();
    void sample();
    void notify(Stage stage, int iteration) {
        if (progress) progress(stage, iteration);
    }
};

void Sampler::initialize_run() {
    run.fingerprint = fingerprint(m, o, scorer);
    run.windows.rng.seed(o.seed + 73184);
    run.stability = PopulationStability(o.seed);
    run.rngs = make_rngs(o.seed, population_size(m, o.chains));
    run.state = initialize(m, scorer, run.rngs);
    run.fixed_scales.assign(m.fixed.size(), 0.5);
    run.fixed_allocation.probability = Vec::Ones(m.fixed.size());
    run.fixed_allocation.fixed_rows = Vec::Zero(m.fixed.size());
    for (Vec* x : {&run.fixed_allocation.fixed_jump, &run.fixed_allocation.other_jump,
                   &run.fixed_allocation.fixed_rate, &run.fixed_allocation.other_rate})
        *x = Vec::Zero(m.fixed_dimension);
    run.transport.resize(m.terms.size());
    for (const auto &t : m.terms) {
        if (t.observed.size()) run.fixed_allocation.probability[t.observed_fixed] = 0;
        auto &allocation = run.sweep_allocation.emplace_back();
        if (!t.covariance.conjugate()) allocation.collapsed = 0;
        run.term_scales.push_back(Vec::Constant(t.levels(), 0.5));
        const int width = t.covariance.slice_dimension();
        run.scale_probabilities.push_back(Vec::Constant(width, 1.0 / width));
    }
    run.fixed_tuning = Mat::Zero(m.fixed.size(), 2);
}

void Sampler::resume() {
    run = checkpoint.load();
    if (run.fingerprint != fingerprint(m, o, scorer))
        throw std::invalid_argument("checkpoint target or sampler settings differ");
    if (run.draws.fixed.size() > size_t(limit) || run.warmup_completed > o.warmup || run.adapt_completed > o.adapt)
        throw std::invalid_argument("checkpoint exceeds requested horizon");
    if (run.state.fixed.cols() != m.fixed_dimension ||
        run.state.effects.cols() != m.effect_dimension ||
        run.state.covariance_coordinates.cols() != m.covariance_dimension ||
        run.state.fixed.rows() != static_cast<int>(run.rngs.size()) ||
        run.state.effects.rows() != run.state.fixed.rows() ||
        run.state.covariance_coordinates.rows() != run.state.fixed.rows())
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
    scorer.restore_factors(run.factor_cost);
    scorer.kernel_cost = run.kernel_cost;
    scorer.restore_stages(run.stage_cost);
    Mat checked = scorer.initial_panel(run.state.predictors, "resume_check", Stage::resume);
    if (checked.rows() != run.state.loglik.rows() ||
        checked.cols() != run.state.loglik.cols() ||
        (checked.array() != run.state.loglik.array()).any())
        throw std::runtime_error("checkpoint likelihood cache differs from supplied target");
    prior_wall = run.wall_seconds;
    if (checkpoint.offset && checkpoint.offset < std::filesystem::file_size(o.checkpoint))
        std::filesystem::resize_file(o.checkpoint, checkpoint.offset);
}

void Sampler::save(bool final) {
    if (o.checkpoint.empty() && !final) return;
    run.cost = scorer.cost;
    scorer.report_factors(run.factor_cost, run.evaluator_cost);
    run.kernel_cost = scorer.kernel_cost;
    run.stage_cost = scorer.report_stages();
    run.wall_seconds =
        prior_wall +
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (!o.checkpoint.empty())
        checkpoint.save(run);
}

void Sampler::construct() {
    if (!run.population_completed) {
        if (!o.resume) save();
        if (o.gradients && !run.population_sweeps)
            run.gradient_start = gradient_starts(scorer, run, o);
        while (run.gradient_start ? run.population_sweeps < 32 : !run.stability.stopped) {
            notify(Stage::construction, run.population_sweeps);
            at_boundary = false;
            auto stats = population_sweep(m, scorer, run.state, run.rngs, o.cores);
            ++run.population_sweeps;
            run.population_reference_fits += stats.reference_fits;
            for (const auto &b : stats.brackets)
                for (int n : b.second)
                    run.population_brackets += n;
            if (!run.gradient_start) run.stability.observe(m, run.state, run.population_sweeps, o.cores);
            at_boundary = true;
            if (!run.stability.stopped && run.population_sweeps % 25 == 0)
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
    }
    if (!run.guides_ready) {
        run.guidance = GuideController(run.guidance.guide, o.seed);
        run.local = LocalController(m, o.chains, o.seed);
        run.independent_guide = run.guidance.guide;
        run.independent_guide.components.resize(std::min(
            int(run.independent_guide.components.size()), o.chains));
        run.guides_ready = true;
        save();
    }
}

void Sampler::refresh_geometry() {
    geometry.clear();
    fixed_geometry.clear();
    for (const auto& block : m.fixed)
        fixed_geometry.emplace_back(block, run.guidance.guide);
    for (int t = 0; t < int(m.terms.size()); ++t)
        geometry.push_back(transport_geometry(m, t, run.guidance.guide));
}

void Sampler::prepare() {
    refresh_geometry();
    run.scans.resize(m.terms.size());
    if (!run.transport.empty() && !run.transport[0].root.size())
        fit_transport_metrics(m, run, geometry);
    scorer.observer = {};
    if (!run.production_started && !run.training.activated && !(m.terms.empty() && !run.local_transport.empty()))
        scorer.observer = [this](int f, const Mat &x, const Mat &y, const Vec &a, const Vec &b) {
            run.guidance.observe(f, x, y, a, b);
        };
    for (const auto& a : m.associations) associated[a.fixed] = true;
    if (!run.production_started && !run.training.activated && !m.associations.empty()) location = location_projection(m);
    if (!run.tempering.hot.empty())
        exchange = std::make_unique<ReplicaExchange>(scorer, o, native_chains);
    else if (native_chains && !run.local_hmc.frequency && run.gradient_transport.empty())
        executor = std::make_unique<ChainExecutor>(m, scorer, o, associated, location);
    else
        levels = std::make_unique<LevelExecutor>(scorer, o.chains, o.cores);
    prepare_direction(m, run.directional);
    if (run.axes.cumulative.size()) axes = population_axes(m);
    for (const auto& term : m.terms)
        full.emplace_back(term.levels(), term.local_dimension());
}

template<class Observe>
void Sampler::advance(int index, Stage stage, int count, Observe observe) {
    const Methods selected = stage == Stage::warmup ? run.local.methods() : Methods{};
    const Methods& methods = stage == Stage::warmup ? selected : full;
    const auto* map = run.local_transport.empty() ? nullptr : &run.local_transport;
    // Only a single sweep of training proposals needs to be kept for ordered replay.
    const int batch = scorer.observer ? 1 : count;
    const bool refining = stage == Stage::adaptation && run.training.activated;
    const int first = index - run.sweep_origin();
    for (int i = 0; i < count; ++i) {
        SweepStats stats;
        if (executor) {
            if (i % batch == 0)
                executor->advance(run, methods, batch, index + i, stage, geometry, fixed_geometry, map, axes);
            stats = executor->merge(run, i % batch);
        } else if (exchange)
            stats = exchange->step(scorer, run, run.rngs, frozen_sweep, first + i, stage);
        else
            stats = transition(m, scorer, run.state, run.rngs, run, methods, index + i, stage,
                               geometry, fixed_geometry, o, associated, *levels, map, location, axes,
                               stage == Stage::production ? &run.sums : nullptr);
        if (!refining) observe_sweep(m, run, stats, methods, index + i, stage, o);
        if (refining || stage == Stage::production) finish_sweep(first + i, stage);
        observe();
        if (stage == Stage::adaptation && !refining && run.directional.association >= 0)
            score_direction(m, run, stats.rows, o.cores);
    }
}

void Sampler::warmup() {
    while (run.warmup_completed < o.warmup && !run.warmup_learning.stopped) {
        notify(Stage::warmup, run.warmup_completed);
        at_boundary = false;
        advance(run.warmup_completed, Stage::warmup, 1, [&] {
            ++run.warmup_completed;
            if (learn_length) run.training.record(run.state);
            bool final = run.warmup_completed == o.warmup;
            if (run.windows.sweeps >= run.windows.length || final) {
                tune_window();
                if (learn_length && !final) {
                    final = warmup_stable(m, run, o);
                    run.warmup_learning.stopped = final;
                }
                run.local.update(run.windows.sweeps, final, o.cores);
                run.windows.finish(final);
                run.guidance.update(final && o.adapt == 0, o.cores);
                refresh_geometry();
                if (!final) refresh_independence(m, scorer, run, Stage::warmup);
            }
            if (final) scale_probabilities(m, run, run.warmup_completed);
        });
        at_boundary = true;
        if (run.warmup_completed % o.checkpoint_every == 0 &&
            run.warmup_completed < o.warmup && !run.warmup_learning.stopped) save();
    }
}

void Sampler::refit_map(const TransportHistory& bank) {
    Vec collapsed(m.terms.size());
    for (int t = 0; t < collapsed.size(); ++t) collapsed[t] = run.sweep_allocation[t].collapsed;
    run.local_transport = LocalTransport(m, run.guidance.guide, bank,
                                         o.cores, collapsed, o.collapsed_batch);
    // Fixed-only maps learn directly from coefficient draws.
    if (m.terms.empty()) scorer.observer = {};
}

void Sampler::tune_window() {
    update_fixed_allocation(m, run.fixed_allocation, associated);
    update_epoch_tuning(run, o);
    fit_transport_metrics(m, run, geometry);
}

void Sampler::finish_window(bool final) {
    tune_window();
    scale_probabilities(m, run, run.adapt_completed);
    run.windows.finish(final);
    if (m.terms.empty() && !run.local_transport.empty()) return;
    run.guidance.update(final, o.cores);
    refresh_geometry();
}

void Sampler::review_training() {
    auto& phase = run.adapt_learning;
    const auto review_start = std::chrono::steady_clock::now();
    auto& bank = run.training;
    const int count = std::min<int>(run.adapt_completed, bank.recent.size());
    const double rhat = count >= min_history ? bank.max_rhat(count, o.cores) : NAN;
    bool plateau;
    if (bank.activated) {
        plateau = review_proposals(scorer, run, o, rhat) || !bank.disagreement();
    } else {
        plateau = bank.review(m, run.guidance.guide, run.adapt_completed, rhat, o.cores);
        if (bank.refitted()) refresh_geometry();
        refit_map(bank.states);
        // When the ordinary guide stops improving, try the sampling moves
        // if chains still disagree and there is room to review them.
        if (plateau && bank.disagreement() && !m.terms.empty() && o.adapt - run.adapt_completed >= min_history) {
            plateau = false;
            if (run.adapt_completed >= MapTraining::window) {
                calibrate();
                bank.activated = run.adapt_completed;
                plateau = !run.local_hmc.frequency && run.gradient_transport.empty();
            }
        }
    }
    phase.stopped = plateau && run.adapt_completed < o.adapt;
    phase.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - review_start).count();
}

void Sampler::adapt() {
    run.warmup_learning.tuning.resize(0);
    run.independent_guide.components.clear();
    if (!learn_length) {
        run.local.update(0, true, o.cores);
        return;
    }
    const int direction_start = std::min(250, o.adapt / 2);
    // Two reviews span the first paired directional windows.
    const int first_review = (direction_start + 2 * direction_window + 1) * 2 / 3;
    if (run.local_transport.empty() && run.training.recent.size() > 1) {
        at_boundary = false;
        refit_map(run.training.recent);
        at_boundary = true;
        save();
    }
    // Fit once halfway to the first review, then only at reviews.
    int64_t review = first_review;
    while (run.adapt_completed < o.adapt && !run.adapt_learning.stopped) {
        // Reserve complete control/treatment windows after choosing the direction.
        if (run.directional.start < 0 && run.adapt_completed >= direction_start
            && o.adapt - run.adapt_completed >= 2 * direction_window) {
            auto observer = std::move(scorer.observer);
            learn_direction(m, scorer, run);
            scorer.observer = std::move(observer);
        }
        notify(Stage::adaptation, run.adapt_completed);
        at_boundary = false;
        while (review <= run.adapt_completed) review += review / 2;
        int next = std::min<int64_t>(o.adapt, review);
        if (run.adapt_completed < first_review / 2) next = std::min(next, first_review / 2);
        if (run.adapt_completed < direction_start) next = std::min(next, direction_start);
        const int count = std::min({run.windows.length - run.windows.sweeps, next - run.adapt_completed,
            o.checkpoint_every - run.adapt_completed % o.checkpoint_every});
        advance(run.warmup_completed + run.adapt_completed, Stage::adaptation, count, [&] {
            ++run.adapt_completed;
            run.training.record(run.state, run.adapt_completed - run.training.activated);
            if (run.windows.sweeps >= run.windows.length)
                finish_window(run.adapt_completed == o.adapt);
        });
        auto& phase = run.adapt_learning;
        if ((run.adapt_completed == review || run.adapt_completed == o.adapt) &&
            run.training.states.size() >= 16) {
            review_training();
        } else if (run.adapt_completed == first_review / 2 && run.adapt_completed < o.adapt) {
            refit_map(run.training.recent);
        }
        at_boundary = true;
        if (run.adapt_completed % o.checkpoint_every == 0 || phase.stopped || run.adapt_completed == o.adapt)
            save();
    }
}

void Sampler::calibrate() {
    if (run.windows.sweeps) finish_window(true);

    for (size_t t = 0; t < m.terms.size(); ++t)
        std::fill(run.local.terms[t].methods.begin(), run.local.terms[t].methods.end(), m.terms[t].local_dimension());

    scorer.observer = {};
    if (executor) executor->finish_learning();
    run.guidance.finish();
    auto& direction = run.directional;
    if (direction.pairs) {
        // A zero log gain is one neutral prior pair. Update the pilot odds
        // with the measured change in ESS per row across discarded windows.
        const double gain = std::exp(direction.log_gain / (1 + direction.pairs));
        auto adjust = [gain](double p) { return p * gain / (1 - p + p * gain); };
        direction.mean_frequency = adjust(direction.mean_frequency);
        direction.row_frequency = adjust(direction.row_frequency);
    }
    axes = population_axes(m);
    calibrate_population_axes(m, scorer, run, axes, location);
    set_scan_widths(run, scorer.stage_cost(Stage::adaptation));
    GradientTraining training;
    if (!m.terms.empty() && !run.training.reviews.empty()) {
        discover_modes(scorer, run, o);
        if (o.gradients) training = train_gradients(scorer, run.training);
        const bool disagree = run.training.disagreement();
        if (disagree || !training.scores.empty()) {
            calibrate_local_hmc(m, scorer, run, o, frozen_sweep, training);
            if (disagree) {
                executor.reset();
                levels.reset();
                exchange = std::make_unique<ReplicaExchange>(scorer, o, native_chains);
            }
        }
    }
    // Keep the local HMC comparison independent of direction selection.
    // The temperature pilot then uses the actual production scans.
    for (size_t i = 0; i < geometry.size(); ++i) {
        auto& scan = run.scans[i];
        const auto& t = run.transport[i];
        if (scan.width < t.steps.size())
            scan.weights = scan_weights(transport_history(run, m.terms[i], geometry[i]), o.chains, t, o.cores);
    }
    if (exchange) exchange->calibrate(scorer, run, o, frozen_sweep);
    if (!training.scores.empty()) calibrate_transport(scorer, run, training, o.seed);
    if (exchange && o.joint_hmc) calibrate_joint_hmc(scorer, run, training, o);
    if (executor && (run.local_hmc.frequency || !run.gradient_transport.empty())) {
        executor.reset();
        levels = std::make_unique<LevelExecutor>(scorer, o.chains, o.cores);
    }
    run.training.clear_states();
}

void Sampler::freeze() {
    at_boundary = false;
    if (!run.training.activated) calibrate();
    else {
        run.training.clear_states();
        for (auto& f : run.gradient_transport) f.attempts = f.accepted = 0;
        for (auto& move : run.modes) move.attempts = move.accepted = 0;
        run.tempering.attempts.setZero();
        run.tempering.accepted.setZero();
        run.joint.restart();
    }
    location.resize(0, 0);
    run.production_started = true;
    at_boundary = true;
    save();
}

void Sampler::finish_sweep(int draw, Stage stage) {
    if (!exchange) move_modes(scorer, run.state, run.rngs, run.modes, stage);
    const bool joint = run.joint.association >= 0;
    const double local_rate = run.local_hmc.frequency;
    const bool local_scores = joint && local_rate > 0 &&
        !run.local_hmc.charts[m.associations[run.joint.association].term].scores.empty();
    const bool hmc = sweep_due(draw, local_rate);
    // After a run of score-trained local sweeps, make one joint proposal.
    const bool first_regular = !hmc && (draw == 0 || sweep_due(draw - 1, local_rate));
    if (joint && (!local_scores || first_regular))
        joint_hmc(scorer, run.state, run.joint.streams, run.joint, stage);
    for (auto& g : run.gradient_transport) move_transport(scorer, run.state, g, stage);
    if (stage == Stage::production) {
        const int steps = hmc ? run.local_hmc.steps : (m.terms.empty() ? 1 : gibbs_steps + 1);
        run.sums.add(m, run.state, 1. / steps);
        run.sums.intermediate += steps - 1;
    }
}

void Sampler::sample() {
    if (run.draws.fixed.empty()) run.sums.reset(m);
    // Space reviews geometrically to bound the cost of ranking all retained draws.
    int next = monitor ? std::min(limit, std::max(6, o.iterations)) : limit;
    auto extend = [&] {
        const int batch = int(std::ceil(next * 0.25));
        next += std::min(limit - next, batch);
    };
    while (next < int(run.draws.fixed.size())) extend();
    for (;;) {
        const int completed = run.draws.fixed.size();
        if (completed == next) {
            if (!monitor) break;
            run.stopping = check_sampling(m, run.draws, o);
            if (run.stopping.met || completed == limit) break;
            extend();
        }
        if (completed > checkpoint.saved && completed % o.checkpoint_every == 0) save();
        int index = run.warmup_completed + run.adapt_completed + completed;
        notify(Stage::production, completed);
        at_boundary = false;
        int count = std::min({next - completed,
            o.checkpoint_every - completed % o.checkpoint_every,
            run.windows.length});
        if (exchange || !run.modes.empty()) count = 1;
        advance(index, Stage::production, count, [&] {
            run.draws.fixed.push_back(run.state.fixed);
            run.draws.effects.push_back(run.state.effects);
            run.draws.covariance_coordinates.push_back(run.state.covariance_coordinates);
            if (o.log_likelihood == SamplerOptions::LogLikelihood::Factors)
                run.draws.loglik.push_back(run.state.loglik);
            else if (o.log_likelihood == SamplerOptions::LogLikelihood::Total)
                run.draws.loglik.emplace_back(run.state.loglik.rowwise().sum());
            if (o.store_predictors) {
                run.draws.predictors.push_back(run.state.predictors);
                if (!m.derived.empty())
                    for (auto& rows : run.draws.predictors.back())
                        for (int i = 0; i < rows.rows(); ++i) m.derive(rows.row(i));
            }
        });
        at_boundary = true;
    }
}
} // namespace

SamplerRun sample_mcmc(const Model& m, Scorer& scorer, const SamplerOptions& o, const Progress& progress) {
    if (o.cores < 1) throw std::invalid_argument("cores must be positive");
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, o.cores);
    tbb::task_arena pool(o.cores);
    return pool.execute([&] { return sample_in_pool(m, scorer, o, progress); });
}

SamplerRun sample_in_pool(const Model& m, Scorer& scorer, const SamplerOptions& o, const Progress& progress) {
    validate_options(m, o);
    Sampler sampler(m, scorer, o, progress);
    scorer.prepare(o.cores, scorer.plan->native && o.cores > 1);
    if (o.resume) sampler.resume();
    else sampler.initialize_run();

    try {
        sampler.construct();
        sampler.prepare();
        if (!sampler.run.production_started) {
            sampler.warmup();
            sampler.adapt();
            sampler.freeze();
        }
        sampler.sample();
        sampler.save(true);
        return std::move(sampler.run);
    } catch (...) {
        scorer.observer = {};
        // Keep the last complete checkpoint if a transition failed partway through.
        if (sampler.at_boundary) sampler.save();
        throw;
    }
}
} // namespace byom
