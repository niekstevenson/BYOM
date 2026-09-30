#include <byom/diagnostics.hpp>
#include <byom/sampler.hpp>
#include <filesystem>
#include <fstream>

namespace byom {
namespace {
uint64_t fingerprint(const Model &m, const SamplerOptions &o) {
    std::ostringstream bytes(std::ios::binary);
    Writer a(bytes);
    a(std::string("BYOM-4"), m.target_id, m.response_names, o.chains, o.warmup, o.population_sweeps,
      o.seed, o.online, o.store_predictors);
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
void transport_record(TransportTuning &t, const KernelStats &s, const std::string &stage,
                      bool adapt, bool hamiltonian) {
    auto key = [&](const std::string &x) {
        return stage + "_" + (hamiltonian ? "hamiltonian_" : "scalar_") + x;
    };
    t.diagnostics[key("updates")] += 1;
    t.diagnostics[key("attempted")] += s.accepted.size();
    t.diagnostics[key("accepted")] += s.accepted.sum();
    t.diagnostics[key("density_evaluations")] += s.cheap_evaluations;
    t.diagnostics[key("likelihood_rows")] += s.rows;
    t.diagnostics[key("squared_jump")] += s.squared_jump.sum();
    if (hamiltonian) {
        ++t.updates;
        t.diagnostics[key("invalid")] += s.invalid.sum();
        for (int i = 0; i < s.energy_defect.size(); ++i)
            if (std::isfinite(s.energy_defect[i]) && !std::isnan(s.residual_change[i])) {
                t.diagnostics[key("scored")] += 1;
                t.diagnostics[key("energy_defect_abs")] += std::abs(s.energy_defect[i]);
                t.diagnostics[key("proxy_acceptance")] +=
                    std::exp(std::min(0.0, s.energy_defect[i]));
                t.diagnostics[key("residual_acceptance")] +=
                    std::exp(std::min(0.0, s.residual_change[i]));
                t.diagnostics[key("corrected_acceptance")] +=
                    std::exp(std::min(0.0, s.energy_defect[i] + s.residual_change[i]));
            }
        if (adapt)
            t.step_size = std::clamp(t.step_size * std::exp(std::pow(double(t.updates), -0.6) *
                                                            (s.accepted.mean() - 0.65)),
                                     1e-5, 0.5);
    }
}
void sweep(const Model &m, Scorer &scorer, SamplerRun &run, int index, const std::string &stage,
           bool adapt) {
    auto methods = run.local.methods();
    uint64_t before = scorer.cost.factor_rows;
    centered_updates(m, run.state, run.rngs);
    std::vector<bool> associated(m.fixed.size(), false);
    for (const auto &a : m.associations)
        associated[a.fixed] = true;
    int due = m.fixed.empty() ? -1 : index % m.fixed.size();
    for (size_t i = 0; i < m.fixed.size(); ++i) {
        if (associated[i] && int(i) != due)
            continue;
        auto stats = fixed_update(m, scorer, run.state, run.rngs, i, run.fixed_scales[i],
                                  run.guidance.guide, stage);
        if (adapt)
            run.fixed_scales[i] = adapted(run.fixed_scales[i], stats.accepted.mean(), 0.35,
                                          std::pow(index + 1.0, -0.6));
        if (stage == "production")
            record(run.fixed_movement[m.fixed[i].name], stats);
    }
    auto observe = [&](int term, int level, int dimension, uint64_t rows) {
        run.local.observe_level(term, level, dimension, rows);
    };
    for (size_t i = 0; i < m.terms.size(); ++i) {
        auto stats = collapsed_update(m, scorer, run.state, run.rngs, i, run.term_scales[i],
                                      methods[i], run.guidance.guide, stage, observe);
        if (adapt) {
            Vec gains = run.local.scale_gain(i);
            for (int g = 0; g < m.terms[i].levels(); ++g)
                if (methods[i][g] == 0)
                    run.term_scales[i][g] = adapted(run.term_scales[i][g],
                                                    stats.accepted.col(g).mean(), 0.35, gains[g]);
        }
        if (stage == "production")
            record(run.term_movement[m.terms[i].name], stats);
    }
    invariant_updates(m, run.state, run.rngs);
    for (size_t i = 0; i < m.terms.size(); ++i) {
        if (index % 2 == 0) {
            auto stats =
                hamiltonian_transport(m, scorer, run.state, run.rngs, i, run.guidance.guide,
                                      run.transport[i].step_size, stage);
            transport_record(run.transport[i], stats, stage, adapt, true);
        }
        Vec p = run.scale_probabilities[i];
        if (stage == "warmup")
            p = Vec::Constant(m.terms[i].dimension(), 1.0 / m.terms[i].dimension());
        auto stats =
            scalar_transport(m, scorer, run.state, run.rngs, i, run.guidance.guide, p, stage);
        transport_record(run.transport[i], stats, stage, false, false);
    }
    if (adapt)
        run.local.observe_sweep(m, run.state, double(scorer.cost.factor_rows - before));
}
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
        header(std::string("BYOM-native-checkpoint-4"), uint32_t(0x01020304),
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
    if (magic != "BYOM-native-checkpoint-4" || endian != 0x01020304)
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
    if (o.chains < 1 || o.iterations < 1 || o.warmup < 0 || o.population_sweeps < -1 ||
        o.checkpoint_every < 1)
        throw std::invalid_argument("invalid sampler counts");
    if (!o.checkpoint.empty() && m.target_id.empty())
        throw std::invalid_argument("checkpointing requires target_id");
    if (o.resume && o.checkpoint.empty())
        throw std::invalid_argument("resume requires a checkpoint path");
    if (!o.resume && !o.checkpoint.empty() && std::filesystem::exists(o.checkpoint))
        throw std::invalid_argument("checkpoint exists; use resume=true");
    auto start = std::chrono::steady_clock::now();
    SamplerRun run;
    double prior_wall = 0;
    const uint64_t identity = fingerprint(m, o);
    if (o.resume) {
        run = load_checkpoint(o.checkpoint);
        if (run.fingerprint != identity)
            throw std::invalid_argument("checkpoint target or sampler settings differ");
        if (run.draws.fixed.size() > size_t(o.iterations) || run.warmup_completed > o.warmup)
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
        run.stability = PopulationStability(o.seed);
        run.population_completed = o.population_sweeps == 0;
        run.rngs =
            make_rngs(o.seed, run.population_completed ? o.chains : population_size(m, o.chains));
        run.state = initialize(m, scorer, run.rngs);
        run.fixed_scales.assign(m.fixed.size(), 0.5);
        run.transport.resize(m.terms.size());
        for (const auto &t : m.terms) {
            run.term_scales.push_back(Vec::Constant(t.levels(), 0.5));
            run.scale_probabilities.push_back(Vec::Constant(t.dimension(), 1.0 / t.dimension()));
        }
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
                auto stats = population_sweep(m, scorer, run.state, run.rngs);
                ++run.population_sweeps;
                run.population_reference_fits += stats.reference_fits;
                for (const auto &b : stats.brackets)
                    for (int n : b.second)
                        run.population_brackets += n;
                Vec totals = run.state.loglik.rowwise().sum();
                std::vector<double> sorted(totals.data(), totals.data() + totals.size());
                std::sort(sorted.begin(), sorted.end());
                Vec summary(3);
                summary << sorted.front(),
                    0.5 * (sorted[(sorted.size() - 1) / 2] + sorted[sorted.size() / 2]),
                    sorted.back();
                run.population_loglik.push_back(summary);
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
            save();
        }
        if (!run.guides_ready) {
            Guide guide = run.guidance.guide.components.empty()
                              ? fit_quadratic(scorer, run.state, std::min(4, o.chains))
                              : run.guidance.guide;
            run.guidance = GuideController(guide, o.seed);
            run.local = LocalController(m, o.chains, o.seed);
            run.guides_ready = true;
            save();
        }
        if (run.warmup_completed < o.warmup || o.online)
            scorer.observer = [&](int f, const Mat &x, const Mat &y, const Vec &a, const Vec &b) {
                run.guidance.observe(f, x, y, a, b);
            };
        while (run.warmup_completed < o.warmup) {
            notify("warmup", run.warmup_completed);
            at_boundary = false;
            sweep(m, scorer, run, run.warmup_completed, "warmup", true);
            ++run.warmup_completed;
            bool final = run.warmup_completed == o.warmup && !o.online;
            if (run.local.sweeps >= run.local.window || final) {
                run.local.update(final, "warmup");
                run.guidance.update(run.warmup_completed, "warmup");
            }
            if (!m.terms.empty() && o.warmup >= 6 && o.chains >= 2) {
                add_scale_history(m, run);
                if (run.warmup_completed == o.warmup) {
                    scale_probabilities(m, run);
                    if (!o.online)
                        run.scale_history.clear();
                }
            }
            at_boundary = true;
            if (run.warmup_completed % o.checkpoint_every == 0 || run.warmup_completed == o.warmup)
                save();
        }
        if (!o.online) {
            run.local.update(true, "warmup");
            scorer.observer = {};
        }
        if (!run.production_started) {
            run.local.begin_production();
            run.production_started = true;
        }
        while (run.draws.fixed.size() < size_t(o.iterations)) {
            int index = o.warmup + run.draws.fixed.size();
            notify("production", run.draws.fixed.size());
            at_boundary = false;
            sweep(m, scorer, run, index, "production", o.online);
            if (o.online) {
                if (!m.terms.empty() && o.chains >= 2)
                    add_scale_history(m, run);
                if (run.local.sweeps >= run.local.window) {
                    run.local.update(false, "production");
                    run.guidance.update(index + 1, "production");
                    scale_probabilities(m, run);
                }
            }
            run.draws.fixed.push_back(run.state.fixed);
            run.draws.effects.push_back(run.state.effects);
            run.draws.covariance.push_back(run.state.covariance);
            run.draws.loglik.push_back(run.state.loglik);
            if (o.store_predictors)
                run.draws.predictors.push_back(run.state.predictors);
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
