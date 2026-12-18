#include <byom/scorer.hpp>
#include <byom/parallel.hpp>
#include <atomic>

namespace byom {
namespace {
bool input_changed(const Factor& factor, const Mat& previous, const Mat& proposed, int row) {
    if (factor.columns.empty())
        return (previous.row(row).array() != proposed.row(row).array()).any();
    return std::any_of(factor.columns.begin(), factor.columns.end(),
                       [&](int j) { return previous(row,j) != proposed(row,j); });
}
}
const std::string& stage_name(Stage stage) {
    static const std::string names[] = {
        "initialization", "population", "construction", "warmup", "adaptation", "production", "resume",
        "axis_calibration", "direction_calibration", "local HMC review", "trajectory calibration",
        "local HMC calibration", "mode discovery", "tempering calibration"
    };
    static_assert(std::size(names) == static_cast<size_t>(Stage::count));
    return names[static_cast<size_t>(stage)];
}

void Scorer::restore_stages(const CostMap& named) {
    for (size_t i = 0; i < stages_.size(); ++i) {
        const auto it = named.find(stage_name(static_cast<Stage>(i)));
        if (it != named.end()) stages_[i] = it->second;
    }
}

CostMap Scorer::report_stages() const {
    CostMap named;
    for (size_t i = 0; i < stages_.size(); ++i)
        if (stages_[i].physical_callbacks) named.emplace(stage_name(static_cast<Stage>(i)), stages_[i]);
    return named;
}

Scorer::Plan::Plan(const Model& model, std::vector<Likelihood> callbacks)
    : evaluators(std::move(callbacks)) {
    for (const auto& factor : model.factors)
        if (factor.evaluator < 0 || factor.evaluator >= int(evaluators.size()) ||
            !evaluators[factor.evaluator])
            throw std::invalid_argument("factor requires a valid likelihood evaluator");
    native = std::all_of(evaluators.begin(), evaluators.end(),
                         [](const auto& p) { return bool(p.evaluate_worker); });
    for (const auto& t : model.terms) {
        max_levels = std::max(max_levels, t.levels());
        auto& levels = order.emplace_back(t.levels());
        std::iota(levels.begin(), levels.end(), 0);
        std::vector<uint64_t> observations(t.levels());
        for (int g = 0; g < t.levels(); ++g)
            for (int f : t.level_factors[g]) observations[g] += model.factors[f].observations;
        std::stable_sort(levels.begin(), levels.end(), [&](int a, int b) {
            return observations[a] > observations[b];
        });
    }
}

Scorer::Scorer(const Model& m, std::vector<Likelihood> callbacks, int cores, int worker_offset)
    : model(m), plan(std::make_shared<Plan>(m, std::move(callbacks))),
      factors_(m.factor_count()), cores_(cores), worker_offset_(worker_offset) {}

Scorer::Scorer(const Scorer& parent, int cores, int worker_offset)
    : model(parent.model), plan(parent.plan), factors_(model.factor_count()),
      cores_(cores), worker_offset_(worker_offset),
      group_(parent.worker_offset_ < 0 ? std::max(0, worker_offset) / parent.cores_ : parent.group_) {}

void Scorer::prepare(int cores, int workers) {
    cores_ = cores;
    for (const auto& likelihood : plan->evaluators)
        if (likelihood.prepare) likelihood.prepare(workers ? workers : cores);
}

void Scorer::restore_factors(const CostMap& factors) {
    for (int f = 0; f < model.factor_count(); ++f) {
        auto it = factors.find(model.factors[f].name);
        if (it != factors.end()) factors_[f] = it->second;
    }
}

void Scorer::report_factors(CostMap& factors, CostMap& evaluators) const {
    std::vector<Cost> totals(plan->evaluators.size());
    for (int f = 0; f < model.factor_count(); ++f) {
        if (!factors_[f].physical_callbacks) continue;
        factors[model.factors[f].name] = factors_[f];
        totals[model.factors[f].evaluator] += factors_[f];
    }
    for (int i = 0; i < int(totals.size()); ++i)
        if (totals[i].physical_callbacks) evaluators[std::to_string(i)] = totals[i];
}

void Scorer::collect(Scorer& other) {
    if (!other.cost.physical_callbacks) return;
    cost += other.cost;
    other.cost = {};
    for (int f : other.touched_) {
        if (!factors_[f].physical_callbacks) touched_.push_back(f);
        factors_[f] += other.factors_[f];
        other.factors_[f] = {};
    }
    other.touched_.clear();
    for (size_t i = 0; i < stages_.size(); ++i) {
        if (!other.stages_[i].physical_callbacks) continue;
        stages_[i] += other.stages_[i];
        other.stages_[i] = {};
    }
    for (auto& [name, used] : other.kernel_cost) {
        if (!used.physical_callbacks) continue;
        kernel_cost[name] += used;
        used = {};
    }
}

void Scorer::charge(int f, const Cost& used, Account account) {
    if (!factors_[f].physical_callbacks) touched_.push_back(f);
    factors_[f] += used;
    account.kernel += used;
    account.stage += used;
    cost += used;
}

Vec Scorer::evaluate(int f, const Mat& inputs, int worker, ProposalBatch batch) const {
    const auto& factor = model.factors[f];
    const auto& provider = plan->evaluators[factor.evaluator];
    if (provider.propose && batch.current) {
        Mat selected;
        batch.current = &model.inputs(f, *batch.current, selected);
        batch.group = group_;
        return provider.propose(factor.data_index, inputs, worker, batch);
    }
    return worker < 0 ? provider(factor.data_index, inputs)
                      : provider.evaluate_worker(factor.data_index, inputs, worker);
}

Vec Scorer::score(int f, const Mat &rows, Account counters, ProposalBatch batch) {
    if (rows.rows() == 0)
        return Vec(0);
    const auto &factor = model.factors[f];
    const Mat& input = model.inputs(f, rows, input_);
    if (worker_offset_ >= 0 && cores_ > 1 && rows.rows() > 1) {
        const int count = std::min(cores_, int(rows.rows()));
        Vec result(rows.rows());
        std::vector<Cost> costs(count);
        auto record = [&] {
            Cost total;
            for (const auto& used : costs) total += used;
            charge(f, total, counters);
        };
        try {
            parallel_for(cores_, count, [&](int worker) {
                const int begin = rows.rows() * worker / count, end = rows.rows() * (worker + 1) / count;
                auto& used = costs[worker];
                used.factor_rows = end - begin;
                used.observation_rows = used.factor_rows * factor.observations;
                used.physical_callbacks = used.logical_factor_calls = 1;
                used.same_factor_grouped_rows = end - begin > 1 ? end - begin : 0;
                const auto start = std::chrono::steady_clock::now();
                try {
                    auto part = batch;
                    part.row = begin;
                    result.segment(begin, end - begin) = evaluate(
                        f, input.middleRows(begin, end - begin), worker_offset_ + worker, part);
                } catch (...) {
                    used.callback_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    throw;
                }
                used.callback_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            });
        } catch (...) { record(); throw; }
        record();
        return result;
    }
    Cost used;
    used.factor_rows = rows.rows();
    used.observation_rows = rows.rows() * factor.observations;
    used.physical_callbacks = used.logical_factor_calls = 1;
    used.same_factor_grouped_rows = rows.rows() > 1 ? rows.rows() : 0;
    const auto start = std::chrono::steady_clock::now();
    auto charge = [&]() {
        used.callback_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        this->charge(f, used, counters);
    };
    Vec result;
    try {
        result = evaluate(f, input, worker_offset_, batch);
    } catch (...) {
        charge();
        throw;
    }
    charge();
    return result;
}
Mat Scorer::changed_panel(const std::vector<int>& factors, const State& state,
                         const std::vector<Mat>& proposed, const std::vector<int>& chains,
                         const std::string& kernel, Stage stage) {
    const auto counters = account(kernel, stage);
    const int F = factors.size(), P = model.response_count();
    Mat result(state.chains(), F);
    panel_.selected.resize(F);
    panel_.rows.resize(F);
    panel_.inputs.resize(F);
    panel_.values.resize(F);
    panel_.used.resize(F);
    auto& selected = panel_.selected;
    auto& rows = panel_.rows;
    auto& values = panel_.values;
    auto& used = panel_.used;
    auto& native = panel_.native;
    native.clear();
    for (int j = 0; j < F; ++j) {
        selected[j].clear();
        used[j] = {};
        const int f = factors[j];
        result.col(j) = state.loglik.col(f);
        for (int c : chains)
            if (input_changed(model.factors[f], state.predictors[f], proposed[j], c))
                selected[j].push_back(c);
        if (selected[j].empty()) continue;
        rows[j].resize(selected[j].size(), P);
        for (int r = 0; r < rows[j].rows(); ++r)
            rows[j].row(r) = proposed[j].row(selected[j][r]);
        if (cores_ > 1 && F > 1 && plan->evaluators[model.factors[f].evaluator].evaluate_worker)
            native.push_back(j);
        else
            values[j] = score(f, rows[j], counters, {&state.predictors[f], selected[j].data()});
    }
    auto record = [&] {
        for (int j : native)
            if (used[j].physical_callbacks) charge(factors[j], used[j], counters);
    };
    try {
        const int workers = std::min(cores_, int(native.size()));
        std::atomic<int> next{0};
        parallel_for(cores_, workers, [&](int worker) {
            for (int task = next.fetch_add(1, std::memory_order_relaxed);
                 task < int(native.size()); task = next.fetch_add(1, std::memory_order_relaxed)) {
                const int j = native[task];
                const auto& factor = model.factors[factors[j]];
                const Mat& input = model.inputs(factors[j], rows[j], panel_.inputs[j]);
                auto& count = used[j];
                count.factor_rows = rows[j].rows();
                count.observation_rows = count.factor_rows * factor.observations;
                count.physical_callbacks = count.logical_factor_calls = 1;
                count.same_factor_grouped_rows = rows[j].rows() > 1 ? rows[j].rows() : 0;
                const auto start = std::chrono::steady_clock::now();
                try {
                    values[j] = evaluate(factors[j], input, std::max(0, worker_offset_) + worker,
                                         {&state.predictors[factors[j]], selected[j].data()});
                } catch (...) {
                    count.callback_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                    throw;
                }
                count.callback_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            }
        });
    } catch (...) {
        record();
        throw;
    }
    record();
    for (int j = 0; j < F; ++j) {
        if (selected[j].empty()) continue;
        const int f = factors[j];
        if (observer) {
            Mat old(selected[j].size(), P);
            Vec previous(selected[j].size());
            for (int r = 0; r < old.rows(); ++r) {
                old.row(r) = state.predictors[f].row(selected[j][r]);
                previous[r] = state.loglik(selected[j][r], f);
            }
            observer(f, old, rows[j], previous, values[j]);
        }
        for (int r = 0; r < int(selected[j].size()); ++r)
            result(selected[j][r], j) = values[j][r];
    }
    return result;
}
Vec Scorer::changed(int f, const Mat &old_rows, const Mat &new_rows, const Vec &old_logs, Account counters, ProposalBatch batch) {
    if (!batch.current) batch.current = &old_rows;
    if (new_rows.rows() == 1) {
        if (!input_changed(model.factors[f], old_rows, new_rows, 0))
            return old_logs;
        Vec result = score(f, new_rows, counters, batch);
        if (observer) observer(f, old_rows, new_rows, old_logs, result);
        return result;
    }
    std::vector<int> selected;
    for (int i = 0; i < new_rows.rows(); ++i)
        if (input_changed(model.factors[f], old_rows, new_rows, i))
            selected.push_back(i);
    if (selected.empty())
        return old_logs;
    if (selected.size() == static_cast<size_t>(new_rows.rows())) {
        Vec result = score(f, new_rows, counters, batch);
        if (observer)
            observer(f, old_rows, new_rows, old_logs, result);
        return result;
    }
    Vec result = old_logs;
    Mat proposed(selected.size(), new_rows.cols());
    for (size_t j = 0; j < selected.size(); ++j)
        proposed.row(j) = new_rows.row(selected[j]);
    std::vector<int> indices;
    if (batch.indices) {
        for (int i : selected) indices.push_back(batch.indices[i]);
        batch.indices = indices.data();
    } else batch.indices = selected.data();
    Vec values = score(f, proposed, counters, batch);
    if (observer) {
        Mat incumbent(selected.size(), new_rows.cols());
        Vec previous(selected.size());
        for (size_t j = 0; j < selected.size(); ++j) {
            incumbent.row(j) = old_rows.row(selected[j]);
            previous[j] = old_logs[selected[j]];
        }
        observer(f, incumbent, proposed, previous, values);
    }
    for (size_t j = 0; j < selected.size(); ++j)
        result[selected[j]] = values[j];
    return result;
}
Mat Scorer::panel(const std::vector<Mat> &predictors, const std::string &kernel,
                  Stage stage) {
    const auto counters = account(kernel, stage);
    Mat out(predictors.front().rows(), predictors.size());
    for (size_t f = 0; f < predictors.size(); ++f)
        out.col(f) = score(f, predictors[f], counters);
    return out;
}

Mat Scorer::initial_panel(const std::vector<Mat> &predictors, const std::string &kernel,
                         Stage stage) {
    if (predictors.size() != model.factors.size())
        throw std::invalid_argument("predictor factor count mismatch");
    const auto counters = account(kernel, stage);
    const int rows = predictors.front().rows();
    Mat out(rows, predictors.size());
    for (size_t f = 0; f < predictors.size(); ++f) {
        const Mat &values = predictors[f];
        if (values.rows() != rows || values.cols() != model.response_count() || !values.allFinite())
            throw std::invalid_argument("likelihood predictor dimensions or values are invalid");
        Vec result = score(f, values, counters);
        if (result.size() != rows)
            throw std::runtime_error("likelihood returned the wrong number of rows");
        for (int i = 0; i < rows; ++i)
            if (std::isnan(result[i]) || result[i] == std::numeric_limits<double>::infinity())
                throw std::runtime_error("likelihood returned NaN or positive infinity");
        out.col(f) = result;
    }
    return out;
}
} // namespace byom
