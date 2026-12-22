#include <byom/scorer.hpp>
#include <byom/parallel.hpp>
#include <numeric>
#include <tbb/task_arena.h>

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
        "local HMC calibration", "mode discovery", "tempering calibration", "joint HMC calibration"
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

Scorer::Scorer(const Model& m, std::vector<Likelihood> callbacks, int cores, int worker)
    : model(m), plan(std::make_shared<Plan>(m, std::move(callbacks))),
      factors_(new Cost[m.factor_count()]), cores_(cores), worker_(worker) {}

Scorer::Scorer(const Scorer& parent, int cores, int worker, int group)
    : model(parent.model), plan(parent.plan), factors_(new Cost[model.factor_count()]),
      cores_(cores), worker_(worker < 0 ? parent.worker_ : worker),
      group_(group < 0 ? parent.group_ : group), concurrent_(parent.concurrent_) {}

// Levels of one term own disjoint likelihood factors. Only their totals need reducing.
Scorer::Scorer(Scorer& parent, LevelWorker worker)
    : model(parent.model), plan(parent.plan), factors_(parent.factors_),
      worker_(plan->native ? worker.index : -1), group_(parent.group_), concurrent_(parent.concurrent_) {}

void Scorer::prepare(int cores, bool concurrent) {
    cores_ = cores;
    concurrent_ = concurrent;
    for (const auto& likelihood : plan->evaluators)
        if (likelihood.prepare) likelihood.prepare(cores);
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
    if (factors_ == other.factors_) {
        touched_.insert(touched_.end(), other.touched_.begin(), other.touched_.end());
    } else {
        for (int f : other.touched_) {
            if (!factors_[f].physical_callbacks) touched_.push_back(f);
            factors_[f] += other.factors_[f];
            other.factors_[f] = {};
        }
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
    // Scratch follows the executing thread. Proposal history follows the chain.
    if (concurrent_ && worker >= 0) worker = tbb::this_task_arena::current_thread_index();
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
    if (worker_ >= 0 && cores_ > 1 && rows.rows() > 1) {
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
                LikelihoodCall call(costs[worker], end - begin, factor.observations);
                auto part = batch;
                part.row = begin;
                result.segment(begin, end - begin) = evaluate(
                    f, input.middleRows(begin, end - begin), worker_ + worker, part);
            });
        } catch (...) { record(); throw; }
        record();
        return result;
    }
    Cost used;
    Vec result;
    try {
        LikelihoodCall call(used, rows.rows(), factor.observations);
        result = evaluate(f, input, worker_, batch);
    } catch (...) {
        charge(f, used, counters);
        throw;
    }
    charge(f, used, counters);
    return result;
}
Mat Scorer::changed_panel(const std::vector<int>& factors, const State& state,
                         const std::vector<Mat>& proposed, const std::vector<int>& chains,
                         const std::string& kernel, Stage stage, std::vector<Mat>* gradients) {
    const auto counters = account(kernel, stage);
    const int F = factors.size();
    if (gradients) gradients->resize(F);
    const bool fresh = gradients || state.predictors.empty();
    Mat result(state.chains(), F);
    panel_.selected.resize(F);
    panel_.rows.resize(F);
    panel_.inputs.resize(F);
    panel_.used.resize(F);
    auto& selected = panel_.selected;
    auto& rows = panel_.rows;
    auto& used = panel_.used;
    auto& native = panel_.native;
    native.clear();
    // Fresh panels (scores and numerical differences) already have a shared index.
    const bool ordered = int(chains.size()) == state.chains() && std::is_sorted(chains.begin(), chains.end());
    auto indices = [&](int j) -> const std::vector<int>& { return fresh ? chains : selected[j]; };
    auto inputs = [&](int j) -> const Mat& {
        return ordered && indices(j).size() == chains.size() ? proposed[j] : rows[j];
    };
    auto store = [&](int j, const Vec& values) {
        const auto& ids = indices(j);
        if (ordered && ids.size() == chains.size()) result.col(j) = values;
        else for (int i = 0; i < int(ids.size()); ++i) result(ids[i], j) = values[i];
    };
    auto batch = [&](int j) {
        return fresh ? ProposalBatch{} : ProposalBatch{&state.predictors[factors[j]], selected[j].data()};
    };
    for (int j = 0; j < F; ++j) {
        const int f = factors[j];
        used[j] = {};
        if (!fresh) {
            result.col(j) = state.loglik.col(f);
            selected[j].clear();
            for (int c : chains)
                if (input_changed(model.factors[f], state.predictors[f], proposed[j], c))
                    selected[j].push_back(c);
        }
        const auto& ids = indices(j);
        if (ids.empty()) continue;
        if (!ordered || ids.size() != chains.size()) rows[j] = proposed[j](ids, Eigen::all);
        if (gradients || (cores_ > 1 && F > 1 && plan->evaluators[model.factors[f].evaluator].evaluate_worker))
            native.push_back(j);
        else
            store(j, score(f, inputs(j), counters, batch(j)));
    }
    auto record = [&] {
        for (int j : native)
            if (used[j].physical_callbacks) charge(factors[j], used[j], counters);
    };
    try {
        auto score_column = [&](int worker, int task) {
            const int j = native[task], f = factors[j];
            const auto& factor = model.factors[f];
            const Mat& input = model.inputs(f, inputs(j), panel_.inputs[j]);
            LikelihoodCall call(used[j], input.rows(), factor.observations);
            if (gradients) {
                const int slot = concurrent_ ? tbb::this_task_arena::current_thread_index() : worker;
                Mat& g = (*gradients)[j];
                g.resize(input.rows(), input.cols());
                store(j, plan->evaluators[factor.evaluator].gradient(factor.data_index, input, slot, g));
            } else {
                store(j, evaluate(f, input, worker, batch(j)));
            }
        };
        if (concurrent_ && cores_ > 1 && native.size() > 1)
            tbb::parallel_for(0, int(native.size()), [&](int i) { score_column(0, i); });
        else
            parallel_tasks(cores_, native.size(), score_column);
    } catch (...) {
        record();
        throw;
    }
    record();
    if (observer && !fresh) {
        Vec before, after;
        for (int j = 0; j < F; ++j) {
            const int f = factors[j];
            const auto& ids = selected[j];
            if (ids.empty()) continue;
            if (ordered && ids.size() == chains.size()) {
                before = state.loglik.col(f);
                after = result.col(j);
                observer(f, state.predictors[f], proposed[j], before, after);
            } else {
                before = state.loglik(ids, f);
                after = result(ids, j);
                observer(f, state.predictors[f](ids, Eigen::all), inputs(j), before, after);
            }
        }
    }
    return result;
}
Vec Scorer::changed(int f, const Mat &old_rows, const Mat &new_rows, const Vec &old_logs,
                    Account counters, ProposalBatch batch) {
    if (!batch.current) batch.current = &old_rows;
    const auto& factor = model.factors[f];
    const int n = new_rows.rows();
    if (!n) return old_logs;
    int first = 0;
    while (first < n && input_changed(factor, old_rows, new_rows, first)) ++first;
    if (first == n) {
        Vec result = score(f, new_rows, counters, batch);
        if (observer) observer(f, old_rows, new_rows, old_logs, result);
        return result;
    }
    // Only a partial batch needs an index and a copy.
    std::vector<int> selected(first);
    std::iota(selected.begin(), selected.end(), 0);
    for (int i = first + 1; i < n; ++i)
        if (input_changed(factor, old_rows, new_rows, i)) selected.push_back(i);
    if (selected.empty()) return old_logs;
    const Mat proposed = new_rows(selected, Eigen::all);
    std::vector<int> indices;
    if (batch.indices) {
        for (int i : selected) indices.push_back(batch.indices[i]);
        batch.indices = indices.data();
    } else batch.indices = selected.data();
    Vec values = score(f, proposed, counters, batch);
    if (observer) observer(f, old_rows(selected, Eigen::all), proposed, old_logs(selected), values);
    Vec result = old_logs;
    result(selected) = values;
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
