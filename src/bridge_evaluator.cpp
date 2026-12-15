#include <byom/bridge_evaluator.hpp>
#include <byom/parallel.hpp>
#include <atomic>

namespace byom {

BatchLikelihood::BatchLikelihood(const Model& model, std::vector<Likelihood> providers,
                                 int cores)
    : model_(model), providers_(std::move(providers)), plans_(model.factor_count()),
      cores_(cores) {
    if (cores < 1) throw std::invalid_argument("cores must be positive");
    scratch_.resize(cores);
    for (int f = 0; f < model.factor_count(); ++f) {
        const int evaluator = model.factors[f].evaluator;
        if (evaluator < 0 || evaluator >= int(providers_.size()) || !providers_[evaluator])
            throw std::invalid_argument("factor requires a valid likelihood evaluator");
        (providers_[evaluator].evaluate_worker ? native_ : serial_).push_back(f);
    }
    for (const auto& block : model.fixed)
        for (int f : block.affected)
            plans_[f].designs.push_back({block.offset, &block.design[f]});
    for (const auto& term : model.terms)
        for (int f : term.affected)
            plans_[f].designs.push_back({model.fixed_dimension + term.effect_offset +
                                            term.membership[f] * term.dimension(),
                                        &term.design[f]});
    for (auto& provider : providers_)
        if (provider.prepare) provider.prepare(cores);
}

void BatchLikelihood::evaluate_chunk(const Mat& packed, int f, int begin, int count,
                                    int worker, bool native) {
    auto& scratch = scratch_[worker];
    Mat& predictors = scratch.predictors;
    predictors.setZero(count, model_.response_count());
    if (model_.linear_offset.size())
        predictors.rowwise() += model_.linear_offset.row(f);
    for (const auto& design : plans_[f].designs)
        predictors.noalias() += packed.block(begin, design.offset, count, design.matrix->cols()) *
                                design.matrix->transpose();

    const auto& factor = model_.factors[f];
    const auto& provider = providers_[factor.evaluator];
    const Mat* input = &predictors;
    if (!factor.columns.empty()) {
        scratch.input.resize(count, factor.columns.size());
        for (int j = 0; j < int(factor.columns.size()); ++j)
            scratch.input.col(j) = predictors.col(factor.columns[j]);
        input = &scratch.input;
    }
    auto& used = scratch.used;
    used.factor_rows += count;
    used.observation_rows += uint64_t(count) * factor.observations;
    ++used.physical_callbacks;
    ++used.logical_factor_calls;
    if (count > 1) used.same_factor_grouped_rows += count;
    const auto start = std::chrono::steady_clock::now();
    try {
        values_.col(f).segment(begin, count) =
            native ? provider.evaluate_worker(factor.data_index, *input, worker)
                   : provider.evaluate(factor.data_index, *input);
    } catch (...) {
        used.callback_seconds +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        throw;
    }
    used.callback_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

const Mat& BatchLikelihood::factors(const Mat& packed) {
    constexpr int chunk_size = 256;
    const int rows = packed.rows(), chunks = (rows + chunk_size - 1) / chunk_size;
    values_.resize(rows, model_.factor_count());
    for (auto& scratch : scratch_) scratch.used = {};
    auto record = [&] {
        for (const auto& scratch : scratch_) cost += scratch.used;
    };
    try {
        // R-backed callbacks stay on the caller; only prepared native entries
        // are eligible for worker scheduling.
        for (int f : serial_)
            for (int begin = 0; begin < rows; begin += chunk_size)
                evaluate_chunk(packed, f, begin, std::min(chunk_size, rows - begin), 0, false);

        const int tasks = int(native_.size()) * chunks;
        std::atomic<int> next{0};
        parallel_for(cores_, std::min(cores_, tasks), [&](int worker) {
            for (int task = next.fetch_add(1, std::memory_order_relaxed); task < tasks;
                 task = next.fetch_add(1, std::memory_order_relaxed)) {
                const int f = native_[task / chunks], begin = (task % chunks) * chunk_size;
                evaluate_chunk(packed, f, begin, std::min(chunk_size, rows - begin), worker, true);
            }
        });
    } catch (...) {
        record();
        throw;
    }
    record();
    return values_;
}

Vec BatchLikelihood::evaluate(const Mat& packed) {
    factors(packed);
    Vec result = Vec::Zero(packed.rows());
    // Each task owns a disjoint factor/chunk. Summing afterwards fixes the
    // floating-point order independently of the worker schedule.
    for (int f = 0; f < model_.factor_count(); ++f) result += values_.col(f);
    return result;
}

} // namespace byom
