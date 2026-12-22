#include <byom/bridge_evaluator.hpp>
#include <byom/parallel.hpp>

namespace byom {

BatchLikelihood::BatchLikelihood(const Model& model, std::vector<Likelihood> providers,
                                 int cores)
    : model_(model), providers_(std::move(providers)), plans_(model), cores_(cores) {
    if (cores < 1) throw std::invalid_argument("cores must be positive");
    scratch_.resize(cores);
    for (int f = 0; f < model.factor_count(); ++f) {
        const int evaluator = model.factors[f].evaluator;
        if (evaluator < 0 || evaluator >= int(providers_.size()) || !providers_[evaluator])
            throw std::invalid_argument("factor requires a valid likelihood evaluator");
        (providers_[evaluator].evaluate_worker ? native_ : serial_).push_back(f);
    }
    for (auto& provider : providers_)
        if (provider.prepare) provider.prepare(cores);
}

void BatchLikelihood::evaluate_chunk(const Mat& packed, int f, int begin, int count,
                                    int worker, bool native) {
    auto& scratch = scratch_[worker];
    const auto& factor = model_.factors[f];
    const auto& provider = providers_[factor.evaluator];
    const Mat& input = plans_.inputs(f, packed.middleRows(begin, count), scratch);
    LikelihoodCall call(scratch.used, count, factor.observations);
    values_.col(f).segment(begin, count) =
        native ? provider.evaluate_worker(factor.data_index, input, worker)
               : provider.evaluate(factor.data_index, input);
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
        parallel_tasks(cores_, tasks, [&](int worker, int task) {
            const int f = native_[task / chunks], begin = (task % chunks) * chunk_size;
            evaluate_chunk(packed, f, begin, std::min(chunk_size, rows - begin), worker, true);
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
