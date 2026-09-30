#include <byom/scorer.hpp>

namespace byom {
Scorer::Scorer(const Model &m, std::vector<Likelihood> callbacks)
    : model(m), evaluators(std::move(callbacks)) {
    for (const auto &factor : model.factors)
        if (factor.evaluator < 0 || factor.evaluator >= static_cast<int>(evaluators.size()) ||
            !evaluators[factor.evaluator])
            throw std::invalid_argument("factor requires a valid likelihood evaluator");
}

Vec Scorer::score(int f, const Mat &rows, const std::string &kernel, const std::string &stage) {
    if (rows.rows() == 0)
        return Vec(0);
    const auto &factor = model.factors[f];
    const auto &evaluator = evaluators[factor.evaluator];
    Cost used;
    used.factor_rows = rows.rows();
    used.observation_rows = rows.rows() * factor.observations;
    used.physical_callbacks = used.logical_factor_calls = 1;
    used.same_factor_grouped_rows = rows.rows() > 1 ? rows.rows() : 0;
    const auto start = std::chrono::steady_clock::now();
    auto charge = [&]() {
        used.callback_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        cost += used;
        factor_cost[factor.name] += used;
        stage_cost[stage] += used;
        kernel_cost[kernel] += used;
        evaluator_cost[std::to_string(factor.evaluator)] += used;
    };
    Vec result;
    try {
        result = evaluator(factor.data_index, rows);
    } catch (...) {
        charge();
        throw;
    }
    charge();
    return result;
}
Vec Scorer::changed(int f, const Mat &old_rows, const Mat &new_rows, const Vec &old_logs,
                    const std::string &kernel, const std::string &stage) {
    std::vector<int> selected;
    for (int i = 0; i < new_rows.rows(); ++i)
        if ((new_rows.row(i).array() != old_rows.row(i).array()).any())
            selected.push_back(i);
    if (selected.empty())
        return old_logs;
    if (selected.size() == static_cast<size_t>(new_rows.rows())) {
        Vec result = score(f, new_rows, kernel, stage);
        if (observer)
            observer(f, old_rows, new_rows, old_logs, result);
        return result;
    }
    Vec result = old_logs;
    Mat proposed(selected.size(), new_rows.cols());
    for (size_t j = 0; j < selected.size(); ++j)
        proposed.row(j) = new_rows.row(selected[j]);
    Vec values = score(f, proposed, kernel, stage);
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
                  const std::string &stage) {
    Mat out(predictors.front().rows(), predictors.size());
    for (size_t f = 0; f < predictors.size(); ++f)
        out.col(f) = score(f, predictors[f], kernel, stage);
    return out;
}

Mat Scorer::initial_panel(const std::vector<Mat> &predictors, const std::string &kernel,
                         const std::string &stage) {
    if (predictors.size() != model.factors.size())
        throw std::invalid_argument("predictor factor count mismatch");
    const int rows = predictors.front().rows();
    Mat out(rows, predictors.size());
    for (size_t f = 0; f < predictors.size(); ++f) {
        const Mat &values = predictors[f];
        if (values.rows() != rows || values.cols() != model.response_count() || !values.allFinite())
            throw std::invalid_argument("likelihood predictor dimensions or values are invalid");
        Vec result = score(f, values, kernel, stage);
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
