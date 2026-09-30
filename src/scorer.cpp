#include <byom/scorer.hpp>

namespace byom {
Vec Scorer::score(int f, const Mat &rows, const std::string &kernel, const std::string &stage) {
    if (rows.rows() == 0)
        return Vec(0);
    const auto &factor = model.factors.at(f);
    if (rows.cols() != static_cast<int>(model.response_names.size()) || !rows.allFinite())
        throw std::invalid_argument("likelihood predictor dimensions or values are invalid");
    const auto &evaluator = evaluators.at(factor.evaluator);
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
    if (result.size() != rows.rows())
        throw std::runtime_error("likelihood returned the wrong number of rows");
    for (int i = 0; i < result.size(); ++i)
        if (std::isnan(result[i]) || result[i] == std::numeric_limits<double>::infinity())
            throw std::runtime_error("likelihood returned NaN or positive infinity");
    return result;
}
Vec Scorer::changed(int f, const Mat &old_rows, const Mat &new_rows, const Vec &old_logs,
                    const std::string &kernel, const std::string &stage) {
    if (old_rows.rows() != new_rows.rows() || old_rows.cols() != new_rows.cols() ||
        old_logs.size() != new_rows.rows())
        throw std::invalid_argument("changed likelihood panel dimensions do not agree");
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
    if (predictors.size() != model.factors.size())
        throw std::invalid_argument("predictor factor count mismatch");
    Mat out(predictors.empty() ? 0 : predictors.front().rows(), predictors.size());
    for (size_t f = 0; f < predictors.size(); ++f)
        out.col(f) = score(f, predictors[f], kernel, stage);
    return out;
}
} // namespace byom
