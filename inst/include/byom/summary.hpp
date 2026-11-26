#pragma once
#include "model.hpp"
#include <optional>

namespace byom {
enum class DrawSelection { Individual, Mean, Variance, Covariance, Correlation };

struct SummaryCell {
    std::string name;
    std::vector<int> rows;
    Vec weights;
};
struct SummaryProfile {
    std::string name;
    std::vector<SummaryCell> cells;
    std::vector<int> terms; // Random terms varied for this population grouping.
};
struct SummaryPlan {
    bool marginal = false;
    std::vector<SummaryProfile> profiles;
};

// Formula RHS: retained variables, optionally followed by | grouping variables.
// Population dispersion varies one new grouping unit after integrating the
// other groups. Without |, return every grouping. Population NULL queries retain
// distinct design rows; individual NULL queries retain fitted original rows.
SummaryPlan summary_plan(const Model&, const std::optional<std::string>& formula,
                         DrawSelection, bool observation_mapping = false);

} // namespace byom
