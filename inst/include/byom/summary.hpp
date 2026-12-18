#pragma once
#include "model.hpp"
#include <optional>

namespace byom {
enum class DrawSelection { Combined, Fixed, Random, Mean, Variance, Covariance, Correlation };

inline bool uses_effects(DrawSelection selection) {
    return selection == DrawSelection::Combined || selection == DrawSelection::Random;
}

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

// Each parameter indexes its own distinct rows.
struct ParameterGrid {
    std::vector<int> rows;
    std::vector<std::string> labels;
};
std::vector<ParameterGrid> parameter_grids(const Model&, const std::vector<std::vector<std::string>>& predictors, bool natural);

std::string condition_label(const DataFrame&, const std::vector<std::string>& variables, int row);
std::vector<SummaryProfile> grouping_profiles(const Model&, std::vector<std::string> selected = {});

// Formula RHS: retained variables, optionally followed by | grouping variables.
// Population dispersion varies one new grouping unit after integrating the
// other groups. Without |, return every grouping. Population NULL queries retain
// distinct design rows; combined and random queries retain original rows.
SummaryPlan summary_plan(const Model&, const std::optional<std::string>& formula,
                         DrawSelection, bool observation_mapping = false);

} // namespace byom
