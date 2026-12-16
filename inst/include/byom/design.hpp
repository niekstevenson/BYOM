#pragma once
#include "model.hpp"
#include <utility>

namespace byom {

struct DesignSpec {
    bool intercept = true;
    std::vector<std::vector<std::string>> terms;
};

struct DesignMatrix {
    Mat values;
    std::vector<std::string> names;
};

struct GroupingIndex {
    std::vector<std::string> names;
    IVec values;
    std::vector<bool> active;
};
GroupingIndex grouping_index(const DataFrame&, const std::vector<std::string>& variables);

// Supported grammar: additive terms, :, *, 0/-1; random terms in formulas
// additionally use (design | group), ||, grouping :, and / nesting.
DesignSpec parse_design(const std::string &expression);
// Read fixed terms for an existing matrix without constructing a second design.
std::pair<std::string, std::vector<std::string>>
reporting_terms(const std::string &key, const std::string &formula);
DesignMatrix build_design(const DesignSpec &spec, const DataFrame &data,
                          const std::vector<bool> &active = {});
DesignMatrix build_design(const std::string &expression, const DataFrame &data);

// RHS of a one-sided reporting formula: 1, A, A * B, or A + B. Variables
// must occur in the model's retained data; no transformations or random terms.
std::vector<std::string> parse_query_variables(const std::string &rhs, const DataFrame &data);

struct FormulaOptions {
    double fixed_prior_mean = 0.0, fixed_prior_scale = 10.0;
    double huang_wand_df = 2.0, huang_wand_scale = 1.0;
};

// Empty mapping keys require an explicit response on the formula LHS.
Model compile_formula(const std::vector<std::pair<std::string, std::string>> &formulas,
                      const DataFrame &data, std::vector<Factor> factors,
                      const FormulaOptions &options = {},
                      std::vector<std::vector<std::string>> *fixed_terms = nullptr);

} // namespace byom
