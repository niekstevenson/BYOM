#pragma once
#include "core.hpp"
#include <map>

namespace byom {

struct DataColumn {
    bool categorical = false;
    Vec numeric;
    std::vector<std::string> values;
    // Empty levels means first-observed ordering. Declared factor levels keep
    // their order, including levels absent from this data set.
    std::vector<std::string> levels;
    std::vector<bool> missing;
    Mat contrasts; // Optional levels × contrast columns, used with an intercept.
    std::vector<std::string> contrast_names;
};

struct DataFrame {
    int rows = 0;
    std::map<std::string, DataColumn> columns;
};

} // namespace byom
