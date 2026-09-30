#pragma once
#include "core.hpp"
namespace byom {
// Each element is one draw, with chains in rows and features in columns.
Vec rank_rhat(const std::vector<Mat> &trace);
Vec bulk_ess(const std::vector<Mat> &trace);
} // namespace byom
