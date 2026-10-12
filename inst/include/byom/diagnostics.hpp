#pragma once
#include "core.hpp"
namespace byom {
// Each element is one draw, with chains in rows and features in columns.
Vec rank_rhat(const std::vector<Mat> &trace);
Vec bulk_ess(const std::vector<Mat> &trace);
// ESS for the mean of an unranked quantity, with chains in rows.
double mean_ess(const Mat& chains);
} // namespace byom
