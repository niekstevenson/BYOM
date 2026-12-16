#pragma once
#include "core.hpp"
namespace byom {
struct Model;
// Each element is one draw, with chains in rows and features in columns.
// Compute requested ESS values from the same ordinary and folded ranks.
Vec rank_rhat(const std::vector<Mat>& trace, int cores = 1, Vec* bulk = nullptr, Vec* folded = nullptr);
// Retained draws require movement within each split chain.
void sampling_diagnostics(const std::vector<Mat>& trace, int cores, Vec* rhats, Vec* bulk);
void covariance_diagnostics(const Model&, const std::vector<Mat>& coordinates, int cores, Vec* rhats, Vec* bulk);
Vec bulk_ess(const std::vector<Mat> &trace, int cores = 1);
// ESS for the mean of an unranked quantity, with chains in rows.
double mean_ess(const Mat& chains);
} // namespace byom
