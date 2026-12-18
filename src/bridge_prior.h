#pragma once
#include <byom/model.hpp>

namespace byom::bridge_detail {
// Normalized joint density on [fixed, effects, packed covariance]. The compiled
// model owns the layout; Huang--Wand auxiliary scales are integrated out.
class PreparedPrior {
    const Model &model_;
    std::vector<Mat> fixed_whiteners_;
    std::vector<Vec> log_inverse_scales_;
    Vec covariance_constants_, log_degrees_;
    double gaussian_constant_;
public:
    explicit PreparedPrior(const Model &model);
    Vec evaluate(const Mat &packed, int cores = 1) const;
};

// Integrate each Huang--Wand covariance out after adjoining its conditional
// inverse-gamma auxiliaries. Rows are [fixed, effects, log auxiliaries].
class CollapsedPrior {
    const Model& model_;
    std::vector<Mat> fixed_whiteners_;
    std::vector<Vec> inverse_scale_squares_;
    std::vector<int> offsets_;
    Vec constants_;
    double fixed_constant_;
    int dimension_;
public:
    explicit CollapsedPrior(const Model&);
    int dimension() const { return dimension_; }
    Mat augment(const Mat& packed, uint64_t seed) const;
    Vec evaluate(const Mat&, int cores = 1) const;
};
} // namespace byom::bridge_detail
