#pragma once
#include "model.hpp"
#include "moments.hpp"
#include "summary.hpp"

namespace byom {
enum class DrawScale { Coefficient, Linear, Natural };

// Each result is a coefficient block or one summary profile. Mapped vectors
// are cells x parameters; covariance coordinates follow that column-major order.
// Population moments condition on this joint fixed/covariance draw.
// Prepare invariant links and row indices once for all draws in a query.
class DrawQuery {
public:
    DrawQuery(const Model&, DrawSelection, DrawScale, SummaryPlan);
    const SummaryPlan& plan() const { return plan_; }
    // Draw vectors must be finite and have the model's coordinate dimensions.
    std::vector<Mat> evaluate(const Vec& fixed, const Vec& other) const;
private:
    const Model& model_;
    DrawSelection selection_;
    DrawScale scale_;
    SummaryPlan plan_;
    std::vector<LinkTransform> links_;
    std::vector<int> rows_;
    bool affine_;
};
} // namespace byom
