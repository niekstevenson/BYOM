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
    struct Coefficients {
        std::string name;
        std::vector<std::string> levels, columns;
        std::vector<std::pair<int, int>> effects;
    };
    DrawQuery(const Model&, DrawSelection, DrawScale, SummaryPlan);
    const SummaryPlan& plan() const { return plan_; }
    const std::vector<Coefficients>& coefficients() const { return coefficients_; }
    bool needs_fixed() const;
    bool needs_covariance() const;
    // Each call overwrites this query's previous result.
    const std::vector<Mat>& evaluate(const Vec& fixed, const Vec& other) &;
    std::vector<Mat> evaluate(const Vec& fixed, const Vec& other) && {
        evaluate(fixed, other);
        return std::move(result_);
    }
private:
    struct Row {
        Vec mean, variance;
        std::vector<Mat> projected;
        std::vector<SignedLogValue> moments;
    };
    struct Profile {
        std::vector<std::vector<Vec>> loadings;
        std::vector<SignedLogValue> variances;
    };
    const Model& model_;
    DrawSelection selection_;
    DrawScale scale_;
    SummaryPlan plan_;
    std::vector<Coefficients> coefficients_;
    std::vector<LinkTransform> links_;
    std::vector<int> rows_;
    bool affine_;
    std::vector<Row> cache_;
    std::vector<Profile> profiles_;
    std::vector<Mat> factors_, result_;
    std::vector<std::vector<Mat>> covariance_scratch_;
    std::vector<SignedLogValue> terms_;
    Vec packed_;
    void coefficient_values(const Vec& fixed, const Vec& other);
};
} // namespace byom
