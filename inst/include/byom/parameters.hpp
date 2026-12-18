#pragma once
#include "model.hpp"
#include "moments.hpp"
#include "summary.hpp"

namespace byom {
enum class DrawScale { Coefficient, Linear, Natural };

// A reported quantity is a weighted sum of linked parameter values. Source
// designs have independent rows, but share the same coefficient coordinates.
struct ReportPlan {
    struct Row { const Model* design; int index, source; const Mat* mapped = nullptr; };
    struct Input { int row, parameter; double weight; };
    struct Profile {
        std::string name;
        std::vector<int> terms;
        std::vector<int> offsets{0};
        std::vector<Input> inputs;
        int size() const { return int(offsets.size()) - 1; }
    };
    std::vector<Row> rows;
    std::vector<Profile> profiles;
    int columns = 1;
    void append(const Model&, int source, int profile, const SummaryCell&, int parameter,
                const Mat& transform, std::vector<int>& slots);
};

class DrawQuery {
public:
    struct Coefficients {
        std::string name;
        std::vector<std::string> levels, columns;
        std::vector<std::pair<int, int>> effects;
    };
    DrawQuery(const Model&, DrawSelection, DrawScale, SummaryPlan);
    DrawQuery(const Model&, DrawSelection, DrawScale, ReportPlan);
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
        Vec scales;
    };
    const Model& model_;
    DrawSelection selection_;
    DrawScale scale_;
    ReportPlan plan_;
    std::vector<Coefficients> coefficients_;
    LinkTransform identity_;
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
