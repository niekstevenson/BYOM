#pragma once
#include "model.hpp"

namespace byom {

// Compiled designs and provider scratch are reused across bridge batches. Packed
// rows contain fixed coefficients, random effects, then covariance coordinates.
class BatchLikelihood {
public:
    BatchLikelihood(const Model& model, std::vector<Likelihood> providers, int cores);
    Vec evaluate(const Mat& packed);
    const Mat& factors(const Mat& packed);
    Cost cost;

private:
    struct Design {
        int offset;
        const Mat* matrix;
    };
    struct FactorPlan {
        std::vector<Design> designs;
    };
    struct Scratch {
        Mat predictors, input;
        Cost used;
    };
    const Model& model_;
    std::vector<Likelihood> providers_;
    std::vector<FactorPlan> plans_;
    std::vector<int> native_, serial_;
    std::vector<Scratch> scratch_;
    Mat values_;
    int cores_;

    void evaluate_chunk(const Mat& packed, int factor, int begin, int count,
                        int worker, bool native);
};

} // namespace byom
