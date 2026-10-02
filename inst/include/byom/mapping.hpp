#pragma once
#include "core.hpp"
#include <unordered_map>

namespace byom {

// Phase specifies WHEN an operation runs, not its mathematical type. A link
// for a trend's own parameter can therefore run within Premap, before the
// trend consumes it. Operations retain their declared order within a phase.
enum class MappingPhase { Premap, Map, Pretransform, Transform, Posttransform };
enum class Link { Identity, Exp, Probit, Logit };

// Affine scaling is applied after the link: offset + scale * link(value).
struct LinkTransform {
    Link link = Link::Identity;
    double offset = 0.0, scale = 1.0;
    void validate() const;
    double apply(double value) const;
};

struct MappingScratch {
    // Executor buffers may be compact. Custom stages use named inputs and matrices.
    std::vector<Mat> inputs, outputs;
    std::unordered_map<std::string, Mat> matrices;
    void reset() { matrices.clear(); }
};

using MappingFunction = std::function<void(const Mat&, Eigen::Ref<Mat>, MappingScratch&)>;

struct MappingOperation {
    std::string name;
    MappingPhase phase = MappingPhase::Map;
    std::vector<std::string> inputs, outputs;
    int rows = 0; // Zero permits any trial count; built-in designs fix this at setup.
    // The function receives only its named inputs (trial rows × channels).
    // Captures must be immutable prepared data. All mutable kernel state and
    // shared-output caches belong in scratch, which is reset per candidate.
    MappingFunction apply;
};

// A coefficient channel is replicated down trial rows. Premap operations may
// replace it by trial-specific coefficients before a design operation uses it.
// Explicit names distinguish coefficient channels from native parameter names.
class MappingPlan {
public:
    int rows = 0;
    std::vector<std::string> coefficient_names, data_names, output_names;
    Mat data;
    std::vector<MappingOperation> operations;

    // Recompile after editing declarations; providers capture prepared plans as const.
    void compile();
    void prepare(MappingScratch& scratch) const;
    // Rows guaranteed to have identical output values, for provider preparation.
    std::vector<std::vector<int>> output_groups(int column) const;
    // Prepared native providers guarantee dimensions; output is column-major.
    void evaluate_into(const Vec& coefficients, MappingScratch& scratch, double* output) const;
    Mat evaluate(const Vec& coefficients) const;
    std::vector<Mat> evaluate_batch(const Mat& coefficients) const;

private:
    struct Channel {
        enum class Source { Coefficient, Data, Operation };
        Source source;
        int column, operation = 0;
    };
    struct BoundOperation {
        std::vector<Channel> inputs;
        std::vector<int> representatives, row_index;
        MappingFunction apply;
    };
    std::vector<Channel> outputs_;
    std::vector<BoundOperation> bound_;
};

MappingOperation design_operation(std::string name,
                                  std::vector<std::string> coefficient_channels,
                                  std::string output_channel, Mat design);
MappingOperation link_operation(std::string name, MappingPhase phase,
                                std::string input_channel, std::string output_channel,
                                Link link, double offset = 0.0, double scale = 1.0);

} // namespace byom
