#pragma once
#include "core.hpp"
#include <unordered_map>
#include <memory>

namespace byom {

// Phases order parameter versions; dependencies determine execution order.
// Auxiliary designs and links can execute before their usual phase when needed.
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
    std::vector<Mat> inputs, outputs;
    std::vector<std::shared_ptr<void>> workspace;
};

using MappingFunction = std::function<void(const Mat&, Eigen::Ref<Mat>, void*)>;
using MappingStep = std::function<void(const Mat&, Eigen::Ref<Mat>, void*, int)>;

struct MappingCursor {
    std::vector<Mat> inputs, outputs;
    std::vector<std::shared_ptr<void>> workspace;
    Mat data;
};

struct MappingOperation {
    std::string name;
    MappingPhase phase = MappingPhase::Map;
    std::vector<std::string> inputs, outputs;
    int rows = 0; // Zero permits any trial count; built-in designs fix this at setup.
    // Row-wise operations depend only on the supplied input values. Ordered
    // operations retain all rows. Mutable state is private to each workspace.
    bool rowwise = false;
    std::function<std::shared_ptr<void>()> prepare;
    MappingFunction apply;
    // Ordered operations expose a prediction and an optional state update.
    // Row-wise operations use apply automatically. Row indices are original.
    MappingStep step;
    std::function<void(const Mat&, void*, int)> advance;
    std::function<void(void*)> reset;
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
    void prepare(MappingCursor& cursor) const;
    // Reset operation state between replicates. The caller owns cursor.data.
    void reset(MappingCursor& cursor) const;
    // Predict rows of an observation, write its feedback into cursor.data, then
    // advance those rows in the same order. All buffers are prepared once.
    void evaluate_row(const Vec& coefficients, MappingCursor& cursor, int row,
                      Eigen::Ref<Mat> output) const;
    void advance_row(const Vec& coefficients, MappingCursor& cursor, int row) const;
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
        MappingStep step;
        bool refresh;
        int declaration;
    };
    std::vector<Channel> outputs_;
    std::vector<BoundOperation> bound_;
    void row_inputs(const Vec&, MappingCursor&, int operation, int row) const;
};

// A provider prepares one plan per individual on the original observation rows.
// Each plan returns linear channels followed by natural channels. Inputs are
// sampled coefficients followed by constants; groups index coefficient_draws().
struct ObservationMapping {
    std::vector<MappingPlan> plans;
    std::vector<std::vector<int>> rows;
    std::vector<int> groups;
    Vec coefficients;
};

MappingOperation design_operation(std::string name,
                                  std::vector<std::string> coefficient_channels,
                                  std::string output_channel, Mat design);
MappingOperation link_operation(std::string name, MappingPhase phase,
                                std::string input_channel, std::string output_channel,
                                Link link, double offset = 0.0, double scale = 1.0);

} // namespace byom
