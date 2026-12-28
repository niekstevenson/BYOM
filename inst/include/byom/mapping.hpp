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
    bool identity() const { return link == Link::Identity && scale == 1 && offset == 0; }
    double apply(double x) const {
        if (scale == 0) return offset;
        switch (link) {
            case Link::Identity: break;
            case Link::Exp: x = std::exp(x); break;
            case Link::Probit: x = 0.5 * std::erfc(-x / std::sqrt(2.0)); break;
            case Link::Logit: x = logistic(x); break;
        }
        return offset + scale * x;
    }
    double derivative(double x) const {
        if (scale == 0) return 0;
        switch (link) {
            case Link::Identity: return scale;
            case Link::Exp: return scale * std::exp(x);
            case Link::Probit: return scale * 0.3989422804014327 * std::exp(-0.5*x*x);
            case Link::Logit: return scale * logistic(x) * logistic(-x);
        }
        return 0;
    }
};

// Scalar expressions use slots resolved once when the formula is prepared.
struct Expression {
    struct Node {
        enum Op { Input, Constant, Add, Subtract, Multiply, Divide, Power,
                  Exp, Log, Sqrt, Abs, Probit, Logit, Tanh, Log1p, Expm1,
                  Missing, Finite, Not, Min, Max, Eq, Ne, Lt, Le, Gt, Ge, And, Or, If };
        Op op;
        int left = 0, right = 0, other = 0;
        double value = 0;
    };
    std::vector<Node> nodes;

    template<class Read> double evaluate(const Read& read, int k) const {
        const auto& n = nodes[k];
        if (n.op == Node::Input) return read(n.left);
        if (n.op == Node::Constant) return n.value;
        double x = evaluate(read, n.left);
        switch (n.op) {
            case Node::Add: return x + evaluate(read, n.right);
            case Node::Subtract: return x - evaluate(read, n.right);
            case Node::Multiply: return x * evaluate(read, n.right);
            case Node::Divide: return x / evaluate(read, n.right);
            case Node::Power: return std::pow(x, evaluate(read, n.right));
            case Node::Exp: return std::exp(x);
            case Node::Log: return std::log(x);
            case Node::Sqrt: return std::sqrt(x);
            case Node::Abs: return std::abs(x);
            case Node::Probit: return 0.5 * std::erfc(-x / std::sqrt(2.0));
            case Node::Logit: return logistic(x);
            case Node::Tanh: return std::tanh(x);
            case Node::Log1p: return std::log1p(x);
            case Node::Expm1: return std::expm1(x);
            case Node::Missing: return std::isnan(x);
            case Node::Finite: return std::isfinite(x);
            case Node::Not: return std::isnan(x) ? x : double(!x);
            case Node::If: return std::isnan(x) ? x : evaluate(read, x ? n.right : n.other);
            default: break;
        }
        double y = evaluate(read, n.right);
        if (n.op == Node::And && (!x || !y)) return 0;
        if (n.op == Node::Or && ((!std::isnan(x) && x) || (!std::isnan(y) && y))) return 1;
        if (std::isnan(x) || std::isnan(y)) return x + y;
        switch (n.op) {
            case Node::Min: return std::min(x, y);
            case Node::Max: return std::max(x, y);
            case Node::Eq: return x == y;
            case Node::Ne: return x != y;
            case Node::Lt: return x < y;
            case Node::Le: return x <= y;
            case Node::Gt: return x > y;
            case Node::Ge: return x >= y;
            case Node::And: return 1;
            case Node::Or: return 0;
            default: throw std::logic_error("Unknown expression operator");
        }
    }
};

struct DerivedParameter {
    int target;
    bool natural;
    std::vector<int> sources;
    Expression expression;
};

struct MappingScratch {
    bool linear_outputs = false;
    std::shared_ptr<ProposalBatch> proposal;
    std::vector<Mat> inputs, outputs, adjoints;
    Vec partial;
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
    // A provider can vary a row-wise operation's workspace between evaluations.
    // Reverse receives the forward inputs and output adjoints, then writes input adjoints.
    bool varying = false;
    // Equal inputs give equal outputs within one evaluation, even when the workspace changes.
    bool compact_varying = false;
    // For a fixed state the output is affine in the standardized signal.
    bool affine_signal = false;
    std::function<void(const Mat&, const Mat&, Eigen::Ref<Mat>, void*)> reverse;
};

// Each output is a linear combination of linked parameters on the same row.
// Skip structural zeros, including when an unrelated channel is infinite.
struct ParameterTransform {
    std::vector<std::vector<std::pair<int, double>>> rows;

    explicit ParameterTransform(const Mat& weights) : rows(weights.rows()) {
        if (weights.rows() != weights.cols() || !weights.allFinite())
            throw std::invalid_argument("post-transform weights must be finite and square");
        for (int i = 0; i < weights.rows(); ++i)
            for (int j = 0; j < weights.cols(); ++j)
                if (weights(i, j) != 0) rows[i].emplace_back(j, weights(i, j));
    }

    void operator()(const Mat& input, Eigen::Ref<Mat> output, void* = nullptr) const {
        output.setZero();
        for (int i = 0; i < int(rows.size()); ++i)
            for (auto [j, weight] : rows[i]) output.col(i) += weight * input.col(j);
    }
};

inline MappingOperation post_transform_operation(const std::vector<std::string>& names,
                                                 const Mat& weights) {
    if (int(names.size()) != weights.rows())
        throw std::invalid_argument("post-transform needs one name per parameter");
    MappingOperation op;
    op.name = "post-transform";
    op.phase = MappingPhase::Posttransform;
    op.inputs = op.outputs = names;
    op.rowwise = true;
    op.apply = ParameterTransform(weights);
    return op;
}

// A coefficient channel is replicated down trial rows. Premap operations may
// replace it by trial-specific coefficients before a design operation uses it.
// Explicit names distinguish coefficient channels from native parameter names.
class MappingPlan {
public:
    int rows = 0;
    std::vector<std::string> coefficient_names, data_names, output_names;
    Mat data;
    std::vector<MappingOperation> operations;

    // Keep the full history for state updates and emit only these rows (zero based).
    // Empty selects all rows. Incremental simulation always visits every row.
    std::vector<int> output_rows;
    int output_count() const { return output_rows.empty() ? rows : int(output_rows.size()); }

    // Recompile after editing declarations; providers capture prepared plans as const.
    void compile();
    // Evaluate an operation on the full history and expose selected rows to
    // smaller plans. Insert the returned operation before coefficient links.
    using SharedRows = std::function<MappingOperation(std::vector<int>)>;
    SharedRows share(const std::string& operation, const std::vector<int>& varying) const;
    bool shared_history() const;
    void prepare(MappingScratch& scratch) const;
    void prepare(MappingCursor& cursor) const;
    // Reset operation state between replicates. The caller owns cursor.data.
    void reset(MappingCursor& cursor) const;
    // Predict rows of an observation, write its feedback into cursor.data, then
    // advance those rows in the same order. All buffers are prepared once.
    void evaluate_row(const Vec& coefficients, MappingCursor& cursor, int row,
                      Eigen::Ref<Mat> output) const;
    void advance_row(const Vec& coefficients, MappingCursor& cursor, int row) const;
    // Read the current mapped values without stepping the state again.
    void read_row(const Vec& coefficients, const MappingCursor& cursor, int row,
                  Eigen::Ref<Mat> output) const {
        for (int j = 0; j < int(outputs_.size()); ++j) {
            const auto& channel = outputs_[j];
            output(0, j) = channel.source == Channel::Source::Coefficient ? coefficients[channel.column] :
                channel.source == Channel::Source::Data ? cursor.data(row, channel.column) :
                cursor.outputs[channel.operation](row, channel.column);
        }
    }
    // Rows guaranteed to have identical output values, for provider preparation.
    std::vector<std::vector<int>> output_groups(int column) const;
    // Prepared native providers guarantee dimensions; output is column-major.
    void evaluate_into(const Vec& coefficients, MappingScratch& scratch, double* output) const;
    // Reuse the previous evaluation at unchanged coefficients. Only descendants
    // of varying operations are recomputed, into the same output buffer.
    void refresh(const Vec& coefficients, MappingScratch& scratch, double* output) const;
    const std::vector<int>& operation_rows(int index) const { return bound_[index].row_index; }
    int operation_index(const std::string& name) const {
        for (int i = 0; i < int(bound_.size()); ++i)
            if (operations[bound_[i].declaration].name == name) return i;
        throw std::invalid_argument("Unknown mapping operation: " + name);
    }
    // Terminal links that can be evaluated outside the mapping for quadrature.
    const auto& signal_links() const { return signal_links_; }
    // Rows of linear constraints sufficient to preserve every downstream output.
    Mat input_design(int inputs) const;
    bool differentiable() const;
    void pullback(MappingScratch& scratch, const double* seed, Vec& gradient) const;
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
        bool refresh, varying, terminal = false;
        int declaration;
    };
    std::vector<std::pair<int, LinkTransform>> signal_links_;
    std::vector<int> varying_ops_, varying_outputs_;
    template<bool Refresh> void run(const Vec&, MappingScratch&, double*) const;
    std::vector<Channel> outputs_;
    std::vector<BoundOperation> bound_;
    void row_inputs(const Vec&, MappingCursor&, int operation, int row) const;
};

// Numeric predictors supplied at evaluation time multiply the coefficient
// after any premap update. Keep the fixed part of its design column intact.
inline void multiply_design_column(MappingPlan& plan, const std::string& coefficient,
                                   const std::vector<std::string>& predictors) {
    const auto source = "coefficient:" + coefficient;
    MappingOperation product;
    product.name = "product:" + coefficient;
    product.inputs = {source};
    for (const auto& name : predictors) product.inputs.push_back("data:" + name);
    product.outputs = {product.name};
    product.rowwise = true;
    product.affine_signal = true;
    product.apply = [](const Mat& in, Eigen::Ref<Mat> out, void*) {
        out.col(0) = in.rowwise().prod();
    };
    product.reverse = [](const Mat& in, const Mat& adj, Eigen::Ref<Mat> out, void*) {
        // Avoid division by zero for predictors or coefficients equal to zero.
        for (int j = 0; j < in.cols(); ++j) {
            out.col(j) = adj.col(0);
            for (int k = 0; k < in.cols(); ++k)
                if (k != j) out.col(j).array() *= in.col(k).array();
        }
    };
    for (auto& op : plan.operations)
        if (op.name.compare(0, 7, "design:") == 0)
            std::replace(op.inputs.begin(), op.inputs.end(), source, product.name);
    plan.operations.push_back(std::move(product));
}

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
