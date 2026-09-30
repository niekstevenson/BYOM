#include <byom/mapping.hpp>
#include <set>

namespace byom {
void LinkTransform::validate() const {
    if (!std::isfinite(offset) || !std::isfinite(scale))
        throw std::invalid_argument("invalid affine link parameters");
    switch (link) {
        case Link::Identity: case Link::Exp: case Link::Probit: case Link::Logit: return;
    }
    throw std::invalid_argument("unknown link");
}

double LinkTransform::apply(double value) const {
    if (scale == 0) return offset;
    switch (link) {
        case Link::Identity: break;
        case Link::Exp: value = std::exp(value); break;
        case Link::Probit: value = 0.5 * std::erfc(-value / std::sqrt(2.0)); break;
        case Link::Logit: value = logistic(value); break;
    }
    return offset + scale * value;
}

void MappingPlan::compile() {
    if (rows < 1 || data.rows() != rows || data.cols() != static_cast<int>(data_names.size())
        || !data.allFinite()) throw std::invalid_argument("mapping data dimensions or values are invalid");
    std::unordered_map<std::string, int> channels;
    auto declare = [&](const std::string& name) {
        if (name.empty() || channels.count(name)) throw std::invalid_argument("duplicate mapping input channel: " + name);
        int index = channels.size(); channels[name] = index; return index;
    };
    coefficient_indices_.clear(); data_indices_.clear(); output_indices_.clear(); bound_.clear();
    for (const auto& name : coefficient_names) coefficient_indices_.push_back(declare(name));
    for (const auto& name : data_names) data_indices_.push_back(declare(name));
    MappingPhase phase = MappingPhase::Premap;
    std::set<std::string> operation_names;
    for (const auto& operation : operations) {
        if (operation.name.empty() || !operation_names.insert(operation.name).second || !operation.apply)
            throw std::invalid_argument("mapping operations need unique names and native functions");
        if (operation.rows && operation.rows != rows)
            throw std::invalid_argument("mapping design row count does not match trial rows");
        if (operation.phase < phase) throw std::invalid_argument("mapping operation phases are out of order");
        phase = operation.phase;
        BoundOperation bound;
        for (const auto& name : operation.inputs) {
            auto found = channels.find(name);
            if (found == channels.end()) throw std::invalid_argument("mapping input is not available at this stage: " + name);
            bound.inputs.push_back(found->second);
        }
        std::set<std::string> outputs;
        for (const auto& name : operation.outputs) {
            if (name.empty() || !outputs.insert(name).second) throw std::invalid_argument("invalid mapping output channel");
            auto found = channels.find(name);
            bound.outputs.push_back(found == channels.end() ? declare(name) : found->second);
        }
        if (bound.outputs.empty()) throw std::invalid_argument("mapping operation needs an output");
        bound_.push_back(std::move(bound));
    }
    std::set<std::string> outputs;
    for (const auto& name : output_names) {
        auto found = channels.find(name);
        if (found == channels.end() || !outputs.insert(name).second)
            throw std::invalid_argument("mapping final outputs must be unique available channels");
        output_indices_.push_back(found->second);
    }
    if (output_indices_.empty()) throw std::invalid_argument("mapping needs final outputs");
    channel_count_ = channels.size();
}

void MappingPlan::prepare(MappingScratch& scratch) const {
    if (bound_.size() != operations.size() || channel_count_ < 1)
        throw std::invalid_argument("mapping is uncompiled");
    scratch.channels.resize(rows, channel_count_);
    scratch.inputs.resize(bound_.size());
    scratch.outputs.resize(bound_.size());
    for (std::size_t k = 0; k < bound_.size(); ++k) {
        scratch.inputs[k].resize(rows, bound_[k].inputs.size());
        scratch.outputs[k].resize(rows, bound_[k].outputs.size());
    }
}

void MappingPlan::evaluate_into(const Vec& coefficients, MappingScratch& scratch, double* output) const {
    scratch.reset();
    Mat& channels = scratch.channels;
    for (int j = 0; j < static_cast<int>(coefficient_indices_.size()); ++j)
        channels.col(coefficient_indices_[j]).setConstant(coefficients[j]);
    for (int j = 0; j < static_cast<int>(data_indices_.size()); ++j)
        channels.col(data_indices_[j]) = data.col(j);
    for (std::size_t k = 0; k < operations.size(); ++k) {
        const auto& bound = bound_[k];
        Mat& inputs = scratch.inputs[k];
        Mat& outputs = scratch.outputs[k];
        for (int j = 0; j < static_cast<int>(bound.inputs.size()); ++j)
            inputs.col(j) = channels.col(bound.inputs[j]);
        operations[k].apply(inputs, outputs, scratch);
        for (int j = 0; j < static_cast<int>(bound.outputs.size()); ++j)
            channels.col(bound.outputs[j]) = outputs.col(j);
    }
    Eigen::Map<Mat> result(output, rows, output_indices_.size());
    for (int j = 0; j < static_cast<int>(output_indices_.size()); ++j) result.col(j) = channels.col(output_indices_[j]);
}

Mat MappingPlan::evaluate(const Vec& coefficients) const {
    if (coefficients.size() != static_cast<int>(coefficient_names.size()))
        throw std::invalid_argument("mapping coefficients have wrong dimensions");
    MappingScratch scratch;
    prepare(scratch);
    Mat result(rows, output_indices_.size());
    evaluate_into(coefficients, scratch, result.data());
    return result;
}
std::vector<Mat> MappingPlan::evaluate_batch(const Mat& coefficients) const {
    if (coefficients.cols() != static_cast<int>(coefficient_names.size()))
        throw std::invalid_argument("mapping coefficients have wrong dimensions");
    MappingScratch scratch;
    prepare(scratch);
    std::vector<Mat> result;
    result.reserve(coefficients.rows());
    Vec candidate(coefficients.cols());
    for (int row = 0; row < coefficients.rows(); ++row) {
        candidate = coefficients.row(row).transpose();
        result.emplace_back(rows, output_indices_.size());
        evaluate_into(candidate, scratch, result.back().data());
    }
    return result;
}

MappingOperation design_operation(std::string name,
                                  std::vector<std::string> coefficient_channels,
                                  std::string output_channel, Mat design) {
    if (design.cols() != static_cast<int>(coefficient_channels.size()) || !design.allFinite())
        throw std::invalid_argument("mapping design does not match coefficient channels");
    MappingOperation operation;
    operation.name = std::move(name);
    operation.phase = MappingPhase::Map;
    operation.rows = design.rows();
    operation.inputs = std::move(coefficient_channels);
    operation.outputs = {std::move(output_channel)};
    operation.apply = [design = std::move(design)](const Mat& inputs, Eigen::Ref<Mat> outputs, MappingScratch&) {
        outputs.setZero();
        // Skip exact zeros so an inactive coefficient with an infinite link
        // does not introduce a spurious 0 * infinity into another parameter.
        for (int row = 0; row < design.rows(); ++row)
            for (int col = 0; col < design.cols(); ++col)
                if (design(row, col) != 0.0) outputs(row, 0) += design(row, col) * inputs(row, col);
    };
    return operation;
}

MappingOperation link_operation(std::string name, MappingPhase phase,
                                std::string input_channel, std::string output_channel,
                                Link link, double offset, double scale) {
    LinkTransform transform{link, offset, scale};
    transform.validate();
    MappingOperation operation;
    operation.name = std::move(name);
    operation.phase = phase;
    operation.inputs = {std::move(input_channel)};
    operation.outputs = {std::move(output_channel)};
    operation.apply = [transform](const Mat& inputs, Eigen::Ref<Mat> outputs, MappingScratch&) {
        for (int row = 0; row < inputs.rows(); ++row)
            outputs(row, 0) = transform.apply(inputs(row, 0));
    };
    return operation;
}
} // namespace byom
