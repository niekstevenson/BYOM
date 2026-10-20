#include <byom/mapping.hpp>
#include <set>
#include <optional>
#include <cstdint>
#include <cstring>

namespace byom {
namespace {
uint64_t row_key(double value) {
    uint64_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
struct DesignOperation {
    std::shared_ptr<const Mat> design;
    void operator()(const Mat& inputs, Eigen::Ref<Mat> outputs, void*) const {
        outputs.setZero();
        for (int col = 0; col < design->cols(); ++col)
            for (int row = 0; row < design->rows(); ++row)
                if ((*design)(row, col) != 0.0)
                    outputs(row, 0) += (*design)(row, col) * inputs(row, col);
    }
};
struct LinkOperation {
    LinkTransform transform;
    void operator()(const Mat& inputs, Eigen::Ref<Mat> outputs, void*) const {
        for (int row = 0; row < inputs.rows(); ++row)
            outputs(row, 0) = transform.apply(inputs(row, 0));
    }
};
} // namespace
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
    if (rows < 1 || data.rows() != rows || data.cols() != static_cast<int>(data_names.size()))
        throw std::invalid_argument("mapping data dimensions are invalid");
    std::unordered_map<std::string, Channel> channels;
    auto declare = [&](const std::string& name, Channel channel) {
        if (name.empty() || channels.count(name)) throw std::invalid_argument("duplicate mapping input channel: " + name);
        channels.emplace(name, channel);
    };
    outputs_.clear(); bound_.clear();
    for (int j = 0; j < static_cast<int>(coefficient_names.size()); ++j)
        declare(coefficient_names[j], {Channel::Source::Coefficient, j});
    for (int j = 0; j < static_cast<int>(data_names.size()); ++j)
        declare(data_names[j], {Channel::Source::Data, j});
    std::vector<int> declarations(operations.size());
    std::iota(declarations.begin(), declarations.end(), 0);
    std::stable_sort(declarations.begin(), declarations.end(), [&](int a, int b) {
        return operations[a].phase < operations[b].phase;
    });
    std::unordered_map<std::string, std::vector<Channel>> producers;
    std::set<std::string> operation_names;
    for (int k : declarations) {
        const auto& operation = operations[k];
        if (operation.name.empty() || !operation_names.insert(operation.name).second || !operation.apply)
            throw std::invalid_argument("mapping operations need unique names and native functions");
        if (operation.rows && operation.rows != rows)
            throw std::invalid_argument("mapping design row count does not match trial rows");
        std::set<std::string> outputs;
        for (int j = 0; j < int(operation.outputs.size()); ++j) {
            const auto& name = operation.outputs[j];
            if (name.empty() || !outputs.insert(name).second)
                throw std::invalid_argument("invalid mapping output channel");
            producers[name].push_back({Channel::Source::Operation, j, k});
        }
        if (outputs.empty()) throw std::invalid_argument("mapping operation needs an output");
    }
    std::vector<int> position(operations.size());
    for (int i = 0; i < int(declarations.size()); ++i) position[declarations[i]] = i;
    std::vector<std::vector<Channel>> inputs(operations.size());
    for (int k : declarations) for (const auto& name : operations[k].inputs) {
        auto root = channels.find(name);
        auto found = producers.find(name);
        std::optional<Channel> source;
        if (root != channels.end()) source = root->second;
        if (found != producers.end()) {
            for (const auto& candidate : found->second)
                if (position[candidate.operation] < position[k]) source = candidate;
            // An auxiliary parameter's design/link may be needed before the
            // ordinary mapping stage. Its earliest producer is the dependency.
            if (!source) for (const auto& candidate : found->second)
                if (candidate.operation != k) { source = candidate; break; }
        }
        if (!source) throw std::invalid_argument("unavailable mapping input: " + name);
        inputs[k].push_back(*source);
    }
    std::vector<int> state(operations.size()), order, bound_index(operations.size());
    std::function<void(int)> visit = [&](int k) {
        if (state[k] == 2) return;
        if (state[k] == 1) throw std::invalid_argument("cyclic mapping dependency at " + operations[k].name);
        state[k] = 1;
        for (const auto& input : inputs[k])
            if (input.source == Channel::Source::Operation) visit(input.operation);
        state[k] = 2;
        bound_index[k] = order.size();
        order.push_back(k);
    };
    for (int k : declarations) visit(k);
    for (int k : order) {
        const auto& operation = operations[k];
        BoundOperation bound;
        bound.declaration = k;
        bound.inputs = inputs[k];
        for (auto& input : bound.inputs)
            if (input.source == Channel::Source::Operation) input.operation = bound_index[input.operation];
        bound.apply = operation.apply;
        bound.row_index.resize(rows);
        const auto* design = operation.apply.target<DesignOperation>();
        const auto* link = operation.apply.target<LinkOperation>();
        bound.refresh = design || link || operation.rowwise;
        bound.step = operation.step;
        if (design) {
            bound.step = [design = design->design](const Mat& in, Eigen::Ref<Mat> out, void*, int row) {
                out.setZero();
                for (int j = 0; j < design->cols(); ++j)
                    if ((*design)(row, j) != 0) out(0, 0) += (*design)(row, j) * in(0, j);
            };
        } else if (!bound.step && (link || operation.rowwise)) {
            bound.step = [apply = operation.apply](const Mat& in, Eigen::Ref<Mat> out, void* work, int) {
                apply(in, out, work);
            };
        }
        if (design && (design->design->rows() != rows ||
                       design->design->cols() != int(bound.inputs.size()) ||
                       operation.outputs.size() != 1))
            throw std::invalid_argument("mapping design dimensions do not match its channels");
        if (link && (bound.inputs.size() != 1 || operation.outputs.size() != 1))
            throw std::invalid_argument("mapping link needs one input and one output");
        if (design || link || operation.rowwise) {
            std::map<std::vector<uint64_t>, int> unique;
            for (int row = 0; row < rows; ++row) {
                std::vector<uint64_t> key;
                for (int j = 0; j < int(bound.inputs.size()); ++j) {
                    if (design) key.push_back(row_key((*design->design)(row, j)));
                    const auto& input = bound.inputs[j];
                    if (design && (*design->design)(row, j) == 0) key.push_back(0);
                    else if (input.source == Channel::Source::Coefficient) key.push_back(0);
                    else if (input.source == Channel::Source::Data)
                        key.push_back(row_key(data(row, input.column)));
                    else key.push_back(bound_[input.operation].row_index[row]);
                }
                auto entry = unique.emplace(std::move(key), int(unique.size()));
                if (entry.second) bound.representatives.push_back(row);
                bound.row_index[row] = entry.first->second;
            }
            if (design) {
                Mat compact(bound.representatives.size(), design->design->cols());
                for (int row = 0; row < compact.rows(); ++row)
                    compact.row(row) = design->design->row(bound.representatives[row]);
                bound.apply = DesignOperation{std::make_shared<const Mat>(std::move(compact))};
            }
        } else {
            bound.representatives.resize(rows);
            std::iota(bound.representatives.begin(), bound.representatives.end(), 0);
            bound.row_index = bound.representatives;
        }
        bound_.push_back(std::move(bound));
    }
    for (const auto& entry : producers) {
        auto source = entry.second.back();
        source.operation = bound_index[source.operation];
        channels[entry.first] = source;
    }
    std::set<std::string> outputs;
    for (const auto& name : output_names) {
        auto found = channels.find(name);
        if (found == channels.end() || !outputs.insert(name).second)
            throw std::invalid_argument("mapping final outputs must be unique available channels");
        outputs_.push_back(found->second);
    }
    if (outputs_.empty()) throw std::invalid_argument("mapping needs final outputs");
}

void MappingPlan::prepare(MappingScratch& scratch) const {
    if (bound_.size() != operations.size() || outputs_.empty())
        throw std::invalid_argument("mapping is uncompiled");
    scratch.inputs.resize(bound_.size());
    scratch.outputs.resize(bound_.size());
    scratch.workspace.resize(bound_.size());
    for (std::size_t k = 0; k < bound_.size(); ++k) {
        scratch.inputs[k].resize(bound_[k].representatives.size(), bound_[k].inputs.size());
        const auto& operation = operations[bound_[k].declaration];
        scratch.outputs[k].resize(bound_[k].representatives.size(), operation.outputs.size());
        scratch.workspace[k] = operation.prepare ? operation.prepare() : nullptr;
    }
}

void MappingPlan::prepare(MappingCursor& cursor) const {
    cursor.data = data;
    cursor.inputs.resize(bound_.size());
    cursor.outputs.resize(bound_.size());
    cursor.workspace.resize(bound_.size());
    for (std::size_t k = 0; k < bound_.size(); ++k) {
        if (!bound_[k].step) throw std::invalid_argument("mapping operation has no incremental implementation: " +
                                                       operations[bound_[k].declaration].name);
        const auto& operation = operations[bound_[k].declaration];
        cursor.inputs[k].resize(1, bound_[k].inputs.size());
        cursor.outputs[k].resize(rows, operation.outputs.size());
        cursor.workspace[k] = operation.prepare ? operation.prepare() : nullptr;
    }
    reset(cursor);
}

void MappingPlan::reset(MappingCursor& cursor) const {
    for (std::size_t k = 0; k < bound_.size(); ++k) {
        const auto& operation = operations[bound_[k].declaration];
        if (operation.reset) operation.reset(cursor.workspace[k].get());
    }
}

void MappingPlan::row_inputs(const Vec& coefficients, MappingCursor& cursor, int k, int row) const {
    const auto& inputs = bound_[k].inputs;
    for (int j = 0; j < int(inputs.size()); ++j) {
        const auto& input = inputs[j];
        cursor.inputs[k](0, j) = input.source == Channel::Source::Coefficient ? coefficients[input.column] :
            input.source == Channel::Source::Data ? cursor.data(row, input.column) :
            cursor.outputs[input.operation](row, input.column);
    }
}

void MappingPlan::evaluate_row(const Vec& coefficients, MappingCursor& cursor, int row,
                               Eigen::Ref<Mat> output) const {
    for (int k = 0; k < int(bound_.size()); ++k) {
        row_inputs(coefficients, cursor, k, row);
        bound_[k].step(cursor.inputs[k], cursor.outputs[k].middleRows(row, 1), cursor.workspace[k].get(), row);
    }
    for (int j = 0; j < int(outputs_.size()); ++j) {
        const auto& channel = outputs_[j];
        output(0, j) = channel.source == Channel::Source::Coefficient ? coefficients[channel.column] :
            channel.source == Channel::Source::Data ? cursor.data(row, channel.column) :
            cursor.outputs[channel.operation](row, channel.column);
    }
}

void MappingPlan::advance_row(const Vec& coefficients, MappingCursor& cursor, int row) const {
    for (int k = 0; k < int(bound_.size()); ++k) {
        const auto& operation = operations[bound_[k].declaration];
        row_inputs(coefficients, cursor, k, row);
        if (operation.advance) operation.advance(cursor.inputs[k], cursor.workspace[k].get(), row);
        else if (bound_[k].refresh)
            bound_[k].step(cursor.inputs[k], cursor.outputs[k].middleRows(row, 1), cursor.workspace[k].get(), row);
    }
}

std::vector<std::vector<int>> MappingPlan::output_groups(int column) const {
    const auto& channel = outputs_.at(column);
    std::map<uint64_t, int> groups;
    std::vector<std::vector<int>> result;
    for (int row = 0; row < rows; ++row) {
        uint64_t key = 0;
        if (channel.source == Channel::Source::Data) key = row_key(data(row, channel.column));
        else if (channel.source == Channel::Source::Operation)
            key = bound_[channel.operation].row_index[row];
        auto entry = groups.emplace(key, int(groups.size()));
        if (entry.second) result.emplace_back();
        result[entry.first->second].push_back(row);
    }
    return result;
}

void MappingPlan::evaluate_into(const Vec& coefficients, MappingScratch& scratch, double* output) const {
    auto copy_channel = [&](const Channel& channel, auto destination,
                            const std::vector<int>& representatives) {
        if (channel.source == Channel::Source::Coefficient) {
            destination.setConstant(coefficients[channel.column]);
        } else if (channel.source == Channel::Source::Data) {
            for (int r = 0; r < destination.rows(); ++r)
                destination[r] = data(representatives[r], channel.column);
        } else {
            const auto& index = bound_[channel.operation].row_index;
            const Mat& source = scratch.outputs[channel.operation];
            for (int r = 0; r < destination.rows(); ++r)
                destination[r] = source(index[representatives[r]], channel.column);
        }
    };
    for (std::size_t k = 0; k < operations.size(); ++k) {
        const auto& bound = bound_[k];
        Mat& inputs = scratch.inputs[k];
        for (int j = 0; j < static_cast<int>(bound.inputs.size()); ++j)
            copy_channel(bound.inputs[j], inputs.col(j), bound.representatives);
        bound.apply(inputs, scratch.outputs[k], scratch.workspace[k].get());
    }
    Eigen::Map<Mat> result(output, rows, outputs_.size());
    for (int j = 0; j < static_cast<int>(outputs_.size()); ++j) {
        const auto& channel = outputs_[j];
        if (channel.source == Channel::Source::Coefficient)
            result.col(j).setConstant(coefficients[channel.column]);
        else if (channel.source == Channel::Source::Data)
            result.col(j) = data.col(channel.column);
        else {
            const auto& index = bound_[channel.operation].row_index;
            const Mat& source = scratch.outputs[channel.operation];
            if (source.rows() == 1) result.col(j).setConstant(source(0, channel.column));
            else for (int r = 0; r < rows; ++r)
                    result(r, j) = source(index[r], channel.column);
        }
    }
}

Mat MappingPlan::evaluate(const Vec& coefficients) const {
    MappingScratch scratch;
    prepare(scratch);
    Mat result(rows, outputs_.size());
    evaluate_into(coefficients, scratch, result.data());
    return result;
}
std::vector<Mat> MappingPlan::evaluate_batch(const Mat& coefficients) const {
    MappingScratch scratch;
    prepare(scratch);
    std::vector<Mat> result;
    result.reserve(coefficients.rows());
    Vec candidate(coefficients.cols());
    for (int row = 0; row < coefficients.rows(); ++row) {
        candidate = coefficients.row(row).transpose();
        result.emplace_back(rows, outputs_.size());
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
    operation.apply = DesignOperation{std::make_shared<const Mat>(std::move(design))};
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
    operation.apply = LinkOperation{transform};
    return operation;
}
} // namespace byom
