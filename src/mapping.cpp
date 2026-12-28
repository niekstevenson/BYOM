#include <byom/mapping.hpp>
#include <set>
#include <mutex>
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

void MappingPlan::compile() {
    if (rows < 1 || data.rows() != rows || data.cols() != static_cast<int>(data_names.size()))
        throw std::invalid_argument("mapping data dimensions are invalid");
    for (int row : output_rows)
        if (row < 0 || row >= rows) throw std::invalid_argument("invalid mapping output row");
    std::unordered_map<std::string, Channel> channels;
    auto declare = [&](const std::string& name, Channel channel) {
        if (name.empty() || channels.count(name)) throw std::invalid_argument("duplicate mapping input channel: " + name);
        channels.emplace(name, channel);
    };
    outputs_.clear(); bound_.clear();
    varying_ops_.clear(); varying_outputs_.clear();
    signal_links_.clear();
    bool affine = true;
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
        bound.varying = operation.varying;
        for (const auto& input : bound.inputs)
            if (input.source == Channel::Source::Operation && bound_[input.operation].varying)
                bound.varying = true;
        if (bound.varying) {
            if (!bound.refresh)
                throw std::invalid_argument("A varying predictor cannot feed an ordered operation: " + operation.name);
            // A terminal link can be applied after interpolation. A nonlinear
            // intermediate result or a custom operation needs the full mapping.
            bound.terminal = link != nullptr;
            if (!design && !link && !operation.affine_signal) affine = false;
            for (const auto& input : bound.inputs)
                if (input.source == Channel::Source::Operation && bound_[input.operation].terminal)
                    affine = false;
            varying_ops_.push_back(bound_.size());
        }
        if (bound.refresh && (!operation.varying || operation.compact_varying)) {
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
        if (found->second.source == Channel::Source::Operation && bound_[found->second.operation].varying)
            varying_outputs_.push_back(outputs_.size());
        outputs_.push_back(found->second);
    }
    if (affine) for (int j : varying_outputs_) {
        const auto& b = bound_[outputs_[j].operation];
        const auto* link = b.apply.target<LinkOperation>();
        signal_links_.emplace_back(j, link ? link->transform : LinkTransform{});
    }
    if (outputs_.empty()) throw std::invalid_argument("mapping needs final outputs");
}

namespace {
// A sequence spans multiple likelihood factors. Keep its current output and
// the candidates in one proposal batch. The next call supplies the accepted
// inputs, so accepting a proposal only swaps buffers.
struct SharedHistory {
    struct Entry {
        Vec key;
        Mat values;
        bool matches(const Mat& inputs) const {
            if (!values.size()) return false;
            for (int j = 0; j < inputs.cols(); ++j)
                if (row_key(key[j]) != row_key(inputs(0, j))) return false;
            return true;
        }
    };
    struct Slot { Entry current; std::vector<Entry> proposed; };
    MappingPlan plan;
    MappingScratch scratch;
    std::vector<int> columns;
    std::vector<std::vector<Slot>> groups;
    Entry standalone;
    std::mutex mutex;

    const Mat& evaluate(Entry& entry, const Mat& inputs) {
        if (entry.matches(inputs)) return entry.values;
        entry.key = inputs.row(0).transpose();
        entry.values.resize(plan.rows, plan.output_names.size());
        try {
            plan.evaluate_into(entry.key, scratch, entry.values.data());
        } catch (...) {
            entry.values.resize(0, 0);
            throw;
        }
        return entry.values;
    }

    const Mat& lookup(const Mat& inputs, const ProposalBatch& batch) {
        if (!batch.current) return evaluate(standalone, inputs);
        const int candidate = batch.candidate();
        const int chain = candidate / batch.copies, copy = candidate % batch.copies;
        if (batch.group >= int(groups.size())) groups.resize(batch.group + 1);
        auto& slots = groups[batch.group];
        slots.resize(batch.current->rows());
        auto& slot = slots[chain];
        if (slot.current.matches(inputs)) return slot.current.values;
        if (copy < int(slot.proposed.size()) && slot.proposed[copy].matches(inputs))
            return slot.proposed[copy].values;

        // Only the sampled columns can change. Constants follow them.
        auto accepted = [&](auto read) {
            for (int j = 0; j < int(columns.size()); ++j) {
                const int col = columns[j];
                if (col < batch.current->cols() &&
                    row_key(read(j)) != row_key((*batch.current)(chain, col))) return false;
            }
            return true;
        };
        for (auto& trial : slot.proposed) {
            if (trial.values.size() && accepted([&](int j) { return trial.key[j]; })) {
                std::swap(slot.current, trial);
                break;
            }
        }
        if (accepted([&](int j) { return inputs(0, j); }))
            return evaluate(slot.current, inputs);
        slot.proposed.resize(batch.copies);
        return evaluate(slot.proposed[copy], inputs);
    }
};

struct SharedOperation {
    std::shared_ptr<SharedHistory> history;
    std::vector<int> rows;
    void operator()(const Mat& in, Eigen::Ref<Mat> out, void* work) const {
        std::lock_guard<std::mutex> lock(history->mutex);
        const auto& values = history->lookup(in, *static_cast<ProposalBatch*>(work));
        for (int r = 0; r < out.rows(); ++r) out.row(r) = values.row(rows[r]);
    }
};
}

MappingPlan::SharedRows MappingPlan::share(const std::string& name, const std::vector<int>& varying) const {
    auto history = std::make_shared<SharedHistory>();
    auto& plan = history->plan;
    // Follow resolved channels, including coefficient links and earlier trends.
    std::vector<bool> keep(operations.size()), used(coefficient_names.size());
    for (auto it = bound_.rbegin(); it != bound_.rend(); ++it) {
        const auto& op = operations[it->declaration];
        if (op.name == name) {
            plan.output_names = op.outputs;
            keep[it->declaration] = true;
        }
        if (!keep[it->declaration]) continue;
        for (const auto& input : it->inputs) {
            if (input.source == Channel::Source::Operation)
                keep[bound_[input.operation].declaration] = true;
            if (input.source == Channel::Source::Coefficient) used[input.column] = true;
        }
    }
    for (int j : varying) if (used.at(j))
        throw std::invalid_argument(name + " depends on " + coefficient_names[j] +
                                    " which varies within the shared history");
    plan.rows = rows;
    plan.data = data;
    plan.data_names = data_names;
    for (int j = 0; j < int(used.size()); ++j)
        if (used[j]) {
            plan.coefficient_names.push_back(coefficient_names[j]);
            history->columns.push_back(j);
        }
    for (int k = 0; k < int(operations.size()); ++k)
        if (keep[k]) plan.operations.push_back(operations[k]);
    plan.compile();
    plan.prepare(history->scratch);
    MappingOperation op;
    op.name = name;
    op.phase = MappingPhase::Premap;
    op.outputs = plan.output_names;
    op.inputs = plan.coefficient_names;
    return [history, op](std::vector<int> rows) {
        for (int r : rows) if (r < 0 || r >= history->plan.rows)
            throw std::invalid_argument("Invalid row in shared history");
        auto local = op;
        local.rows = rows.size();
        local.apply = SharedOperation{history, std::move(rows)};
        return local;
    };
}

bool MappingPlan::shared_history() const {
    return std::any_of(operations.begin(), operations.end(), [](const MappingOperation& op) {
        return op.apply.target<SharedOperation>() != nullptr;
    });
}

void MappingPlan::prepare(MappingScratch& scratch) const {
    if (bound_.size() != operations.size() || outputs_.empty())
        throw std::invalid_argument("mapping is uncompiled");
    scratch.proposal.reset();
    if (!scratch.adjoints.empty()) scratch.adjoints.resize(bound_.size());
    scratch.inputs.resize(bound_.size());
    scratch.outputs.resize(bound_.size());
    scratch.workspace.resize(bound_.size());
    for (std::size_t k = 0; k < bound_.size(); ++k) {
        scratch.inputs[k].resize(bound_[k].representatives.size(), bound_[k].inputs.size());
        const auto& operation = operations[bound_[k].declaration];
        if (operation.reverse && scratch.inputs[k].size() > scratch.partial.size())
            scratch.partial.resize(scratch.inputs[k].size());
        scratch.outputs[k].resize(bound_[k].representatives.size(), operation.outputs.size());
        if (!scratch.adjoints.empty())
            scratch.adjoints[k].resizeLike(scratch.outputs[k]);
        if (operation.apply.target<SharedOperation>()) {
            if (!scratch.proposal) scratch.proposal = std::make_shared<ProposalBatch>();
            scratch.workspace[k] = scratch.proposal;
        } else scratch.workspace[k] = operation.prepare ? operation.prepare() : nullptr;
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
    read_row(coefficients, cursor, row, output);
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
    for (int i = 0; i < output_count(); ++i) {
        const int row = output_rows.empty() ? i : output_rows[i];
        uint64_t key = 0;
        if (channel.source == Channel::Source::Data) key = row_key(data(row, channel.column));
        else if (channel.source == Channel::Source::Operation)
            key = bound_[channel.operation].row_index[row];
        auto entry = groups.emplace(key, int(groups.size()));
        if (entry.second) result.emplace_back();
        result[entry.first->second].push_back(i);
    }
    return result;
}

void MappingPlan::evaluate_into(const Vec& coefficients, MappingScratch& scratch, double* output) const {
    run<false>(coefficients, scratch, output);
}

void MappingPlan::refresh(const Vec& coefficients, MappingScratch& scratch, double* output) const {
    run<true>(coefficients, scratch, output);
}

template<bool Refresh>
void MappingPlan::run(const Vec& coefficients, MappingScratch& scratch, double* output) const {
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
            if (source.rows() == 1) destination.setConstant(source(0, channel.column));
            else if (source.rows() == rows && destination.rows() == rows && output_rows.empty())
                destination = source.col(channel.column);
            else for (int r = 0; r < destination.rows(); ++r)
                destination[r] = source(index[representatives[r]], channel.column);
        }
    };
    const int count = Refresh ? varying_ops_.size() : bound_.size();
    for (int i = 0; i < count; ++i) {
        const int k = Refresh ? varying_ops_[i] : i;
        const auto& bound = bound_[k];
        Mat& inputs = scratch.inputs[k];
        for (int j = 0; j < static_cast<int>(bound.inputs.size()); ++j) {
            const auto& in = bound.inputs[j];
            if constexpr (Refresh)
                if (in.source != Channel::Source::Operation || !bound_[in.operation].varying) continue;
            copy_channel(in, inputs.col(j), bound.representatives);
        }
        if (scratch.linear_outputs && bound.terminal) scratch.outputs[k] = inputs;
        else bound.apply(inputs, scratch.outputs[k], scratch.workspace[k].get());
    }
    Eigen::Map<Mat> result(output, output_count(), outputs_.size());
    const int n = Refresh ? varying_outputs_.size() : outputs_.size();
    for (int i = 0; i < n; ++i) {
        const int j = Refresh ? varying_outputs_[i] : i;
        const auto& channel = outputs_[j];
        if (!output_rows.empty()) {
            copy_channel(channel, result.col(j), output_rows);
            continue;
        }
        if (channel.source == Channel::Source::Coefficient)
            result.col(j).setConstant(coefficients[channel.column]);
        else if (channel.source == Channel::Source::Data)
            result.col(j) = data.col(channel.column);
        else {
            const auto& index = bound_[channel.operation].row_index;
            const Mat& source = scratch.outputs[channel.operation];
            if (source.rows() == 1) result.col(j).setConstant(source(0, channel.column));
            else if (source.rows() == rows) result.col(j) = source.col(channel.column);
            else for (int r = 0; r < rows; ++r)
                    result(r, j) = source(index[r], channel.column);
        }
    }
}

// Keep each design output fixed. Follow affine coefficient links through
// the plan, and pin the raw inputs of every opaque or nonlinear operation.
Mat MappingPlan::input_design(int inputs) const {
    // Each affine premap link still refers to at most one raw coefficient.
    struct Source { int column = -1; double scale = 1; };
    std::vector<Source> links(bound_.size());
    auto source = [&](const Channel& x) -> Source {
        if (x.source == Channel::Source::Operation) return links[x.operation];
        if (x.source == Channel::Source::Coefficient && x.column < inputs) return {x.column,1};
        return {};
    };
    std::vector<bool> pinned(inputs);
    auto pin = [&](const Channel& x) {
        const auto s = source(x);
        if (s.column >= 0) pinned[s.column] = true;
    };
    int rows = 0;
    for (int i = 0; i < int(bound_.size()); ++i) {
        const auto& op = bound_[i];
        const auto* link = op.apply.target<LinkOperation>();
        if (link && link->transform.link == Link::Identity) {
            links[i] = source(op.inputs.front());
            links[i].scale *= link->transform.scale;
        } else if (auto d = op.apply.target<DesignOperation>()) rows += d->design->rows();
        else for (const auto& x : op.inputs) pin(x);
    }
    for (const auto& x : outputs_) pin(x);
    Mat out = Mat::Zero(rows + std::count(pinned.begin(), pinned.end(), true), inputs);
    int row = 0;
    for (const auto& op : bound_) if (auto d = op.apply.target<DesignOperation>()) {
        const auto& X = *d->design;
        for (int j = 0; j < X.cols(); ++j) {
            const auto s = source(op.inputs[j]);
            if (s.column >= 0) out.col(s.column).segment(row,X.rows()) += s.scale * X.col(j);
        }
        row += X.rows();
    }
    for (int i = 0; i < inputs; ++i) if (pinned[i]) out(row++,i) = 1;
    return out;
}

bool MappingPlan::differentiable() const {
    for (const auto& b : bound_)
        if (!b.apply.target<DesignOperation>() && !b.apply.target<LinkOperation>() &&
            !b.apply.target<ParameterTransform>() && !operations[b.declaration].reverse) return false;
    return true;
}

// Reverse the compact forward pass. Repeated observation rows contribute to
// the same representative before we propagate through its design and link.
void MappingPlan::pullback(MappingScratch& s, const double* seed, Vec& gradient) const {
    // Keep invariant outputs available for refresh. Ordinary mappings can
    // reuse the forward buffer as soon as the likelihood has been evaluated.
    auto& adj = varying_ops_.empty() ? s.outputs : s.adjoints;
    if (adj.empty()) {
        adj.resize(s.outputs.size());
        for (std::size_t k = 0; k < adj.size(); ++k)
            adj[k].resize(s.outputs[k].rows(), s.outputs[k].cols());
    }
    for (auto& a : adj) a.setZero();
    gradient.setZero(coefficient_names.size());
    auto add = [&](const Channel& c, int row, double value) {
        if (c.source == Channel::Source::Coefficient) gradient[c.column] += value;
        else if (c.source != Channel::Source::Data)
            adj[c.operation](bound_[c.operation].row_index[row], c.column) += value;
    };
    const int n = output_count();
    for (const auto& c : outputs_) {
        if (c.source == Channel::Source::Coefficient) {
            gradient[c.column] += Eigen::Map<const Vec>(seed, n).sum();
        } else if (c.source == Channel::Source::Operation) {
            auto dest = adj[c.operation].col(c.column);
            const auto& index = bound_[c.operation].row_index;
            if (dest.size() == 1)
                dest[0] += Eigen::Map<const Vec>(seed, n).sum();
            else if (output_rows.empty() && dest.size() == n)
                dest += Eigen::Map<const Vec>(seed, n);
            else if (output_rows.empty())
                for (int r = 0; r < n; ++r) dest[index[r]] += seed[r];
            else
                for (int r = 0; r < n; ++r) dest[index[output_rows[r]]] += seed[r];
        }
        seed += n;
    }
    for (int k = int(bound_.size()) - 1; k >= 0; --k) {
        const auto& b = bound_[k];
        const auto& reverse = operations[b.declaration].reverse;
        if (reverse) {
            const auto& inputs = s.inputs[k];
            Eigen::Map<Mat> in(s.partial.data(), inputs.rows(), inputs.cols());
            reverse(inputs, adj[k], in, s.workspace[k].get());
            for (int j = 0; j < in.cols(); ++j)
                for (int i = 0; i < in.rows(); ++i)
                    add(b.inputs[j], b.representatives[i], in(i, j));
            continue;
        }
        const auto* design = b.apply.target<DesignOperation>();
        const auto* link = b.apply.target<LinkOperation>();
        const auto* linear = b.apply.target<ParameterTransform>();
        for (int i = 0; i < adj[k].rows(); ++i) {
            const int row = b.representatives[i];
            if (linear) {
                for (int j = 0; j < adj[k].cols(); ++j)
                    for (auto [col, w] : linear->rows[j]) add(b.inputs[col], row, w * adj[k](i, j));
                continue;
            }
            const double g = adj[k](i, 0);
            if (g == 0) continue;
            if (design) {
                for (int j = 0; j < design->design->cols(); ++j)
                    add(b.inputs[j], row, g * (*design->design)(i, j));
            } else {
                const double scale = s.linear_outputs && b.terminal ? 1.0 :
                    link->transform.derivative(s.inputs[k](i, 0));
                add(b.inputs[0], row, g * scale);
            }
        }
    }
}

Mat MappingPlan::evaluate(const Vec& coefficients) const {
    MappingScratch scratch;
    prepare(scratch);
    Mat result(output_count(), outputs_.size());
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
        result.emplace_back(output_count(), outputs_.size());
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
