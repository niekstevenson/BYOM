#include <byom/summary.hpp>
#include <byom/archive.hpp>
#include <byom/design.hpp>
#include <iomanip>
#include <numeric>
#include <set>
#include <sstream>

namespace byom {
namespace {
using Key = std::vector<std::string>;

std::string value(const DataColumn& column, int row, bool display) {
    if ((!column.missing.empty() && column.missing[row]) ||
        (!column.categorical && std::isnan(column.numeric[row]))) return display ? "NA" : "M";
    if (column.categorical) {
        if (!display) return "C" + column.values[row];
        std::ostringstream out;
        out << std::quoted(column.values[row]);
        return out.str();
    }
    std::ostringstream out;
    if (!display) out << "N";
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << (column.numeric[row] == 0 ? 0 : column.numeric[row]);
    return out.str();
}
Key key(const DataFrame& data, const Key& variables, int row) {
    Key out;
    for (const auto& name : variables) out.push_back(value(data.columns.at(name), row, false));
    return out;
}
std::string label(const DataFrame& data, const Key& variables, int row) {
    if (variables.empty()) return "all";
    std::string out;
    for (const auto& name : variables) {
        if (!out.empty()) out += ", ";
        out += name + "=" + value(data.columns.at(name), row, true);
    }
    return out;
}
std::string join(const Key& values, const std::string& separator) {
    std::string result;
    for (const auto& value : values) {
        if (!result.empty()) result += separator;
        result += value;
    }
    return result;
}

// A new unit's distribution depends on design and term presence, not fitted IDs.
// Exact signatures avoid pooling different numerical designs.
std::string signature(const Model& model, int row, bool by_level) {
    std::ostringstream bytes;
    Writer write(bytes);
    if (model.linear_offset.size()) write(Vec(model.linear_offset.row(row).transpose()));
    for (const auto& block : model.fixed) write(block.design[row]);
    for (const auto& term : model.terms) write(term.design[row], by_level ? term.membership[row] : int(term.membership[row] >= 0));
    return bytes.str();
}

} // namespace

std::vector<SummaryProfile> grouping_profiles(const Model& model, std::vector<std::string> selected) {
    std::sort(selected.begin(), selected.end());
    std::map<Key, int> index;
    std::vector<SummaryProfile> result;
    for (int t = 0; t < int(model.terms.size()); ++t) {
        const auto& variables = model.terms[t].grouping_variables;
        if (variables.empty())
            throw std::invalid_argument("specify grouping_variables for each random-effects term");
        auto id = variables;
        std::sort(id.begin(), id.end());
        auto inserted = index.emplace(id, result.size());
        if (inserted.second) result.push_back({join(variables, ":"), {}, {}});
        result[inserted.first->second].terms.push_back(t);
    }
    if (selected.empty()) return result;
    auto found = index.find(selected);
    if (found == index.end()) {
        Key choices;
        for (const auto& profile : result) choices.push_back(profile.name);
        throw std::invalid_argument("select one model grouping after |: " + join(choices, " or "));
    }
    return {std::move(result[found->second])};
}

namespace {
std::vector<SummaryCell> average_cells(const Model& model, const std::vector<int>& indices,
                                     const Key& retained, const Key& nongroup,
                                     const std::vector<int>& representative) {
    Key omitted;
    for (const auto& name : nongroup)
        if (std::find(retained.begin(), retained.end(), name) == retained.end()) omitted.push_back(name);
    std::map<Key, std::vector<int>> cells;
    for (int row : indices) cells[key(model.design_data, retained, row)].push_back(row);
    std::vector<SummaryCell> result;
    for (auto& entry : cells) {
        auto& rows = entry.second;
        std::stable_sort(rows.begin(), rows.end(), [&](int a, int b) {
            return key(model.design_data, nongroup, a) < key(model.design_data, nongroup, b);
        });
        std::map<Key, int> counts;
        for (int row : rows) ++counts[key(model.design_data, omitted, row)];
        Vec weights(rows.size());
        for (int i = 0; i < int(rows.size()); ++i)
            weights[i] = 1. / (double(counts.size()) * counts.at(key(model.design_data, omitted, rows[i])));
        const auto name = label(model.design_data, retained, rows.front());
        if (!representative.empty()) {
            std::map<int, int> unique;
            std::vector<int> representatives;
            Vec combined = Vec::Zero(rows.size());
            for (int i = 0; i < int(rows.size()); ++i) {
                const int row = representative[rows[i]];
                auto inserted = unique.emplace(row, representatives.size());
                if (inserted.second) representatives.push_back(row);
                combined[inserted.first->second] += weights[i];
            }
            rows = std::move(representatives);
            weights = combined.head(rows.size());
        }
        result.push_back({name, std::move(rows), std::move(weights)});
    }
    return result;
}
} // namespace

SummaryPlan summary_plan(const Model& model, const std::optional<std::string>& formula,
                         DrawSelection selection, bool observation_mapping) {
    const bool mean = selection == DrawSelection::Mean || selection == DrawSelection::Fixed;
    const bool by_level = uses_effects(selection);
    SummaryPlan plan;
    plan.marginal = formula.has_value();
    Key retained, focal, nongroup;
    const auto& data = model.design_data;
    const std::set<std::string> grouping(model.grouping_variables.begin(), model.grouping_variables.end());
    for (const auto& entry : data.columns)
        if (!grouping.count(entry.first)) nongroup.push_back(entry.first);
    if (formula) {
        if (data.rows != model.factor_count() || (!model.terms.empty() && grouping.empty()))
            throw std::invalid_argument("summary formulas require row-aligned design data and the model's grouping variables");
        const auto bar = formula->find('|');
        if (bar != std::string::npos && formula->find('|', bar + 1) != std::string::npos)
            throw std::invalid_argument("a summary formula has at most one grouping separator");
        retained = parse_query_variables(formula->substr(0, bar), data);
        if (bar != std::string::npos) {
            if (mean) throw std::invalid_argument("omit | for fixed effects and population means");
            focal = parse_query_variables(formula->substr(bar + 1), data);
            if (focal.empty()) throw std::invalid_argument("a summary grouping clause needs a model grouping variable");
            for (const auto& name : focal)
                if (!grouping.count(name)) throw std::invalid_argument("unknown model grouping variable: " + name);
        } else if (by_level) focal = model.grouping_variables;
    }

    // An observation mapping can depend on trial history even at identical design rows.
    std::vector<int> representative;
    if (!observation_mapping) {
        std::map<std::string, int> unique;
        representative.reserve(model.factor_count());
        for (int row = 0; row < model.factor_count(); ++row)
            representative.push_back(unique.emplace(signature(model, row, by_level), row).first->second);
    }

    if (!by_level) {
        std::vector<SummaryCell> cells;
        if (formula) {
            std::vector<int> rows(model.factor_count());
            std::iota(rows.begin(), rows.end(), 0);
            cells = average_cells(model, rows, retained, nongroup, representative);
        } else {
            std::map<std::string, int> names;
            for (int row = 0; row < model.factor_count(); ++row) {
                if (!representative.empty() && representative[row] != row) continue;
                std::string name = nongroup.empty() ? "design" : label(data, nongroup, row);
                int occurrence = ++names[name];
                if (occurrence > 1) name += " [" + std::to_string(occurrence) + "]";
                cells.push_back({std::move(name), {row}, Vec::Ones(1)});
            }
        }
        if (mean) plan.profiles.push_back({"all", std::move(cells), {}});
        else {
            plan.profiles = grouping_profiles(model, focal);
            for (auto& profile : plan.profiles) profile.cells = cells;
        }
        return plan;
    }

    if (!formula) {
        SummaryProfile profile{"rows", {}, {}};
        for (int row = 0; row < model.factor_count(); ++row)
            profile.cells.push_back({model.factors[row].name, {representative.empty() ? row : representative[row]}, Vec::Ones(1)});
        plan.profiles.push_back(std::move(profile));
        return plan;
    }
    std::map<Key, std::vector<int>> identities;
    std::map<Key, int> profile_index;
    std::vector<std::vector<int>> profile_rows;
    for (int row = 0; row < model.factor_count(); ++row) {
        auto inserted = identities.try_emplace(key(data, model.grouping_variables, row), model.terms.size(), -1);
        auto& levels = inserted.first->second;
        for (int t = 0; t < int(model.terms.size()); ++t) {
            int level = model.terms[t].membership[row];
            if (level < 0) continue;
            if (levels[t] >= 0 && levels[t] != level)
                throw std::invalid_argument("design grouping variables do not identify all random-effect levels");
            levels[t] = level;
        }
        auto profile = profile_index.emplace(key(data, focal, row), plan.profiles.size());
        if (profile.second) {
            plan.profiles.push_back({label(data, focal, row), {}, {}});
            profile_rows.emplace_back();
        }
        profile_rows[profile.first->second].push_back(row);
    }
    for (int p = 0; p < int(plan.profiles.size()); ++p)
        plan.profiles[p].cells = average_cells(model, profile_rows[p], retained, nongroup, representative);
    return plan;
}
} // namespace byom
