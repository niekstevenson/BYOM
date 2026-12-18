#include <algorithm>
#include <byom/design.hpp>
#include <cmath>
#include <functional>
#include <iomanip>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace byom {
namespace {
using Term = std::vector<std::string>;
using Key = std::set<std::string>;
std::string trim(const std::string &s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
std::vector<std::string> split(const std::string &s, char separator) {
    std::vector<std::string> result;
    std::size_t start = 0;
    for (std::size_t i = 0; i <= s.size(); ++i)
        if (i == s.size() || s[i] == separator) {
            result.push_back(trim(s.substr(start, i - start)));
            start = i + 1;
        }
    return result;
}
std::string join(const Term &values, const std::string &separator) {
    std::string result;
    for (const auto &value : values) {
        if (!result.empty())
            result += separator;
        result += value;
    }
    return result;
}
std::string identifier(const std::string &raw) {
    const std::string value = trim(raw);
    static const std::regex pattern("[A-Za-z_][A-Za-z0-9_.]*");
    if (!std::regex_match(value, pattern))
        throw std::invalid_argument("formula variables must be unquoted identifiers: " + raw);
    return value;
}
std::vector<std::pair<int, std::string>> additive(const std::string &expression) {
    const auto text = trim(expression);
    if (text.empty())
        throw std::invalid_argument("empty formula expression");
    std::vector<std::pair<int, std::string>> result;
    int depth = 0, sign = 1;
    std::size_t start = 0;
    for (std::size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (c == '(') {
            if (depth++)
                throw std::invalid_argument("nested parentheses are unsupported");
        } else if (c == ')') {
            if (--depth != 0)
                throw std::invalid_argument("unmatched formula parenthesis");
        } else if (depth == 0 && (c == '+' || c == '-')) {
            auto token = trim(text.substr(start, i - start));
            if (!token.empty())
                result.emplace_back(sign, token);
            else if (i != 0)
                throw std::invalid_argument("empty formula term");
            sign = c == '+' ? 1 : -1;
            start = i + 1;
        }
    }
    auto token = trim(text.substr(start));
    if (depth || token.empty())
        throw std::invalid_argument("incomplete formula");
    result.emplace_back(sign, token);
    return result;
}
void append_term(DesignSpec &spec, const Term &term) {
    Key key(term.begin(), term.end());
    if (key.size() != term.size())
        throw std::invalid_argument("an interaction repeats a variable");
    for (const auto &existing : spec.terms)
        if (Key(existing.begin(), existing.end()) == key)
            return;
    spec.terms.push_back(term);
}
void add_token(DesignSpec &spec, int sign, const std::string &token) {
    if (token == "0") {
        if (sign < 0)
            throw std::invalid_argument("-0 is unsupported");
        spec.intercept = false;
    } else if (token == "1")
        spec.intercept = sign > 0;
    else {
        if (sign < 0)
            throw std::invalid_argument("only -1 subtraction is supported");
        if (token.find_first_of("()|~/") != std::string::npos)
            throw std::invalid_argument("unsupported formula term: " + token);
        const bool star = token.find('*') != std::string::npos;
        if (star && token.find(':') != std::string::npos)
            throw std::invalid_argument("mixing * and : in a term is unsupported");
        auto variables = split(token, star ? '*' : ':');
        for (auto &variable : variables)
            variable = identifier(variable);
        if (!star)
            append_term(spec, variables);
        else {
            Term selected;
            std::function<void(std::size_t, int)> choose = [&](std::size_t start, int remaining) {
                if (!remaining) {
                    append_term(spec, selected);
                    return;
                }
                for (std::size_t i = start; i + remaining <= variables.size(); ++i) {
                    selected.push_back(variables[i]);
                    choose(i + 1, remaining - 1);
                    selected.pop_back();
                }
            };
            for (int n = 1; n <= static_cast<int>(variables.size()); ++n)
                choose(0, n);
        }
    }
}
const DataColumn &column(const DataFrame &data, const std::string &name) {
    auto found = data.columns.find(name);
    if (found == data.columns.end())
        throw std::invalid_argument("missing formula variable: " + name);
    const auto &result = found->second;
    const int size = result.categorical ? result.values.size() : result.numeric.size();
    if (size != data.rows ||
        (!result.missing.empty() && static_cast<int>(result.missing.size()) != data.rows))
        throw std::invalid_argument("data column has wrong row count: " + name);
    return result;
}
bool missing(const DataColumn &column, int row) {
    return (!column.missing.empty() && column.missing[row]) ||
           (!column.categorical && std::isnan(column.numeric[row]));
}
std::string scalar(const DataColumn &column, int row) {
    if (column.categorical)
        return column.values[row];
    std::ostringstream stream;
    stream << std::setprecision(17) << (column.numeric[row] == 0.0 ? 0.0 : column.numeric[row]);
    return stream.str();
}
struct VariableEncoding {
    bool categorical = false;
    std::vector<std::string> levels;
    Mat contrasts;
    std::vector<std::string> contrast_names;
};
VariableEncoding encoding(const std::string &name, const DataColumn &source,
                          const std::vector<bool> &active) {
    VariableEncoding result;
    result.categorical = source.categorical;
    if (!source.categorical)
        return result;
    result.levels = source.levels;
    std::set<std::string> seen(result.levels.begin(), result.levels.end());
    if (seen.size() != result.levels.size())
        throw std::invalid_argument("duplicate categorical levels: " + name);
    for (int row = 0; row < static_cast<int>(active.size()); ++row) {
        if (!active[row] || missing(source, row))
            continue;
        if (seen.insert(source.values[row]).second) {
            if (!source.levels.empty())
                throw std::invalid_argument("value absent from declared levels: " + name);
            result.levels.push_back(source.values[row]);
        }
    }
    const int n = result.levels.size();
    if (source.contrasts.size()) {
        if (source.contrasts.rows() != n || source.contrasts.cols() < 1 ||
            !source.contrasts.allFinite())
            throw std::invalid_argument("invalid contrast matrix for " + name);
        result.contrasts = source.contrasts;
        result.contrast_names = source.contrast_names;
        if (result.contrast_names.empty())
            for (int j = 0; j < source.contrasts.cols(); ++j)
                result.contrast_names.push_back("C" + std::to_string(j + 1));
        if (static_cast<int>(result.contrast_names.size()) != source.contrasts.cols())
            throw std::invalid_argument("contrast names have wrong length");
    } else {
        result.contrasts = Mat::Zero(n, std::max(0, n - 1));
        for (int j = 1; j < n; ++j) {
            result.contrasts(j, j - 1) = 1.0;
            result.contrast_names.push_back("T." + result.levels[j]);
        }
    }
    return result;
}
struct EncodedColumn {
    std::string name;
    Vec values;
};
std::vector<EncodedColumn> variable_columns(const std::string &name, const DataFrame &data,
                                            const std::vector<bool> &active,
                                            const VariableEncoding &enc, bool full) {
    const auto &raw = column(data, name);
    std::vector<EncodedColumn> result;
    if (!raw.categorical) {
        Vec values = Vec::Zero(data.rows);
        for (int row = 0; row < data.rows; ++row)
            if (active[row]) {
                if (missing(raw, row) || !std::isfinite(raw.numeric[row]))
                    throw std::invalid_argument("active numeric data must be finite: " + name);
                values[row] = raw.numeric[row];
            }
        result.push_back({name, std::move(values)});
        return result;
    }
    const int width = full ? enc.levels.size() : enc.contrasts.cols();
    std::map<std::string, int> levels;
    for (int g = 0; g < static_cast<int>(enc.levels.size()); ++g)
        levels[enc.levels[g]] = g;
    for (int j = 0; j < width; ++j)
        result.push_back({name + "[" + (full ? enc.levels[j] : enc.contrast_names[j]) + "]",
                          Vec::Zero(data.rows)});
    for (int row = 0; row < data.rows; ++row)
        if (active[row]) {
            if (missing(raw, row))
                throw std::invalid_argument("missing active categorical data: " + name);
            const int level = levels.at(raw.values[row]);
            for (int j = 0; j < width; ++j)
                result[j].values[row] = full ? (level == j ? 1.0 : 0.0) : enc.contrasts(level, j);
        }
    return result;
}
struct RandomSpec {
    DesignSpec design;
    std::vector<Term> groups;
    bool correlated = true;
};
struct ParsedFormula {
    std::string response;
    DesignSpec fixed;
    std::vector<RandomSpec> random;

    Term labels() const {
        Term result;
        for (const auto &term : fixed.terms) result.push_back(join(term, ":"));
        return result;
    }
};
ParsedFormula parse_formula(const std::string &key, const std::string &text) {
    auto halves = split(text, '~');
    if (halves.size() != 2)
        throw std::invalid_argument("formula needs exactly one ~");
    ParsedFormula result;
    result.response = identifier(halves[0].empty() ? key : halves[0]);
    if (!key.empty() && result.response != key)
        throw std::invalid_argument("formula response disagrees with mapping key");
    for (const auto &signed_token : additive(halves[1])) {
        int sign = signed_token.first;
        const auto &token = signed_token.second;
        if (token.find_first_of("()") == std::string::npos) {
            add_token(result.fixed, sign, token);
            continue;
        }
        if (sign < 0 || token.front() != '(' || token.back() != ')')
            throw std::invalid_argument("parentheses may contain only random effects");
        auto body = token.substr(1, token.size() - 2);
        auto bar = body.find('|');
        if (bar == std::string::npos)
            throw std::invalid_argument("random term needs a bar");
        bool doubled = bar + 1 < body.size() && body[bar + 1] == '|';
        std::size_t width = doubled ? 2 : 1;
        if (body.find('|', bar + width) != std::string::npos)
            throw std::invalid_argument("malformed random-effect bar");
        RandomSpec spec;
        spec.correlated = !doubled;
        spec.design = parse_design(body.substr(0, bar));
        auto grouping = trim(body.substr(bar + width));
        if (grouping.find_first_of("+-*()|~") != std::string::npos)
            throw std::invalid_argument("unsupported grouping expression");
        Term prefix;
        for (const auto &piece : split(grouping, '/')) {
            for (const auto &variable : split(piece, ':'))
                prefix.push_back(identifier(variable));
            if (Key(prefix.begin(), prefix.end()).size() != prefix.size())
                throw std::invalid_argument("grouping repeats a variable");
            spec.groups.push_back(prefix);
        }
        result.random.push_back(std::move(spec));
    }
    return result;
}
GroupingIndex membership(const DataFrame &data, const Term &group) {
    GroupingIndex result{{}, IVec::Constant(data.rows, -1), std::vector<bool>(data.rows, true)};
    std::vector<const DataColumn *> columns;
    for (const auto &name : group)
        columns.push_back(&column(data, name));
    std::map<std::string, int> lookup;
    for (int row = 0; row < data.rows; ++row) {
        Term key;
        for (const auto *col : columns) {
            if (missing(*col, row)) {
                result.active[row] = false;
                break;
            }
            if (!col->categorical && !std::isfinite(col->numeric[row]))
                throw std::invalid_argument("grouping values must be finite");
            key.push_back(scalar(*col, row));
        }
        if (!result.active[row])
            continue;
        std::string label;
        for (std::size_t j = 0; j < key.size(); ++j) {
            if (j)
                label += ":";
            if (key.size() > 1) {
                label += group[j] + "=";
                // Escape delimiters so distinct grouping tuples stay distinct.
                for (char ch : key[j]) {
                    if (ch == '\\' || ch == ':' || ch == '=')
                        label += '\\';
                    label += ch;
                }
            } else
                label += key[j];
        }
        auto found = lookup.find(label);
        if (found == lookup.end()) {
            int index = result.names.size();
            result.names.push_back(label);
            found = lookup.emplace(label, index).first;
        }
        result.values[row] = found->second;
    }
    if (result.names.empty())
        throw std::invalid_argument("grouping has no observed levels");
    return result;
}

std::string unique_name(const std::string &base, std::set<std::string> &used) {
    if (used.insert(base).second)
        return base;
    for (int i = 2;; ++i) {
        auto value = base + "#" + std::to_string(i);
        if (used.insert(value).second)
            return value;
    }
}
// A joint regression has one design row per output at the same observation.
// Apply linear definitions here, before certifying any fixed/random identities.
std::vector<Mat> channel_design(const Mat &matrix, int rows, const Mat &projection) {
    std::vector<Mat> result(rows, Mat::Zero(projection.rows(), matrix.cols()));
    for (int j = 0; j < projection.cols(); ++j)
        for (int i = 0; i < projection.rows(); ++i)
            if (projection(i, j) != 0)
                for (int f = 0; f < rows; ++f)
                    result[f].row(i) += projection(i, j) * matrix.row(f + j * rows);
    return result;
}
bool equal_column(const std::vector<Mat> &fixed, int col, const RandomTerm &random,
                  int random_col) {
    for (int f = 0; f < static_cast<int>(fixed.size()); ++f) {
        Vec target = random.membership[f] < 0 ? Vec::Zero(fixed[f].rows()).eval()
                                              : random.design[f].col(random_col).eval();
        if (!(fixed[f].col(col).array() == target.array()).all())
            return false;
    }
    return true;
}
} // namespace

GroupingIndex grouping_index(const DataFrame &data, const std::vector<std::string> &variables) {
    return membership(data, variables);
}

DesignSpec parse_design(const std::string &expression) {
    DesignSpec result;
    for (const auto &token : additive(expression))
        add_token(result, token.first, token.second);
    return result;
}

std::vector<std::string> parse_query_variables(const std::string &rhs, const DataFrame &data) {
    const auto spec = parse_design(rhs);
    if (!spec.intercept)
        throw std::invalid_argument("a reporting formula must retain its intercept");
    std::vector<std::string> result;
    std::set<std::string> seen;
    for (const auto &term : spec.terms)
        for (const auto &name : term) {
            column(data, name);
            if (seen.insert(name).second)
                result.push_back(name);
        }
    return result;
}

static DesignMatrix expand_design(const DesignSpec &spec, const DataFrame &data,
                                  const std::vector<bool> &mask, bool joint) {
    if (data.rows < 1)
        throw std::invalid_argument("design data must have rows");
    const auto active = mask.empty() ? std::vector<bool>(data.rows, true) : mask;
    if (static_cast<int>(active.size()) != data.rows)
        throw std::invalid_argument("active mask has wrong size");
    DesignMatrix result;
    std::map<std::string, VariableEncoding> encodings;
    for (const auto &term : spec.terms)
        for (const auto &name : term)
            if (!encodings.count(name))
                encodings.emplace(name, encoding(name, column(data, name), active));
    std::vector<EncodedColumn> columns;
    std::map<std::pair<std::string, bool>, std::vector<EncodedColumn>> variable_cache;
    std::set<Key> represented;
    if (spec.intercept) {
        Vec values(data.rows);
        for (int row = 0; row < data.rows; ++row)
            values[row] = active[row] ? 1.0 : 0.0;
        columns.push_back({"(Intercept)", values});
        represented.insert(Key{});
    }
    auto terms = spec.terms;
    std::stable_sort(terms.begin(), terms.end(),
                     [](const Term &a, const Term &b) { return a.size() < b.size(); });
    for (const auto &term : terms) {
        std::set<std::string> full;
        for (const auto &name : term)
            if (encodings.at(name).categorical) {
                Key lower(term.begin(), term.end());
                lower.erase(name);
                if (!represented.count(lower))
                    full.insert(name);
            }
        if (full.size() > 1 && !represented.empty())
            throw std::invalid_argument(
                "categorical interactions require lower-order terms or an explicit design");
        std::vector<const std::vector<EncodedColumn> *> pieces;
        for (const auto &name : term) {
            auto inserted = variable_cache.try_emplace({name, full.count(name) != 0});
            if (inserted.second)
                inserted.first->second = variable_columns(
                    name, data, active, encodings.at(name), full.count(name));
            pieces.push_back(&inserted.first->second);
        }
        std::function<void(std::size_t, std::string, Vec)> product =
            [&](std::size_t i, std::string name, Vec values) {
                if (i == pieces.size()) {
                    columns.push_back({name, std::move(values)});
                    return;
                }
                // Match model.matrix() for joint regressions and cell means.
                const bool first_fastest = joint || full.size() > 1;
                for (const auto &piece : *pieces[first_fastest ? pieces.size() - i - 1 : i])
                    product(i + 1, name.empty() ? piece.name :
                            (first_fastest ? piece.name + ":" + name : name + ":" + piece.name),
                            values.cwiseProduct(piece.values));
            };
        product(0, "", Vec::Ones(data.rows));
        represented.insert(Key(term.begin(), term.end()));
        for (const auto &name : full) {
            Key lower(term.begin(), term.end());
            lower.erase(name);
            represented.insert(lower);
        }
    }
    result.values.resize(data.rows, columns.size());
    std::set<std::string> used;
    for (int j = 0; j < static_cast<int>(columns.size()); ++j) {
        if (!used.insert(columns[j].name).second)
            throw std::invalid_argument("duplicate design column");
        result.names.push_back(columns[j].name);
        result.values.col(j) = columns[j].values;
    }
    return result;
}
DesignMatrix build_design(const DesignSpec &spec, const DataFrame &data,
                          const std::vector<bool> &mask) {
    return expand_design(spec, data, mask, false);
}
DesignMatrix build_design(const std::string &expression, const DataFrame &data) {
    return build_design(parse_design(expression), data);
}

Model compile_formula(const std::vector<std::pair<std::string, std::string>> &formulas,
                      DataFrame data, std::vector<Factor> factors,
                      const FormulaOptions &options, std::vector<std::vector<std::string>> *fixed_terms) {
    if (formulas.empty() || data.rows != static_cast<int>(factors.size()))
        throw std::invalid_argument("formulas need one data row per likelihood factor");
    if (!std::isfinite(options.fixed_prior_mean) || !(options.fixed_prior_scale > 0) ||
        !std::isfinite(options.fixed_prior_scale))
        throw std::invalid_argument("invalid fixed prior");
    Model model;
    std::vector<DesignMatrix> fixed_designs;
    model.factors = std::move(factors);
    std::vector<ParsedFormula> parsed;
    for (const auto &formula : formulas) {
        parsed.push_back(parse_formula(formula.first, formula.second));
        model.response_names.push_back(parsed.back().response);
        if (fixed_terms) fixed_terms->push_back(parsed.back().labels());
    }
    if (!options.outputs.empty()) model.response_names = options.outputs;
    model.design_data.rows = data.rows;
    auto retain = [&](const std::string &name) {
        if (model.design_data.columns.count(name) ||
            (options.projections.count(name) && options.projections.at(name).cols() > 1))
            return;
        DataColumn saved = column(data, name);
        saved.contrasts.resize(0, 0);
        saved.contrast_names.clear();
        if (saved.categorical) {
            saved.numeric.resize(0);
            if (saved.levels.empty()) {
                std::set<std::string> levels;
                for (int row = 0; row < data.rows; ++row)
                    if (!missing(saved, row) && levels.insert(saved.values[row]).second)
                        saved.levels.push_back(saved.values[row]);
            }
        } else {
            saved.values.clear();
            saved.levels.clear();
        }
        model.design_data.columns.emplace(name, std::move(saved));
    };
    std::set<std::string> grouping;
    for (const auto &formula : parsed) {
        for (const auto &term : formula.fixed.terms)
            for (const auto &name : term)
                retain(name);
        for (const auto &random : formula.random) {
            for (const auto &term : random.design.terms)
                for (const auto &name : term)
                    retain(name);
            for (const auto &group : random.groups)
                for (const auto &name : group) {
                    if (options.projections.count(name) && options.projections.at(name).cols() > 1)
                        throw std::invalid_argument("Use a data column as the grouping factor");
                    retain(name);
                    if (grouping.insert(name).second)
                        model.grouping_variables.push_back(name);
                }
        }
    }
    const int P = model.response_count(), F = data.rows;
    std::vector<Mat> projections;
    std::set<std::string> used;
    std::vector<int> term_responses;
    for (int p = 0; p < int(parsed.size()); ++p) {
        const auto &name = parsed[p].response;
        auto projection = options.projections.find(name);
        if (projection == options.projections.end())
            projections.push_back(Vec::Unit(P, p));
        else
            projections.push_back(projection->second);
        const int count = projections.back().cols();
        auto build = [&](const DesignSpec& spec, const std::vector<bool>& active = {}) {
            if (count == 1) return build_design(spec, data, active);
            auto& factor = data.columns.at(name);
            DesignMatrix block;
            for (int j = 0; j < count; ++j) {
                factor.values.assign(F, factor.levels.at(j));
                auto part = expand_design(spec, data, active, true);
                if (!j) {
                    block.names = std::move(part.names);
                    block.values.resize(F * count, part.values.cols());
                }
                block.values.middleRows(j * F, F) = part.values;
            }
            return block;
        };
        fixed_designs.push_back(build(parsed[p].fixed));
        for (int r = 0; r < static_cast<int>(parsed[p].random.size()); ++r) {
            const auto &spec = parsed[p].random[r];
            for (int g = 0; g < static_cast<int>(spec.groups.size()); ++g) {
                const auto &group = spec.groups[g];
                auto members = membership(data, group);
                auto matrix = build(spec.design, members.active);
                if (matrix.names.empty())
                    throw std::invalid_argument("random term has no coefficients");
                const int blocks = spec.correlated ? 1 : matrix.names.size();
                for (int b = 0; b < blocks; ++b) {
                    RandomTerm term;
                    if (P > 1) term.parameter = parsed[p].response;
                    term.grouping_variables = group;
                    term.level_names = members.names;
                    term.membership = members.values;
                    term.coefficient_names =
                        spec.correlated ? matrix.names : std::vector<std::string>{matrix.names[b]};
                    Mat values =
                        spec.correlated ? matrix.values : matrix.values.middleCols(b, 1).eval();
                    term.design = channel_design(values, F, projections[p]);
                    term.name = unique_name(
                        parsed[p].response + ":(" + join(term.coefficient_names, " + ") +
                            (spec.correlated ? " | " : " || ") + join(group, ":") + ")",
                        used);
                    term.covariance.df = options.huang_wand_df;
                    term.covariance.scale = Vec::Constant(term.dimension(), options.huang_wand_scale);
                    model.terms.push_back(std::move(term));
                    term_responses.push_back(p);
                }
            }
        }
    }
    struct FixedSource {
        int response;
        std::vector<int> associated;
    };
    std::vector<FixedSource> fixed_sources;
    for (int p = 0; p < int(parsed.size()); ++p) {
        const auto &built = fixed_designs[p];
        auto full = channel_design(built.values, F, projections[p]);
        using GroupKey = std::pair<std::vector<int>, std::vector<int>>;
        std::vector<std::pair<GroupKey, std::vector<int>>> groups;
        std::map<std::pair<int, int>, std::vector<Mat>> maps;
        for (int j = 0; j < static_cast<int>(built.names.size()); ++j) {
            GroupKey key;
            std::vector<Mat> selected;
            for (int t = 0; t < static_cast<int>(model.terms.size()); ++t) {
                if (term_responses[t] != p)
                    continue;
                const auto &term = model.terms[t];
                auto named = std::find(term.coefficient_names.begin(), term.coefficient_names.end(),
                                       built.names[j]);
                std::vector<Mat> mapping;
                if (named != term.coefficient_names.end() &&
                    equal_column(full, j, term, named - term.coefficient_names.begin())) {
                    Mat selector = Mat::Zero(term.dimension(), 1);
                    selector(named - term.coefficient_names.begin(), 0) = 1;
                    mapping.push_back(selector);
                    key.second.push_back(t);
                } else {
                    if (selected.empty())
                        for (const auto& value : full) selected.push_back(value.middleCols(j, 1));
                    mapping = absorption_maps(selected, term);
                }
                if (!mapping.empty()) {
                    key.first.push_back(t);
                    maps[{j, t}] = std::move(mapping);
                }
            }
            auto found = std::find_if(groups.begin(), groups.end(),
                                      [&](const auto &pair) { return pair.first == key; });
            if (found == groups.end())
                groups.push_back({key, {j}});
            else
                found->second.push_back(j);
        }
        for (const auto &group : groups) {
            const auto &columns = group.second;
            const auto &associated = group.first.first;
            FixedBlock block;
            if (P > 1) block.parameter = parsed[p].response;
            block.name = unique_name("fixed:" + parsed[p].response, used);
            for (int j : columns)
                block.coefficient_names.push_back(built.names[j]);
            block.design.assign(F, Mat::Zero(P, columns.size()));
            for (int f = 0; f < F; ++f)
                for (int j = 0; j < static_cast<int>(columns.size()); ++j)
                    block.design[f].col(j) = full[f].col(columns[j]);
            block.prior_mean = Vec::Constant(columns.size(), options.fixed_prior_mean);
            block.prior_covariance = Mat::Identity(columns.size(), columns.size()) *
                                     std::pow(options.fixed_prior_scale, 2);
            int index = model.fixed.size();
            model.fixed.push_back(std::move(block));
            fixed_sources.push_back({p, associated});
            for (int t : associated) {
                const auto &term = model.terms[t];
                bool common = true;
                for (int j : columns)
                    if (maps.at({j, t}).size() > 1)
                        common = false;
                std::vector<Mat> mapping(common ? 1 : term.levels(),
                                         Mat(term.dimension(), columns.size()));
                for (int g = 0; g < static_cast<int>(mapping.size()); ++g)
                    for (int j = 0; j < static_cast<int>(columns.size()); ++j) {
                        const auto &source = maps.at({columns[j], t});
                        mapping[g].col(j) = source[source.size() == 1 ? 0 : g].col(0);
                    }
                model.associations.push_back(
                    {model.fixed[index].name + "|" + term.name, index, t, std::move(mapping)});
            }
        }
    }
    // Merge independent fixed-only columns across responses, keeping exact
    // prior blocks and remapping structural indices after the merge.
    std::vector<int> merge;
    for (int b = 0; b < static_cast<int>(model.fixed.size()); ++b)
        if (fixed_sources[b].associated.empty())
            merge.push_back(b);
    if (merge.size() > 1) {
        FixedBlock joint;
        joint.name = unique_name("fixed:joint", used);
        int dimension = 0;
        for (int b : merge)
            dimension += model.fixed[b].dimension();
        joint.prior_mean.resize(dimension);
        joint.prior_covariance = Mat::Zero(dimension, dimension);
        joint.design.assign(F, Mat::Zero(P, dimension));
        int start = 0;
        for (int b : merge) {
            const auto &block = model.fixed[b];
            int d = block.dimension();
            joint.prior_mean.segment(start, d) = block.prior_mean;
            joint.prior_covariance.block(start, start, d, d) = block.prior_covariance;
            for (const auto &name : block.coefficient_names)
                joint.coefficient_names.push_back(parsed[fixed_sources[b].response].response + ":" +
                                                  name);
            for (int f = 0; f < F; ++f)
                joint.design[f].middleCols(start, d) = block.design[f];
            start += d;
        }
        std::vector<FixedBlock> blocks;
        std::vector<int> reindex(model.fixed.size(), -1);
        for (int b = 0; b < static_cast<int>(model.fixed.size()); ++b) {
            if (b == merge.front()) {
                reindex[b] = blocks.size();
                blocks.push_back(std::move(joint));
            } else if (std::find(merge.begin(), merge.end(), b) == merge.end()) {
                reindex[b] = blocks.size();
                blocks.push_back(std::move(model.fixed[b]));
            }
        }
        for (auto &association : model.associations)
            association.fixed = reindex[association.fixed];
        model.fixed = std::move(blocks);
    }
    add_crossed_shifts(model);
    model.compile();
    return model;
}

// Equal columns on crossed factors admit an exact, likelihood-preserving shift.
void add_crossed_shifts(Model& model) {
    for (int a = 0; a < static_cast<int>(model.terms.size()); ++a)
        for (int b = a + 1; b < static_cast<int>(model.terms.size()); ++b) {
            const auto &left = model.terms[a];
            const auto &right = model.terms[b];
            Key ga(left.grouping_variables.begin(), left.grouping_variables.end()),
                gb(right.grouping_variables.begin(), right.grouping_variables.end());
            bool nested = std::includes(ga.begin(), ga.end(), gb.begin(), gb.end()) ||
                          std::includes(gb.begin(), gb.end(), ga.begin(), ga.end());
            if (left.parameter != right.parameter || nested)
                continue;
            for (int j = 0; j < left.dimension(); ++j) {
                auto found = std::find(right.coefficient_names.begin(),
                                       right.coefficient_names.end(), left.coefficient_names[j]);
                if (found == right.coefficient_names.end())
                    continue;
                int k = found - right.coefficient_names.begin();
                if (!equal_column(left.design, j, right, k))
                    continue;
                Vec positive = Vec::Zero(left.dimension()), negative = Vec::Zero(right.dimension());
                positive[j] = negative[k] = 1.0;
                model.shifts.push_back(
                    {left.name + "<->" + right.name + ":" + left.coefficient_names[j], a, b,
                     positive, negative});
            }
        }
}

} // namespace byom
