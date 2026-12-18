#include "r_api.h"
#include <byom/parameters.hpp>
#include <byom/prior.hpp>
#include <memory>

using namespace Rcpp;
using namespace byom_r;
namespace {
NumericVector prior_array(const byom::Mat& x, const std::vector<std::string>& names) {
    NumericVector out(x.size());
    std::copy_n(x.data(), x.size(), out.begin());
    out.attr("dim") = IntegerVector::create(1, x.rows(), x.cols());
    if (!names.empty()) out.attr("dimnames") = List::create(R_NilValue, R_NilValue, names);
    return out;
}
}

// [[Rcpp::export]]
Rcpp::List cpp_prior(Rcpp::List graph, int iterations, double seed, bool effects) {
    auto model = model_value(graph, ModelUse::Prior);
    const auto random_seed = byom_r::checked_seed(seed);
    auto state = byom::sample_prior(model, iterations, random_seed, effects);
    return List::create(_["fixed"] = prior_array(state.fixed, fixed_names(model)),
                        _["effects"] = prior_array(state.effects, effects ? effect_names(model) : std::vector<std::string>{}),
                        _["covariance_coordinates"] = prior_array(state.covariance_coordinates, covariance_names(model, true)));
}

// [[Rcpp::export]]
Rcpp::NumericVector cpp_pack_covariance(Rcpp::NumericMatrix covariance) {
    byom::Mat sigma = byom_r::matrix(covariance);
    if (sigma.rows() != sigma.cols() || !sigma.allFinite() || !sigma.isApprox(sigma.transpose()))
        stop("Supply a finite symmetric covariance matrix");
    Eigen::LLT<byom::Mat> llt(sigma);
    if (llt.info() != Eigen::Success) stop("The generating covariance must be positive definite");
    const auto packed = byom::pack_covariance(llt.matrixL());
    return NumericVector(packed.data(), packed.data() + packed.size());
}

// [[Rcpp::export]]
Rcpp::List cpp_covariance_parameters(Rcpp::List graph, SEXP coordinates) {
    const auto model = model_value(graph, ModelUse::Coefficients);
    DrawArray draws(coordinates, model.covariance_dimension);
    const R_xlen_t n = R_xlen_t(draws.chains) * draws.iterations;
    List out;
    for (const auto& term : model.terms) {
        if (!term.covariance.custom()) continue;
        const auto& spec = term.covariance.model;
        List block;
        std::vector<NumericVector> arrays;
        int last = 0;
        for (const auto& p : spec.parameters) {
            last = std::max(last, p.output);
            std::vector<int> shape{draws.chains, draws.iterations, p.rows};
            List labels = List::create(R_NilValue, R_NilValue, R_NilValue);
            if (p.rows == term.dimension()) labels[2] = term.coefficient_names;
            if (p.cols > 1) { shape.push_back(p.cols); labels.push_back(R_NilValue); }
            NumericVector values(n * p.rows * p.cols);
            values.attr("dim") = wrap(shape);
            values.attr("dimnames") = labels;
            block[p.name] = values;
            arrays.push_back(values);
        }
        byom::Vec x(spec.width);
        std::vector<byom::Mat> values;
        for (R_xlen_t i = 0; i < n; ++i) {
            for (int j = 0; j < spec.width; ++j)
                x[j] = draws.values[i + n * (term.covariance_offset + j)];
            spec.evaluate(x, values, last, NA_REAL);
            for (size_t j = 0; j < arrays.size(); ++j) {
                const auto& y = values[spec.parameters[j].output];
                for (int k = 0; k < y.size(); ++k) arrays[j][i + n * k] = y(k);
            }
        }
        out[term.name] = block;
    }
    return out;
}

namespace {
using namespace byom;

// A blocked likelihood partitions a level's coefficient channels across factors.
// Combine those disjoint rows directly in the reporting model.
void combine_blocks(Model& model) {
    if (model.factors.empty() || model.factors.front().columns.empty()) return;
    const int G = model.terms.empty() ? 1 : model.terms.front().levels();
    for (const auto& factor : model.factors)
        if (factor.data_index < 0 || factor.data_index >= G)
            stop("invalid coefficient block index");
    auto combine = [&](auto& block) {
        std::vector<Mat> design(G, Mat::Zero(model.response_count(), block.dimension()));
        for (int f = 0; f < model.factor_count(); ++f) design[model.factors[f].data_index] += block.design[f];
        block.design = std::move(design);
    };
    for (auto& block : model.fixed) combine(block);
    for (auto& term : model.terms) {
        combine(term);
        term.membership = IVec::LinSpaced(G, 0, G - 1);
    }
    model.factors.clear();
    for (int g = 0; g < G; ++g)
        model.factors.push_back({model.terms.empty() ? "individual" : model.terms.front().level_names[g], 0, g});
}

using Columns = std::vector<R_xlen_t>;
} // namespace

// [[Rcpp::export]]
Rcpp::List cpp_parameter_grids(Rcpp::List graph, Rcpp::List predictors) {
    const auto model = model_value(graph, ModelUse::Reporting);
    auto vars = as<std::vector<std::vector<std::string>>>(predictors);
    auto grids = [&](bool natural) {
        auto rows = parameter_grids(model, vars, natural);
        List result(rows.size());
        for (int p = 0; p < result.size(); ++p) {
            auto& grid = rows[p];
            IntegerVector ids = wrap(grid.rows);
            ids.attr("names") = grid.labels;
            result[p] = ids;
        }
        return result;
    };
    List out = List::create(_["linear"] = grids(false));
    if (model.post_transform.size()) out["natural"] = grids(true);
    return out;
}

namespace {
// A mapping may depend on trial history. Run every row of each requested
// level's plan, even when the plot uses only its final observation.
struct MappedDraws {
    ObservationMapping& mapping;
    const Model& hierarchy;
    struct Group { int plan, factor; };
    std::vector<Group> active;
    std::vector<MappingScratch> scratch;
    Vec mapped;
    Mat observations;
    Vec candidate;
    int start;

    MappedDraws(ObservationMapping& m, const Model& report, const Model& source,
                const std::vector<int>& slots, IntegerVector factors, DrawScale scale)
        : mapping(m), hierarchy(source),
          observations(report.row_count(), report.response_count()),
          candidate(m.coefficients), start(scale == DrawScale::Natural ? report.response_count() : 0) {
        const int levels = factors.size() ? factors.size() : hierarchy.factor_count();
        const int width = factors.size() ? hierarchy.factors[factors[0]-1].columns.size() : hierarchy.response_count();
        if (m.plans.size() != m.rows.size() || m.groups.size() != m.plans.size() ||
            candidate.size() < width) stop("invalid observation mapping dimensions");
        std::vector<bool> seen(report.row_count());
        for (int g = 0; g < int(m.plans.size()); ++g) {
            const auto& p = m.plans[g];
            if (p.output_count() != int(m.rows[g].size()) || int(p.output_names.size()) != 2 * report.response_count() ||
                int(p.coefficient_names.size()) != candidate.size() ||
                m.groups[g] < 0 || m.groups[g] >= levels)
                stop("observation mapping does not match reporting rows or parameters");
            bool used = false;
            for (int r : m.rows[g]) {
                if (r < 0 || r >= report.row_count() || seen[r]) stop("invalid observation row index");
                seen[r] = true;
                used |= slots[r] >= 0;
            }
            if (used) {
                int level = m.groups[g];
                active.push_back({g, factors.size() ? factors[level] - 1 : level});
                p.prepare(scratch.emplace_back());
                const Eigen::Index size = p.output_count() * Eigen::Index(p.output_names.size());
                if (size > mapped.size()) mapped.resize(size);
            }
        }
        if (std::find(seen.begin(), seen.end(), false) != seen.end()) stop("observation mapping omits rows");
    }

    void evaluate(const Vec& fixed, const Vec& other) {
        for (size_t i = 0; i < active.size(); ++i) {
            auto [g, f] = active[i];
            const auto& columns = hierarchy.factors[f].columns;
            const int n = columns.empty() ? hierarchy.response_count() : columns.size();
            for (int j = 0; j < n; ++j) {
                const int p = columns.empty() ? j : columns[j];
                double value = 0;
                for (const auto& b : hierarchy.fixed)
                    value += b.design[f].row(p).dot(fixed.segment(b.offset, b.dimension()));
                if (other.size()) for (const auto& t : hierarchy.terms) {
                    const int k = t.effect_offset + t.membership[f] * t.dimension();
                    value += t.design[f].row(p).dot(other.segment(k, t.dimension()));
                }
                candidate[j] = value;
            }
            mapping.plans[g].evaluate_into(candidate, scratch[i], mapped.data());
            const auto& rows = mapping.rows[g];
            for (int p = 0; p < observations.cols(); ++p) {
                const double* values = mapped.data() + (start + p) * rows.size();
                for (size_t r = 0; r < rows.size(); ++r) observations(rows[r], p) = values[r];
            }
        }
    }
};

// A column references a parameter and either one stored design row or a
// weighted summary of rows. Only requested columns enter the numerical plan.
struct Column {
    int source, parameter, row;
    const SummaryCell* cell;
};
struct Axis {
    std::vector<std::string> labels, parameters;
    std::vector<Column> columns;
    int width = 0;
    List names() const {
        if (width) return List::create(labels, parameters);
        return List::create(labels);
    }
};

struct Report {
    std::vector<Model> designs;
    std::vector<SummaryPlan> summaries;
    std::vector<Axis> axes;
    ReportPlan plan;
    std::optional<Model> hierarchy;
    std::vector<std::unique_ptr<MappedDraws>> mappings;

    Report(List graphs, List mapping, DrawSelection selection, DrawScale scale,
           const std::optional<std::string>& rhs, bool subset) :
        designs(graphs.size()), summaries(graphs.size()), mappings(graphs.size()) {
        const bool individual = uses_effects(selection);
        const bool location = selection == DrawSelection::Mean || selection == DrawSelection::Fixed;
        std::map<std::string, int> profiles;
        CharacterVector keys = Rf_isNull(graphs.attr("names")) ? CharacterVector() : CharacterVector(graphs.names());
        for (int h = 0; h < graphs.size(); ++h) {
            List graph = graphs[h];
            auto& m = designs[h];
            m = model_value(graph, ModelUse::Reporting);
            const bool native = !Rf_isNull(mapping[h]);
            const bool distinct = !rhs && !individual && !native;
            const std::string prefix = keys.size() ? as<std::string>(keys[h]) + "." : "";
            auto& summary = summaries[h];
            List grids;
            if (distinct) {
                List index = graph["grids"];
                grids = index[scale == DrawScale::Natural && m.post_transform.size() ? "natural" : "linear"];
                if (location) summary.profiles.push_back({"all", {}, {}});
                else summary.profiles = grouping_profiles(m);
            } else summary = summary_plan(m, rhs, selection, native || (individual && !rhs && subset));
            if (summary.profiles.empty()) stop("This model has no random effects.");
            for (const auto& profile : summary.profiles) {
                auto [it, fresh] = profiles.try_emplace(profile.name, axes.size());
                if (fresh) {
                    axes.emplace_back();
                    plan.profiles.push_back({profile.name, profile.terms});
                }
                auto& axis = axes[it->second];
                bool rectangular = !keys.size();
                if (distinct)
                    for (int p = 1; rectangular && p < grids.size(); ++p)
                        rectangular = R_compute_identical(grids[0], grids[p], 0);
                if (rectangular) {
                    axis.width = m.response_count();
                    axis.parameters = m.response_names;
                    if (distinct) axis.labels = as<std::vector<std::string>>(IntegerVector(grids[0]).names());
                    else for (const auto& cell : profile.cells) axis.labels.push_back(cell.name);
                }
                for (int p = 0; p < m.response_count(); ++p) {
                    IntegerVector ids;
                    CharacterVector names;
                    if (distinct) {
                        ids = grids[p];
                        names = ids.names();
                    }
                    const int n = distinct ? ids.size() : profile.cells.size();
                    const auto name = prefix + m.response_names[p];
                    for (int q = 0; q < n; ++q) {
                        auto* cell = distinct ? nullptr : &profile.cells[q];
                        axis.columns.push_back({h, p, distinct ? ids[q] : -1, cell});
                        if (!rectangular) {
                            auto label = distinct ? as<std::string>(names[q]) : cell->name;
                            axis.labels.push_back(n == 1 && (distinct || label == "all") ? name :
                                                  name + "[" + label + "]");
                        }
                    }
                }
            }
        }
    }

    void prepare(List graphs, List mapping, SEXP source, DrawScale scale,
                 std::vector<Columns>& selected, bool matrix) {
        std::vector<std::vector<int>> slots;
        for (const auto& design : designs) slots.emplace_back(design.row_count(), -1);
        const Mat empty;
        SummaryCell single{"", {0}, Vec::Ones(1)};
        for (int b = 0; b < int(axes.size()); ++b) {
            const auto& axis = axes[b];
            const auto n = axis.columns.size();
            std::vector<int> index(n, selected.empty() ? 0 : -1);
            if (!selected.empty()) for (auto k : selected[b]) {
                index[k % n] = 0;
                if (matrix) index[k / n] = 0;
            }
            for (size_t k = 0; k < n; ++k) {
                if (index[k] < 0) continue;
                index[k] = plan.profiles[b].size();
                const auto& col = axis.columns[k];
                const int h = col.source;
                const auto& design = designs[h];
                single.rows[0] = col.row;
                const bool transform = scale == DrawScale::Natural && Rf_isNull(mapping[h]);
                plan.append(design, h, b, col.cell ? *col.cell : single, col.parameter,
                            transform ? design.post_transform : empty, slots[h]);
            }
            if (!selected.empty())
                for (auto& k : selected[b])
                    k = index[k % n] + (matrix ? R_xlen_t(plan.profiles[b].size()) * index[k / n] : 0);
        }
        for (int h = 0; h < graphs.size(); ++h) {
            SEXP pointer = mapping[h];
            if (Rf_isNull(pointer) || std::none_of(slots[h].begin(), slots[h].end(),
                                                   [](int slot) { return slot >= 0; })) continue;
            if (TYPEOF(pointer) != EXTPTRSXP || R_ExternalPtrTag(pointer) != Rf_install("byom_observation_mapping") ||
                !R_ExternalPtrAddr(pointer)) stop("invalid native observation mapping");
            List graph = graphs[h];
            IntegerVector factors;
            if (graph.containsElementNamed("factors_by_level")) factors = graph["factors_by_level"];
            if (!hierarchy) {
                hierarchy.emplace(model_value(List(source), ModelUse::Reporting));
                if (!factors.size()) combine_blocks(*hierarchy);
            }
            mappings[h] = std::make_unique<MappedDraws>(*static_cast<ObservationMapping*>(R_ExternalPtrAddr(pointer)),
                designs[h], *hierarchy, slots[h], factors, scale);
        }
        for (auto& row : plan.rows)
            if (const auto& m = mappings[row.source]) row.mapped = &m->observations;
        axes.clear();
        summaries.clear();
    }
};
} // namespace

// [[Rcpp::export]]
SEXP cpp_draws(Rcpp::List graph, Rcpp::List draws, std::string selection,
               std::string scale, SEXP formula, SEXP mapping = R_NilValue,
               SEXP source = R_NilValue, SEXP select = R_NilValue, bool grouped = false) {
    using namespace byom;
    DrawSelection selected;
    if (selection == "combined") selected = DrawSelection::Combined;
    else if (selection == "fixed") selected = DrawSelection::Fixed;
    else if (selection == "random") selected = DrawSelection::Random;
    else if (selection == "mean") selected = DrawSelection::Mean;
    else if (selection == "variance") selected = DrawSelection::Variance;
    else if (selection == "covariance") selected = DrawSelection::Covariance;
    else if (selection == "correlation") selected = DrawSelection::Correlation;
    else stop("unknown draw selection");
    DrawScale transformed;
    if (scale == "coefficient") transformed = DrawScale::Coefficient;
    else if (scale == "linear") transformed = DrawScale::Linear;
    else if (scale == "natural") transformed = DrawScale::Natural;
    else stop("unknown draw scale");
    const bool by_level = byom::uses_effects(selected);
    const bool mean = selected == DrawSelection::Mean || selected == DrawSelection::Fixed;
    const bool matrix_result = selected == DrawSelection::Covariance || selected == DrawSelection::Correlation;
    const bool coefficient = transformed == DrawScale::Coefficient && !grouped;
    const bool subset = !Rf_isNull(select);
    const bool simplify = !coefficient && !grouped && Rf_isNull(formula) && (by_level || mean);
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    std::optional<Report> report;
    std::optional<DrawQuery> query;
    Model hierarchy;
    if (coefficient || grouped) {
        hierarchy = model_value(graph, grouped ? ModelUse::Reporting : ModelUse::Coefficients);
        if (grouped) {
            combine_blocks(hierarchy);
            transformed = DrawScale::Linear;
            query.emplace(hierarchy, selected, transformed, summary_plan(hierarchy, rhs, selected, true));
        } else query.emplace(hierarchy, selected, transformed, SummaryPlan{});
    } else report.emplace(graph, List(mapping), selected, transformed, rhs, subset);
    const auto& model = report ? report->designs.front() : hierarchy;
    const int count = report ? report->axes.size() : grouped ? 1 :
        selected == DrawSelection::Combined ? query->coefficients().size() : model.terms.size();
    List axes(count);
    CharacterVector names(count);
    for (int b = 0; b < count; ++b) {
        if (report) {
            names[b] = report->plan.profiles[b].name;
            axes[b] = report->axes[b].names();
        } else if (grouped) {
            names[b] = model.grouping_variables.empty() ? "rows" : model.grouping_variables[0];
            CharacterVector levels(model.factor_count());
            for (int i = 0; i < levels.size(); ++i) levels[i] = model.factors[i].name;
            axes[b] = List::create(levels, model.response_names);
        } else if (selected == DrawSelection::Combined) {
            const auto& layout = query->coefficients()[b];
            names[b] = layout.name;
            axes[b] = List::create(layout.levels, layout.columns);
        } else {
            const auto& term = model.terms[b];
            names[b] = term.name;
            axes[b] = by_level ? List::create(term.level_names, term.coefficient_names)
                               : List::create(term.coefficient_names);
        }
    }
    if (!simplify) axes.attr("names") = names;
    std::vector<Columns> columns;
    if (subset) {
        List requested = Function(select)(axes);
        if (requested.size() != count) stop("invalid draw selection");
        for (int b = 0; b < count; ++b) {
            auto& selected_columns = columns.emplace_back(as<Columns>(requested[b]));
            R_xlen_t size = 1;
            for (SEXP dim : List(axes[b])) size *= Rf_xlength(dim);
            for (auto& col : selected_columns)
                if (--col < 0 || col >= (matrix_result ? size * size : size)) stop("invalid draw column");
        }
    }

    if (report) {
        report->prepare(graph, List(mapping), source, transformed, columns, matrix_result);
        query.emplace(model, selected, transformed, std::move(report->plan));
    }
    const auto& input = model;
    DrawArray beta(draws["fixed"], input.fixed_dimension);
    const int C = beta.chains, N = beta.iterations;
    const R_xlen_t stride = R_xlen_t(C) * N;
    std::optional<DrawArray> other;
    if (by_level || query->needs_covariance()) {
        other.emplace(draws[by_level ? "effects" : "covariance_coordinates"],
                      by_level ? input.effect_dimension : input.covariance_dimension);
        other->match(beta);
    }
    List output(count);
    std::vector<NumericVector> arrays;
    for (int b = 0; b < count; ++b) {
        std::vector<int> shape{C, N};
        List labels = List::create(R_NilValue, R_NilValue);
        R_xlen_t size = stride;
        if (subset) {
            size *= columns[b].size();
            shape.push_back(columns[b].size());
        } else {
            for (int j = 0; j <= int(matrix_result); ++j)
                for (SEXP axis : List(axes[b])) {
                    shape.push_back(Rf_length(axis));
                    labels.push_back(axis);
                    size *= Rf_length(axis);
                }
        }
        NumericVector values = no_init(size);
        values.attr("dim") = wrap(shape);
        if (!subset) values.attr("dimnames") = labels;
        output[b] = values;
        arrays.push_back(values);
    }
    Vec fixed(query->needs_fixed() ? input.fixed_dimension : 0);
    Vec extra(by_level ? input.effect_dimension : query->needs_covariance() ? input.covariance_dimension : 0);
    for (R_xlen_t i = 0; i < stride; ++i) {
        if (i % (64 * C) == 0) checkUserInterrupt();
        beta.read(i, fixed);
        if (other) other->read(i, extra);
        if (report) for (auto& m : report->mappings) if (m) m->evaluate(fixed, extra);
        const auto& values = query->evaluate(fixed, extra);
        for (int b = 0; b < count; ++b) {
            const auto* data = values[b].data();
            if (subset) {
                for (size_t k = 0; k < columns[b].size(); ++k)
                    arrays[b][i + stride * k] = data[columns[b][k]];
            } else {
                for (R_xlen_t k = 0; k < values[b].size(); ++k)
                    arrays[b][i + stride * k] = data[k];
            }
        }
    }
    if (simplify && !subset) return output[0];
    output.attr("names") = names;
    return output;
}
