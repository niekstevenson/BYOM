#include "r_api.hpp"
#include <byom/parameters.hpp>
#include <byom/prior.hpp>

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

// Keep only cells used on this page. Matrix columns index two cell/parameter pairs.
void select_cells(SummaryProfile& profile, Columns& columns, int parameters, bool matrix) {
    const R_xlen_t Q = profile.cells.size(), K = Q * parameters;
    std::vector<int> index(Q, -1);
    for (auto col : columns) {
        index[col % Q] = 0;
        if (matrix) index[(col / K) % Q] = 0;
    }
    std::vector<SummaryCell> cells;
    for (int q = 0; q < Q; ++q) {
        if (index[q] < 0) continue;
        index[q] = cells.size();
        cells.push_back(std::move(profile.cells[q]));
    }
    const R_xlen_t size = cells.size();
    auto position = [&](R_xlen_t k) { return index[k % Q] + size * (k / Q); };
    for (auto& col : columns)
        col = matrix ? position(col % K) + size * parameters * position(col / K) : position(col);
    profile.cells = std::move(cells);
}

// A mapping may depend on trial history. Run every row of each requested
// level's plan, even when the plot uses only its final observation.
struct MappedDraws {
    ObservationMapping& mapping;
    std::vector<int> active;
    std::vector<MappingScratch> scratch;
    std::vector<Mat> mapped, result;
    Mat observations;
    Vec candidate;
    int start;

    MappedDraws(ObservationMapping& m, const Model& report, const Model& source,
                const SummaryPlan& plan, DrawScale scale)
        : mapping(m), observations(report.factor_count(), report.response_count()),
          candidate(m.coefficients), start(scale == DrawScale::Natural ? report.response_count() : 0) {
        if (m.plans.size() != m.rows.size() || m.groups.size() != m.plans.size() ||
            candidate.size() < source.response_count()) stop("invalid observation mapping dimensions");
        std::vector<bool> needed(report.factor_count()), seen(report.factor_count());
        for (const auto& profile : plan.profiles) {
            result.emplace_back(profile.cells.size(), report.response_count());
            for (const auto& cell : profile.cells)
                for (int row : cell.rows) needed[row] = true;
        }
        for (int g = 0; g < int(m.plans.size()); ++g) {
            const auto& p = m.plans[g];
            if (p.rows != int(m.rows[g].size()) || int(p.output_names.size()) != 2 * report.response_count() ||
                int(p.coefficient_names.size()) != candidate.size() ||
                m.groups[g] < 0 || m.groups[g] >= source.factor_count())
                stop("observation mapping does not match reporting rows or parameters");
            bool used = false;
            for (int r : m.rows[g]) {
                if (r < 0 || r >= report.factor_count() || seen[r]) stop("invalid observation row index");
                seen[r] = true;
                used |= needed[r];
            }
            if (used) {
                active.push_back(g);
                p.prepare(scratch.emplace_back());
                mapped.emplace_back(p.rows, p.output_names.size());
            }
        }
        if (std::find(seen.begin(), seen.end(), false) != seen.end()) stop("observation mapping omits rows");
    }

    const std::vector<Mat>& evaluate(const Mat& alpha, const SummaryPlan& plan) {
        for (size_t i = 0; i < active.size(); ++i) {
            int g = active[i];
            candidate.head(alpha.cols()) = alpha.row(mapping.groups[g]).transpose();
            mapping.plans[g].evaluate_into(candidate, scratch[i], mapped[i].data());
            for (int p = 0; p < observations.cols(); ++p)
                for (int r = 0; r < mapped[i].rows(); ++r)
                    observations(mapping.rows[g][r], p) = mapped[i](r, start + p);
        }
        for (size_t b = 0; b < result.size(); ++b) {
            auto& value = result[b];
            value.setZero();
            for (int q = 0; q < value.rows(); ++q) {
                const auto& cell = plan.profiles[b].cells[q];
                for (int r = 0; r < int(cell.rows.size()); ++r)
                    value.row(q) += cell.weights[r] * observations.row(cell.rows[r]);
            }
        }
        return result;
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
    const bool native = !Rf_isNull(mapping), subset = !Rf_isNull(select);
    const bool simplify = !coefficient && !grouped && Rf_isNull(formula) && (by_level || mean);
    auto model = model_value(graph, coefficient ? ModelUse::Coefficients : ModelUse::Reporting);
    if (grouped) {
        combine_blocks(model);
        transformed = DrawScale::Linear;
    }
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    SummaryPlan plan;
    std::optional<DrawQuery> query;
    if (coefficient) query.emplace(model, selected, transformed, SummaryPlan{});
    else plan = summary_plan(model, rhs, selected, native || (by_level && !rhs && (grouped || subset)));

    const int count = !coefficient ? plan.profiles.size() :
        selected == DrawSelection::Combined ? query->coefficients().size() : model.terms.size();
    List axes(count);
    CharacterVector names(count);
    for (int b = 0; b < count; ++b) {
        if (!coefficient) {
            const auto& profile = plan.profiles[b];
            names[b] = grouped && !model.grouping_variables.empty() ? model.grouping_variables[0] : profile.name;
            CharacterVector cells(profile.cells.size());
            for (int i = 0; i < cells.size(); ++i) cells[i] = profile.cells[i].name;
            axes[b] = List::create(cells, model.response_names);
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
            if (!coefficient) select_cells(plan.profiles[b], selected_columns, model.response_count(), matrix_result);
        }
    }

    Model hierarchy;
    std::optional<MappedDraws> mapped;
    if (native) {
        if ((selected != DrawSelection::Combined && selected != DrawSelection::Fixed) ||
            coefficient || TYPEOF(mapping) != EXTPTRSXP ||
            R_ExternalPtrTag(mapping) != Rf_install("byom_observation_mapping") ||
            !R_ExternalPtrAddr(mapping)) stop("invalid native observation mapping");
        hierarchy = model_value(List(source), ModelUse::Reporting);
        combine_blocks(hierarchy);
        mapped.emplace(*static_cast<ObservationMapping*>(R_ExternalPtrAddr(mapping)),
                       model, hierarchy, plan, transformed);
        query.emplace(hierarchy, selected, DrawScale::Linear,
                      summary_plan(hierarchy, std::nullopt, DrawSelection::Combined, true));
    } else if (!coefficient) query.emplace(model, selected, transformed, std::move(plan));

    const auto& input = native ? hierarchy : model;
    DrawArray beta(draws["fixed"], input.fixed_dimension);
    const int C = beta.chains, N = beta.iterations;
    const R_xlen_t stride = R_xlen_t(C) * N;
    std::optional<DrawArray> other;
    if (by_level || query->needs_covariance()) {
        other.emplace(draws[by_level ? "effects" : "covariance_coordinates"],
                      by_level ? input.effect_dimension : input.covariance_dimension);
        if (other->chains != C || other->iterations != N)
            stop("joint draw arrays have different chain or iteration counts");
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
        const auto& raw = query->evaluate(fixed, extra);
        const auto& values = mapped ? mapped->evaluate(raw[0], plan) : raw;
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
