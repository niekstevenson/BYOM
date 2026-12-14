#include "r_api.hpp"
#include <byom/parameters.hpp>
#include <byom/prior.hpp>

using namespace Rcpp;
using namespace byom_r;
namespace {
struct DrawArray {
    NumericVector values;
    int chains, iterations, width;
    DrawArray(SEXP x, int expected) : values(x) {
        IntegerVector dim = values.attr("dim");
        if (dim.size() != 3 || dim[0] < 1 || dim[1] < 1 || dim[2] != expected)
            stop("draw arrays must have chain, iteration and model-coordinate dimensions");
        if (!std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); }))
            stop("draw arrays must contain finite coefficients");
        chains = dim[0]; iterations = dim[1]; width = dim[2];
    }
    byom::Vec row(int chain, int iteration) const {
        byom::Vec result(width);
        for (int j = 0; j < width; ++j)
            result[j] = values[chain + R_xlen_t(chains) * (iteration + R_xlen_t(iterations) * j)];
        return result;
    }
};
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
    auto model = model_value(graph);
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        stop("seed must be a nonnegative exactly represented integer");
    auto state = byom::sample_prior(model, iterations, uint64_t(seed), effects);
    return List::create(_["fixed"] = prior_array(state.fixed, fixed_names(model)),
                        _["effects"] = prior_array(state.effects, effects ? effect_names(model) : std::vector<std::string>{}),
                        _["covariance"] = prior_array(state.covariance, covariance_names(model)));
}

// [[Rcpp::export]]
Rcpp::List cpp_covariance_draws(Rcpp::List graph, SEXP coordinates) {
    const auto model = model_value(graph);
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

// [[Rcpp::export]]
SEXP cpp_draws(Rcpp::List graph, Rcpp::List draws, std::string selection,
               std::string scale, SEXP formula, SEXP mapping = R_NilValue,
               SEXP coefficients = R_NilValue) {
    using byom::DrawSelection; using byom::DrawScale;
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
    const bool coefficient = transformed == DrawScale::Coefficient;
    auto model = model_value(graph);
    const bool combined = coefficient && selected == DrawSelection::Combined;
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    if (coefficient && rhs) stop("a marginalization formula cannot be used on the coefficient scale");
    auto plan = coefficient ? byom::SummaryPlan{} : byom::summary_plan(model, rhs, selected, !Rf_isNull(mapping));
    std::unique_ptr<byom::DrawQuery> query;
    if (Rf_isNull(mapping)) {
        query = std::make_unique<byom::DrawQuery>(model, selected, transformed, std::move(plan));
        plan = query->plan();
    }
    byom::ObservationMapping* native = nullptr;
    std::vector<byom::MappingScratch> scratch;
    std::vector<byom::Mat> mapped;
    byom::Mat observation_values;
    byom::Vec candidate;
    NumericVector alpha;
    IntegerVector alpha_dim;
    if (!Rf_isNull(mapping)) {
        if ((selected != DrawSelection::Combined && selected != DrawSelection::Fixed) ||
            coefficient || TYPEOF(mapping) != EXTPTRSXP ||
            R_ExternalPtrTag(mapping) != Rf_install("byom_observation_mapping") ||
            !R_ExternalPtrAddr(mapping)) stop("invalid native observation mapping");
        native = static_cast<byom::ObservationMapping*>(R_ExternalPtrAddr(mapping));
        alpha = NumericVector(coefficients);
        alpha_dim = alpha.attr("dim");
        if (alpha_dim.size() != 4 || native->plans.size() != native->rows.size() ||
            native->groups.size() != native->plans.size() ||
            native->coefficients.size() < alpha_dim[3]) stop("invalid observation mapping dimensions");
        std::vector<int> seen(model.factor_count());
        for (int g = 0; g < int(native->plans.size()); ++g) {
            const auto& p = native->plans[g];
            if (p.rows != int(native->rows[g].size()) || int(p.output_names.size()) != 2 * model.response_count() ||
                int(p.coefficient_names.size()) != native->coefficients.size() ||
                native->groups[g] < 0 || native->groups[g] >= alpha_dim[2])
                stop("observation mapping does not match reporting rows or parameters");
            for (int r : native->rows[g]) {
                if (r < 0 || r >= model.factor_count() || seen[r]++) stop("invalid observation row index");
            }
            scratch.emplace_back(); p.prepare(scratch.back());
            mapped.emplace_back(p.rows, p.output_names.size());
        }
        if (std::find(seen.begin(), seen.end(), 0) != seen.end()) stop("observation mapping omits rows");
        candidate = native->coefficients;
        observation_values.resize(model.factor_count(), model.response_count());
    }
    DrawArray beta(draws["fixed"], model.fixed_dimension);
    DrawArray other(draws[by_level ? "effects" : "covariance"],
                    by_level ? model.effect_dimension : model.covariance_dimension);
    if (beta.chains != other.chains || beta.iterations != other.iterations)
        stop("joint draw arrays have different chain or iteration counts");
    const int C = beta.chains, N = beta.iterations;
    if (native && (alpha_dim[0] != C || alpha_dim[1] != N)) stop("mapping draws are not aligned");
    const int count = !coefficient ? plan.profiles.size() :
        combined ? query->coefficients().size() : model.terms.size();
    List output(count);
    CharacterVector names(count);
    std::vector<NumericVector> arrays;
    for (int b = 0; b < count; ++b) {
        std::vector<int> shape{C, N};
        List labels = List::create(R_NilValue, R_NilValue);
        if (coefficient) {
            if (combined) {
                const auto& layout = query->coefficients()[b];
                names[b] = layout.name;
                shape.push_back(layout.levels.size()); labels.push_back(wrap(layout.levels));
                shape.push_back(layout.columns.size()); labels.push_back(wrap(layout.columns));
            } else {
                const auto& term = model.terms[b];
                names[b] = term.name;
                if (by_level) {
                    shape.push_back(term.levels()); labels.push_back(wrap(term.level_names));
                }
                shape.push_back(term.dimension()); labels.push_back(wrap(term.coefficient_names));
                if (matrix_result) {
                    shape.push_back(term.dimension()); labels.push_back(wrap(term.coefficient_names));
                }
            }
        } else {
            const auto& profile = plan.profiles[b];
            names[b] = profile.name;
            std::vector<std::string> cells;
            for (const auto& cell : profile.cells) cells.push_back(cell.name);
            shape.push_back(cells.size()); shape.push_back(model.response_count());
            labels.push_back(wrap(cells)); labels.push_back(wrap(model.response_names));
            if (matrix_result) {
                shape.push_back(cells.size()); shape.push_back(model.response_count());
                labels.push_back(wrap(cells)); labels.push_back(wrap(model.response_names));
            }
        }
        R_xlen_t size = 1;
        for (int dimension : shape) size *= dimension;
        NumericVector values(size);
        values.attr("dim") = wrap(shape); values.attr("dimnames") = labels;
        output[b] = values;
        arrays.push_back(values);
    }
    for (int n = 0; n < N; ++n) {
        if (n % 64 == 0) Rcpp::checkUserInterrupt();
        for (int c = 0; c < C; ++c) {
            std::vector<byom::Mat> values;
            if (native) {
                for (int g = 0; g < int(native->plans.size()); ++g) {
                    for (int j = 0; j < alpha_dim[3]; ++j)
                        candidate[j] = alpha[c + R_xlen_t(C) * (n + R_xlen_t(N) *
                            (native->groups[g] + R_xlen_t(alpha_dim[2]) * j))];
                    native->plans[g].evaluate_into(candidate, scratch[g], mapped[g].data());
                    int start = transformed == DrawScale::Natural ? model.response_count() : 0;
                    for (int p = 0; p < model.response_count(); ++p)
                        for (int r = 0; r < mapped[g].rows(); ++r)
                            observation_values(native->rows[g][r], p) = mapped[g](r, start + p);
                }
                for (const auto& profile : plan.profiles) {
                    byom::Mat value = byom::Mat::Zero(profile.cells.size(), model.response_count());
                    for (int q = 0; q < int(profile.cells.size()); ++q) {
                        const auto& cell = profile.cells[q];
                        for (int r = 0; r < int(cell.rows.size()); ++r)
                            value.row(q) += cell.weights[r] * observation_values.row(cell.rows[r]);
                    }
                    values.push_back(std::move(value));
                }
            } else values = query->evaluate(beta.row(c, n), other.row(c, n));
            for (int b = 0; b < count; ++b)
                for (R_xlen_t k = 0; k < values[b].size(); ++k)
                    arrays[b][c + R_xlen_t(C) * (n + R_xlen_t(N) * k)] = values[b].data()[k];
        }
    }
    output.attr("names") = names;
    if (!coefficient && !rhs && (by_level || mean)) return output[0];
    return output;
}
