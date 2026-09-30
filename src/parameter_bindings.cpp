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
SEXP cpp_draws(Rcpp::List graph, Rcpp::List draws, std::string selection,
               std::string scale, SEXP formula) {
    using byom::DrawSelection; using byom::DrawScale;
    DrawSelection selected;
    if (selection == "individual") selected = DrawSelection::Individual;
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
    const bool individual = selected == DrawSelection::Individual;
    const bool mean = selected == DrawSelection::Mean;
    const bool matrix_result = selected == DrawSelection::Covariance || selected == DrawSelection::Correlation;
    const bool coefficient = transformed == DrawScale::Coefficient;
    auto model = model_value(graph);
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    if (coefficient && rhs) stop("a marginalization formula cannot be used on the coefficient scale");
    byom::DrawQuery query(model, selected, transformed,
        coefficient ? byom::SummaryPlan{} : byom::summary_plan(model, rhs, selected));
    const auto& plan = query.plan();
    DrawArray beta(draws["fixed"], model.fixed_dimension);
    DrawArray other(draws[individual ? "effects" : "covariance"],
                    individual ? model.effect_dimension : model.covariance_dimension);
    if (beta.chains != other.chains || beta.iterations != other.iterations)
        stop("joint draw arrays have different chain or iteration counts");
    const int C = beta.chains, N = beta.iterations;
    const int count = coefficient ? (mean ? 1 : model.terms.size()) : plan.profiles.size();
    List output(count);
    CharacterVector names(count);
    std::vector<NumericVector> arrays;
    for (int b = 0; b < count; ++b) {
        std::vector<int> shape{C, N};
        List labels = List::create(R_NilValue, R_NilValue);
        if (coefficient) {
            if (mean) {
                shape.push_back(model.fixed_dimension); labels.push_back(wrap(fixed_names(model)));
                names[b] = "mean";
            } else {
                const auto& term = model.terms[b];
                names[b] = term.name;
                if (individual) {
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
            auto values = query.evaluate(beta.row(c, n), other.row(c, n));
            for (int b = 0; b < count; ++b)
                for (R_xlen_t k = 0; k < values[b].size(); ++k)
                    arrays[b][c + R_xlen_t(C) * (n + R_xlen_t(N) * k)] = values[b].data()[k];
        }
    }
    output.attr("names") = names;
    if ((coefficient && mean) || (!coefficient && !rhs && (individual || mean))) return output[0];
    return output;
}
