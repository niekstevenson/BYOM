#include "r_api.hpp"
#include <byom/kernels.hpp>
#include <byom/summary.hpp>

using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_hypothesis_design(Rcpp::List graph, SEXP formula) {
    auto model = byom_r::model_value(graph);
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    const auto plan = byom::summary_plan(model, rhs, byom::DrawSelection::Mean);
    const auto& cells = plan.profiles.front().cells;
    const int Q = cells.size(), P = model.response_count();
    NumericMatrix out(Q * P, 1 + model.fixed_dimension);
    CharacterVector rows(Q * P), columns(1 + model.fixed_dimension);
    columns[0] = "(offset)";
    const auto names = byom_r::fixed_names(model);
    for (int j = 0; j < model.fixed_dimension; ++j) columns[j + 1] = names[j];
    for (int p = 0; p < P; ++p) for (int q = 0; q < Q; ++q) {
        const int target = q + Q * p;
        rows[target] = model.response_names[p] + (Q == 1 ? "" : "[" + cells[q].name + "]");
        for (int i = 0; i < int(cells[q].rows.size()); ++i) {
            const int row = cells[q].rows[i];
            const double weight = cells[q].weights[i];
            if (model.linear_offset.size()) out(target, 0) += weight * model.linear_offset(row, p);
            for (const auto& block : model.fixed)
                for (int j = 0; j < block.dimension(); ++j)
                    out(target, 1 + block.offset + j) += weight * block.design[row](p, j);
        }
    }
    out.attr("dimnames") = List::create(rows, columns);
    return out;
}

// [[Rcpp::export]]
Rcpp::List cpp_hypothesis_normal(Rcpp::List graph, Rcpp::List draws,
                                 Rcpp::NumericVector weights, double offset, double H0) {
    auto model = byom_r::model_value(graph);
    const byom::Vec w = byom_r::vector(weights);
    if (w.size() != model.fixed_dimension || !w.allFinite() ||
        !std::isfinite(offset) || !std::isfinite(H0))
        stop("affine hypotheses require finite weights, offset and null value");
    double prior_mean = offset, prior_variance = 0;
    int active = -1;
    bool multiple = false;
    for (int b = 0; b < static_cast<int>(model.fixed.size()); ++b) {
        const auto& block = model.fixed[b];
        const byom::Vec part = w.segment(block.offset, block.dimension());
        prior_mean += part.dot(block.prior_mean);
        prior_variance += (block.prior_cholesky.transpose() * part).squaredNorm();
        if (!part.isZero(0)) {
            multiple |= active >= 0;
            active = b;
        }
    }
    if (!(prior_variance > 0) || !std::isfinite(prior_variance))
        stop("the hypothesis must have a finite, positive prior variance");
    List out = List::create(_["prior_log_density"] = R::dnorm(H0, prior_mean, std::sqrt(prior_variance), true),
        _["prior_mean"] = prior_mean, _["prior_sd"] = std::sqrt(prior_variance),
        _["posterior_log_density"] = NA_REAL, _["method"] = "logspline");
    const byom::Association* association = nullptr;
    if (!multiple)
        for (const auto& candidate : model.associations)
            if (candidate.fixed == active) {
                association = &candidate;
                break;
            }
    if (!association) return out;

    const auto& block = model.fixed[active];
    const auto& term = model.terms[association->term];
    NumericVector beta = draws["fixed"], effects = draws["effects"], covariance = draws["covariance"];
    IntegerVector shape = beta.attr("dim");
    if (shape.size() != 3 || shape[0] < 1 || shape[1] < 1 || shape[2] != model.fixed_dimension)
        stop("posterior arrays do not match the model");
    const int chains = shape[0], iterations = shape[1];
    const R_xlen_t count = R_xlen_t(chains) * iterations;
    auto check_array = [&](const NumericVector& values, int width) {
        IntegerVector dim = values.attr("dim");
        if (dim.size() != 3 || dim[0] != chains || dim[1] != iterations || dim[2] != width ||
            !std::all_of(values.begin(), values.end(), [](double x) { return std::isfinite(x); }))
            stop("posterior arrays must have matching dimensions and finite values");
    };
    check_array(beta, model.fixed_dimension);
    check_array(effects, model.effect_dimension);
    check_array(covariance, model.covariance_dimension);
    auto row = [&](const NumericVector& values, R_xlen_t sample, int start, int width) {
        byom::Vec result(width);
        for (int j = 0; j < width; ++j) result[j] = values[sample + count * (start + j)];
        return result;
    };
    const byom::Vec contrast = w.segment(block.offset, block.dimension());
    const byom::Mat prior_precision = byom::precision(block.prior_cholesky);
    const byom::Vec prior_natural = prior_precision * block.prior_mean;
    NumericMatrix ordinates(chains, iterations);
    for (int n = 0; n < iterations; ++n) {
        if (n % 64 == 0) checkUserInterrupt();
        for (int c = 0; c < chains; ++c) {
            const R_xlen_t sample = c + R_xlen_t(chains) * n;
            const byom::Vec beta_draw = row(beta, sample, block.offset, block.dimension());
            const byom::Mat precision = byom::precision(byom::unpack_covariance(
                row(covariance, sample, term.covariance_offset, term.covariance_dimension()),
                term.dimension()));
            // Holding alpha_g = u_g + H_g beta fixes every likelihood predictor.
            byom::Mat Q = prior_precision;
            byom::Vec natural = prior_natural;
            if (association->maps.size() == 1) {
                const byom::Mat& H = association->maps.front();
                const byom::Mat projected = H.transpose() * precision;
                const byom::Mat information = term.levels() * projected * H;
                byom::Vec sum = byom::Vec::Zero(term.dimension());
                for (int g = 0; g < term.levels(); ++g)
                    sum += row(effects, sample, term.effect_offset + g * term.dimension(), term.dimension());
                Q += information;
                natural += information * beta_draw + projected * sum;
            } else {
                for (int g = 0; g < term.levels(); ++g) {
                    const byom::Mat& H = association->map(g);
                    const byom::Mat projected = H.transpose() * precision;
                    const byom::Mat information = projected * H;
                    Q += information;
                    natural += information * beta_draw + projected * row(effects, sample,
                        term.effect_offset + g * term.dimension(), term.dimension());
                }
            }
            const Eigen::LLT<byom::Mat> conditional(Q);
            const double mean = offset + contrast.dot(conditional.solve(natural));
            const double variance = contrast.dot(conditional.solve(contrast));
            ordinates(c, n) = R::dnorm(H0, mean, std::sqrt(variance), true);
        }
    }
    const Eigen::Map<const byom::Vec> logs(ordinates.begin(), ordinates.size());
    out["posterior_log_density"] = byom::logsumexp(logs) - std::log(double(count));
    out["conditional_log_density"] = ordinates;
    out["method"] = "conditional Gaussian";
    return out;
}
