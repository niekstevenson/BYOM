#include "r_api.hpp"
#include "scatter.hpp"
#include <byom/kernels.hpp>
#include <byom/summary.hpp>
#include <byom/moments.hpp>

using namespace Rcpp;

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_hypothesis_design(Rcpp::List graph, SEXP formula) {
    auto model = byom_r::model_value(graph, byom_r::ModelUse::Reporting);
    std::optional<std::string> rhs;
    if (!Rf_isNull(formula)) rhs = as<std::string>(formula);
    // Keep a source row for each label. Different conditions can share a design.
    const auto plan = byom::summary_plan(model, rhs, byom::DrawSelection::Mean, rhs.has_value());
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
    if (rhs) {
        IntegerVector source(Q);
        for (int q = 0; q < Q; ++q) source[q] = cells[q].rows.front() + 1;
        out.attr("rows") = source;
    }
    return out;
}

// [[Rcpp::export]]
Rcpp::List cpp_prior_design(Rcpp::List graph) {
    using namespace byom;
    auto model = byom_r::model_value(graph, byom_r::ModelUse::Reporting);
    const int P = model.response_count(), D = model.fixed_dimension;
    // Keep distinct fixed predictions within each observed condition. In
    // particular, a participant covariate can enter through a mean design.
    std::string rhs;
    for (const auto& entry : model.design_data.columns)
        if (std::find(model.grouping_variables.begin(), model.grouping_variables.end(),
                      entry.first) == model.grouping_variables.end())
            rhs += (rhs.empty() ? "" : "+") + entry.first;
    if (!model.design_data.rows) model.design_data.rows = model.factor_count();
    const auto plan = summary_plan(model, rhs.empty() ? "1" : rhs, DrawSelection::Fixed, true);
    std::vector<int> rows;
    std::vector<double> weights;
    Mat design(P, D + 1);
    for (const auto& cell : plan.profiles.front().cells) {
        std::map<std::vector<double>, int> seen;
        for (int row : cell.rows) {
            design.col(0).setZero();
            if (model.linear_offset.size()) design.col(0) = model.linear_offset.row(row).transpose();
            for (const auto& b : model.fixed)
                design.middleCols(1 + b.offset, b.dimension()) = b.design[row];
            auto slot = seen.try_emplace(std::vector<double>(design.data(), design.data() + design.size()), rows.size());
            if (slot.second) {
                rows.push_back(row + 1);
                weights.push_back(0);
            }
            weights[slot.first->second] += 1;
        }
        for (const auto& slot : seen) weights[slot.second] /= cell.rows.size();
    }
    List matrices(P);
    for (int p = 0; p < P; ++p) {
        NumericMatrix x(rows.size(), D + 1);
        for (int i = 0; i < int(rows.size()); ++i) {
            const int row = rows[i] - 1;
            if (model.linear_offset.size()) x(i, 0) = model.linear_offset(row, p);
            for (const auto& b : model.fixed)
                for (int j = 0; j < b.dimension(); ++j) x(i, 1 + b.offset + j) = b.design[row](p, j);
        }
        matrices[p] = x;
    }
    matrices.attr("names") = model.response_names;
    return List::create(_["rows"] = rows, _["weights"] = weights, _["designs"] = matrices);
}

// [[Rcpp::export]]
Rcpp::List cpp_probit_moments(Rcpp::NumericVector mean, Rcpp::NumericMatrix cov) {
    const byom::LinkTransform link{byom::Link::Probit};
    const int n = mean.size();
    if (cov.nrow() != n || cov.ncol() != n) stop("Expected a square covariance for the supplied means");
    NumericVector m(n);
    NumericMatrix v(n, n);
    for (int i = 0; i < n; ++i) {
        m[i] = byom::gaussian_mean(mean[i], cov(i, i), link).value();
        for (int j = 0; j <= i; ++j)
            v(i, j) = v(j, i) = byom::gaussian_covariance(mean[i], cov(i, i), link,
                mean[j], cov(j, j), link, cov(i, j)).value();
    }
    return List::create(_["mean"] = m, _["cov"] = v);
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
    NumericVector beta = draws["fixed"], effects = draws["effects"], covariance = draws["covariance_coordinates"];
    IntegerVector shape = beta.attr("dim");
    if (shape.size() != 3 || shape[0] < 1 || shape[1] < 1 || shape[2] != model.fixed_dimension)
        stop("posterior arrays do not match the model");
    const int chains = shape[0], iterations = shape[1];
    const R_xlen_t count = R_xlen_t(chains) * iterations;
    auto check_array = [&](const NumericVector& values, int width) {
        IntegerVector dim = values.attr("dim");
        if (dim.size() != 3 || dim[0] != chains || dim[1] != iterations || dim[2] != width)
            stop("posterior arrays must have matching dimensions");
    };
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
            const byom::Mat precision = byom::precision(term.covariance.factor(
                row(covariance, sample, term.covariance_offset, term.covariance_dimension())));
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

// [[Rcpp::export]]
Rcpp::List cpp_hypothesis_covariance(Rcpp::List graph, Rcpp::List draws, int block,
                                    Rcpp::IntegerVector index, std::string selection,
                                    double H0, double seed) {
    using namespace byom;
    const auto model = byom_r::model_value(graph, byom_r::ModelUse::Coefficients);
    const auto& term = model.terms.at(block - 1);
    const auto& prior = term.covariance;
    const int d = term.dimension(), n = term.levels();
    const bool variance = selection == "variance", ratio = selection == "sd_ratio",
               correlation = selection == "correlation";
    if (prior.custom() || index.size() != (variance ? 1 : 2) ||
        is_true(any(index < 1)) || is_true(any(index > d)))
        stop("invalid random coefficient selection");
    int i = index[0] - 1, j = variance ? i : index[1] - 1;
    if (!ratio && j < i) std::swap(i, j);
    byom_r::DrawArray coordinates(draws["covariance_coordinates"], model.covariance_dimension);
    const R_xlen_t count = R_xlen_t(coordinates.chains) * coordinates.iterations;
    NumericVector values(count);
    List out = List::create(_["values"] = values);
    const bool conditional = prior.conjugate();
    NumericMatrix logs;
    NumericVector effects, transformed;
    if (conditional) {
        byom_r::DrawArray b(draws["effects"], model.effect_dimension);
        if (b.chains != coordinates.chains || b.iterations != coordinates.iterations)
            stop("posterior arrays must have matching dimensions");
        effects = b.values;
        logs = NumericMatrix(b.chains, b.iterations);
        out["conditional_log_density"] = logs;
    } else if (variance || ratio || correlation) {
        transformed = NumericVector(count);
        out["transformed"] = transformed;
    }

    // Given deviations and auxiliaries, the two selected rows and columns
    // follow IW_2(m, S). Only their entries of S = B'B + 2 df diag(1/a) matter.
    const double m = prior.df + n + 1;
    const double log_beta = conditional && (ratio || correlation)
        ? R::lbeta(.5, .5 * (ratio ? m : m - 1)) : 0;
    const auto key = byom_r::checked_seed(seed);
    std::seed_seq sequence{uint32_t(key), uint32_t(key >> 32), uint32_t(20261006), uint32_t(2)};
    RNG rng(sequence);
    Vec packed(term.covariance_dimension()), column(d);
    Mat L(d, d);
    // Solve only for the one or two precision diagonals needed by this test.
    auto diagonal = [&](int h) {
        column.setZero();
        column[h] = 1;
        L.triangularView<Eigen::Lower>().solveInPlace(column);
        return 2 * prior.df * byom::detail::hw_inverse_auxiliary(
            rng, d, prior.df, prior.scale[h], column.squaredNorm());
    };
    for (R_xlen_t k = 0; k < count; ++k) {
        if (k % 4096 == 0) checkUserInterrupt();
        const auto start = k + count * term.covariance_offset;
        if (variance || ratio) {
            const double first = coordinates.values[start + count * i];
            const double value = variance ? 2 * first : first - coordinates.values[start + count * j];
            values[k] = std::exp(value);
            if (!conditional) {
                transformed[k] = value;
                continue;
            }
        }
        coordinates.read(start, packed);
        if (correlation && !conditional) packed.head(d).setZero();
        unpack_covariance(packed, d, L);
        double residual = 0;
        if (!variance && !ratio) {
            const double xy = L.row(i).dot(L.row(j));
            values[k] = xy;
            if (correlation) {
                const double v = L.row(i).squaredNorm();
                if (!conditional || H0 != 0)
                    residual = (L.row(j) - L.row(i) * (xy / v)).stableNorm();
                if (!conditional) transformed[k] = std::asinh(xy / (std::sqrt(v) * residual));
                values[k] = std::clamp(xy / std::sqrt(v) / L.row(j).norm(), -1., 1.);
            }
        }
        if (!conditional) continue;
        const double first = diagonal(std::min(i, j));
        const double second = variance ? 0 : diagonal(std::max(i, j));
        double x = i <= j ? first : second, xy = 0, remainder = i <= j ? second : first;
        // Update the residual sum of squares directly. Subtracting xy^2 / x
        // from y loses precision for almost perfectly correlated effects.
        for (int g = 0; g < n; ++g) {
            const auto offset = k + count * (term.effect_offset + g * d);
            const double a = effects[offset + count * i];
            const double next = x + a * a;
            if (!variance) {
                const double b = effects[offset + count * j];
                const double error = b - a * (xy / x);
                remainder += (x / next) * error * error;
                xy += a * b;
            }
            x = next;
        }
        if (variance) {
            logs[k] = R::dgamma(1 / H0, .5 * (m - 1), 2 / x, true) - 2 * std::log(H0);
            continue;
        }
        const double slope = xy / x, y = remainder + xy * slope;
        if (ratio) {
            // The SD ratio is the ratio of lengths of two correlated
            // Gaussian vectors in the Wishart precision matrix.
            const double t = std::log(H0) + .5 * (std::log(y) - std::log(x));
            const double s = std::sinh(t), det = remainder / y;
            logs[k] = std::log(std::cosh(t)) - std::log(H0) - log_beta -
                .5 * std::log(det) - .5 * (m + 1) * std::log1p(s * s / det);
        } else if (correlation && H0 == 0) {
            logs[k] = .5 * m * std::log(remainder / y) - log_beta;
        } else {
            // Regress j on i. The slope is Student t marginally and
            // Gaussian given the residual variance. Include the Jacobian.
            const double v = L.row(i).squaredNorm();
            if (correlation) {
                const double scale = std::sqrt(x / v);
                logs[k] = R::dnorm(H0 * scale / std::sqrt(1 - H0 * H0),
                                   slope * std::sqrt(x) / residual, 1, true) +
                    std::log(scale) - 1.5 * std::log1p(-H0 * H0);
            } else {
                const double scale = v * std::sqrt(remainder / (m * x));
                logs[k] = R::dt((H0 - v * slope) / scale, m, true) - std::log(scale);
            }
        }
    }
    return out;
}
