// Compile with Rcpp::sourceCpp("examples/custom_likelihood.cpp") after
// installing BYOM. The fitted loop calls this compiled function directly.
// [[Rcpp::depends(BYOM, RcppEigen, BH)]]
// [[Rcpp::plugins(cpp17)]]
#include <Rcpp.h>
#include <byom/api.hpp>

// [[Rcpp::export]]
SEXP quartic_likelihood_pointer(Rcpp::NumericVector observations) {
    std::vector<double> y(observations.begin(), observations.end());
    auto callback = new byom::Likelihood{[y](int index, const byom::Mat &parameters) {
        if (index < 0 || index >= static_cast<int>(y.size()) || parameters.cols() != 1)
            throw std::invalid_argument(
                "quartic provider expects one parameter and a valid data index");
        byom::Vec result(parameters.rows());
        for (int i = 0; i < parameters.rows(); ++i) {
            double residual = parameters(i, 0) - y[index];
            result[i] = -0.5 * residual * residual - 0.025 * std::pow(residual, 4);
        }
        return result;
    }, {}};
    return Rcpp::XPtr<byom::Likelihood>(callback, true, Rf_install(byom::likelihood_pointer_tag));
}
