// One observation per factor, with one location parameter per candidate row.
// [[Rcpp::depends(BYOM, RcppEigen, BH)]]
// [[Rcpp::plugins(cpp17)]]
#include <Rcpp.h>
#include <byom/api.hpp>

// [[Rcpp::export]]
SEXP normal_likelihood_pointer(Rcpp::NumericVector observations, Rcpp::NumericVector scales) {
    byom::Vec y = Eigen::Map<byom::Vec>(observations.begin(), observations.size());
    byom::Vec sd = Eigen::Map<byom::Vec>(scales.begin(), scales.size());
    if (y.size() == 0 || sd.size() != y.size() || !y.allFinite() || !sd.allFinite() ||
        (sd.array() <= 0).any())
        Rcpp::stop("normal likelihood requires finite observations and positive scales");
    auto evaluate = [y = std::move(y), sd = std::move(sd)](int index, const byom::Mat& rows) -> byom::Vec {
        return (-0.5 * ((rows.col(0).array() - y[index]) / sd[index]).square() -
                std::log(sd[index]) - 0.5 * std::log(2 * byom::pi)).matrix();
    };
    auto callback = new byom::Likelihood{evaluate, {},
        [evaluate](int index, const byom::Mat& rows, int) { return evaluate(index, rows); },
        [evaluate](int index, const byom::Mat& rows, int) -> byom::Mat { return evaluate(index, rows); }};
    return Rcpp::XPtr<byom::Likelihood>(callback, true, Rf_install(byom::likelihood_pointer_tag));
}

// [[Rcpp::export]]
SEXP normal_simulator(double sd = 1) {
    if (!std::isfinite(sd) || sd <= 0) Rcpp::stop("sd must be positive");
    auto simulate = [sd](int, const byom::Mat& rows, byom::RNG& rng, const byom::Simulation& out) {
        std::normal_distribution<double> noise(0, sd);
        for (int i = 0; i < rows.rows(); ++i)
            for (int j = 0; j < out.observations; ++j)
                out(i, j) = rows(i, 0) + noise(rng);
    };
    auto callback = new byom::Simulator{{"score"}, simulate};
    return Rcpp::XPtr<byom::Simulator>(callback, true, Rf_install(byom::simulator_pointer_tag));
}

/*** R
normal_likelihood <- function(y, sd = 1) {
  if (!length(sd) %in% c(1L, length(y)))
    stop("sd must have length one or one value per observation")
  BYOM::native_likelihood(
    normal_likelihood_pointer(as.numeric(y), rep_len(as.numeric(sd), length(y))),
    data.frame(.factor = seq_along(y), .observation = 1L, .response = y),
    rebuild = function(data) {
      if (any(data$.observation != 1L)) stop("This example uses one score per factor")
      normal_likelihood(data$score, if (length(sd) == 1L) sd else sd[data$.data_index])
    })
}
*/
