// [[Rcpp::depends(BYOM, RcppEigen, BH)]]
// [[Rcpp::plugins(cpp17)]]
#include <Rcpp.h>
#include <byom/observation.hpp>

// A unit-variance Gaussian observation. Its mean is the sum of the
// contributions of its parameter rows (usually just one).
// [[Rcpp::export]]
SEXP gaussian_observations(Rcpp::DataFrame data) {
    auto p = new byom::Observations;
    p->parameters = {"mu"};
    p->outcomes = {"y"};
    p->differentiable = true;
    auto y = Rcpp::as<std::vector<double>>(data["y"]);
    auto mean = [](const byom::Mat& x, const std::vector<int>& rows, int t) {
        return x.col(0).segment(rows[t], rows[t+1]-rows[t]).sum();
    };
    p->evaluate = [mean,y](const byom::ObservationBatch& batch, const byom::Mat& x,
                          std::vector<double>& ll, byom::Mat* gradient) {
        const auto& index = batch.index;
        const auto& rows = batch.offsets;
        for (int t = 0; t < int(index.size()); ++t) {
            if (batch.finished && batch.finished[t]) continue;
            double residual = y[index[t]] - mean(x, rows, t);
            ll[t] = -0.5 * (std::log(2*byom::pi) + residual*residual);
            if (gradient) gradient->col(0).segment(rows[t],rows[t+1]-rows[t]).setConstant(residual);
        }
    };
    p->simulate = [mean](const auto& index, const auto& rows, const byom::Mat& x,
                         byom::RNG& rng, const byom::Simulation& out, int draw) {
        for (int t = 0; t < int(index.size()); ++t)
            out(draw,t) = mean(x, rows, t) + byom::normal(rng);
    };
    return Rcpp::XPtr<byom::Observations>(p,true,Rf_install(byom::observation_tag));
}
