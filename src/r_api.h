#pragma once
#include <Rcpp.h>
#include <byom/model.hpp>
#include <byom/coefficient_model.hpp>

// Shared conversions for the thin R interfaces. Numerical work stays in the core.
namespace byom { struct ObservationModel; struct Simulator; }
namespace byom_r {
SEXP observation_likelihood(byom::ObservationModel&&);
// A holdout only changes the weights of the original observations.
struct MaskedScore {
    std::function<byom::Vec(int,const byom::Mat&,int)> score;
    std::vector<const byom::MappingPlan*> plans;
    byom::Vec operator()(int f, const byom::Mat& rows) const { return score(f,rows,-1); }
};
const byom::MappingPlan* observation_plan(const byom::Likelihood&, int);
SEXP observation_simulator(byom::ObservationModel&&);
std::vector<byom::Mat> simulate_observations(const byom::Simulator&, const std::vector<byom::Mat>&, uint64_t, int);
inline uint64_t checked_seed(double seed) {
    if (!std::isfinite(seed) || seed < 0 || seed != std::floor(seed) || seed > 9007199254740991.)
        Rcpp::stop("seed must be a nonnegative exactly represented integer");
    return uint64_t(seed);
}

struct DrawArray {
    Rcpp::NumericVector values;
    int chains, iterations;
    DrawArray(SEXP x, int expected) : values(x) {
        Rcpp::IntegerVector dim = values.attr("dim");
        if (dim.size() != 3 || dim[0] < 1 || dim[1] < 1 || dim[2] != expected)
            Rcpp::stop("draw arrays must have chain, iteration and model-coordinate dimensions");
        chains = dim[0]; iterations = dim[1];
    }
    void match(const DrawArray& other) const {
        if (chains != other.chains || iterations != other.iterations)
            Rcpp::stop("joint draw arrays have different chain or iteration counts");
    }
    void read(R_xlen_t i, byom::Vec& row) const {
        const R_xlen_t stride = R_xlen_t(chains) * iterations;
        for (int j = 0; j < row.size(); ++j) row[j] = values[i + stride * j];
    }
};

std::vector<byom::ParameterDesign> read_designs(const Rcpp::List&);
byom::Mat matrix(SEXP);
byom::Vec vector(SEXP);
byom::DataFrame data_frame(SEXP);
Rcpp::List model_list(const byom::Model&);
Rcpp::List coefficient_report(const byom::Model&, const Rcpp::List&);
std::vector<byom::DerivedParameter> read_expressions(SEXP, const std::vector<std::string>&);
void parameter_options(byom::Model&, const Rcpp::List&);
enum class ModelUse { Sampling, Evaluation, Reporting, Coefficients, Prior };
byom::Model model_value(const Rcpp::List&, ModelUse use = ModelUse::Sampling,
                        const std::vector<byom::Likelihood>& providers = {});
std::vector<std::string> fixed_names(const byom::Model&);
std::vector<std::string> effect_names(const byom::Model&);
std::vector<std::string> covariance_names(const byom::Model&, bool coordinates);
std::vector<byom::Likelihood> likelihood_values(const byom::Model&, const Rcpp::List&);
Rcpp::List cost_list(const byom::Cost&);
}
