#include <byom/kernels.hpp>
#include <byom/prior.hpp>
#include <iostream>

using namespace byom;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}
Model prior_model() {
    Model model;
    model.response_names = {"a", "b", "c"};
    model.factors = {{"one", 0, 0, 1}, {"two", 0, 1, 1}};
    FixedBlock block;
    block.name = "population";
    block.coefficient_names = {"a", "b"};
    block.design.assign(2, Mat::Identity(3, 2));
    block.prior_mean.resize(2);
    block.prior_mean << 1., -.5;
    block.prior_covariance.resize(2, 2);
    block.prior_covariance << .25, .18, .18, .49;
    model.fixed.push_back(block);
    RandomTerm term;
    term.name = "participant";
    term.coefficient_names = model.response_names;
    term.level_names = {"one", "two"};
    term.membership = IVec::LinSpaced(2, 0, 1);
    term.design.assign(2, Mat::Identity(3, 3));
    term.covariance.df = 2.;
    term.covariance.scale.resize(3);
    term.covariance.scale << .4, .9, 1.3;
    model.terms.push_back(term);
    model.compile();
    return model;
}
} // namespace

int main() {
    Model model = prior_model();
    const int n = 12000;
    State draws = sample_prior(model, n, 61823);
    State population = sample_prior(model, 64, 61823, false);
    require((draws.fixed.topRows(64).array() == population.fixed.array()).all() &&
                (draws.covariance_coordinates.topRows(64).array() == population.covariance_coordinates.array()).all(),
            "omitting effects changed population prior draws");
    require(population.effects.rows() == 64 && population.effects.cols() == 0 &&
                draws.loglik.size() == 0 && draws.predictors.empty(),
            "prior generation evaluated the likelihood or retained omitted effects");

    // Whiten with the declared Gaussian covariance, not an empirical fit.
    Mat fixed =
        model.fixed[0]
            .prior_cholesky.triangularView<Eigen::Lower>()
            .solve((draws.fixed.rowwise() - model.fixed[0].prior_mean.transpose()).transpose())
            .transpose();
    Mat white(n, 6);
    Vec conditional_product(n);
    for (int i = 0; i < n; ++i) {
        Mat factor = unpack_covariance(draws.covariance_coordinates.row(i).transpose(), 3);
        for (int level = 0; level < 2; ++level)
            white.row(i).segment(3 * level, 3) =
                factor.triangularView<Eigen::Lower>()
                    .solve(draws.effects.row(i).segment(3 * level, 3).transpose())
                    .transpose();
        Mat covariance = factor * factor.transpose();
        double scale = std::sqrt(covariance(0, 0) * covariance(1, 1));
        double correlation = covariance(0, 1) / scale;
        conditional_product[i] =
            correlation * (draws.effects(i, 0) * draws.effects(i, 1) / scale - correlation);
    }
    double maximum = 0;
    for (const Mat *values : {&fixed, &white}) {
        for (int j = 0; j < values->cols(); ++j) {
            maximum = std::max(maximum, std::abs(values->col(j).mean()) * std::sqrt(n));
            for (int k = 0; k <= j; ++k) {
                double moment = values->col(j).dot(values->col(k)) / n;
                double target = j == k ? 1. : 0.;
                maximum = std::max(maximum,
                                   std::abs(moment - target) * std::sqrt(n / (j == k ? 2. : 1.)));
            }
        }
    }
    // Marginal HW scales are A_j |t_df|. For df=2,
    // P(tau_j <= A_j sqrt(2 p^2/(1-p^2))) = p, even in this 3D covariance prior.
    for (int j = 0; j < 3; ++j)
        for (double p : {.2, .5, .8}) {
            double quantile = model.terms[0].covariance.scale[j] * std::sqrt(2 * p * p / (1 - p * p));
            double observed =
                (draws.covariance_coordinates.col(j).array() <= std::log(quantile)).cast<double>().mean();
            maximum = std::max(maximum, std::abs(observed - p) / std::sqrt(p * (1 - p) / n));
        }
    // Given Sigma, E[u_0 u_1/(tau_0 tau_1)] = rho. Multiplying by rho
    // distinguishes effects drawn with Sigma from independent marginal normals.
    double mean = conditional_product.mean();
    double se =
        std::sqrt((conditional_product.array() - mean).square().sum() / (n * double(n - 1)));
    maximum = std::max(maximum, std::abs(mean) / se);
    require(maximum < 5., "prior moments differ from declared Gaussian/Huang-Wand law");
    bool rejected = false;
    try {
        sample_prior(model, 0, 1);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "zero prior draws accepted");
    std::cout << "Gaussian/Huang-Wand prior law passed; zero likelihood rows\n";
}
