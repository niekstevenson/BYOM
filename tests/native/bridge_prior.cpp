#include <byom/bridge.hpp>
#include <byom/prior.hpp>
#include <byom/kernels.hpp>
#include "bridge_prior.hpp"
#include <atomic>
#include <iostream>

using namespace byom;
namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
double logdet(const Mat& x) {
    Mat lower = x.llt().matrixL();
    return 2 * lower.diagonal().array().log().sum();
}
double gaussian(const Vec& x, const Mat& lower) {
    return -.5 * (x.size() * std::log(2 * pi) +
        lower.triangularView<Eigen::Lower>().solve(x).squaredNorm()) -
        lower.diagonal().array().log().sum();
}
double inverse_wishart(const Mat& sigma, double v, const Mat& scale) {
    const int d = sigma.rows();
    double gamma = .25 * d * (d - 1) * std::log(pi);
    for (int j = 0; j < d; ++j) gamma += std::lgamma(.5 * (v - j));
    return .5 * v * logdet(scale) - .5 * v * d * std::log(2.) - gamma -
        .5 * (v + d + 1) * logdet(sigma) - .5 * (scale * sigma.inverse()).trace();
}
Model make_model(bool crossed) {
    Model model; model.response_names = {"a", "b"};
    for (int g = 0; g < 4; ++g) model.factors.push_back({"g" + std::to_string(g), 0, g, 1});
    FixedBlock fixed; fixed.name = "population"; fixed.coefficient_names = model.response_names;
    fixed.prior_mean = Vec::LinSpaced(2, -.2, .4);
    fixed.prior_covariance.resize(2, 2); fixed.prior_covariance << .8, .2, .2, 1.1;
    fixed.design.assign(4, Mat::Identity(2, 2)); model.fixed = {fixed};
    RandomTerm term; term.name = "group"; term.coefficient_names = model.response_names;
    term.membership.resize(4); term.membership << 0, 1, 2, 3;
    for (int g = 0; g < 4; ++g) term.level_names.push_back("g" + std::to_string(g));
    term.design.assign(4, Mat::Identity(2, 2)); term.covariance.df = 4.; term.covariance.scale.resize(2); term.covariance.scale << .5, .8;
    model.terms = {term};
    if (crossed) {
        term.name = "item"; term.coefficient_names = {"a"}; term.level_names = {"x", "y"};
        term.membership << 0, 1, 0, 1; term.design.assign(4, Mat::Ones(2, 1));
        term.covariance.df = 3.5; term.covariance.scale = Vec::Constant(1, 1.2); model.terms.push_back(term);
    }
    model.compile(); return model;
}
Mat pack(const Model& model, const State& state) {
    Mat rows(state.fixed.rows(), model.fixed_dimension + model.effect_dimension + model.covariance_dimension);
    rows << state.fixed, state.effects, state.covariance_coordinates; return rows;
}
void normalization() {
    Model model = make_model(true);
    Mat original = pack(model, sample_prior(model, 17, 2571));
    const int q = model.fixed_dimension + model.effect_dimension;
    for (double df : {.7, 2., 4.5}) {
        model.terms[0].covariance.df = df;
        bridge_detail::CollapsedPrior prior(model);
        Mat rows = prior.augment(original, 7781);
        Vec actual = prior.evaluate(rows), parallel = prior.evaluate(rows, 8);
        bridge_detail::PreparedPrior uncollapsed(model);
        Vec original_density = uncollapsed.evaluate(original);
        require((original_density - uncollapsed.evaluate(original, 8)).squaredNorm() == 0,
                "parallel uncollapsed prior density differs");
        require((rows.leftCols(q) - original.leftCols(q)).squaredNorm() == 0 &&
                    (rows - prior.augment(original, 7781)).squaredNorm() == 0,
                "auxiliary augmentation changed coefficients or is not reproducible");
        require((actual - parallel).squaredNorm() == 0, "parallel collapsed prior density differs");
        for (int i = 0; i < rows.rows(); ++i) {
            double expected = 0, original_expected = 0; int aux = q;
            for (const auto& block : model.fixed)
                expected += gaussian(rows.row(i).segment(block.offset, block.dimension()).transpose() -
                                     block.prior_mean, block.prior_cholesky);
            original_expected = expected;
            for (const auto& term : model.terms) {
                const int d = term.dimension(), n = term.levels(); const double v = term.covariance.df + d - 1;
                Mat lower = unpack_covariance(original.row(i).segment(q + term.covariance_offset,
                    term.covariance_dimension()).transpose(), d);
                Mat sigma = lower * lower.transpose(), scatter = Mat::Zero(d, d);
                Vec loga = rows.row(i).segment(aux, d).transpose(); aux += d;
                Mat scale = (2 * term.covariance.df * (-loga.array()).exp()).matrix().asDiagonal();
                for (int g = 0; g < n; ++g) {
                    Vec b = rows.row(i).segment(model.fixed_dimension + term.effect_offset + g * d, d).transpose();
                    scatter.noalias() += b * b.transpose();
                    double log_gaussian = gaussian(b, lower);
                    expected += log_gaussian; original_expected += log_gaussian;
                }
                // p(B,a) = p(B|Sigma) p(Sigma|a) p(a) / p(Sigma|B,a).
                expected += inverse_wishart(sigma, v, scale) - inverse_wishart(sigma, v + n, scale + scatter);
                const double log_aux = (-term.covariance.scale.array().log() - std::lgamma(.5) - .5 * loga.array() -
                                        (-loga.array()).exp() / term.covariance.scale.array().square()).sum();
                expected += log_aux;
                Vec rate = term.covariance.df * sigma.inverse().diagonal() + term.covariance.scale.array().square().inverse().matrix();
                const double shape = .5 * (term.covariance.df + d);
                const double log_conditional_aux = (shape * rate.array().log() - std::lgamma(shape) -
                    shape * loga.array() - rate.array() * (-loga.array()).exp()).sum();
                Vec packed = original.row(i).segment(q + term.covariance_offset, term.covariance_dimension()).transpose();
                double log_jacobian = d * std::log(2.) + (d + 1) * packed.head(d).sum();
                for (int j = 0, coordinate = d; j < d; ++j)
                    for (int k = 0; k < j; ++k)
                        log_jacobian -= (d - k) * std::log(std::cosh(packed[coordinate++]));
                original_expected += inverse_wishart(sigma, v, scale) + log_aux -
                                     log_conditional_aux + log_jacobian;
            }
            require(std::isfinite(actual[i]) && std::abs(actual[i] - expected) < 2e-9,
                    "collapsed prior differs from normalized Gaussian/IW/IG identity");
            require(std::isfinite(original_density[i]) && std::abs(original_density[i] - original_expected) < 2e-9,
                    "uncollapsed prior differs from normalized Gaussian/IW/IG identity");
        }
    }
}
void evidence() {
    Model model = make_model(false);
    constexpr int chains = 4, iterations = 4000, repetitions = 2;
    constexpr double constant = .3;
    Mat samples = pack(model, sample_prior(model, chains * iterations, 44538));
    Mat cached = Mat::Constant(samples.rows(), model.factor_count(), constant);
    std::atomic<uint64_t> rows{0}, calls{0}; Likelihood likelihood;
    likelihood.evaluate_worker = [&](int, const Mat& x, int) {
        rows.fetch_add(x.rows(), std::memory_order_relaxed);
        calls.fetch_add(1, std::memory_order_relaxed);
        return Vec::Constant(x.rows(), constant).eval();
    };
    likelihood.evaluate = [&](int index, const Mat& x) { return likelihood.evaluate_worker(index, x, 0); };
    auto result = warp_bridge(model, {likelihood}, samples, cached, chains, iterations, {8, repetitions, 98321});
    const uint64_t expected = model.factor_count() * chains * (iterations / 2) * (1 + 2 * repetitions);
    require((result.dimension == 12 || result.dimension == samples.cols()) && result.cost.factor_rows == expected && rows == expected &&
                result.cost.physical_callbacks == calls && result.cost.same_factor_grouped_rows == expected,
            "bridge dimension or likelihood accounting differs");
    for (const auto& estimate : result.estimates) {
        require(estimate.converged && std::isfinite(estimate.mcse) && estimate.mcse < .05 &&
                    std::abs(estimate.logml - model.factor_count() * constant) < 4 * estimate.mcse,
                "bridge differs from exact constant-likelihood evidence");
        std::cout << "Exact log evidence " << model.factor_count() * constant << ", estimate "
                  << estimate.logml << ", MCSE " << estimate.mcse << '\n';
    }
    std::cout << result.cost.factor_rows << " factor rows, " << result.cost.physical_callbacks
              << " callbacks, mean batch " << result.cost.mean_batch() << '\n';
}
}
int main() {
    normalization(); evidence();
    std::cout << "Normalized original/collapsed HW identities and exact prior evidence passed\n";
}
