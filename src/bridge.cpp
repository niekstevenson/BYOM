#include <byom/bridge.hpp>
#include <byom/bridge_evaluator.hpp>
#include <byom/diagnostics.hpp>
#include <byom/parallel.hpp>
#include "bridge_prior.hpp"
#include "bridge_transport.hpp"
#include <tbb/global_control.h>

namespace byom {
namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
double logadd(double a, double b) {
    if (a == neg_inf) return b;
    if (b == neg_inf) return a;
    const double m = std::max(a, b);
    return m + std::log1p(std::exp(-std::abs(a - b)));
}
double log_sigmoid(double x) { return -std::max(-x, 0.) - std::log1p(std::exp(-std::abs(x))); }

} // namespace

using bridge_detail::Warp;
using bridge_detail::fit_warp;
Warp bridge_detail::fit_warp(const Mat& samples, int chains, int iterations, int cores) {
    const int half = iterations / 2, n = chains * half, d = samples.cols();
    Mat x(n, d);
    for (int c = 0; c < chains; ++c) x.middleRows(c * half, half) = samples.middleRows(c * iterations, half);
    Warp warp;
    warp.mean = x.colwise().mean();
    x.rowwise() -= warp.mean.transpose();
    Vec scale = (x.colwise().squaredNorm().array() / (n - 1)).sqrt().matrix();
    if (!scale.allFinite() || (scale.array() <= 0).any())
        throw std::invalid_argument("bridge fitting draws need finite, nonzero variance in every coefficient");
    x.array().rowwise() /= scale.transpose().array();
    Mat covariance(d, d);
    constexpr int block = 32;
    parallel_for(cores, (d + block - 1) / block, [&](int i) {
        const int begin = i * block, count = std::min(block, d - begin);
        covariance.middleRows(begin, count).noalias() = x.middleCols(begin, count).transpose() * x / (n - 1);
    });
    // OAS on standardized coordinates; it regularizes the proposal, never the target.
    const double trace = covariance.trace(), square = covariance.squaredNorm();
    const double denominator = (n + 1. - 2. / d) * (square - trace * trace / d);
    warp.shrinkage = denominator > 0 ? std::min(1., ((1. - 2. / d) * square + trace * trace) / denominator) : 1.;
    covariance *= 1. - warp.shrinkage;
    covariance.diagonal().array() += warp.shrinkage * trace / d;
    Eigen::LLT<Mat> decomposition(covariance);
    if (decomposition.info() != Eigen::Success)
        throw std::runtime_error("bridge proposal covariance could not be factored");
    warp.factor = decomposition.matrixL();
    warp.factor.array().colwise() *= scale.array();
    warp.log_jacobian = warp.factor.diagonal().array().log().sum();
    return warp;
}

namespace {
struct Representation {
    const Model& model;
    std::vector<int> free_columns;
    std::unique_ptr<bridge_detail::PreparedPrior> conditional_prior;
    std::unique_ptr<bridge_detail::CollapsedPrior> collapsed_prior;
    std::unique_ptr<bridge_detail::ConditionalTransport> conditional;
    std::unique_ptr<bridge_detail::PredictorTransport> predictor;
    std::unique_ptr<bridge_detail::TriangularShear> shear;
    std::unique_ptr<bridge_detail::PowerWarp> power;
    Mat augmented, samples;
    const Mat& original;
    Vec inverse_jacobian;
    Warp warp;

    Representation(const Model& model, const bridge_detail::PredictorBasis* basis, const Mat& source, const Mat& cached,
                   int chains, int iterations, const BridgeOptions& options)
        : model(model), original(basis ? augmented : source) {
        const int cores = options.cores;
        if (basis) {
            collapsed_prior = std::make_unique<bridge_detail::CollapsedPrior>(model);
            augmented = collapsed_prior->augment(source, options.seed);
        } else {
            conditional_prior = std::make_unique<bridge_detail::PreparedPrior>(model);
        }
        // The density includes measured deviations, but both maps act only on free coordinates.
        if (std::any_of(model.terms.begin(), model.terms.end(),
                        [](const RandomTerm& t) { return t.observed.size(); })) {
            for (int j = 0; j < model.fixed_dimension; ++j) free_columns.push_back(j);
            for (const auto& term : model.terms)
                for (int g = 0; g < term.levels(); ++g)
                    for (int j = 0; j < term.latent_dimension(); ++j)
                        free_columns.push_back(model.fixed_dimension + term.effect_offset + g * term.dimension() + j);
            for (int j = model.fixed_dimension + model.effect_dimension; j < original.cols(); ++j)
                free_columns.push_back(j);
            samples.resize(original.rows(), free_columns.size());
            for (int j = 0; j < samples.cols(); ++j) samples.col(j) = original.col(free_columns[j]);
        } else samples = original;

        if (basis) {
            predictor = std::make_unique<bridge_detail::PredictorTransport>(model, *basis, samples, chains, iterations, cores);
            predictor->transform(samples, true, cores, &inverse_jacobian);
            shear = std::make_unique<bridge_detail::TriangularShear>(samples, predictor->metadata(), chains, iterations, cores);
            shear->transform(samples, true, cores);
        } else {
            auto guide = bridge_detail::fit_training_guide(model, source, cached, chains, iterations, cores);
            conditional = std::make_unique<bridge_detail::ConditionalTransport>(model, guide, cores);
            conditional->transform(samples, true, cores, &inverse_jacobian);
        }
        power = std::make_unique<bridge_detail::PowerWarp>(samples, chains, iterations, cores);
        Vec jacobian;
        power->transform(samples, true, cores, &jacobian);
        inverse_jacobian += jacobian;
        warp = fit_warp(samples, chains, iterations, cores);
    }
    Vec prior_density(const Mat& x, int cores) const {
        return collapsed_prior ? collapsed_prior->evaluate(x, cores) : conditional_prior->evaluate(x, cores);
    }
    void decode(Mat& x, Vec& jacobian, int cores) const {
        power->transform(x, false, cores, &jacobian);
        Vec coordinate_jacobian;
        if (predictor) {
            shear->transform(x, false, cores);
            predictor->transform(x, false, cores, &coordinate_jacobian);
        } else conditional->transform(x, false, cores, &coordinate_jacobian);
        jacobian += coordinate_jacobian;
        if (!free_columns.empty()) {
            Mat full(x.rows(), original.cols());
            for (int j = 0; j < x.cols(); ++j) full.col(free_columns[j]) = x.col(j);
            for (const auto& t : model.terms) if (t.observed.size()) {
                const int offset = model.fixed[t.observed_fixed].offset;
                for (int g = 0; g < t.levels(); ++g)
                    for (int j = 0; j < t.observed.cols(); ++j)
                        full.col(model.fixed_dimension + t.effect_offset + g * t.dimension() + t.latent_dimension() + j)
                            = t.observed(g, j) - full.col(offset + j).array();
            }
            x.swap(full);
        }
    }
    Mat whiten(const Mat& x, int cores) const {
        Mat white = (x.rowwise() - warp.mean.transpose()).transpose();
        parallel_for(cores, (x.rows() + 63) / 64, [&](int task) {
            const int first = task * 64, length = std::min(64, int(x.rows()) - first);
            auto block = white.middleCols(first, length);
            warp.factor.triangularView<Eigen::Lower>().solveInPlace(block);
        });
        return white;
    }
    std::pair<double, double> validation_score(const Mat& cached, int chains, int iterations, int cores) const {
        const int half = iterations / 2, count = iterations - half;
        const double constant = warp.log_jacobian + .5 * samples.cols() * std::log(2 * pi);
        Vec log_weights(chains * count);
        for (int c = 0; c < chains; ++c) {
            const int begin = c * iterations + half;
            Vec target = prior_density(original.middleRows(begin, count), cores) +
                         cached.middleRows(begin, count).rowwise().sum();
            Mat white = whiten(samples.middleRows(begin, count), cores);
            log_weights.segment(c * count, count) = -.5 * (target.array() +
                inverse_jacobian.segment(begin, count).array() + constant +
                .5 * white.colwise().squaredNorm().transpose().array());
        }
        // E_posterior[sqrt(proposal / target)] = Hellinger affinity / sqrt(evidence).
        const double score = -2 * (logsumexp(log_weights) - std::log(double(log_weights.size())));
        const int q = log_weights.size() / 4;
        double *begin = log_weights.data(), *end = begin + log_weights.size();
        std::nth_element(begin, begin + q, end);
        std::nth_element(begin + q, end - q - 1, end);
        return {score, 2 * (*(end - q - 1) - begin[q]) / 1.349};
    }
};

bool select_representation(Vec& scores, const Model& model, const bridge_detail::PredictorBasis* basis, const Mat& source, const Mat& cached,
                          int chains, int iterations, const BridgeOptions& options) {
    const int half = iterations / 2;
    Mat training(chains * half, source.cols()), logs(chains * half, cached.cols());
    for (int c = 0; c < chains; ++c) {
        training.middleRows(c * half, half) = source.middleRows(c * iterations, half);
        logs.middleRows(c * half, half) = cached.middleRows(c * iterations, half);
    }
    // Under a Gaussian log ratio with SD s the affinity is exp(-s^2/8).
    // Switch only when every candidate predicts less than one overlapping draw.
    const double limit = std::sqrt(8 * std::log(double(chains * (iterations - half))));
    bool separated = true;
    for (int candidate = 0; candidate < (basis ? 2 : 1); ++candidate) {
        Representation fit(model, candidate ? basis : nullptr, training, logs, chains, half, options);
        const auto [score, spread] = fit.validation_score(logs, chains, half, options.cores);
        scores[candidate] = score;
        separated &= spread > limit;
    }
    return separated;
}

Vec joint_density(Mat x, const Representation& representation, BatchLikelihood& likelihood, int cores) {
    Vec jacobian;
    representation.decode(x, jacobian, cores);
    Vec value = representation.prior_density(x, cores) + jacobian;
    std::vector<int> valid;
    valid.reserve(x.rows());
    for (int i = 0; i < x.rows(); ++i) if (std::isfinite(value[i])) valid.push_back(i);
    if (int(valid.size()) == x.rows()) return value + likelihood.evaluate(x);
    // Nonrepresentable prior proposals have zero density and need no likelihood.
    if (!valid.empty()) {
        Mat finite(valid.size(), x.cols());
        for (int i = 0; i < int(valid.size()); ++i) finite.row(i) = x.row(valid[i]);
        Vec loglik = likelihood.evaluate(finite);
        for (int i = 0; i < int(valid.size()); ++i) value[valid[i]] += loglik[i];
    }
    return value;
}

struct Equation { double value, derivative; };
Equation equation(const Vec& a, const Vec& b, double z, double log_odds) {
    Vec u(b.size()), v(a.size());
    for (int i = 0; i < b.size(); ++i) u[i] = log_sigmoid(b[i] - z + log_odds);
    for (int i = 0; i < a.size(); ++i) v[i] = log_sigmoid(z - a[i] - log_odds);
    const double su = logsumexp(u), sv = logsumexp(v);
    double derivative = 0;
    for (int i = 0; i < u.size(); ++i) derivative -= std::exp(u[i] - su) * -std::expm1(u[i]);
    for (int i = 0; i < v.size(); ++i) derivative -= std::exp(v[i] - sv) * -std::expm1(v[i]);
    return {su - std::log(double(b.size())) - sv + std::log(double(a.size())) - log_odds, derivative};
}
BridgeEstimate solve(const Vec& a, const Vec& b, double effective, int chains, int per_chain) {
    BridgeEstimate out;
    if (b.maxCoeff() == neg_inf) return out;
    const double log_odds = std::log(effective / b.size());
    Vec sorted = a;
    std::nth_element(sorted.data(), sorted.data() + sorted.size() / 2, sorted.data() + sorted.size());
    double z = sorted[sorted.size() / 2], lower = z, upper = z, span = 1.;
    while (equation(a, b, lower, log_odds).value < 0) { lower -= span; span *= 2; }
    span = 1.;
    while (equation(a, b, upper, log_odds).value > 0) { upper += span; span *= 2; }
    // Safeguarded Newton solves the same optimal-bridge equation without slow
    // fixed-point oscillation. Absolute log-evidence tolerance also works at Z=1.
    for (int i = 0; i < 1000; ++i) {
        Equation e = equation(a, b, z, log_odds);
        out.iterations = i + 1;
        if (e.value > 0) lower = z; else upper = z;
        double next = z - e.value / e.derivative;
        if (!(next > lower && next < upper)) next = .5 * (lower + upper);
        if (std::abs(e.value) < 1e-10 || upper - lower < 1e-8) { out.converged = true; break; }
        z = next;
    }
    out.logml = z;
    const double s1 = effective / (effective + b.size()), s2 = 1. - s1;
    Vec A(b.size());
    Mat B(chains, per_chain);
    for (int i = 0; i < b.size(); ++i) A[i] = log_sigmoid(b[i] - z + log_odds) - std::log(s1);
    for (int c = 0; c < chains; ++c)
        for (int t = 0; t < per_chain; ++t) B(c, t) = log_sigmoid(z - a[c * per_chain + t] - log_odds) - std::log(s2);
    const double log_ma = logsumexp(A) - std::log(double(A.size())),
                 log_mb = logsumexp(Eigen::Map<Vec>(B.data(), B.size())) - std::log(double(B.size()));
    A = (A.array() - log_ma).exp();
    B = (B.array() - log_mb).exp();
    out.posterior_ess = mean_ess(B);
    out.proposal_ess = A.sum() * A.sum() / A.squaredNorm();
    out.overlap = std::exp(logadd(log_ma, log_mb) - std::log(2.));
    if (out.overlap == 0) return BridgeEstimate{};
    const double variance = (A.array() - 1).square().sum() / ((A.size() - 1.) * A.size()) +
        (B.array() - 1).square().sum() / ((B.size() - 1.) * out.posterior_ess);
    out.mcse = std::sqrt(std::log1p(variance));
    return out;
}
} // namespace

BridgeEstimate bridge_detail::estimate_bridge(const Vec& a, const Vec& b, int chains) {
    const int n = a.size(), per_chain = n / chains;
    auto estimate = solve(a, b, n, chains, per_chain);
    if (!estimate.converged || !(estimate.posterior_ess > 0)) return estimate;
    auto adjusted = solve(a, b, estimate.posterior_ess, chains, per_chain);
    adjusted.iterations += estimate.iterations;
    return adjusted;
}

BridgeResult warp_bridge(const Model& model, std::vector<Likelihood> providers, const Mat& source_samples,
                         const Mat& cached, int chains, int iterations, const BridgeOptions& options,
                         const std::function<void()>& interrupt) {
    const int source_dimension = model.fixed_dimension + model.effect_dimension + model.covariance_dimension;
    if (chains < 1 || iterations < 8 || source_samples.rows() != chains * iterations || source_samples.cols() != source_dimension ||
        source_dimension < 1 || cached.rows() != source_samples.rows() || cached.cols() != model.factor_count() ||
        !source_samples.allFinite() || !cached.allFinite())
        throw std::invalid_argument("bridge sampling needs complete finite posterior draws, cached likelihoods, and at least eight iterations per chain");
    if (options.cores < 1 || options.repetitions < 1)
        throw std::invalid_argument("bridge cores and repetitions must be positive");
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, options.cores);
    auto start = Clock::now();
    BridgeResult result;
    const bool can_anneal = model.covariance_dimension > 0;
    bool anneal = options.method == BridgeMethod::Annealed;
    if (anneal && !can_anneal)
        throw std::invalid_argument("method = 'annealed' requires a random term with free covariance parameters");
    BatchLikelihood likelihood(model, std::move(providers), options.cores);
    result.selection_scores = Vec::Constant(2, std::numeric_limits<double>::quiet_NaN());
    std::unique_ptr<bridge_detail::PredictorBasis> basis;
    if (!anneal) {
        if (std::all_of(model.terms.begin(), model.terms.end(),
                        [](const RandomTerm& t) { return t.covariance.conjugate(); }))
            basis = std::make_unique<bridge_detail::PredictorBasis>(model);
        const bool automatic = options.method == BridgeMethod::Auto && can_anneal;
        if (basis || automatic) {
            const bool separated = select_representation(result.selection_scores, model, basis.get(),
                                                          source_samples, cached, chains, iterations, options);
            anneal = automatic && separated;
            if (!(result.selection_scores[1] < result.selection_scores[0])) basis.reset();
        }
    }
    if (anneal) {
        result.fit_seconds = seconds(start);
        bridge_detail::path_bridge(result, model, likelihood, source_samples, cached, chains,
                                   iterations, options, interrupt);
        return result;
    }
    Representation representation(model, basis.get(), source_samples, cached, chains, iterations, options);
    result.representation = basis ? "collapsed" : "conditional";
    const Mat& samples = representation.samples;
    const Warp& warp = representation.warp;
    const int dimension = samples.cols();
    result.fit_seconds = seconds(start);
    result.dimension = dimension;
    result.shrinkage = warp.shrinkage;
    const int half = iterations / 2, per_chain = iterations - half, n = chains * per_chain;
    result.fitting_draws = chains * half;
    result.evaluation_draws = n;
    Vec total_loglik = Vec::Zero(cached.rows());
    for (int f = 0; f < cached.cols(); ++f) total_loglik += cached.col(f);
    const double constant = warp.log_jacobian - std::log(2.) + .5 * dimension * std::log(2 * pi);
    constexpr int batch = 2048;
    Vec a(n), b(n);
    start = Clock::now();
    for (int c = 0; c < chains; ++c) for (int begin = 0; begin < per_chain; begin += batch) {
        const int count = std::min(batch, per_chain - begin), source = c * iterations + half + begin;
        Mat x = samples.middleRows(source, count), white = representation.whiten(x, options.cores);
        Vec original = representation.prior_density(representation.original.middleRows(source, count), options.cores) +
                       total_loglik.segment(source, count) + representation.inverse_jacobian.segment(source, count);
        x = (2 * warp.mean).transpose().replicate(count, 1) - x;
        Vec reflected = joint_density(x, representation, likelihood, options.cores);
        for (int i = 0; i < count; ++i)
            a[c * per_chain + begin + i] = logadd(original[i], reflected[i]) + constant + .5 * white.col(i).squaredNorm();
        if (interrupt) interrupt();
    }
    result.evaluation_seconds = seconds(start);
    if (!a.allFinite())
        throw std::runtime_error("nonfinite warped posterior density; check the likelihood and numerical support");
    RNG rng(options.seed);
    std::normal_distribution<double> normal;
    for (int repetition = 0; repetition < options.repetitions; ++repetition) {
        start = Clock::now();
        for (int begin = 0; begin < n; begin += batch) {
            const int count = std::min(batch, n - begin);
            Mat z(count, dimension), x(count, dimension);
            for (int i = 0; i < z.size(); ++i) z.data()[i] = normal(rng);
            parallel_for(options.cores, (count + 63) / 64, [&](int task) {
                const int first = task * 64, length = std::min(64, count - first);
                x.middleRows(first, length).noalias() = z.middleRows(first, length) * warp.factor.transpose();
            });
            x.rowwise() += warp.mean.transpose();
            Vec plus = joint_density(x, representation, likelihood, options.cores);
            x = (2 * warp.mean).transpose().replicate(count, 1) - x;
            Vec minus = joint_density(x, representation, likelihood, options.cores);
            for (int i = 0; i < count; ++i)
                b[begin + i] = logadd(plus[i], minus[i]) + constant + .5 * z.row(i).squaredNorm();
            if (interrupt) interrupt();
        }
        result.evaluation_seconds += seconds(start);
        for (double value : b)
            if (std::isnan(value) || value == std::numeric_limits<double>::infinity())
                throw std::runtime_error("likelihood returned an invalid warped proposal density");
        start = Clock::now();
        result.estimates.push_back(bridge_detail::estimate_bridge(a, b, chains));
        result.solve_seconds += seconds(start);
    }
    result.cost = likelihood.cost;
    return result;
}
} // namespace byom
