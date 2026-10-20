#include <RcppEigen.h>
#include <byom/parallel.hpp>
#include <unsupported/Eigen/FFT>
#include <tbb/global_control.h>
#include <numeric>

namespace {
// PSIS follows loo (Vehtari et al., 2024); relative ESS follows posterior's
// split-chain ess_mean, including its initial positive/monotone sequence.
struct LooWorkspace {
    Eigen::FFT<double> fft;
    std::vector<double> likelihood, weights, input, back, covariance, rho, means, tail;
    std::vector<std::complex<double>> spectrum;
    std::vector<int> order;

    explicit LooWorkspace(int samples) : likelihood(samples), weights(samples), order(samples) {}

    double relative_eff(int chains) {
        const int samples = likelihood.size(), iterations = samples / chains, half = iterations / 2;
        const auto range = std::minmax_element(likelihood.begin(), likelihood.end());
        if (half < 3 || *range.second - *range.first < std::numeric_limits<double>::epsilon()) return 1;
        int size = 1;
        while (size < 2 * half) size *= 2;
        covariance.assign(half, 0);
        means.resize(2 * chains);
        for (int c = 0; c < 2 * chains; ++c) {
            input.assign(size, 0);
            const int start = c < chains ? 0 : iterations - half;
            long double sum = 0;
            for (int t = 0; t < half; ++t) sum += likelihood[(start + t) * chains + c % chains];
            const double mean = double(sum / half);
            means[c] = mean;
            double square = 0;
            for (int t = 0; t < half; ++t) {
                input[t] = likelihood[(start + t) * chains + c % chains] - mean;
                square += input[t] * input[t];
            }
            if (square == 0) continue;
            fft.fwd(spectrum, input);
            for (auto& z : spectrum) z = std::norm(z);
            fft.inv(back, spectrum);
            const double scale = square / (half * back[0] * 2 * chains);
            for (int t = 0; t < half; ++t) covariance[t] += back[t] * scale;
        }
        const double within = covariance[0] * half / (half - 1);
        const double mean = std::accumulate(means.begin(), means.end(), 0.) / means.size();
        double between = 0;
        for (double m : means) between += (m - mean) * (m - mean);
        const double variance = covariance[0] + between / (means.size() - 1);
        rho.assign(half, 0);
        int t = 0;
        double even = 1, odd = 1 - (within - covariance[1]) / variance;
        rho[0] = even; rho[1] = odd;
        while (t < half - 5 && even + odd > 0) {
            t += 2;
            even = 1 - (within - covariance[t]) / variance;
            odd = 1 - (within - covariance[t + 1]) / variance;
            if (even + odd >= 0) { rho[t] = even; rho[t + 1] = odd; }
        }
        const int last = t;
        if (even > 0) rho[last] = even;
        for (t = 2; t <= last - 2; t += 2) {
            if (rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1])
                rho[t] = rho[t + 1] = .5 * (rho[t - 2] + rho[t - 1]);
        }
        const double total = last ? std::accumulate(rho.begin(), rho.begin() + last, 0.) : rho[0];
        const double tau = std::max(-1 + 2 * total + rho[last], 1 / std::log10(2. * chains * half));
        return (2. * chains * half) / (tau * samples);
    }

    double smooth(int length) {
        const int samples = weights.size(), cutoff = samples - length - 1;
        std::iota(order.begin(), order.end(), 0);
        const auto less = [&](int a, int b) { return weights[a] < weights[b]; };
        std::nth_element(order.begin(), order.begin() + cutoff, order.end(), less);
        std::sort(order.begin() + cutoff + 1, order.end(), less);
        if (weights[order.back()] - weights[order[cutoff + 1]] < std::numeric_limits<double>::epsilon() / 100)
            return std::numeric_limits<double>::infinity();
        const double threshold = std::exp(weights[order[cutoff]]);
        tail.resize(length);
        for (int i = 0; i < length; ++i) tail[i] = std::exp(weights[order[cutoff + 1 + i]]) - threshold;
        const int grid = 30 + int(std::sqrt(length));
        const double xstar = tail[int(std::floor(length / 4. + .5)) - 1];
        std::vector<double> theta(grid), log_density(grid);
        for (int j = 0; j < grid; ++j) {
            theta[j] = 1 / tail.back() + (1 - std::sqrt(grid / (j + .5))) / (3 * xstar);
            long double sum = 0;
            for (double x : tail) sum += std::log1p(-theta[j] * x);
            const double k = double(sum / length);
            log_density[j] = length * (std::log(-theta[j] / k) - k - 1);
        }
        const double maximum = *std::max_element(log_density.begin(), log_density.end());
        double sum = 0, theta_sum = 0;
        for (int j = 0; j < grid; ++j) {
            const double w = std::exp(log_density[j] - maximum);
            sum += w; theta_sum += w * theta[j];
        }
        const double estimate = theta_sum / sum;
        long double log_sum = 0;
        for (double x : tail) log_sum += std::log1p(-estimate * x);
        double k = double(log_sum / length);
        const double sigma = -k / estimate;
        k = (length * k + 5) / (length + 10);
        if (!std::isfinite(k)) return std::numeric_limits<double>::infinity();
        for (int i = 0; i < length; ++i) {
            const double log_survival = std::log1p(-(i + .5) / length);
            const double quantile = k == 0 ? -sigma * log_survival : sigma * std::expm1(-k * log_survival) / k;
            weights[order[cutoff + 1 + i]] = std::min(0., std::log(quantile + threshold));
        }
        return k;
    }

    void calculate(const double* ll, int chains, double* pointwise, int stride, double& efficiency, double& ess) {
        const int samples = weights.size();
        const auto range = std::minmax_element(ll, ll + samples);
        const double maximum = *range.second, minimum = *range.first;
        double likelihood_sum = 0;
        for (int i = 0; i < samples; ++i) {
            likelihood[i] = std::exp(ll[i] - maximum);
            likelihood_sum += likelihood[i];
            weights[i] = minimum - ll[i];
        }
        efficiency = relative_eff(chains);
        const int length = std::ceil(std::min(.2 * samples, 3 * std::sqrt(samples / efficiency)));
        const double k = length >= 5 ? smooth(length) : std::numeric_limits<double>::infinity();
        const double weight_max = *std::max_element(weights.begin(), weights.end());
        double weight_sum = 0, weighted_sum = 0, weighted_max = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < samples; ++i) weighted_max = std::max(weighted_max, weights[i] + ll[i]);
        for (int i = 0; i < samples; ++i) {
            weight_sum += std::exp(weights[i] - weight_max);
            weighted_sum += std::exp(weights[i] + ll[i] - weighted_max);
        }
        const double log_norm = weight_max + std::log(weight_sum);
        const double elpd = weighted_max + std::log(weighted_sum) - log_norm;
        double square = 0, variance = 0;
        for (int i = 0; i < samples; ++i) {
            const double log_weight = weights[i] - log_norm, w = std::exp(log_weight);
            const double residual = std::exp(log_weight + ll[i] - elpd) - w;
            square += w * w;
            variance += residual * residual;
        }
        ess = efficiency / square;
        pointwise[0] = elpd;
        pointwise[stride] = std::sqrt(std::log1p(variance / efficiency));
        pointwise[2 * stride] = maximum + std::log(likelihood_sum / samples) - elpd;
        pointwise[3 * stride] = -2 * elpd;
        pointwise[4 * stride] = k;
    }
};
}

// [[Rcpp::export]]
Rcpp::List cpp_loo(Rcpp::NumericMatrix log_likelihood, int chains, int cores) {
    const int samples = log_likelihood.nrow(), units = log_likelihood.ncol();
    if (chains < 1 || samples < 2 || samples % chains || cores < 1)
        Rcpp::stop("LOO requires equal-length chains, at least two draws, and positive cores");
    if (!std::all_of(log_likelihood.begin(), log_likelihood.end(), [](double v) { return std::isfinite(v); }))
        Rcpp::stop("Assessment requires finite log likelihoods at retained posterior draws");
    Rcpp::NumericMatrix pointwise(units, 5);
    Rcpp::NumericVector relative(units), ess(units);
    const double* input = log_likelihood.begin();
    double *output = pointwise.begin(), *r = relative.begin(), *n = ess.begin();
    std::atomic<int> next{0};
    tbb::global_control pool(tbb::global_control::max_allowed_parallelism, cores);
    byom::parallel_for(cores, std::min(cores, units), [&](int) {
        LooWorkspace work(samples);
        for (int u = next.fetch_add(1); u < units; u = next.fetch_add(1))
            work.calculate(input + size_t(u) * samples, chains, output + u, units, r[u], n[u]);
    });
    Rcpp::checkUserInterrupt();
    Rcpp::colnames(pointwise) = Rcpp::CharacterVector::create("elpd_loo", "mcse_elpd_loo", "p_loo", "looic", "influence_pareto_k");
    return Rcpp::List::create(Rcpp::_["pointwise"] = pointwise, Rcpp::_["r_eff"] = relative, Rcpp::_["n_eff"] = ess);
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_assessment_moments(Rcpp::NumericMatrix log_likelihood, int draws,
                                         bool waic, int cores) {
    const int stride = log_likelihood.nrow(), units = log_likelihood.ncol();
    if (draws < 1 || draws > stride || (waic && draws < 2) || cores < 1)
        Rcpp::stop("Invalid assessment draw count or cores");
    Rcpp::NumericMatrix result(units, 4);
    const double* input = log_likelihood.begin();
    double* output = result.begin();
    std::atomic<bool> finite{true};
    tbb::global_control pool(tbb::global_control::max_allowed_parallelism, cores);
    byom::parallel_for(cores, units, [&](int u) {
        const double* ll = input + size_t(u) * stride;
        long double sum = 0;
        double maximum = ll[0];
        for (int i = 0; i < draws; ++i) {
            sum += ll[i] - ll[0];
            maximum = std::max(maximum, ll[i]);
        }
        const double mean = ll[0] + double(sum / draws);
        if (!std::isfinite(mean)) { finite = false; return; }
        output[u] = mean;
        if (waic) {
            long double square = 0, residual = 0;
            double density = 0;
            for (int i = 0; i < draws; ++i) {
                const double centered = ll[i] - mean;
                square += centered * centered;
                residual += centered;
                density += std::exp(ll[i] - maximum);
            }
            output[u + units] = double((square - residual * residual / draws) / (draws - 1));
            output[u + 2 * units] = maximum + std::log(density / draws);
        }
        output[u + 3 * units] = stride > draws ? ll[draws] : NA_REAL;
    });
    if (!finite) Rcpp::stop("Assessment requires finite log likelihoods at retained posterior draws");
    Rcpp::colnames(result) = Rcpp::CharacterVector::create("mean", "variance", "log_mean_exp", "at_mean");
    return result;
}
