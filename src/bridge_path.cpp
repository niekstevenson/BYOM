#include "bridge_transport.hpp"
#include <byom/parallel.hpp>

namespace byom::bridge_detail {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

// In centered coordinates x = map * beta + b - center, the guide is
// exp(h'x - x'Qx/2). Its normalizing constant cancels in the local correction.
struct Site {
    Mat map, Q, cross;
    Vec center, h, linear;

    void fit(Mat x, const Mat& fixed, const std::vector<Mat>& prior) {
        const int d = x.cols(), n = prior.size();
        center = x.colwise().mean();
        x.rowwise() -= center.transpose();
        const Mat I = Mat::Identity(d, d);
        Mat sample = x.transpose() * x / x.rows();
        sample.diagonal().array() += std::numeric_limits<double>::epsilon() * sample.trace();
        Mat H = cholesky(sample);
        Mat inv = H.triangularView<Eigen::Lower>().solve(I);
        Mat q = H.transpose() * Q * H;
        std::vector<Mat> P(n), V(n);
        Mat y(n, d);
        for (int i = 0; i < n; ++i) {
            P[i] = H.transpose() * prior[i] * H;
            y.row(i) = (H.transpose() * prior[i] * (map * fixed.row(i).transpose() - center)).transpose();
        }
        // Match the first two moments averaged over training population states.
        // In sample-whitened coordinates the desired mean is zero and covariance I.
        constexpr int passes = 12;
        for (int step = 0; step < passes; ++step) {
            Mat sum = Mat::Zero(d, d);
            Vec rhs = Vec::Zero(d);
            for (int i = 0; i < n; ++i) {
                V[i] = precision(cholesky(q + P[i]));
                sum += V[i];
                rhs.noalias() -= V[i] * y.row(i).transpose();
            }
            h = precision(cholesky(sum)) * rhs;
            if (step + 1 == passes) break;
            for (int i = 0; i < n; ++i) {
                Vec r = V[i] * (h + y.row(i).transpose());
                sum.noalias() += r * r.transpose();
            }
            q += .85 * (I - n * precision(cholesky(sum)));
            Eigen::SelfAdjointEigenSolver<Mat> eig(q);
            q = eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.).asDiagonal() * eig.eigenvectors().transpose();
        }
        Q = inv.transpose() * q * inv;
        h = inv.transpose() * h;
    }
};

struct Guide {
    const RandomTerm& term;
    const Warp& warp;
    std::vector<Site> sites;
    Mat prior;
    Vec natural;
    double constant;

    Guide(const Model& model, const Warp& warp, const Mat& source, const Mat& cached,
          int chains, int iterations, int cores)
        : term(model.terms.front()), warp(warp), sites(term.levels()) {
        const int d = term.dimension(), p = model.fixed_dimension, half = iterations / 2;
        prior = Mat::Zero(p, p);
        natural.resize(p);
        constant = warp.log_jacobian + .5 * warp.mean.size() * std::log(2 * pi);
        for (const auto& b : model.fixed) {
            const Mat F = precision(b.prior_cholesky);
            prior.block(b.offset, b.offset, b.dimension(), b.dimension()) = F;
            natural.segment(b.offset, b.dimension()) = F * b.prior_mean;
            constant -= .5 * (logdet_cholesky(b.prior_cholesky) + b.prior_mean.dot(F * b.prior_mean));
        }
        const int n = std::min(chains * half, 512);
        Mat fixed(n, p);
        std::vector<Mat> population(n);
        for (int j = 0; j < n; ++j) {
            const int row = int((j + .5) * (chains * half) / n);
            const int i = row / half * iterations + row % half;
            fixed.row(j) = source.row(i).head(p);
            population[j] = precision(term.covariance.factor(source.row(i).tail(warp.mean.size()).transpose()));
        }
        auto chart = fit_training_guide(model, source, cached, chains, iterations, cores);
        parallel_for(cores, term.levels(), [&](int g) {
            auto& site = sites[g];
            site.map.resize(d, p);
            for (const auto& a : model.associations) {
                const auto& b = model.fixed[a.fixed];
                site.map.middleCols(b.offset, b.dimension()) = a.map(g);
            }
            site.Q = Mat::Zero(d, d);
            for (int f : term.level_factors[g])
                site.Q.noalias() += term.design[f].transpose() * chart.precisions[f] * term.design[f];
            Mat x(chains * half, d);
            for (int c = 0; c < chains; ++c)
                x.middleRows(c * half, half) = source.block(c * iterations, p + g*d, half, d) +
                    source.block(c * iterations, 0, half, p) * site.map.transpose();
            site.fit(std::move(x), fixed, population);
        });
        // Expand each quadratic in (beta, b) once. Only the random-effect
        // precision changes along a covariance trajectory.
        for (auto& site : sites) {
            site.cross.noalias() = site.Q * site.map;
            site.linear = site.h + site.Q * site.center;
            prior.noalias() += site.map.transpose() * site.cross;
            natural.noalias() += site.map.transpose() * site.linear;
            constant -= .5 * site.center.dot(site.h + site.linear);
        }
    }
};

// Integrate all Gaussian effects and fixed coefficients. The derivative of the
// marginal log density uses the conditional expected random-effect scatter.
struct Marginal {
    struct Conditional { Mat V, slope; Vec offset; };
    const Guide& guide;
    std::vector<Conditional> local;
    Mat root;
    Vec mean;
    explicit Marginal(const Guide& g) : guide(g), local(g.sites.size()) {}

    double evaluate(const Vec& z, Vec& gradient) {
        const int d = guide.term.dimension();
        const auto& cov = guide.term.covariance;
        Vec x = guide.warp.mean + guide.warp.factor * z;
        Mat L = cov.factor(x);
        if (!L.allFinite() || L.diagonal().minCoeff() <= 0.) return neg_inf;
        Mat M = guide.prior;
        Vec b = guide.natural;
        double value = guide.constant + .5 * z.squaredNorm() + cov.log_density(x);
        const Mat I = Mat::Identity(d, d);
        for (int i = 0; i < int(local.size()); ++i) {
            const auto& s = guide.sites[i];
            auto& f = local[i];
            Mat H = cholesky(I + L.transpose() * s.Q * L);
            Mat U = H.triangularView<Eigen::Lower>().solve(L.transpose());
            f.V.noalias() = U.transpose() * U;
            f.offset.noalias() = f.V * s.linear;
            f.slope.noalias() = -f.V * s.cross;
            M.noalias() += s.cross.transpose() * f.slope;
            b.noalias() -= s.cross.transpose() * f.offset;
            value += .5 * (s.linear.dot(f.offset) - logdet_cholesky(H));
        }
        root = cholesky(M);
        Mat S = precision(root);
        mean.noalias() = S * b;
        value += .5 * (b.dot(mean) - logdet_cholesky(root));
        if (!std::isfinite(value)) return neg_inf;
        Mat scatter = Mat::Zero(d, d);
        for (const auto& f : local) {
            Vec r = f.offset + f.slope * mean;
            scatter += f.V;
            scatter.noalias() += f.slope * S * f.slope.transpose();
            scatter.noalias() += r * r.transpose();
        }
        Mat inv = L.triangularView<Eigen::Lower>().solve(I);
        Mat derivative = (inv.transpose() * (inv * scatter) - double(local.size()) * I) * inv.transpose();
        Vec g = cov.reference<true>(x, Mat(0, d), {}).second;
        cov.add_gradient(x, L, derivative, g);
        gradient.noalias() = guide.warp.factor.transpose() * g;
        gradient += z;
        return value;
    }

    // Work on a path from the normalized Gaussian to the integrated guide.
    // Metropolized leapfrog is reversible at each intermediate temperature.
    double path(RNG& rng, Vec& z, bool reverse) {
        const int p = z.size(), stages = int(std::ceil(8 * std::sqrt(double(p))));
        const double step = .42 / std::sqrt(std::sqrt(double(p)));
        const int leaps = int(std::ceil(1. / step));
        Vec grad;
        double u = evaluate(z, grad), work = u;
        if (!std::isfinite(u)) return neg_inf;
        for (int j = 1; j < stages; ++j) {
            const double beta = double(reverse ? stages - j : j) / stages;
            Vec x = z, g = grad, momentum = normal_vector(rng, p);
            double v = u, start = beta * u - .5 * (z.squaredNorm() + momentum.squaredNorm());
            for (int k = 0; k < leaps; ++k) {
                momentum += (.5 * step) * (beta * g - x);
                x += step * momentum;
                v = evaluate(x, g);
                if (!std::isfinite(v)) break;
                momentum += (.5 * step) * (beta * g - x);
            }
            if (std::log(uniform(rng)) < beta * v - .5 * (x.squaredNorm() + momentum.squaredNorm()) - start) {
                z.swap(x);
                grad.swap(g);
                u = v;
            }
            work += u;
        }
        return work / stages;
    }
};

// A product of unbiased local integrals is an unbiased joint integral given
// the population. In reverse, one slot at each level is the posterior draw.
// The log mean is symmetric, so the slot can always be the first.
Vec work(const Guide& guide, BatchLikelihood& likelihood, const Mat& source, const Mat& cached,
         int chains, int iterations, int count, int particles, int cores, RNG& rng, bool reverse,
         const std::function<void()>& interrupt) {
    const auto& term = guide.term;
    const auto& warp = guide.warp;
    const int d = term.dimension(), p = guide.prior.rows(), k = particles - int(reverse);
    const int half = iterations / 2, per_chain = count / chains;
    const int batch = std::max(1, 4096 / particles);
    Vec result(count);
    auto posterior_row = [&](int j) {
        return j / per_chain * iterations + half + int((j % per_chain + .5) * (iterations - half) / per_chain);
    };
    for (int begin = 0; begin < count; begin += batch) {
        const int n = std::min(batch, count - begin);
        Mat packed(n * k, p + term.levels() * d), correction(n * particles, term.levels());
        std::vector<uint64_t> seeds(n);
        for (auto& seed : seeds) seed = rng();
        parallel_for(cores, n, [&](int i) {
            RNG stream(seeds[i]);
            const int j = begin + i;
            const int row = posterior_row(j);
            Marginal target(guide);
            Vec z;
            if (reverse) {
                z = source.row(row).tail(warp.mean.size()).transpose() - warp.mean;
                warp.factor.triangularView<Eigen::Lower>().solveInPlace(z);
            } else z = normal_vector(stream, warp.mean.size());
            result[j] = target.path(stream, z, reverse);
            if (!std::isfinite(result[j])) {
                if (reverse) throw std::runtime_error("nonfinite bridge guide at a posterior draw");
                packed.middleRows(i*k, k) = source.row(row).head(packed.cols()).replicate(k, 1);
                return;
            }
            Vec beta(p);
            if (reverse) beta = source.row(row).head(p).transpose();
            else {
                Vec grad;
                target.evaluate(z, grad);
                beta = target.mean + target.root.transpose().triangularView<Eigen::Upper>().solve(normal_vector(stream, p));
            }
            packed.block(i*k, 0, k, p).rowwise() = beta.transpose();
            const Vec hp = reverse ? Vec(source.row(row).tail(z.size()).transpose()) : Vec(warp.mean + warp.factor * z);
            const Mat P = precision(term.covariance.factor(hp));
            for (int g = 0; g < term.levels(); ++g) {
                const auto& s = guide.sites[g];
                const Vec offset = s.map * beta - s.center;
                const Mat A = cholesky(P + s.Q);
                Vec b = A.triangularView<Eigen::Lower>().solve(s.h - s.Q * offset);
                for (int l = 0; l < particles; ++l) {
                    const int col = p + g*d;
                    Vec x;
                    if (reverse && !l) x = source.row(row).segment(col, d).transpose();
                    else {
                        x = A.transpose().triangularView<Eigen::Upper>().solve(b + normal_vector(stream, d));
                        packed.row(i*k + l - int(reverse)).segment(col, d) = x.transpose();
                    }
                    x += offset;
                    correction(i * particles + l, g) = x.dot(.5 * s.Q * x - s.h);
                }
            }
        });
        const Mat& ll = likelihood.factors(packed);
        for (int i = 0; i < n; ++i) {
            const int j = begin + i;
            if (result[j] == neg_inf) continue;
            const int row = posterior_row(j);
            for (int g = 0; g < term.levels(); ++g) {
                auto w = correction.col(g).segment(i * particles, particles);
                for (int f : term.level_factors[g]) {
                    if (reverse) w[0] += cached(row, f);
                    w.tail(k) += ll.col(f).segment(i*k, k);
                }
                result[j] += logsumexp(w) - std::log(double(particles));
            }
            if (!std::isfinite(result[j]) && (reverse || result[j] != neg_inf))
                throw std::runtime_error("invalid annealed bridge density");
        }
        if (interrupt) interrupt();
    }
    return result;
}
} // namespace

void path_bridge(BridgeResult& result, const Model& model, BatchLikelihood& likelihood,
                 const Mat& source, const Mat& cached, int chains, int iterations,
                 const BridgeOptions& options, const std::function<void()>& interrupt) {
    auto start = Clock::now();
    const int half = iterations / 2, p = model.covariance_dimension;
    const int particles = std::max(2, int(std::ceil(std::sqrt(2. * model.terms[0].levels()))));
    // Spend the usual three likelihood rows per held-out draw on fewer, more
    // informative paths. Reuse reverse paths across independent forward runs.
    const int n = chains * std::max(4, 3 * (iterations - half) / (2 * particles - 1));
    Warp warp = fit_warp(source.rightCols(p), chains, iterations, options.cores);
    Guide guide(model, warp, source, cached, chains, iterations, options.cores);
    result.representation = "annealed";
    result.dimension = source.cols();
    result.shrinkage = warp.shrinkage;
    result.fitting_draws = chains * half;
    result.evaluation_draws = n;
    result.fit_seconds += elapsed(start);
    RNG rng(options.seed);
    auto evaluate = [&](bool reverse) {
        auto begin = Clock::now();
        Vec values = work(guide, likelihood, source, cached, chains, iterations, n, particles,
                          options.cores, rng, reverse, interrupt);
        result.evaluation_seconds += elapsed(begin);
        return values;
    };
    Vec a = evaluate(true);
    for (int r = 0; r < options.repetitions; ++r) {
        Vec b = evaluate(false);
        start = Clock::now();
        result.estimates.push_back(estimate_bridge(a, b, chains));
        result.solve_seconds += elapsed(start);
    }
    result.cost = likelihood.cost;
}
} // namespace byom::bridge_detail
