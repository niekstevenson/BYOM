#include "bridge_transport.hpp"
#include <byom/parallel.hpp>

namespace byom::bridge_detail {
namespace {
// A level either belongs to one local integral or is shared across them.
// Equal factor sets form a single block, even if the covariance priors differ.
struct Level {
    int term, group, offset, column;
};

struct Site {
    std::vector<int> factors;
    std::vector<Level> levels;
    int width = 0;
    Mat Q, cross;
    Vec linear;
};

struct Layout {
    std::vector<Site> sites;
    std::vector<Level> shared;
    std::vector<IVec> offsets;  // local column, or -1 - shared column
    int width;

    explicit Layout(const Model& model) : width(model.fixed_dimension) {
        std::vector<int> order(model.terms.size());
        std::iota(order.begin(), order.end(), 0);
        auto size = [&](int k) { return model.terms[k].levels() * model.terms[k].latent_dimension(); };
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return size(a) > size(b); });
        offsets.resize(order.size());
        std::vector<int> owner(model.factor_count(), -1);
        for (int k : order) {
            const auto& t = model.terms[k];
            offsets[k].resize(t.levels());
            for (int g = 0; g < t.levels(); ++g) {
                const auto& factors = t.level_factors[g];
                int site = factors.empty() ? -1 : owner[factors.front()];
                if (site < 0 && std::all_of(factors.begin(), factors.end(), [&](int f) { return owner[f] < 0; })) {
                    site = sites.size();
                    sites.emplace_back().factors = factors;
                    for (int f : factors) owner[f] = site;
                }
                const bool local = site >= 0 && sites[site].factors == factors;
                int& offset = local ? sites[site].width : width;
                offsets[k][g] = local ? offset : -1 - offset;
                auto& levels = local ? sites[site].levels : shared;
                levels.push_back({k, g, offset, model.fixed_dimension + t.effect_offset + g * t.dimension()});
                offset += t.latent_dimension();
            }
        }
        // Factors involving shared variables alone are constant across local slots.
        for (int f = 0; f < model.factor_count(); ++f)
            if (owner[f] < 0) sites.front().factors.push_back(f);
    }
};

struct Measurements {
    Vec sum;
    Mat scatter;
};

struct Population {
    Mat P, L, scatter;
    Vec x, score;
    std::vector<Mat> values;
};

// Integrate the centered likelihood approximation over training population
// states and match the empirical moments of the actual coefficients.
void calibrate(Site& site, const Mat& map, Mat x, const Mat& fixed,
               const std::vector<Mat>& prior, const Mat& shift) {
    const int d = x.cols(), n = prior.size();
    Vec center = x.colwise().mean();
    x.rowwise() -= center.transpose();
    const Mat I = Mat::Identity(d, d);
    Mat sample = x.transpose() * x / x.rows();
    sample.diagonal().array() += std::numeric_limits<double>::epsilon() * sample.trace();
    Mat H = cholesky(sample);
    Mat inv = H.triangularView<Eigen::Lower>().solve(I);
    Mat q = H.transpose() * site.Q * H;
    std::vector<Mat> P(n), V(n);
    Mat y(n, d);
    for (int i = 0; i < n; ++i) {
        P[i] = H.transpose() * prior[i] * H;
        y.row(i) = (H.transpose() * (prior[i] * (map * fixed.row(i).transpose() - center) + shift.row(i).transpose())).transpose();
    }
    // Match the first two moments averaged over training population states.
    // In sample-whitened coordinates the desired mean is zero and covariance I.
    Vec h;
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
    site.Q = inv.transpose() * q * inv;
    site.linear = inv.transpose() * h + site.Q * center;
    site.cross.noalias() = site.Q * map;
}

struct Guide : Layout {
    const Model& model;
    const Warp& warp;
    std::vector<Measurements> measurements;
    Mat prior, Q;
    Vec natural, linear;
    double constant;

    Guide(const Model& m, const Warp& w, const Mat& source, const Mat& cached,
          int chains, int iterations, int cores)
        : Layout(m), model(m), warp(w), measurements(m.terms.size()),
          prior(Mat::Zero(width, width)), Q(prior),
          natural(Vec::Zero(width)), linear(natural), constant(w.log_jacobian + .5 * w.mean.size() * std::log(2 * pi)) {
        for (const auto& b : m.fixed) {
            const Mat F = precision(b.prior_cholesky);
            prior.block(b.offset, b.offset, b.dimension(), b.dimension()) = F;
            natural.segment(b.offset, b.dimension()) = F * b.prior_mean;
            constant -= .5 * (logdet_cholesky(b.prior_cholesky) + b.prior_mean.dot(F * b.prior_mean));
        }
        for (int k = 0; k < int(m.terms.size()); ++k) {
            const Mat& z = m.terms[k].observed;
            if (z.size()) measurements[k] = {z.colwise().sum().transpose(), z.transpose() * z};
        }
        const auto chart = fit_training_guide(m, source, cached, chains, iterations, cores);
        // Accumulate the quadratic in local and shared coordinates separately.
        // The shared part of the likelihood correction is applied once per path.
        for (auto& s : sites) {
            s.Q = Mat::Zero(s.width, s.width);
            s.cross = Mat::Zero(s.width, width);
            s.linear = Vec::Zero(s.width);
            for (int f : s.factors) {
                Mat A = Mat::Zero(m.response_count(), s.width), B = Mat::Zero(m.response_count(), width);
                for (const auto& b : m.fixed) B.middleCols(b.offset, b.dimension()) = b.design[f];
                for (int k = 0; k < int(m.terms.size()); ++k) {
                    const auto& t = m.terms[k];
                    const int g = t.membership[f], d = t.latent_dimension();
                    if (g < 0 || t.design[f].isZero(0.)) continue;
                    const int col = offsets[k][g];
                    if (col >= 0) A.middleCols(col, d) = t.design[f].leftCols(d);
                    else B.middleCols(-1 - col, d) = t.design[f].leftCols(d);
                }
                const Mat& H = chart.precisions[f];
                Vec anchor = chart.anchors[f];
                if (m.linear_offset.size())
                    for (int j = 0; j < anchor.size(); ++j)
                        if (std::isfinite(m.linear_offset(f, j))) anchor[j] -= m.linear_offset(f, j);
                Vec h = chart.gradients[f] + H * anchor;
                s.Q.noalias() += A.transpose() * H * A;
                s.cross.noalias() += A.transpose() * H * B;
                s.linear.noalias() += A.transpose() * h;
                Q.noalias() += B.transpose() * H * B;
                linear.noalias() += B.transpose() * h;
            }
        }
        if (shared.empty()) fit_centered(source, chains, iterations, cores);
        prior += Q;
        natural += linear;
    }

    // A centered moment fit needs the local coefficients to absorb the fixed design.
    void fit_centered(const Mat& source, int chains, int iterations, int cores) {
        const auto& m = model;
        const int half = iterations / 2, n = std::min(chains * half, 512);
        std::vector<std::vector<Mat>> population(m.terms.size(), std::vector<Mat>(n));
        Mat fixed(n, m.fixed_dimension);
        for (int j = 0; j < n; ++j) {
            const int row = int((j + .5) * (chains * half) / n);
            const int i = row / half * iterations + row % half;
            fixed.row(j) = source.row(i).head(m.fixed_dimension);
            for (int k = 0; k < int(m.terms.size()); ++k) {
                const auto& t = m.terms[k];
                const int col = source.cols() - warp.mean.size() + t.covariance_offset;
                population[k][j] = precision(t.covariance.factor(source.row(i).segment(col, t.covariance_dimension()).transpose()));
            }
        }
        std::vector<std::pair<Mat, Vec>> changes(sites.size());
        parallel_for(cores, sites.size(), [&](int i) {
            auto& s = sites[i];
            if (chains * half <= s.width) return;
            Mat map = Mat::Zero(s.width, width);
            for (const auto& b : m.fixed) {
                if (b.affected.empty()) continue;
                bool found = false;
                for (const auto& l : s.levels) for (const auto& a : m.associations) {
                    if (found || a.term != l.term || m.fixed[a.fixed].offset != b.offset) continue;
                    const int d = m.terms[l.term].latent_dimension();
                    map.block(l.offset, b.offset, d, b.dimension()) = a.map(l.group).topRows(d);
                    found = true;
                }
                if (!found) return;
            }
            if (!s.cross.isApprox(s.Q * map)) return;
            Mat x(chains * half, s.width), shift = Mat::Zero(n, s.width);
            std::vector<Mat> P(n, Mat::Zero(s.width, s.width));
            for (const auto& l : s.levels) {
                const auto& t = m.terms[l.term];
                const int d = t.latent_dimension(), r = t.observed.cols();
                for (int c = 0; c < chains; ++c)
                    x.block(c * half, l.offset, half, d) = source.block(c * iterations, l.column, half, d);
                for (int j = 0; j < n; ++j) {
                    const Mat& J = population[l.term][j];
                    P[j].block(l.offset, l.offset, d, d) = J.topLeftCorner(d, d);
                    if (r) shift.row(j).segment(l.offset, d) = (J.topRightCorner(d, r) *
                        (fixed.row(j).segment(m.fixed[t.observed_fixed].offset, r) - t.observed.row(l.group)).transpose()).transpose();
                }
            }
            for (int c = 0; c < chains; ++c)
                x.middleRows(c * half, half).noalias() += source.block(c * iterations, 0, half, width) * map.transpose();
            const Mat old = s.cross;
            const Vec old_linear = s.linear;
            calibrate(s, map, std::move(x), fixed, P, shift);
            // Replace the same quadratic in the shared block after calibration.
            changes[i] = {map.transpose() * (s.cross - old), map.transpose() * (s.linear - old_linear)};
        });
        for (const auto& delta : changes) if (delta.first.size()) {
            Q += delta.first;
            linear += delta.second;
        }
    }
};

// For given covariance parameters, eliminate the independent local blocks
// before factoring the much smaller system of fixed and shared coefficients.
struct Conditional {
    Mat root, slope, V, cross;
    Vec offset, linear;
};

struct Marginal {
    const Guide& guide;
    std::vector<Population> population;
    std::vector<Conditional> local;
    Mat root, S, inverse, derivative;
    Vec mean, residual, hp, b, score;
    explicit Marginal(const Guide& g) : guide(g), population(g.model.terms.size()), local(g.sites.size()) {}

    // Both the conditional moments and endpoint sampling need this factorization.
    bool factorize(Mat& A, Mat& V) {
        Eigen::LLT<Eigen::Ref<Mat>> factor(A);
        if (factor.info() != Eigen::Success) return false;
        inverse.setIdentity(A.rows(), A.cols());
        factor.matrixL().solveInPlace(inverse);
        V.noalias() = inverse.transpose() * inverse;
        return true;
    }

    double evaluate(const Vec& z, Vec& gradient) {
        const auto& terms = guide.model.terms;
        hp.noalias() = guide.warp.factor * z;
        hp += guide.warp.mean;
        root = guide.prior;
        b = guide.natural;
        double value = guide.constant + .5 * z.squaredNorm();
        for (int k = 0; k < int(terms.size()); ++k) {
            const auto& t = terms[k];
            auto& pop = population[k];
            pop.x = hp.segment(t.covariance_offset, t.covariance_dimension());
            value += t.covariance.prior_score(pop.x, pop.L, pop.values, pop.score);
            if (!pop.L.allFinite() || pop.L.diagonal().minCoeff() <= 0.) return neg_inf;
            pop.P = precision(pop.L);
            value -= .5 * t.levels() * logdet_cholesky(pop.L);
            const int r = t.observed.cols();
            if (r) {
                // The measured deviations are z - mu. Include their density
                // once per level, without integrating over z.
                const int j = guide.model.fixed[t.observed_fixed].offset;
                const auto R = pop.P.bottomRightCorner(r, r);
                const auto& z = guide.measurements[k];
                root.block(j, j, r, r) += t.levels() * R;
                b.segment(j, r).noalias() += R * z.sum;
                value -= .5 * (t.observed.size() * std::log(2 * pi) + R.cwiseProduct(z.scatter).sum());
            }
        }
        auto add_level = [&](const Level& l, Conditional* site) {
            const auto& t = terms[l.term];
            const auto& P = population[l.term].P;
            const int d = t.latent_dimension(), r = t.observed.cols();
            Mat& A = site ? site->root : root;
            A.block(l.offset, l.offset, d, d) += P.topLeftCorner(d, d);
            if (r) {
                const int j = guide.model.fixed[t.observed_fixed].offset;
                const auto U = P.topRightCorner(d, r);
                (site ? site->cross : root).block(l.offset, j, d, r) -= U;
                if (!site) root.block(j, l.offset, r, d) -= U.transpose();
                (site ? site->linear : b).segment(l.offset, d).noalias() -= U * t.observed.row(l.group).transpose();
            }
        };
        for (const auto& l : guide.shared) add_level(l, nullptr);
        for (int i = 0; i < int(local.size()); ++i) {
            const auto& s = guide.sites[i];
            auto& f = local[i];
            f.cross = s.cross;
            f.linear = s.linear;
            f.root = s.Q;
            for (const auto& l : s.levels) add_level(l, &f);
            if (!factorize(f.root, f.V)) return neg_inf;
            f.offset.noalias() = f.V * f.linear;
            f.slope.noalias() = -f.V * f.cross;
            root.noalias() += f.cross.transpose() * f.slope;
            b.noalias() -= f.cross.transpose() * f.offset;
            value += .5 * (f.linear.dot(f.offset) - logdet_cholesky(f.root));
        }
        if (!factorize(root, S)) return neg_inf;
        mean.noalias() = S * b;
        value += .5 * (b.dot(mean) - logdet_cholesky(root));
        if (!std::isfinite(value)) return neg_inf;

        // Fisher's identity needs only the marginal scatter of each term.
        for (auto& pop : population) pop.scatter.setZero(pop.P.rows(), pop.P.rows());
        auto accumulate = [&](const Level& l, const Vec& mu, const Mat& variance, const Mat& cross) {
            const auto& t = terms[l.term];
            const int d = t.latent_dimension(), r = t.observed.cols();
            residual.resize(t.dimension());
            residual.head(d) = mu.segment(l.offset, d);
            Mat& E = population[l.term].scatter;
            E.topLeftCorner(d, d) += variance.block(l.offset, l.offset, d, d);
            if (r) {
                const int j = guide.model.fixed[t.observed_fixed].offset;
                residual.tail(r) = t.observed.row(l.group).transpose() - mean.segment(j, r);
                E.bottomRightCorner(r, r) += S.block(j, j, r, r);
                E.topRightCorner(d, r) -= cross.block(l.offset, j, d, r);
                E.bottomLeftCorner(r, d) -= cross.block(l.offset, j, d, r).transpose();
            }
            E.noalias() += residual * residual.transpose();
        };
        for (const auto& l : guide.shared) accumulate(l, mean, S, S);
        // The conditional linear and cross terms can now hold marginal moments.
        for (int i = 0; i < int(local.size()); ++i) {
            auto& f = local[i];
            f.linear.noalias() = f.slope * mean;
            f.linear += f.offset;
            f.cross.noalias() = f.slope * S;
            f.V.noalias() += f.cross * f.slope.transpose();
            for (const auto& l : guide.sites[i].levels) accumulate(l, f.linear, f.V, f.cross);
        }
        score.resize(hp.size());
        for (int k = 0; k < int(terms.size()); ++k) {
            const auto& t = terms[k];
            auto& pop = population[k];
            derivative.noalias() = pop.P * pop.scatter;
            derivative.diagonal().array() -= t.levels();
            pop.L.transpose().triangularView<Eigen::Upper>().solveInPlace<Eigen::OnTheRight>(derivative);
            t.covariance.add_gradient(pop.x, pop.L, pop.values, derivative, pop.score);
            score.segment(t.covariance_offset, t.covariance_dimension()) = pop.score;
        }
        gradient.noalias() = guide.warp.factor.transpose() * score;
        gradient += z;
        return value;
    }

    // Split off the standard Gaussian and integrate its rotation exactly.
    // The Metropolis step reverses under a momentum flip. Refreshing between
    // steps is self-adjoint, so the reverse path just reverses the temperatures.
    double path(RNG& rng, Vec& z, Vec& grad, double u, bool reverse) {
        const int p = z.size(), stages = int(std::ceil(18 * std::sqrt(double(p))));
        const double step = .82 / std::sqrt(std::sqrt(double(p)));
        const double rho = std::exp(-.5 * step);
        const double noise = std::sqrt(1. - rho * rho);
        const double c = std::cos(step), s = std::sin(step);
        Vec momentum = normal_vector(rng, p), x(p), g(p), v(p);
        double work = u;
        for (int j = 1; j < stages; ++j) {
            const double beta = double(reverse ? stages - j : j) / stages;
            if (j > 1)
                for (double& m : momentum) m = rho * m + noise * normal(rng);
            const double start = beta * u - .5 * (z.squaredNorm() + momentum.squaredNorm());
            v = momentum + (.5 * step * beta) * grad;
            x = c * z + s * v;
            v = c * v - s * z;
            const double next = evaluate(x, g);
            if (std::isfinite(next)) v += (.5 * step * beta) * g;
            const double end = beta * next - .5 * (x.squaredNorm() + v.squaredNorm());
            if (std::log(uniform(rng)) < end - start) {
                z.swap(x);
                grad.swap(g);
                momentum.swap(v);
                u = next;
            } else {
                momentum = -momentum;
                // Forward draws need the accepted endpoint's conditional factors.
                if (!reverse && j == stages - 1) evaluate(z, g);
            }
            work += u;
        }
        return work / stages;
    }
};

// Each path draws the shared effects once. Within a site, all factors see
// the same draw of every local effect. In reverse, slot zero is the saved draw.
double generate(Marginal& target, RNG& rng, bool reverse,
                Eigen::Ref<const Vec, 0, Eigen::InnerStride<>> draw,
                Eigen::Ref<Mat> packed, Eigen::Ref<Mat> correction) {
    const auto& guide = target.guide;
    const auto& warp = guide.warp;
    const auto& model = guide.model;
    Vec z, grad;
    if (reverse) {
        z = draw.tail(warp.mean.size()) - warp.mean;
        warp.factor.triangularView<Eigen::Lower>().solveInPlace(z);
    } else z = normal_vector(rng, warp.mean.size());
    const double initial = target.evaluate(z, grad);
    if (!std::isfinite(initial)) {
        if (!reverse) packed.rowwise() = draw.head(packed.cols()).transpose();
        return neg_inf;
    }
    Vec beta(guide.width);
    double value = 0;
    if (reverse) {
        beta.head(model.fixed_dimension) = draw.head(model.fixed_dimension);
        for (const auto& l : guide.shared) {
            const int d = model.terms[l.term].latent_dimension();
            beta.segment(l.offset, d) = draw.segment(l.column, d);
        }
    } else {
        value = target.path(rng, z, grad, initial, false);
        beta = target.mean + target.root.transpose().triangularView<Eigen::Upper>().solve(normal_vector(rng, guide.width));
    }
    packed.leftCols(model.fixed_dimension).rowwise() = beta.head(model.fixed_dimension).transpose();
    for (const auto& l : guide.shared) {
        const int d = model.terms[l.term].latent_dimension();
        packed.middleCols(l.column, d).rowwise() = beta.segment(l.offset, d).transpose();
    }
    for (const auto& t : model.terms) if (t.observed.size()) {
        const int j = model.fixed[t.observed_fixed].offset, r = t.observed.cols();
        for (int g = 0; g < t.levels(); ++g) {
            const int col = model.fixed_dimension + t.effect_offset + g * t.dimension() + t.latent_dimension();
            packed.middleCols(col, r).rowwise() = t.observed.row(g) - beta.segment(j, r).transpose();
        }
    }
    Vec mu, h, x, qx;
    for (int i = 0; i < int(guide.sites.size()); ++i) {
        const auto& s = guide.sites[i];
        const auto& f = target.local[i];
        mu.noalias() = f.offset + f.slope * beta;
        h.noalias() = s.linear - s.cross * beta;
        x.resize(s.width);
        for (int j = 0; j < correction.rows(); ++j) {
            const bool saved = reverse && j == 0;
            if (!saved) {
                for (double& v : x) v = normal(rng);
                f.root.transpose().triangularView<Eigen::Upper>().solveInPlace(x);
                x += mu;
            }
            for (const auto& l : s.levels) {
                const int d = model.terms[l.term].latent_dimension();
                if (saved) x.segment(l.offset, d) = draw.segment(l.column, d);
                else packed.row(j - int(reverse)).segment(l.column, d) = x.segment(l.offset, d).transpose();
            }
            qx.noalias() = .5 * s.Q * x;
            correction(j, i) = x.dot(qx - h);
        }
    }
    if (reverse) value = target.path(rng, z, grad, initial, true);
    return value + beta.dot(.5 * guide.Q * beta - guide.linear);
}

Vec work(const Guide& guide, BatchLikelihood& likelihood, const Mat& source, const Mat& cached,
         int chains, int iterations, int count, int particles, int cores, RNG& rng, bool reverse,
         const std::function<void()>& interrupt) {
    const int groups = guide.sites.size(), k = particles - int(reverse);
    const int width = guide.model.fixed_dimension + guide.model.effect_dimension;
    const int half = iterations / 2, per_chain = count / chains;
    const int batch = std::max(1, 4096 / particles);
    const double log_particles = std::log(double(particles));
    Vec result(count);
    auto posterior_row = [&](int j) {
        return j / per_chain * iterations + half + int((j % per_chain + .5) * (iterations - half) / per_chain);
    };
    for (int begin = 0; begin < count; begin += batch) {
        const int n = std::min(batch, count - begin);
        Mat packed(n * k, width), correction(n * particles, groups);
        std::vector<uint64_t> seeds(n);
        for (auto& seed : seeds) seed = rng();
        const int workers = std::min(n, cores);
        parallel_for(cores, workers, [&](int worker) {
            Marginal target(guide);
            for (int i = worker; i < n; i += workers) {
                RNG stream(seeds[i]);
                const int j = begin + i;
                result[j] = generate(target, stream, reverse, source.row(posterior_row(j)).transpose(),
                                     packed.middleRows(i * k, k), correction.middleRows(i * particles, particles));
                if (reverse && !std::isfinite(result[j]))
                    throw std::runtime_error("nonfinite bridge guide at a posterior draw");
            }
        });
        const Mat& ll = likelihood.factors(packed);
        for (int i = 0; i < n; ++i) {
            const int j = begin + i;
            if (result[j] == neg_inf) continue;
            const int row = posterior_row(j);
            for (int g = 0; g < groups; ++g) {
                auto w = correction.col(g).segment(i * particles, particles);
                for (int f : guide.sites[g].factors) {
                    if (reverse) w[0] += cached(row, f);
                    w.tail(k) += ll.col(f).segment(i * k, k);
                }
                result[j] += logsumexp(w) - log_particles;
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
    Warp warp = fit_warp(source.rightCols(p), chains, iterations, options.cores);
    Guide guide(model, warp, source, cached, chains, iterations, options.cores);
    const int particles = std::max(2, int(std::ceil(std::sqrt(2. * guide.sites.size()))));
    // Spend the usual three likelihood rows per held-out draw on fewer, more
    // informative paths. Reuse reverse paths across independent forward runs.
    const int n = chains * std::max(4, 3 * (iterations - half) / (2 * particles - 1));
    result.representation = "annealed";
    result.dimension = source.cols();
    for (const auto& t : model.terms) result.dimension -= t.observed.size();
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
