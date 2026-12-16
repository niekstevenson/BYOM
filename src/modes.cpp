#include "exploration.hpp"
#include <byom/parallel.hpp>

namespace byom {
namespace {
// x is the individual coefficient, including its associated population offset.
// Conditional on everything outside the block, eta_f(x) = base_f + D_f x.
struct Site {
    const RandomTerm& term;
    const LocalBlock& block;
    const std::vector<int>& factors;
    const std::vector<Mat>& design;
    int first;
    Mat offset;
    Site(const Model& m, const ModeMove& move, const Mat& fixed)
        : term(m.terms[move.term]), block(term.local_blocks[move.block]),
          factors(block.level_factors[move.level]), design(block.design.empty() ? term.design : block.design),
          first(term.effect_offset + move.level * term.dimension()),
          offset(population_offset(m, fixed, move.term, move.level)) {}

    struct Context {
        Vec x, mean;
        Mat precision;
        double prior(const Vec& y) const {
            const Vec u = y - mean;
            return -.5 * u.dot(precision * u);
        }
    };
    Context context(const Mat& effects, const Mat& covariance, int c) const {
        const int d = block.dimension();
        const Mat P = precision(
            term.covariance.factor(covariance.row(c).segment(term.covariance_offset, term.covariance_dimension())));
        if (block.other.empty())
            return {(offset.row(c) + effects.row(c).segment(first, d)).transpose(), offset.row(c).transpose(),
                    P};
        Context a{Vec(d), Vec(d), Mat(d, d)};
        Vec cross = Vec::Zero(d);
        for (int j = 0; j < d; ++j) {
            int col = block.columns[j];
            a.mean[j] = offset(c, col);
            a.x[j] = a.mean[j] + effects(c, first + col);
            for (int k = 0; k < d; ++k) a.precision(j, k) = P(col, block.columns[k]);
            for (int k : block.other) cross[j] += P(col, k) * effects(c, first + k);
        }
        a.mean -= a.precision.llt().solve(cross);
        return a;
    }
};

struct Target {
    Scorer& sc;
    const Site& site;
    const std::vector<Mat>& eta;
    int c;
    Site::Context a;
    Mat root;
    Target(Scorer& scorer, const Site& b, const std::vector<Mat>& predictors, const TransportState& state,
           int chain)
        : sc(scorer), site(b), eta(predictors), c(chain), a(b.context(state.effects, state.covariance_coordinates, c)),
          root(cholesky(precision(cholesky(a.precision)))) {}
    Vec likelihood(const Mat& z, const char* kernel) const {
        Mat delta = z * root.transpose();
        delta.rowwise() += (a.mean - a.x).transpose();
        Vec ll = Vec::Zero(z.rows());
        const auto counters = sc.account(kernel, Stage::mode_discovery);
        for (int f : site.factors) {
            Mat rows = delta * site.design[f].transpose();
            rows.rowwise() += eta[f].row(c);
            ll += sc.score(f, rows, counters);
        }
        return ll;
    }
    Vec whiten(const Vec& x) const { return root.triangularView<Eigen::Lower>().solve(x - a.mean); }
    Vec density(const Mat& z) const { return likelihood(z, "mode fit") - .5 * z.rowwise().squaredNorm(); }
};

// Integrate between valleys in grid units. Fit a quadratic to the three log
// densities nearest the peak, including its unseen tail at a grid edge.
double log_area(const Vec& v, int lo, int peak, int hi) {
    double top = v[peak], area = 0;
    int left = peak, right = peak;
    if (hi - lo >= 2) {
        const int mid = std::clamp(peak, lo + 1, hi - 1);
        const double a = v[mid] - v[mid - 1], b = v[mid] - v[mid + 1];
        const double curvature = a + b;
        if (curvature > 0 && std::isfinite(curvature)) {
            const double shift = .5 * (a - b) / curvature;
            const double scale = std::sqrt(.5 * curvature);
            top = v[mid] + .5 * curvature * shift * shift;
            const double lower = peak == lo ? 1 : std::erf(scale * (1 + shift));
            const double upper = peak == hi ? 1 : std::erf(scale * (1 - shift));
            area = .5 * std::sqrt(pi) / scale * (lower + upper);
            left = mid - 1;
            right = mid + 1;
        }
    }
    auto trapezoid = [&](int i) {
        return .5 * (std::exp(v[i] - top) + std::exp(v[i + 1] - top));
    };
    for (int i = lo; i < left; ++i) area += trapezoid(i);
    for (int i = right; i < hi; ++i) area += trapezoid(i);
    return top + std::log(area);
}

struct Peak {
    double score = 0;
    int time = 0, chain = 0;
    Vec start;
};
void screen(const Target& target, int time, const Mat& baseline, Peak& best) {
    const int d = target.root.rows(), radius = 8;
    const Vec center = target.whiten(target.a.x);
    Mat points(2 * radius * d, d);
    for (int j = 0; j < d; ++j) {
        const Vec direction = target.root.row(j).normalized().transpose();
        for (int h = 0; h < 2 * radius; ++h)
            points.row(j * 2 * radius + h) = center + .5 * (h - radius + (h >= radius)) * direction;
    }
    const Vec values = target.density(points);
    double middle = target.a.prior(target.a.x);
    for (int f : target.site.factors) middle += baseline(target.c, f);
    for (int j = 0; j < d; ++j) {
        Vec v(2 * radius + 1);
        v << values.segment(j * 2 * radius, radius), middle, values.segment(j * 2 * radius + radius, radius);
        // Include peaks at either edge. Adjacent regions share a valley.
        int prev = -1;
        double previous_area = 0;
        for (int lo = 0; lo < 2 * radius;) {
            int h = lo;
            while (h < 2 * radius && v[h + 1] >= v[h]) ++h;
            int hi = h;
            while (hi < 2 * radius && v[hi + 1] <= v[hi]) ++hi;
            if (hi == lo || (prev < 0 && hi == 2 * radius)) break;
            const double area = log_area(v, lo, h, hi);
            if (prev >= 0) {
                const double dip = std::min(v[h], v[prev]) - v[lo];
                const double score = 2 * logistic(-std::abs(area - previous_area)) * (-std::expm1(-dip));
                if (score > best.score) {
                    const int at = std::abs(h - radius) > std::abs(prev - radius) ? h : prev;
                    best = {score, time, target.c,
                            points.row(j * 2 * radius + at - (at > radius)).transpose()};
                }
            }
            prev = h;
            previous_area = area;
            lo = hi;
        }
    }
}

// Discarded annealing from a broad Gaussian reference. Cached likelihoods
// determine the next power and the stratified resampling weights.
Mat discover(const Target& target, RNG& rng, int n) {
    const int d = target.root.rows();
    auto noise = [&] { return Mat::NullaryExpr(n, d, [&] { return normal(rng); }).eval(); };
    Mat z = noise();
    Vec ll = target.likelihood(z, "mode particles");
    if (!std::isfinite(ll.maxCoeff())) return Mat(0, d);
    for (double beta = 0; beta < 1;) {
        const Vec centered = ll.array() - ll.maxCoeff();
        auto weights = [&](double b) -> Vec { return ((b - beta) * centered.array()).exp(); };
        double lo = beta, hi = 1;
        Vec w = weights(hi);
        if (w.sum() * w.sum() < .75 * n * w.squaredNorm()) {
            for (int k = 0; k < 32; ++k) {
                double mid = .5 * (lo + hi);
                Vec v = weights(mid);
                if (v.sum() * v.sum() < .75 * n * v.squaredNorm())
                    hi = mid;
                else
                    lo = mid;
            }
            w = weights(hi);
        }
        beta = hi;
        w /= w.sum();
        Mat old = z;
        Vec previous = ll;
        int j = 0;
        double cdf = w[0];
        for (int i = 0; i < n; ++i) {
            const double p = (i + uniform(rng)) / n;
            while (j < n - 1 && cdf < p) cdf += w[++j];
            z.row(i) = old.row(j);
            ll[i] = previous[j];
        }
        Mat x = z.rowwise() - z.colwise().mean();
        Mat step = (2.38 / std::sqrt(d)) * cholesky(x.transpose() * x / (n - 1) + .001 * Mat::Identity(d, d));
        for (int k = 0; k < 4; ++k) {
            Mat y = z + noise() * step.transpose();
            Vec next = target.likelihood(y, "mode particles");
            for (int i = 0; i < n; ++i)
                if (std::log(uniform(rng)) <
                    beta * (next[i] - ll[i]) + .5 * (z.row(i).squaredNorm() - y.row(i).squaredNorm())) {
                    z.row(i) = y.row(i);
                    ll[i] = next[i];
                }
        }
    }
    Mat x = z * target.root.transpose();
    x.rowwise() += target.a.mean.transpose();
    return x;
}

// Spread the starts across the independent cloud and the occupied regions.
Mat starts(const Target& search, const MapTraining& bank, const ModeMove& move, RNG& rng) {
    const auto& m = search.sc.model;
    const auto& b = search.site;
    const int d = search.root.rows(), C = bank.states.front()->fixed.rows();
    // Independent populations keep resampling in one search from eliminating
    // the only representatives of a narrow region in the others.
    const int clouds = bank.disagreement() ? 3 : 1, size = std::max(128, 24 * d);
    Mat x(clouds * size, d);
    int n = 0;
    for (int j = 0; j < clouds; ++j) {
        const Mat cloud = discover(search, rng, size);
        x.middleRows(n, cloud.rows()) = cloud;
        n += cloud.rows();
    }
    const int times = std::min<int>(bank.states.size(), std::max(1, n / C));
    x.conservativeResize(n + C * times, d);
    for (int i = 0; i < times; ++i) {
        const auto& h = *bank.states[(2 * i + 1) * bank.states.size() / (2 * times)];
        const Mat offset = population_offset(m, h.fixed, move.term, move.level);
        for (int j = 0; j < d; ++j) {
            const int col = b.block.columns[j];
            x.col(j).segment(n + i * C, C) = offset.col(col) + h.effects.col(b.first + col);
        }
    }
    Mat centered = x.rowwise() - x.colwise().mean();
    Mat root =
        cholesky(centered.transpose() * centered / x.rows() + 1e-6 * search.root * search.root.transpose());
    Mat z = root.triangularView<Eigen::Lower>().solve(centered.transpose()).transpose();
    Mat seeds(4 + 2 * clouds, d);
    Vec dist = Vec::Ones(x.rows());
    for (int j = 0; j < seeds.rows(); ++j) {
        if (!dist.sum()) return seeds.topRows(j);
        const int k = std::discrete_distribution<int>(dist.data(), dist.data() + dist.size())(rng);
        seeds.row(j) = x.row(k);
        Vec r = (z.rowwise() - z.row(k)).rowwise().squaredNorm();
        dist = j ? dist.cwiseMin(r).eval() : r;
    }
    return seeds;
}

// BFGS uses true, batched conditional values. Store only the likelihood
// quadratic so it can be combined with a different population draw.
Mode fit(const Target& target, Vec z) {
    int d = z.size();
    const Mat I = Mat::Identity(d, d);
    Mat B = I, stencil(2 * d + 1, d);
    Vec g(d), last_g, last_z;
    constexpr double h = .0004;
    for (int iter = 0; iter < 56; ++iter) {
        stencil.rowwise() = z.transpose();
        for (int j = 0; j < d; ++j) {
            stencil(2 * j + 1, j) += h;
            stencil(2 * j + 2, j) -= h;
        }
        Vec lp = target.density(stencil);
        if (!lp.allFinite()) return {};
        for (int j = 0; j < d; ++j) g[j] = (lp[2 * j + 1] - lp[2 * j + 2]) / (2 * h);
        if (g.lpNorm<Eigen::Infinity>() < .001) break;
        if (iter) {
            Vec s = z - last_z, y = last_g - g;
            double sy = s.dot(y);
            if (sy > 1e-10 * s.norm() * y.norm()) {
                Vec by = B * y;
                B.noalias() += ((sy + y.dot(by)) / (sy * sy)) * (s * s.transpose()) -
                               (by * s.transpose() + s * by.transpose()) / sy;
            }
        }
        Vec step = B * g;
        if (step.norm() > 3) step *= 3 / step.norm();
        Mat path(12, d);
        for (int k = 0; k < path.rows(); ++k) path.row(k) = z + std::ldexp(1., -k) * step;
        Vec proposed = target.density(path);
        int k = 0;
        while (k < path.rows() && !(proposed[k] >= lp[0] + std::ldexp(.0001, -k) * step.dot(g))) ++k;
        if (k == path.rows()) break;
        last_z = z;
        last_g = g;
        z = path.row(k);
    }
    std::vector<int> columns(d);
    std::iota(columns.begin(), columns.end(), 0);
    Vec step = Vec::Constant(d, .003);
    Mat probe(1 + 2 * d * d, d), H;
    probe.row(0) = z;
    quadratic_stencil(probe, 1, z, step, columns);
    Vec v = target.likelihood(probe, "mode curvature");
    if (!v.allFinite()) return {};
    quadratic_derivatives(v.tail(v.size() - 1), v[0], step, columns, g, H);
    const Mat inv = target.root.triangularView<Eigen::Lower>().solve(I);
    return {target.a.mean + target.root * z, inv.transpose() * g, inv.transpose() * H * inv, v[0]};
}

// Condition each frozen likelihood approximation on the current Gaussian prior.
// A shared Student residual gives a reversible map between pairs of components.
struct Mixture {
    std::vector<Conditional> refs;
    Vec weight, log_normalizer;
    Mixture(const Site::Context& a, const std::vector<Mode>& modes)
        : weight(modes.size()), log_normalizer(modes.size()) {
        refs.reserve(modes.size());
        for (int j = 0; j < weight.size(); ++j) {
            const auto& q = modes[j];
            Eigen::LLT<Mat> system(a.precision + q.information);
            Vec step = system.solve(q.gradient + a.precision * (a.mean - q.center));
            auto& r = refs.emplace_back(Conditional{q.center + step, system.matrixL()});
            r.precision_chol /= std::sqrt(.84);
            log_normalizer[j] = .5 * logdet_cholesky(r.precision_chol);
            weight[j] = q.loglik + step.dot(q.gradient - .5 * q.information * step) + a.prior(r.mean) -
                        log_normalizer[j];
        }
        weight = (weight.array() - logsumexp(weight)).exp();
        weight = .9 * weight.array() + .1 / weight.size();
        log_normalizer += weight.array().log().matrix();
    }
    Vec labels(const Vec& x) const {
        Vec logp = log_normalizer;
        for (int j = 0; j < logp.size(); ++j) {
            const auto& r = refs[j];
            const double radius = (r.precision_chol.transpose() * (x - r.mean)).squaredNorm();
            logp[j] -= .5 * (8 + x.size()) * std::log1p(radius / 8);
        }
        return logp;
    }
    Candidate propose(const Vec& x, RNG& rng) const {
        Vec l = labels(x);
        Vec prob = (l.array() - l.maxCoeff()).exp();
        int i = std::discrete_distribution<int>(prob.data(), prob.data() + prob.size())(rng);
        prob = weight;
        prob[i] = 0;
        int j = std::discrete_distribution<int>(prob.data(), prob.data() + prob.size())(rng);
        Vec z = refs[i].precision_chol.transpose() * (x - refs[i].mean);
        Vec y = refs[j].mean + refs[j].precision_chol.transpose().triangularView<Eigen::Upper>().solve(z);
        // Component density determinants cancel the Jacobian. Excluding the
        // current label in each direction leaves the two log(1-w) terms.
        double correction =
            logsumexp(l) - logsumexp(labels(y)) + std::log1p(-weight[i]) - std::log1p(-weight[j]);
        return {std::move(y), correction};
    }
};

void train(Scorer& sc, const MapTraining& bank, const Peak& peak, ModeMove& move, RNG& rng) {
    const auto& m = sc.model;
    const auto& s = *bank.states[peak.time];
    const Site site(m, move, s.fixed);
    const auto eta = m.predictors(s.fixed, s.effects);
    const Target target(sc, site, eta, s, peak.chain);
    // A single population draw can contract around the occupied region.
    // Search from the model's broader prior scale, then fit at actual draws.
    Target search = target;
    const auto& t = site.term;
    Mat V;
    if (t.covariance.custom()) {
        // A structured prior has no per-coefficient scale. Pool the training chains.
        V = Mat::Zero(t.dimension(), t.dimension());
        for (int c = 0; c < s.covariance_coordinates.rows(); ++c) {
            const Mat L = t.covariance.factor(s.covariance_coordinates.row(c).segment(
                t.covariance_offset, t.covariance_dimension()).transpose());
            V.noalias() += L * L.transpose();
        }
        V /= s.covariance_coordinates.rows();
    } else V = t.covariance.scale.array().square().matrix().asDiagonal();
    Vec center = Vec::Zero(t.dimension());
    for (const auto& a : m.associations)
        if (a.term == move.term) {
            const auto& fixed = m.fixed[a.fixed];
            const Mat& D = a.map(move.level);
            V.noalias() += D * fixed.prior_covariance * D.transpose();
            center.noalias() += D * fixed.prior_mean;
        }
    const auto& cols = site.block.columns;
    Mat prior(cols.size(), cols.size());
    for (int j = 0; j < int(cols.size()); ++j) {
        search.a.mean[j] = center[cols[j]];
        for (int k = 0; k < int(cols.size()); ++k) prior(j, k) = V(cols[j], cols[k]);
    }
    search.root = cholesky(prior);
    const Mat seeds = starts(search, bank, move, rng);
    auto add = [&](const Target& context, const Vec& z) {
        Mode q = fit(context, z);
        if (!q.center.size()) return;
        for (const auto& r : move.modes) {
            const Vec delta = q.center - r.center;
            if (delta.dot((r.information + context.a.precision) * delta) < .04) return;
        }
        move.modes.push_back(std::move(q));
    };
    add(target, peak.start);
    auto refit = [&](const Target& context) {
        for (int i = 0; i < seeds.rows(); ++i) add(context, context.whiten(seeds.row(i)));
    };
    // A narrow hierarchy can pull every local fit into the occupied region.
    if (bank.disagreement()) {
        search.a.precision = precision(search.root);
        refit(search);
    }
    const int C = std::min<int>(s.fixed.rows(), 4);
    for (int c = 0; c < C; ++c) {
        const int at = (2 * c + 1) * bank.states.size() / (2 * C);
        const auto& h = *bank.states[at];
        const Site b(m, move, h.fixed);
        const auto predictors = m.predictors(h.fixed, h.effects);
        const Target other(sc, b, predictors, h, (2 * c + 1) * s.fixed.rows() / (2 * C));
        add(other, other.whiten(other.a.x));
        refit(other);
    }
    if (move.modes.size() < 2) move.modes.clear();
}
} // namespace

void discover_modes(Scorer& sc, SamplerRun& run, const SamplerOptions& o) {
    const auto& bank = run.training;
    const auto& m = sc.model;
    std::vector<ModeMove> blocks;
    for (int t = 0; t < int(m.terms.size()); ++t) {
        const auto& term = m.terms[t];
        for (int j = 0; j < int(term.local_blocks.size()); ++j)
            for (int g = 0; g < term.levels(); ++g)
                if (!term.local_blocks[j].level_factors[g].empty()) blocks.push_back({t, g, j, {}});
    }
    const int n = blocks.size();
    if (!n) return;
    const bool native = sc.plan->native;
    const int workers = native ? std::min(o.cores, n) : 1;
    std::vector<Scorer> scores;
    for (int i = 0; i < workers; ++i) scores.emplace_back(sc, 1, native ? i : -1);
    std::vector<Peak> peaks(n);
    // Probe beyond the occupied region even if all chains agree.
    const int epochs = bank.disagreement() ? 4 : 1;
    for (int k = 0; k < epochs; ++k) {
        const int at = (2 * k + 1) * bank.states.size() / (2 * epochs);
        const auto& s = *bank.states[at];
        const auto eta = m.predictors(s.fixed, s.effects);
        parallel_for(workers, workers, [&](int w) {
            for (int j = w; j < n; j += workers) {
                Site b(m, blocks[j], s.fixed);
                for (int c = 0; c < o.chains; ++c)
                    screen(Target(scores[w], b, eta, s, c), at, bank.logs[at], peaks[j]);
            }
        });
    }
    for (auto& worker : scores) sc.collect(worker);
    // The inverse concentration of peak scores sets the refit budget.
    Vec mass(n);
    for (int j = 0; j < n; ++j) mass[j] = peaks[j].score;
    const double best = mass.maxCoeff();
    if (!best) return;
    mass /= best;
    const double effective = mass.sum() * mass.sum() / mass.squaredNorm();
    // Discount weak profiles when chains agree. One unit of evidence
    // corresponds to a relative peak score of 1 / training rows.
    const double coverage = -std::expm1(-best * o.chains * bank.states.size());
    const int count =
        std::min(n, int(bank.disagreement() ? std::ceil(effective) : std::round(effective * coverage)));
    if (!count) return;
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + count, order.end(),
                      [&](int i, int j) { return mass[i] > mass[j]; });
    const int tasks = std::min(count, workers), width = o.cores / tasks;
    scores.clear();
    for (int w = 0; w < tasks; ++w) scores.emplace_back(sc, width, native ? w * width : -1);
    parallel_for(tasks, tasks, [&](int w) {
        for (int i = w; i < count; i += tasks) {
            int j = order[i];
            RNG rng(o.seed + 104729ULL * (j + 1));
            train(scores[w], bank, peaks[j], blocks[j], rng);
        }
    });
    for (auto& worker : scores) sc.collect(worker);
    for (auto& block : blocks)
        if (!block.modes.empty()) run.modes.push_back(std::move(block));
}

void move_modes(Scorer& sc, State& state, std::vector<RNG>& rngs, std::vector<ModeMove>& moves) {
    if (moves.empty()) return;
    const int C = state.chains();
    std::vector<int> chains(C);
    std::iota(chains.begin(), chains.end(), 0);
    for (auto& move : moves) {
        Site b(sc.model, move, state.fixed);
        Mat delta(C, b.block.dimension());
        Vec ratio(C);
        for (int c = 0; c < C; ++c) {
            auto a = b.context(state.effects, state.covariance_coordinates, c);
            auto proposal = Mixture(a, move.modes).propose(a.x, rngs[c]);
            delta.row(c) = proposal.value - a.x;
            ratio[c] = proposal.log_correction + a.prior(proposal.value) - a.prior(a.x);
        }
        std::vector<Mat> proposed;
        for (int f : b.factors) proposed.push_back(state.predictors[f] + delta * b.design[f].transpose());
        Mat logs = sc.changed_panel(b.factors, state, proposed, chains, "mode jump", Stage::production);
        for (int j = 0; j < int(b.factors.size()); ++j) ratio += logs.col(j) - state.loglik.col(b.factors[j]);
        move.attempts += C;
        for (int c = 0; c < C; ++c)
            if (std::log(uniform(rngs[c])) < ratio[c]) {
                ++move.accepted;
                for (int j = 0; j < delta.cols(); ++j)
                    state.effects(c, b.first + b.block.columns[j]) += delta(c, j);
                for (int j = 0; j < int(b.factors.size()); ++j) {
                    int f = b.factors[j];
                    state.predictors[f].row(c) = proposed[j].row(c);
                    state.loglik(c, f) = logs(c, j);
                }
            }
    }
}
} // namespace byom
