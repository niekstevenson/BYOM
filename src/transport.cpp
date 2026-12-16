#include <byom/parallel.hpp>
#include "byom/guides.hpp"
#include "byom/kernels.hpp"
#include <Eigen/Eigenvalues>
#include <Eigen/QR>

namespace byom {
namespace {
Mat effects_for(const State &state, const RandomTerm &term, int c) {
    Mat x(term.levels(), term.dimension());
    for (int g = 0; g < term.levels(); ++g)
        x.row(g) = state.effects.row(c).segment(term.effect_offset + g * term.dimension(),
                                                term.dimension());
    return x;
}
// A common column selector needs only a scatter and a gather, even with crossed terms.
std::vector<int> selected_channels(const RandomTerm& term) {
    if (term.affected.empty()) return {};
    const auto& design = term.design[term.affected.front()];
    std::vector<int> channels;
    for (int j = 0; j < design.cols(); ++j) {
        Eigen::Index i;
        if (design.col(j).maxCoeff(&i) != 1 || design.col(j).count() != 1 ||
            design.row(i).count() != 1) return {};
        channels.push_back(i);
    }
    for (int f : term.affected)
        if (term.design[f] != design) return {};
    return channels;
}
Mat conditional_natural(const State& state, const RandomTerm& term, const QuadraticGuide& chart,
                        const TransportGeometry& geometry, const Mat& current, int chain) {
    Mat natural = Mat::Zero(term.levels(), term.dimension());
    const auto& channels = geometry.channels;
    Vec complement, correction;
    for (int g = 0; g < term.levels(); ++g)
        for (int f : term.level_factors[g]) {
            if (channels.empty()) {
                complement.noalias() = term.design[f] * current.row(g).transpose();
                complement = state.predictors[f].row(chain).transpose() - complement - chart.anchors[f];
                correction.noalias() = geometry.weighted[f] * complement;
                natural.row(g) += (geometry.gradient[f] - correction).transpose();
            } else {
                complement = state.predictors[f].row(chain).transpose();
                for (int j = 0; j < term.dimension(); ++j) complement[channels[j]] -= current(g, j);
                complement -= chart.anchors[f];
                correction.noalias() = chart.precisions[f] * complement;
                for (int j = 0; j < term.dimension(); ++j)
                    natural(g, j) += chart.gradients[f][channels[j]] - correction[channels[j]];
            }
        }
    const int r = term.observed.cols();
    if (r) natural.rightCols(r) = current.rightCols(r);
    return natural;
}
struct GaussianConditional {
    std::vector<Mat> precision_chol;
    Mat mean;
};
GaussianConditional conditional(const Mat &natural, const std::vector<Mat> &curvature,
                                const Mat &factor, int observed) {
    if (observed) {
        const int d = factor.rows(), k = d - observed;
        const Mat Q = precision(factor);
        GaussianConditional out;
        out.mean = natural;
        out.precision_chol.assign(natural.rows(), Mat::Identity(d, d));
        for (int g = 0; g < natural.rows(); ++g) {
            auto L = out.precision_chol[g].topLeftCorner(k, k);
            L = cholesky(Q.topLeftCorner(k, k) + curvature[g].topLeftCorner(k, k));
            Vec h = natural.row(g).head(k).transpose() -
                    Q.topRightCorner(k, observed) * natural.row(g).tail(observed).transpose();
            out.mean.row(g).head(k) = L.transpose().triangularView<Eigen::Upper>()
                .solve(L.triangularView<Eigen::Lower>().solve(h)).transpose();
        }
        return out;
    }
    Mat inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(factor.rows(), factor.cols()));
    GaussianConditional out;
    out.mean.resize(natural.rows(), natural.cols());
    out.precision_chol.reserve(natural.rows());
    for (int g = 0; g < natural.rows(); ++g) {
        Mat white = cholesky(Mat::Identity(factor.rows(), factor.cols()) +
                             factor.transpose() * curvature[g] * factor);
        Eigen::HouseholderQR<Mat> qr(white.transpose() * inverse);
        Mat upper = qr.matrixQR().triangularView<Eigen::Upper>();
        for (int j = 0; j < upper.rows(); ++j)
            upper.row(j) *= std::copysign(1., upper(j, j));
        Mat L = upper.transpose();
        Vec n = natural.row(g).transpose();
        out.mean.row(g) = L.transpose()
                              .triangularView<Eigen::Upper>()
                              .solve(L.triangularView<Eigen::Lower>().solve(n))
                              .transpose();
        out.precision_chol.push_back(std::move(L));
    }
    return out;
}
Mat conditioned_effects(const Mat &current, const GaussianConditional &old,
                        const GaussianConditional &next) {
    Mat out(current.rows(), current.cols());
    for (int g = 0; g < current.rows(); ++g) {
        Vec residual =
            old.precision_chol[g].transpose() * (current.row(g) - old.mean.row(g)).transpose();
        out.row(g) = next.mean.row(g) + next.precision_chol[g]
                                            .transpose()
                                            .triangularView<Eigen::Upper>()
                                            .solve(residual)
                                            .transpose();
    }
    return out;
}
// The actual affine carry is corrected against the true Gaussian hierarchy.
double carried_prior_change(const RandomTerm& term, const Vec& old_packed, const Vec& next_packed,
                            const Mat& old_factor, const Mat& next_factor,
                            const Mat& current, const Mat& candidate,
                            const GaussianConditional& old, const GaussianConditional& next) {
    double ratio = term.covariance.log_density(next_packed, next_factor) -
                   term.covariance.log_density(old_packed, old_factor) +
                   term.levels() * (old_factor.diagonal().array().log().sum() -
                                    next_factor.diagonal().array().log().sum());
    for (int g = 0; g < term.levels(); ++g) {
        const Vec a = old_factor.triangularView<Eigen::Lower>().solve(current.row(g).transpose()),
                  b = next_factor.triangularView<Eigen::Lower>().solve(candidate.row(g).transpose());
        ratio += .5 * (a.squaredNorm() - b.squaredNorm()) +
                 old.precision_chol[g].diagonal().array().log().sum() -
                 next.precision_chol[g].diagonal().array().log().sum();
    }
    return ratio;
}
template<class Density>
std::pair<double, std::uint64_t> slice_scale(RNG &rng, double current, double start,
                                             const Density &density) {
    std::uint64_t evaluations = 0;
    auto value = [&](double x) {
        ++evaluations;
        const double result = density(x);
        return std::isfinite(result) ? result : neg_inf;
    };
    double height = start + std::log(uniform(rng)), left = current - uniform(rng), right = left + 1;
    int lb = std::uniform_int_distribution<int>(0, 31)(rng), rb = 31 - lb;
    while (lb > 0 && value(left) > height) {
        left -= 1;
        --lb;
    }
    while (rb > 0 && value(right) > height) {
        right += 1;
        --rb;
    }
    while (true) {
        double x = left + uniform(rng) * (right - left);
        if (value(x) >= height)
            return {x, evaluations};
        if (x < current)
            left = x;
        else
            right = x;
    }
}
// Commit one coherent endpoint, including its exact factor caches.
KernelStats finish_transport(Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, const RandomTerm &t,
                             const std::vector<Mat> &candidate, const Mat &covariance,
                             const Vec &target_change, const Vec &invalid,
                             const std::string &kernel, Stage stage) {
    const int C = state.chains(), F = t.affected.size();
    std::vector<Mat> proposed(F);
    for (int j = 0; j < F; ++j) {
        int f = t.affected[j], g = t.membership[f];
        proposed[j] = state.predictors[f];
        for (int c = 0; c < C; ++c)
            proposed[j].row(c) +=
                (t.design[f] * (candidate[c].row(g).transpose() -
                                state.effects.row(c)
                                    .segment(t.effect_offset + g * t.dimension(), t.dimension())
                                    .transpose()))
                    .transpose();
    }
    std::vector<int> valid;
    for (int c = 0; c < C; ++c)
        if (!invalid[c])
            valid.push_back(c);
    Mat logs = scorer.changed_panel(t.affected, state, proposed, valid, kernel, stage);
    KernelStats out;
    out.accepted = Mat::Zero(C, 1);
    out.squared_jump = Mat::Zero(C, 1);
    out.invalid = invalid;
    for (int c = 0; c < C; ++c) {
        if (invalid[c]) continue;
        double ratio = target_change[c];
        for (int j = 0; j < F; ++j)
            ratio += state.beta * (logs(c, j) - state.loglik(c, t.affected[j]));
        if (!(std::log(uniform(rngs[c])) < std::min(ratio, 0.)))
            continue;
        out.accepted(c, 0) = 1;
        Vec old = state.covariance_coordinates.row(c)
                      .segment(t.covariance_offset, t.covariance_dimension())
                      .transpose(),
            next = covariance.row(c).transpose();
        const int width = t.covariance.slice_dimension();
        out.squared_jump(c, 0) = (next.head(width) - old.head(width)).squaredNorm();
        state.covariance_coordinates.row(c).segment(t.covariance_offset, t.covariance_dimension()) =
            covariance.row(c);
        for (int g = 0; g < t.levels(); ++g)
            state.effects.row(c).segment(t.effect_offset + g * t.dimension(), t.dimension()) =
                candidate[c].row(g);
        for (int j = 0; j < F; ++j) {
            int f = t.affected[j];
            state.predictors[f].row(c) = proposed[j].row(c);
            state.loglik(c, f) = logs(c, j);
        }
    }
    return out;
}
} // namespace

TransportGeometry transport_geometry(const Model &model, int term_index, const Guide &guide) {
    const auto& term = model.terms[term_index];
    TransportGeometry out;
    const auto &chart = guide.first_chart();
    const int d = term.dimension();
    // Fixed blocks can also affect factors outside this random term.
    std::vector<bool> affected(model.factor_count(), false);
    for (int f : term.affected) affected[f] = true;
    int p = 0;
    for (int b = 0; b < int(model.fixed.size()); ++b) {
        const auto& fixed = model.fixed[b];
        if (!std::any_of(term.affected.begin(), term.affected.end(),
                        [&](int f) { return fixed.design[f].squaredNorm() > 0; })) continue;
        out.blocks.push_back(b); out.offsets.push_back(p);
        for (int j = 0; j < fixed.dimension(); ++j) out.columns.push_back(fixed.offset + j);
        p += fixed.dimension();
        for (int f : fixed.affected) affected[f] = true;
    }
    out.design.resize(model.factor_count());
    for (int f = 0; f < model.factor_count(); ++f) {
        if (!affected[f]) continue;
        out.factors.push_back(f);
        out.design[f] = Mat::Zero(model.response_count(), p);
        for (int b = 0; b < int(out.blocks.size()); ++b) {
            const auto& fixed = model.fixed[out.blocks[b]];
            out.design[f].middleCols(out.offsets[b], fixed.dimension()) = fixed.design[f];
        }
    }
    // Project the guide once per refresh. Selectors can use the guide directly.
    out.channels = selected_channels(term);
    if (out.channels.empty()) {
        out.weighted.resize(model.factor_count());
        out.gradient.resize(model.factor_count());
    }
    out.cross.assign(term.levels(), Mat::Zero(d, p));
    Mat weighted;
    for (int g = 0; g < term.levels(); ++g) {
        Mat H = Mat::Zero(d, d);
        for (int f : term.level_factors[g]) {
            weighted.noalias() = term.design[f].transpose() * chart.precisions[f];
            H.noalias() += weighted * term.design[f];
            out.cross[g].noalias() += weighted * out.design[f];
            if (out.channels.empty()) {
                out.weighted[f] = std::move(weighted);
                out.gradient[f].noalias() = term.design[f].transpose() * chart.gradients[f];
            }
        }
        Eigen::SelfAdjointEigenSolver<Mat> eig(symmetric(H));
        Mat noise = eig.eigenvectors() * eig.eigenvalues().cwiseMax(0.).cwiseSqrt().asDiagonal();
        out.curvature.push_back(noise * noise.transpose());
    }
    return out;
}
// Slice the covariance marginal of the frozen quadratic likelihood guide.
// Correct the affine carry with its Jacobian and the true hierarchy density.
KernelStats scalar_transport(const Model &model, Scorer &scorer, State &state,
                             std::vector<RNG> &rngs, int term, const Guide &guide,
                             const TransportGeometry &geometry, const Vec &probabilities,
                             Stage stage, int cores) {
    const auto &t = model.terms[term];
    const auto &chart = guide.first_chart();
    const int C = state.chains();
    auto before = scorer.cost.factor_rows;
    std::vector<Mat> candidate(C);
    Mat covariance = state.covariance_coordinates.middleCols(t.covariance_offset, t.covariance_dimension());
    std::vector<std::uint64_t> cheap(C, 0);
    Vec invalid = Vec::Zero(C), target_change = Vec::Zero(C);
    parallel_for(cores, C, [&](int c) {
        RNG &rng = rngs[c];
        const Mat current = effects_for(state, t, c);
        candidate[c] = current;
        Mat natural = conditional_natural(state, t, chart, geometry, current, c);
        Vec packed = covariance.row(c).transpose();
        Mat oldfactor, newfactor;
        const int coordinate =
            std::discrete_distribution<int>(probabilities.data(), probabilities.data() + probabilities.size())(rng);
        const double start = t.covariance.reference<false>(packed, natural, geometry.curvature, t.observed.cols(), &oldfactor).first;
        cheap[c] = 1;
        if (!std::isfinite(start)) {
            invalid[c] = 1;
            return;
        }
        const double current_scale = packed[coordinate];
        double endpoint = start;
        auto density = [&](double value) {
            packed[coordinate] = value;
            endpoint = t.covariance.reference<false>(packed, natural, geometry.curvature, t.observed.cols(), &newfactor).first;
            return endpoint;
        };
        const auto result = slice_scale(rng, current_scale, start, density);
        cheap[c] += result.second;
        packed[coordinate] = result.first;
        const auto old = conditional(natural, geometry.curvature, oldfactor, t.observed.cols()),
                   next = conditional(natural, geometry.curvature, newfactor, t.observed.cols());
        Mat transported = conditioned_effects(current, old, next);
        const double target = carried_prior_change(t, covariance.row(c).transpose(), packed,
            oldfactor, newfactor, current, transported, old, next) + start - endpoint;
        if (!std::isfinite(target)) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = packed.transpose();
        target_change[c] = target;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
        target_change, invalid, "surrogate_scale:" + t.name, stage);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = std::accumulate(cheap.begin(), cheap.end(), std::uint64_t(0));
    return out;
}

// Three fixed leapfrog steps act on the collapsed Gaussian surrogate. The
// endpoint correction uses the true hierarchy, kinetic energy and carry Jacobian.
KernelStats hamiltonian_transport(const Model &model, Scorer &scorer, State &state,
                                  std::vector<RNG> &rngs, int term, const Guide &guide,
                                  const TransportGeometry &geometry, double step_size, Stage stage, int cores) {
    const auto &t = model.terms[term];
    const int C = state.chains();
    auto before = scorer.cost.factor_rows;
    const auto &chart = guide.first_chart();
    std::vector<Mat> candidate(C);
    Mat covariance = state.covariance_coordinates.middleCols(t.covariance_offset, t.covariance_dimension());
    Vec invalid = Vec::Zero(C), target_change = Vec::Zero(C);
    std::vector<std::uint64_t> evaluations(C, 0);
    parallel_for(cores, C, [&](int c) {
        Mat current = effects_for(state, t, c);
        candidate[c] = current;
        Vec packed = covariance.row(c).transpose(),
            momentum = normal_vector(rngs[c], packed.size());
        Mat oldfactor, nextfactor;
        Mat natural = conditional_natural(state, t, chart, geometry, current, c);
        auto evaluate = [&](const Vec &x, Mat& lower) {
            ++evaluations[c];
            return t.covariance.reference<true>(x, natural, geometry.curvature, t.observed.cols(), &lower);
        };
        auto initial = evaluate(packed, oldfactor);
        Vec position = packed, velocity = momentum + .5 * step_size * initial.second;
        double value = initial.first;
        Vec gradient;
        for (int step = 0; step < 3; ++step) {
            position += step_size * velocity;
            auto next = evaluate(position, nextfactor);
            value = next.first;
            if (!std::isfinite(value)) {
                invalid[c] = 1;
                return;
            }
            gradient = std::move(next.second);
            if (step < 2)
                velocity += step_size * gradient;
        }
        velocity += .5 * step_size * gradient;
        velocity = -velocity;
        const auto old = conditional(natural, geometry.curvature, oldfactor, t.observed.cols()),
                   next = conditional(natural, geometry.curvature, nextfactor, t.observed.cols());
        Mat transported = conditioned_effects(current, old, next);
        const double kinetic = .5 * (momentum.squaredNorm() - velocity.squaredNorm()),
                     energy = value - initial.first + kinetic,
                     target = carried_prior_change(t, packed, position, oldfactor, nextfactor,
                                                    current, transported, old, next) + kinetic;
        if (!std::isfinite(energy) || !std::isfinite(target)) {
            invalid[c] = 1;
            return;
        }
        candidate[c] = std::move(transported);
        covariance.row(c) = position.transpose();
        target_change[c] = target;
    });
    KernelStats out = finish_transport(scorer, state, rngs, t, candidate, covariance,
                                       target_change, invalid, "surrogate_hamiltonian:" + t.name, stage);
    out.rows = scorer.cost.factor_rows - before;
    out.cheap_evaluations = std::accumulate(evaluations.begin(), evaluations.end(), std::uint64_t(0));
    return out;
}

// Laplace momentum conserves the true transformed density plus kinetic energy.
// Random coordinate order gives the reverse sweep the same probability.
// Nishimura, Dunson and Lu (2020), doi:10.1093/biomet/asz083, Algorithm 1.
KernelStats coordinate_transport(const Model& model, Scorer& scorer, State& state,
                                 std::vector<RNG>& rng, int term, const Guide& guide,
                                 const TransportGeometry& geometry, const Mat& root,
                                 const Vec& steps, Stage stage, int cores, const CoordinateScan& scan) {
    const auto& blocks = geometry.blocks;
    const auto& offsets = geometry.offsets;
    const auto& columns = geometry.columns;
    const auto& factors = geometry.factors;
    const auto& design = geometry.design;
    const auto& cross = geometry.cross;
    const auto& curvature = geometry.curvature;
    // A single pass supplies a tuning observation for every coordinate.
    const int p = columns.size();
    const int scans = (stage == Stage::warmup || stage == Stage::adaptation) ? 1 : coordinate_passes;
    const auto& t = model.terms[term];
    const auto& chart = guide.first_chart();
    const int C = state.chains(), d = t.dimension(), G = t.levels(),
              q = t.covariance_dimension(), D = p + q, F = factors.size();
    const auto before = scorer.cost.factor_rows;
    Mat origin(C, D), point = Mat::Zero(C, D), momentum(C, D), theta(C, D), fixed_delta(p, C);
    std::vector<Mat> local(C), residual(C), natural(C), candidate(C), base(F), proposed(F);
    Vec current(C), density(C), width(C), previous(C);
    Eigen::MatrixXi order(D, C);
    std::vector<int> valid;
    valid.reserve(C);
    const std::string kernel = "population_coordinate:" + t.name;
    KernelStats stats;
    const int visits = scan.width ? scan.width : D;
    stats.accepted = Mat::Zero(C, visits); stats.invalid = Vec::Zero(C);
    for (int j = 0; j < p; ++j) origin.col(j) = state.fixed.col(columns[j]);
    origin.rightCols(q) = state.covariance_coordinates.middleCols(t.covariance_offset, q);
    for (int j = 0; j < F; ++j) base[j] = state.predictors[factors[j]];
    auto prior = [&](const Vec& population, const Mat& effects, const Mat& L, double log_prior) {
        double value = log_prior - G * L.diagonal().array().log().sum();
        for (int g = 0; g < G; ++g)
            value -= .5 * L.triangularView<Eigen::Lower>()
                .solve(effects.row(g).transpose()).squaredNorm();
        for (int b = 0; b < int(blocks.size()); ++b) {
            const auto& fixed = model.fixed[blocks[b]];
            value -= .5 * fixed.prior_cholesky.triangularView<Eigen::Lower>()
                .solve(population.segment(offsets[b], fixed.dimension()) - fixed.prior_mean).squaredNorm();
        }
        return value;
    };
    parallel_for(cores, C, [&](int c) {
        local[c] = effects_for(state, t, c);
        natural[c] = conditional_natural(state, t, chart, geometry, local[c], c);
        const Vec packed = origin.row(c).tail(q).transpose();
        const Mat L = t.covariance.factor(packed);
        const auto conditional_value = conditional(natural[c], curvature, L, t.observed.cols());
        residual[c].resize(G, d);
        current[c] = prior(origin.row(c).transpose(), local[c], L,
                           t.covariance.log_density(packed, L));
        for (int g = 0; g < G; ++g) {
            residual[c].row(g) = (conditional_value.precision_chol[g].transpose() *
                (local[c].row(g) - conditional_value.mean.row(g)).transpose()).transpose();
            current[c] -= conditional_value.precision_chol[g].diagonal().array().log().sum();
        }
        for (int f : factors) current[c] += state.beta * state.loglik(c, f);
        momentum.row(c) = normal_vector(rng[c], D).transpose();
        width[c] = (.5 + uniform(rng[c]));
        int* first = order.col(c).data();
        int* last = first + D;
        std::iota(first, last, 0);
        if (scan.weights.size()) {
            // Exponential races select a subset without replacement.
            auto time = theta.row(c); // Scratch until the first proposal.
            for (int j = 0; j < D; ++j)
                time[j] = -std::log(uniform(rng[c])) / scan.weights[j];
            last = first + visits;
            std::nth_element(first, last, first + D, [&](int i, int j) { return time[i] < time[j]; });
        }
        // Give the chosen order and its reverse equal probability.
        std::shuffle(first, last, rng[c]);
        for (int j = 0; j < D; ++j)
            momentum(c, j) = std::copysign(-std::log(uniform(rng[c])), momentum(c, j));
    });
    for (int k = 0; k < scans * visits; ++k) {
        const int slot = k % visits;
        scorer.proposal_order[1] = k;
        parallel_for(cores, C, [&](int c) {
            const int j = order(slot, c);
            previous[c] = point(c, j);
            point(c, j) += std::copysign(width[c] * steps[j], momentum(c, j));
            theta.row(c) = origin.row(c) + (root * point.row(c).transpose()).transpose();
            fixed_delta.col(c) = (theta.row(c).head(p) - origin.row(c).head(p)).transpose();
            Mat n = natural[c];
            for (int g = 0; g < G; ++g) n.row(g) -= (cross[g] * fixed_delta.col(c)).transpose();
            const Vec packed = theta.row(c).tail(q).transpose();
            const Mat L = t.covariance.factor(packed);
            // Nonrepresentable covariance proposals have zero numerical density.
            density[c] = t.covariance.log_density(packed, L);
            if (!std::isfinite(density[c]) || !L.allFinite() || (L.diagonal().array() <= 0).any()) {
                density[c] = neg_inf;
                return;
            }
            const auto conditional_value = conditional(n, curvature, L, t.observed.cols());
            candidate[c].resize(G, d);
            double jacobian = 0;
            for (int g = 0; g < G; ++g) {
                candidate[c].row(g) = conditional_value.mean.row(g) +
                    conditional_value.precision_chol[g].transpose().triangularView<Eigen::Upper>()
                        .solve(residual[c].row(g).transpose()).transpose();
                jacobian -= conditional_value.precision_chol[g].diagonal().array().log().sum();
            }
            density[c] = prior(theta.row(c).transpose(), candidate[c], L, density[c]) + jacobian;
        });
        for (int j = 0; j < F; ++j) {
            const int f = factors[j], g = t.membership[f];
            proposed[j] = base[j];
            for (int c = 0; c < C; ++c) {
                if (!std::isfinite(density[c])) continue;
                proposed[j].row(c) += (design[f] * fixed_delta.col(c)).transpose();
                if (g >= 0) proposed[j].row(c) += (t.design[f] *
                    (candidate[c].row(g) - local[c].row(g)).transpose()).transpose();
            }
        }
        valid.clear();
        for (int c = 0; c < C; ++c)
            if (std::isfinite(density[c])) valid.push_back(c);
            else { density[c] = neg_inf; ++stats.invalid[c]; }
        const Mat logs = scorer.changed_panel(factors, state, proposed, valid,
                                              kernel, stage);
        for (int c = 0; c < C; ++c)
            for (int f = 0; f < F; ++f) density[c] += state.beta * logs(c, f);
        for (int c = 0; c < C; ++c) {
            const int j = order(slot, c);
            const double loss = current[c] - density[c];
            if (!std::isfinite(density[c]) || !(std::abs(momentum(c, j)) > loss)) {
                point(c, j) = previous[c]; momentum(c, j) = -momentum(c, j); continue;
            }
            momentum(c, j) = std::copysign(std::abs(momentum(c, j)) - loss, momentum(c, j));
            current[c] = density[c];
            // Full scans tune named coordinates. Frozen subsets count visits.
            ++stats.accepted(c, visits == D ? j : slot);
            for (int b = 0; b < p; ++b) state.fixed(c, columns[b]) = theta(c, b);
            state.covariance_coordinates.row(c).segment(t.covariance_offset, q) = theta.row(c).tail(q);
            for (int g = 0; g < G; ++g)
                state.effects.row(c).segment(t.effect_offset + g * d, d) = candidate[c].row(g);
            for (int f = 0; f < F; ++f) {
                state.predictors[factors[f]].row(c) = proposed[f].row(c);
                state.loglik(c, factors[f]) = logs(c, f);
            }
        }
    }
    stats.accepted /= scans;
    stats.squared_jump = (point * root.transpose()).array().square().matrix();
    stats.rows = scorer.cost.factor_rows - before;
    stats.cheap_evaluations = C * (1 + scans * visits);
    return stats;
}
} // namespace byom
