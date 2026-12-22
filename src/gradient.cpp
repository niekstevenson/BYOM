#include "exploration.h"

namespace byom {
namespace {
std::vector<int> indices(int n) {
    std::vector<int> x(n);
    std::iota(x.begin(), x.end(), 0);
    return x;
}
} // namespace

// For direct coefficient likelihoods the starts separate by level. Optimize a
// dispersed panel with a weak Gaussian penalty, then restore the hierarchy.
bool gradient_starts(Scorer& sc, SamplerRun& run, const SamplerOptions& o) {
    const auto& m = sc.model;
    if (m.fixed.size() != 1 || m.terms.size() > 1 || m.linear_offset.size() || !m.derived.empty())
        return false;
    const auto& fixed = m.fixed.front();
    const auto* t = m.terms.empty() ? nullptr : &m.terms.front();
    const int d = fixed.dimension(), F = m.factor_count();
    if (m.response_count() != d || !differentiable(sc, fixed.affected)) return false;
    if (t ? t->observed.size() || !t->covariance.conjugate() || t->levels() != F || t->dimension() != d
          : F != 1)
        return false;
    for (int f = 0; f < F; ++f) {
        if (!fixed.design[f].isIdentity(0) || !m.factors[f].columns.empty()) return false;
        if (t && (t->level_factors[f].size() != 1 || !t->design[f].isIdentity(0))) return false;
    }

    Mat cov = fixed.prior_covariance;
    if (t) cov.diagonal().array() += t->covariance.scale.array().square();
    const Mat P = precision(cholesky(cov));
    const auto& s = run.state;
    const int n = std::max(16, 2 * ((o.chains + 1) / 2));
    const auto chains = indices(n), factors = indices(F);
    State next = subset_state(s, chains);
    std::vector<Mat> x(F, Mat(n, d)), scores, trial, gradients;
    for (int f = 0; f < F; f++) {
        Vec y = s.loglik.col(f);
        for (int i = 0; i < s.chains(); i++) {
            Vec u = s.predictors[f].row(i).transpose() - fixed.prior_mean;
            y[i] -= .5 * u.dot(P * u);
        }
        for (int i = 0; i < n; i++) {
            Eigen::Index j;
            y.maxCoeff(&j);
            x[f].row(i) = s.predictors[f].row(j);
            y[j] = -INFINITY;
        }
    }
    auto evaluate = [&](const std::vector<Mat>& positions, std::vector<Mat>& grad) {
        Mat value =
            sc.changed_panel(factors, next, positions, chains, "gradient starts", Stage::population, &grad);
        for (int f = 0; f < F; f++) {
            Mat delta = positions[f].rowwise() - fixed.prior_mean.transpose();
            Mat penalty = delta * P;
            grad[f] -= penalty;
            value.col(f).array() -= .5 * (delta.array() * penalty.array()).rowwise().sum();
        }
        return value;
    };
    Mat value = evaluate(x, scores), step = Mat::Ones(n, F);
    std::vector<Mat> inverse(n * F, cov);
    for (int k = 0; k < 58; k++) {
        trial = x;
        for (int f = 0; f < F; f++)
            for (int i = 0; i < n; i++) {
                Vec delta = inverse[f * n + i] * scores[f].row(i).transpose();
                if (delta.allFinite())
                    trial[f].row(i) += (step(i, f) * std::min(1., .4 / delta.norm())) * delta.transpose();
            }
        Mat proposal = evaluate(trial, gradients);
        for (int f = 0; f < F; f++)
            for (int i = 0; i < n; i++) {
                Vec dx = trial[f].row(i) - x[f].row(i);
                if (gradients[f].row(i).allFinite() &&
                    proposal(i, f) >= value(i, f) + 1e-4 * scores[f].row(i).dot(dx)) {
                    Vec dg = scores[f].row(i) - gradients[f].row(i);
                    double sy = dx.dot(dg);
                    if (sy > 1e-9) {
                        auto& H = inverse[f * n + i];
                        Vec h = H * dg;
                        H += ((sy + h.dot(dg)) / (sy * sy)) * dx * dx.transpose() -
                             (dx * h.transpose() + h * dx.transpose()) / sy;
                    }
                    value(i, f) = proposal(i, f);
                    x[f].row(i) = trial[f].row(i);
                    scores[f].row(i) = gradients[f].row(i);
                    step(i, f) = std::min(1., step(i, f) * 2);
                } else
                    step(i, f) *= .35;
            }
    }
    auto jitter = make_rngs(o.seed + 331278, F);
    next.fixed.setZero();
    for (int f = 0; f < F; f++) {
        for (int i = 0; i < n; i++) {
            auto root = inverse[f * n + i].llt();
            if (root.info() == Eigen::Success)
                x[f].row(i) += .5 * (root.matrixL() * normal_vector(jitter[f], d)).transpose();
        }
        next.fixed += x[f] / F;
    }
    if (t)
        for (int f = 0; f < F; ++f)
            next.effects.middleCols(t->membership[f] * d, d) = x[f] - next.fixed;
    next.predictors = m.predictors(next.fixed, next.effects);
    next.loglik = sc.panel(next.predictors, "site jitter", Stage::population);
    if (!next.loglik.allFinite()) return false;
    run.rngs.resize(n);
    for (int j = 0; t && j < 4; ++j) {
        update_covariances(m, next, run.rngs, 1, o.cores, 0);
        centered_updates(m, next, run.rngs, o.cores, 0);
    }
    run.state = std::move(next);
    return true;
}

// A factor is differentiated once, even if several crossed terms use it.
// Pull its scores back through each design and accumulate by level.
GradientTraining train_gradients(Scorer& sc, const MapTraining& bank) {
    const auto& m = sc.model;
    const int epochs = std::min<int>(128, bank.states.size());
    if (epochs < 2 || !m.derived.empty()) return {};
    const int C = bank.states.front()->fixed.rows(), n = C * epochs;
    GradientTraining result;
    std::vector<int> active;
    for (int i = 0; i < int(m.terms.size()); i++) {
        const auto& t = m.terms[i];
        // Bound the size of the dense d(d+1) score fit relative to the
        // available panel. Multiple local blocks can share a joint move.
        const int d = t.dimension();
        if (t.observed.size() || d >= n || d * (d + 1) > 8 * n || !differentiable(sc, t.affected)) continue;
        if (t.local_blocks.size() == 1 ||
            std::any_of(m.associations.begin(), m.associations.end(),
                        [&](const Association& a) { return a.term == i && joint_mapping(a, t); }))
            active.push_back(i);
    }
    if (active.empty()) return {};
    result.scores.resize(m.terms.size());
    std::vector<bool> needed(m.factor_count());
    for (int i : active) {
        const auto& t = m.terms[i];
        result.scores[i].resize(t.levels(), Mat::Zero(n, t.dimension()));
        for (int f : t.affected)
            needed[f] = true;
    }
    Mat draws(n, m.fixed_dimension + m.effect_dimension);
    for (int i = 0; i < epochs; i++) {
        int j = (2 * i + 1) * bank.states.size() / (2 * epochs);
        result.snapshots.push_back(j);
        const auto& s = *bank.states[j];
        draws.middleRows(i * C, C) << s.fixed, s.effects;
    }
    State batch;
    batch.fixed.resize(n, 0);
    const auto rows = indices(n);
    FactorDesigns plan(m);
    FactorDesigns::Scratch scratch;
    std::vector<int> factors;
    std::vector<Mat> inputs, gradients;
    const int width = std::max(1, (1 << 20) / (n * m.response_count()));
    for (int f = 0; f < m.factor_count();) {
        factors.clear();
        inputs.clear();
        for (; f < m.factor_count() && int(factors.size()) < width; f++)
            if (needed[f]) {
                factors.push_back(f);
                plan.inputs(f, draws, scratch);
                inputs.emplace_back(std::move(scratch.predictors));
            }
        sc.changed_panel(factors, batch, inputs, rows, "training scores", Stage::trajectory_calibration,
                         &gradients);
        for (int j = 0; j < int(factors.size()); j++) {
            const int h = factors[j];
            const auto& columns = m.factors[h].columns;
            for (int i : active) {
                const auto& t = m.terms[i];
                if (t.membership[h] < 0) continue;
                Mat& g = result.scores[i][t.membership[h]];
                if (columns.empty())
                    g.noalias() += gradients[j] * t.design[h];
                else
                    for (int l = 0; l < int(columns.size()); l++)
                        g.noalias() += gradients[j].col(l) * t.design[h].row(columns[l]);
            }
        }
    }
    bool valid = false;
    for (int i : active) {
        auto& g = result.scores[i];
        if (std::any_of(g.begin(), g.end(), [](const Mat& a) { return !a.allFinite(); }))
            g.clear();
        else
            valid = true;
    }
    if (!valid) return {};
    return result;
}
} // namespace byom
