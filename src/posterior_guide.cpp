#include <byom/sampler.hpp>
#include <byom/parallel.hpp>
#include "local_hmc.hpp"

namespace byom {
void MapTraining::record(const State& state, int sweep, int capacity) {
    if (sweep % stride)
        return;
    while (int(states.size()) >= capacity) {
        const auto half = states.size() / 2;
        for (size_t j = 0; j < half; ++j) {
            states[j] = std::move(states[2 * j + 1]);
            logs[j] = std::move(logs[2 * j + 1]);
        }
        states.resize(half);
        logs.resize(half);
        stride *= 2;
    }
    if (sweep % stride)
        return;
    states.emplace_back(state);
    logs.push_back(state.loglik);
}

namespace {
// Pair different chains and different times, so a chart also sees displacements
// across separated chains. All likelihood values came from accepted states.
std::deque<PaidPair> long_pairs(const Mat& x, const Vec& y, int first, int count, int chains) {
    const int half = count / 2;
    std::deque<PaidPair> result;
    for (int i = 0; i < half; ++i)
        for (int c = 0; c < chains; ++c) {
            const int a = (first + i) * chains + c;
            const int b = (first + half + i) * chains + (c + 1) % chains;
            result.push_back({x.row(a).transpose(), x.row(b).transpose(), y[a], y[b]});
        }
    return result;
}
} // namespace

Mat MapTraining::refit(const Model& m, QuadraticGuide& guide, int cores) const {
    const int n = states.size(), chains = states.front().fixed.rows();
    Mat gains = Mat::Zero(8, m.factor_count());
    parallel_for(cores, m.factor_count(), [&](int f) {
        std::vector<int> active;
        for (int j = 0; j < m.response_count(); ++j) {
            const auto& columns = m.factors[f].columns;
            if ((columns.empty() || std::find(columns.begin(), columns.end(), j) != columns.end()) &&
                (!m.linear_offset.size() || std::isfinite(m.linear_offset(f, j))))
                active.push_back(j);
        }
        const int d = active.size();
        if (!d)
            return;
        // Compute each selected predictor from its fixed and random design rows.
        Mat x(n * chains, d);
        Vec y(n * chains);
        for (int k = 0; k < d; ++k) {
            int j = active[k];
            for (int i = 0; i < n; ++i) {
                auto values = x.col(k).segment(i * chains, chains);
                values.setConstant(m.linear_offset.size() ? m.linear_offset(f, j) : 0.);
                for (const auto& b : m.fixed)
                    values.noalias() +=
                        states[i].fixed.middleCols(b.offset, b.dimension()) * b.design[f].row(j).transpose();
                for (const auto& t : m.terms)
                    if (t.membership[f] >= 0)
                        values.noalias() +=
                            states[i].effects.middleCols(t.effect_offset + t.membership[f] * t.dimension(),
                                                         t.dimension()) *
                            t.design[f].row(j).transpose();
            }
        }
        for (int i = 0; i < n; ++i)
            y.segment(i * chains, chains) = logs[i].col(f);
        if (!x.allFinite() || !y.allFinite())
            return;
        Vec anchor(d), gradient(d);
        Mat precision(d, d);
        for (int j = 0; j < d; ++j) {
            anchor[j] = guide.anchors[f][active[j]];
            gradient[j] = guide.gradients[f][active[j]];
            for (int k = 0; k < d; ++k)
                precision(j, k) = guide.precisions[f](active[j], active[k]);
        }
        const int train = 2 * n / 3;
        const Vec center = x.topRows(train * chains).colwise().mean();
        const QuadraticGuide base{{center}, {gradient - precision * (center - anchor)}, {precision}};
        auto q = fit_quadratic_pairs(base, 0, long_pairs(x, y, 0, train, chains));
        const auto held = long_pairs(x, y, train, n - train, chains);
        const auto shorter = fit_quadratic_pairs(base, 0, long_pairs(x, y, 0, train / 2, chains));
        Vec residual(held.size());
        Mat change(held.size(), 2);
        for (int i = 0; i < int(held.size()); ++i) {
            const auto& pair = held[i];
            const double old = base.difference(0, pair.old_value, pair.new_value);
            residual[i] = pair.new_log - pair.old_log - old;
            change(i, 0) = shorter.difference(0, pair.old_value, pair.new_value) - old;
            change(i, 1) = q.difference(0, pair.old_value, pair.new_value) - old;
        }
        // Shrink each fit against the incumbent on exactly the same held-out pairs.
        // Leave the scored block out when estimating its shrinkage.
        double fraction = 0;
        Mat overlap(4, 3);
        auto score = [](const Vec& r) { return .5 + (-r.array().abs()).exp().sum(); };
        auto blend = [](double a, double b) { return b > 0 ? std::clamp(a / b, 0., 1.) : 0.; };
        for (int j = 0; j < 2; ++j) {
            const Vec step = change.col(j);
            const Vec weights = (1 + residual.array().abs() + step.array().abs()).inverse().square();
            const Vec cross = weights.cwiseProduct(residual.cwiseProduct(step));
            const Vec squares = weights.cwiseProduct(step.cwiseProduct(step));
            const double numerator = cross.sum(), denominator = squares.sum();
            for (int batch = 0; batch < 4; ++batch) {
                const int off = batch * held.size() / 4, size = (batch + 1) * held.size() / 4 - off;
                const double weight = blend(numerator - cross.segment(off, size).sum(),
                                            denominator - squares.segment(off, size).sum());
                const auto old = residual.segment(off, size);
                if (j == 0)
                    overlap(batch, 0) = score(old);
                overlap(batch, j + 1) = score(old - weight * step.segment(off, size));
            }
            if (j == 1)
                fraction = blend(numerator, denominator);
        }
        gains.col(f).head(4) = (overlap.col(2).array() / overlap.col(0).array()).log();
        gains.col(f).tail(4) = (overlap.col(2).array() / overlap.col(1).array()).log();
        if (!fraction)
            return;
        q = fit_quadratic_pairs(base, 0, long_pairs(x, y, 0, n, chains));
        for (int j = 0; j < d; ++j) {
            guide.anchors[f][active[j]] = center[j];
            guide.gradients[f][active[j]] =
                (1 - fraction) * base.gradients[0][j] + fraction * q.gradients[0][j];
            for (int k = 0; k < d; ++k)
                guide.precisions[f](active[j], active[k]) =
                    (1 - fraction) * precision(j, k) + fraction * q.precisions[0](j, k);
        }
    });
    const Vec mean = gains.rowwise().mean();
    return Eigen::Map<const Mat>(mean.data(), 4, 2);
}
// Proper held-out scores for the location and spread of the population coordinates.
Vec MapTraining::population_gain() const {
    const int n = states.size(), C = states.front().fixed.rows();
    Vec gain = Vec::Zero(4);
    int families = 0;
    for (bool covariance : {false, true}) {
        auto values = [&](int i) -> const Mat& {
            return covariance ? states[i].covariance : states[i].fixed;
        };
        const int p = values(0).cols();
        if (!p)
            continue;
        ++families;
        Mat x(n * C, p);
        for (int i = 0; i < n; ++i)
            x.middleRows(i * C, C) = values(i);
        auto prediction = [&](int age) {
            const int k = age * C;
            auto train = x.middleRows((n / 4) * C, k);
            const Vec mean = train.colwise().mean();
            const Vec sd =
                ((train.rowwise() - mean.transpose()).colwise().squaredNorm().transpose() / (k - 1))
                    .cwiseMax(1e-16)
                    .cwiseSqrt();
            Mat z = (x.bottomRows((n - n / 2 - n / 4) * C).rowwise() - mean.transpose()) *
                    sd.cwiseInverse().asDiagonal();
            return Vec((-.5 * 7 * (z.array().square() / 6).log1p().rowwise().mean()).matrix().array() -
                       sd.array().log().mean());
        };
        const Vec difference = prediction(n / 2) - prediction(n / 4);
        for (int k = 0; k < 4; ++k) {
            const int lo = k * difference.size() / 4, hi = (k + 1) * difference.size() / 4;
            gain[k] += difference.segment(lo, hi - lo).mean();
        }
    }
    return gain / std::max(1, families);
}
bool MapTraining::review(Scorer& scorer, Guide& guide, int iteration, double rhat, double cost, int cores,
                         bool& refitted) {
    const Model& model = scorer.model;
    auto upper = [](const Vec& blocks) {
        const double n = blocks.size(), mean = blocks.mean();
        return mean + std::sqrt((blocks.array() - mean).square().sum() / (n * (n - 1)));
    };
    double local = 0, population = 0;
    refitted = false;
    if (std::log(std::max(1., rhat)) > cost) {
        auto trial = guide.first_chart();
        if (!model.terms.empty()) {
            const Mat gains = refit(model, trial, cores);
            local = upper(gains.col(1));
            if (gains.col(0).mean() > 0) {
                guide.components[0] = std::move(trial);
                refitted = true;
            }
        }
        population = upper(population_gain());
        if (!model.terms.empty() && std::max(local, population) <= cost)
            local = std::max(local, upper(local_hmc_training_gain(scorer, *this, cores)));
    }
    Vec result(6);
    result << iteration, rhat, local, population, cost, double(refitted);
    reviews.push_back(std::move(result));
    return std::max(local, population) > cost;
}
} // namespace byom
