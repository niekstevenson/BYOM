#include <byom/sampler.hpp>
#include <byom/parallel.hpp>
#include "exploration.h"

namespace byom {
void MapTraining::record(const State& state, int adapt_sweep) {
    recent.push_back(std::make_shared<TransportState>(state));
    if (recent.size() > window) recent.pop_front();
    if (adapt_sweep) append(state, adapt_sweep, capacity, recent.back());
}

void MapTraining::append(const State& state, int sweep, int capacity, Snapshot snapshot) {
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
    states.push_back(snapshot ? std::move(snapshot) : std::make_shared<TransportState>(state));
    logs.push_back(state.loglik);
}

namespace {
// Pair different chains and different times, so a chart also sees displacements
// across separated chains. All likelihood values came from accepted states.
ProposalPairs long_pairs(const Mat& x, const Vec& y, int first, int count, int chains) {
    const int half = count / 2;
    ProposalPairs result;
    result.data.resize(2 * x.cols() + 2, half * chains);
    for (int i = 0; i < half; ++i)
        for (int c = 0; c < chains; ++c) {
            const int a = (first + i) * chains + c;
            const int b = (first + half + i) * chains + (c + 1) % chains;
            result.set(result.count, x.row(a).transpose(), x.row(b).transpose(), y[a], y[b], half * chains);
        }
    return result;
}
} // namespace

Mat MapTraining::refit(const Model& m, QuadraticGuide& guide, int cores) const {
    const int n = states.size(), chains = states.front()->fixed.rows();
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
                        states[i]->fixed.middleCols(b.offset, b.dimension()) * b.design[f].row(j).transpose();
                for (const auto& t : m.terms)
                    if (t.membership[f] >= 0)
                        values.noalias() +=
                            states[i]->effects.middleCols(t.effect_offset + t.membership[f] * t.dimension(),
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
        const int half = train / 2;
        const auto early = fit_quadratic_pairs(base, 0, long_pairs(x, y, 0, half, chains));
        const auto recent = fit_quadratic_pairs(base, 0, long_pairs(x, y, train - half, half, chains));
        const Vec old = base.differences(0, held);
        Vec residual(held.size());
        for (int i = 0; i < held.size(); ++i) {
            const auto pair = held[i];
            residual[i] = pair.new_log - pair.old_log - old[i];
        }
        Mat change(held.size(), 3);
        change.col(0) = early.differences(0, held) - old;
        change.col(1) = recent.differences(0, held) - old;
        change.col(2) = q.differences(0, held) - old;
        // Shrink each fit against the incumbent on exactly the same held-out pairs.
        // Leave the scored block out when estimating its shrinkage.
        double fraction = 0;
        Mat overlap(4, 4);
        auto score = [](const Vec& r) { return .5 + (-r.array().abs()).exp().sum(); };
        auto blend = [](double a, double b) { return b > 0 ? std::clamp(a / b, 0., 1.) : 0.; };
        for (int j = 0; j < change.cols(); ++j) {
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
            if (j == change.cols() - 1)
                fraction = blend(numerator, denominator);
        }
        gains.col(f).head(4) = (overlap.col(3).array() / overlap.col(0).array()).log();
        gains.col(f).tail(4) = (overlap.col(3).array() / overlap.col(1).cwiseMax(overlap.col(2)).array()).log();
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
    const int n = states.size(), C = states.front()->fixed.rows();
    Vec gain = Vec::Zero(4);
    int families = 0;
    for (bool covariance : {false, true}) {
        auto values = [&](int i) -> const Mat& {
            return covariance ? states[i]->covariance_coordinates : states[i]->fixed;
        };
        const int p = values(0).cols();
        if (!p)
            continue;
        ++families;
        Mat x(n * C, p);
        for (int i = 0; i < n; ++i)
            x.middleRows(i * C, C) = values(i);
        auto prediction = [&](int start, int age) {
            const int k = age * C;
            auto train = x.middleRows(start * C, k);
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
        const int first = n / 4, span = n / 2, half = span / 2;
        const Vec longer = prediction(first, span), early = prediction(first, half),
                  recent = prediction(first + span - half, half);
        for (int k = 0; k < 4; ++k) {
            const int lo = k * longer.size() / 4, len = (k + 1) * longer.size() / 4 - lo;
            gain[k] += longer.segment(lo, len).mean() -
                std::max(early.segment(lo, len).mean(), recent.segment(lo, len).mean());
        }
    }
    return gain / std::max(1, families);
}

double paired_gain(const Vec& blocks) {
    const double n = blocks.size(), mean = blocks.mean();
    return mean - std::sqrt((blocks.array() - mean).square().sum() / (n * (n - 1)));
}

bool MapTraining::record_review(int iteration, double rhat, double guide, double population,
                                double local, double transport, bool refitted) {
    const bool gain = guide > 0 || population > 0 || local > 0 || transport > 0;
    // Count only consecutive reviews of the same family of proposals.
    const bool plateau = !gain && !reviews.empty() && reviews.back()[0] > activated && !improving();
    Vec result(8);
    result << iteration, rhat, guide, population, local, transport, double(gain), double(refitted);
    reviews.push_back(std::move(result));
    return plateau;
}

bool MapTraining::review(const Model& m, Guide& guide, int iteration, double rhat, int cores) {
    double local = NAN;
    bool refitted = false;
    if (!m.terms.empty()) {
        auto trial = guide.first_chart();
        const Mat scores = refit(m, trial, cores);
        local = paired_gain(scores.col(1));
        if (paired_gain(scores.col(0)) > 0) {
            guide.components[0] = std::move(trial);
            refitted = true;
        }
    }
    return record_review(iteration, rhat, local, paired_gain(population_gain()), NAN, NAN, refitted);
}

bool review_proposals(Scorer& sc, SamplerRun& run, const SamplerOptions& o, double rhat) {
    auto& bank = run.training;
    // Hold back a fresh time block. The incumbent never saw it either.
    const int fresh = (run.adapt_completed - int(bank.reviews.back()[0])) / bank.stride;
    const int count = std::min<int>(bank.states.size() / 4, fresh);
    if (count < 4) return false;
    MapTraining held;
    held.states.assign(bank.states.end() - count, bank.states.end());
    bank.states.resize(bank.states.size() - count);
    std::move(bank.logs.end() - count, bank.logs.end(), std::back_inserter(held.logs));
    bank.logs.resize(bank.states.size());

    GradientTraining data;
    if (o.gradients) data = train_gradients(sc, bank);
    double local = NAN, transport = NAN;
    if (run.local_hmc.frequency)
        local = refit_local_hmc(sc, run.local_hmc, bank, held, data, o.seed + run.adapt_completed, o.cores);
    for (auto& fit : run.gradient_transport) {
        const int t = sc.model.associations[fit.association].term;
        const bool native = !data.scores.empty() && !data.scores[t].empty();
        GradientTraining numerical;
        if (!native) {
            numerical = numerical_scores(sc, bank.states, t);
            if (numerical.scores.empty()) continue;
        }
        const double gain = refit_transport(sc, fit, bank, held, native ? data : numerical,
                                            run.local_hmc.steps);
        transport = std::fmax(transport, gain);
    }
    bank.states.insert(bank.states.end(), held.states.begin(), held.states.end());
    std::move(held.logs.begin(), held.logs.end(), std::back_inserter(bank.logs));
    return bank.record_review(run.adapt_completed, rhat, NAN, NAN, local, transport,
                              local > 0 || transport > 0);
}
} // namespace byom
