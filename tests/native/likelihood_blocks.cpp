#include <byom/guides.hpp>
#include <byom/kernels.hpp>
#include <byom/bridge_evaluator.hpp>
#include <atomic>
#include <iostream>
#include <numeric>

using namespace byom;
namespace {
void require(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

void projected_callbacks() {
    Model m;
    m.response_names = {"first", "second", "third"};
    m.factors = {{"reordered", 0, 0, 1, {2, 0}}, {"single", 0, 1, 1, {1}},
                 {"all", 0, 2, 1}};
    FixedBlock fixed;
    fixed.name = "mean";
    fixed.coefficient_names = m.response_names;
    fixed.prior_mean = Vec::Zero(3);
    fixed.prior_covariance = Mat::Identity(3, 3);
    fixed.design.assign(3, Mat::Identity(3, 3));
    m.fixed = {fixed};
    m.linear_offset.resize(3, 3);
    m.linear_offset << .1, .2, .3, -.2, .4, -.6, .8, -.9, .7;
    m.compile();
    auto expected = [](int f, const Mat& rows) -> Vec {
        if (f == 0) return -.5 * (rows.col(2).array().square() + 2. * rows.col(0).array().square()).matrix();
        if (f == 1) return -.5 * rows.col(1).array().square().matrix();
        return -.5 * (rows.col(0).array().square() + 2. * rows.col(1).array().square() +
                       3. * rows.col(2).array().square()).matrix();
    };
    auto evaluate = [](int f, const Mat& rows) -> Vec {
        require(rows.cols() == (f == 0 ? 2 : f == 1 ? 1 : 3),
                "provider received the wrong projected width");
        Vec result = Vec::Zero(rows.rows());
        for (int j = 0; j < rows.cols(); ++j)
            result.array() -= .5 * (j + 1.) * rows.col(j).array().square();
        return result;
    };
    std::atomic<int> native_calls{0};
    Likelihood provider;
    provider.evaluate = evaluate;
    provider.evaluate_worker = [&](int f, const Mat& rows, int) {
        ++native_calls;
        return evaluate(f, rows);
    };
    constexpr int rows = 11;
    State state;
    state.fixed.resize(rows, 3);
    for (int i = 0; i < rows; ++i) state.fixed.row(i) << i * .1, i * -.3, i * .7;
    state.effects.resize(rows, 0);
    state.covariance_coordinates.resize(rows, 0);
    state.predictors = m.predictors(state.fixed, state.effects);
    Scorer serial(m, {provider}), native(m, {provider}, 8, 0);
    state.loglik = serial.panel(state.predictors, "projection", Stage::production);
    for (int f = 0; f < 3; ++f) {
        const Vec oracle = expected(f, state.predictors[f]);
        require((state.loglik.col(f) - oracle).norm() < 1e-12,
                "serial score reordered selected columns incorrectly");
        require((native.score(f, state.predictors[f], "projection", Stage::production) - oracle).norm() < 1e-12,
                "parallel score reordered selected columns incorrectly");
    }
    require(native_calls == 24, "parallel score did not split callbacks across eight workers");
    auto proposed = state.predictors;
    for (auto& values : proposed) values.bottomRows(rows - 1).array() += .25;
    proposed[0](0,1) += .25; // The first factor reads only columns 2 and 0.
    proposed[1](0,0) += .25; // The second factor reads only column 1.
    std::vector<int> chains(rows);
    std::iota(chains.begin(), chains.end(), 0);
    const auto panel_before = native.cost.factor_rows;
    const Mat changed = native.changed_panel({0, 1, 2}, state, proposed, chains, "projection", Stage::production);
    for (int f = 0; f < 3; ++f)
        require((changed.col(f) - expected(f, proposed[f])).norm() < 1e-12,
                "native panel projected columns or unchanged rows incorrectly");
    require(native_calls == 27, "native panel did not batch each changed factor");
    require(native.cost.factor_rows - panel_before == 3 * (rows - 1),
            "panel charged for an unchanged likelihood input");
    const auto single_before = serial.cost.factor_rows;
    const Vec direct = serial.changed(1, state.predictors[1], proposed[1], state.loglik.col(1),
                                      "projection", Stage::production);
    require((direct - changed.col(1)).norm() < 1e-12 && serial.cost.factor_rows - single_before == rows - 1,
            "single-factor cache ignored the provider's selected columns");
    const auto before = serial.cost.factor_rows;
    const Guide guide = fit_quadratic(serial, state, 1);
    require(serial.cost.factor_rows - before == 28,
            "guide construction probed unrelated task coordinates");
    for (int f = 0; f < 3; ++f) {
        Vec diagonal(3);
        if (f == 0) diagonal << 2., 0., 1.;
        else if (f == 1) diagonal << 0., 1., 0.;
        else diagonal << 1., 2., 3.;
        const auto& chart = guide.first_chart();
        require((chart.gradients[f] + diagonal.cwiseProduct(chart.anchors[f])).norm() < 1e-10 &&
                (chart.precisions[f] - diagonal.asDiagonal().toDenseMatrix()).norm() < 1e-9,
                "guide derivatives differ from analytic task derivatives");
        for (int j = 0; j < 3; ++j)
            if (diagonal[j] == 0)
                require(chart.gradients[f][j] == 0 && chart.precisions[f].row(j).isZero(0) &&
                        chart.precisions[f].col(j).isZero(0), "guide populated unrelated coordinates");
    }
    const Vec total = state.loglik.rowwise().sum();
    BatchLikelihood parallel_bridge(m, {provider}, 8);
    require((parallel_bridge.evaluate(state.fixed) - total).norm() < 1e-12,
            "native bridge did not project likelihood columns");
    provider.evaluate_worker = {};
    BatchLikelihood serial_bridge(m, {provider}, 1);
    require((serial_bridge.evaluate(state.fixed) - total).norm() < 1e-12,
            "serial bridge did not project likelihood columns");
}

Vec likelihood(int factor, const Mat &rows) {
    const int task = factor % 2;
    const double center = task ? -.35 : .45, precision = task ? 5. : 3.;
    return (-.5 * precision * (rows.col(task).array() - center).square()).matrix();
}

Model model() {
    Model m;
    m.target_id = "two-task-full-covariance";
    m.response_names = {"task_a", "task_b"};
    RandomTerm t;
    t.name = "participant";
    t.coefficient_names = m.response_names;
    t.level_names = {"one", "two"};
    t.membership.resize(4);
    t.membership << 0, 0, 1, 1;
    t.covariance.df = 8.;
    t.covariance.scale = Vec::Constant(2, .6);
    for (int f = 0; f < 4; ++f) {
        m.factors.push_back({"participant-task-" + std::to_string(f), 0, f, 1});
        Mat design = Mat::Zero(2, 2);
        design(f % 2, f % 2) = 1;
        t.design.push_back(design);
    }
    // Separate factor designs induce task-local transitions, retaining one covariance.
    m.terms.push_back(t);
    m.compile();
    require(m.terms.size() == 1 && m.covariance_dimension == 3,
            "likelihood blocks split the population covariance");
    require(m.terms[0].local_dimension() == 1,
            "factor dependencies did not compile task-local updates");
    return m;
}

void cache(const Model &m, State &state) {
    state.predictors = m.predictors(state.fixed, state.effects);
    state.loglik.resize(state.chains(), m.factor_count());
    for (int f = 0; f < m.factor_count(); ++f)
        state.loglik.col(f) = likelihood(f, state.predictors[f]);
}

State gaussian_starts(const Model &m, int chains) {
    Mat sigma(2, 2);
    sigma << .9, .72, .72, 1.4;
    Mat precision = sigma.inverse();
    precision.diagonal() += (Vec(2) << 3., 5.).finished();
    const Mat posterior = precision.inverse(), lower = cholesky(posterior);
    const Vec mean = posterior * (Vec(2) << 3. * .45, 5. * -.35).finished();
    const Vec covariance = pack_covariance(cholesky(sigma));
    RNG rng(81233);
    State state;
    state.fixed.resize(chains, 0);
    state.effects.resize(chains, 4);
    state.covariance_coordinates.resize(chains, 3);
    for (int c = 0; c < chains; ++c) {
        state.covariance_coordinates.row(c) = covariance.transpose();
        for (int g = 0; g < 2; ++g)
            state.effects.row(c).segment(2 * g, 2) =
                (mean + lower * normal_vector(rng, 2)).transpose();
    }
    cache(m, state);
    return state;
}

// Independent posterior starts by rejecting prior draws against L <= 1.
// This tests collapsed transitions without using any BYOM MCMC warmup.
State hierarchical_starts(const Model &m, int chains) {
    const auto &term = m.terms[0];
    RNG rng(71445);
    State state;
    state.fixed.resize(chains, 0);
    state.effects.resize(chains, 4);
    state.covariance_coordinates.resize(chains, 3);
    for (int c = 0; c < chains; ++c) {
        for (;;) {
            const Mat lower = hw_prior_factor(rng, 2, term.covariance.df, term.covariance.scale);
            double loglik = 0.;
            for (int g = 0; g < 2; ++g) {
                const Vec value = lower * normal_vector(rng, 2);
                state.effects.row(c).segment(2 * g, 2) = value.transpose();
                loglik -= .5 * (3. * std::pow(value[0] - .45, 2) +
                                5. * std::pow(value[1] + .35, 2));
            }
            if (std::log(uniform(rng)) < loglik) {
                state.covariance_coordinates.row(c) = pack_covariance(lower).transpose();
                break;
            }
        }
    }
    cache(m, state);
    return state;
}

Mat features(const State &state, bool covariance) {
    Mat result(state.chains(), covariance ? 13 : 10);
    result.leftCols(4) = state.effects;
    result.middleCols(4, 4) = state.effects.array().square().matrix();
    for (int c = 0; c < state.chains(); ++c) {
        result(c, 8) = state.effects(c, 0) * state.effects(c, 1);
        result(c, 9) = state.effects(c, 2) * state.effects(c, 3);
        if (covariance) {
            Mat lower = unpack_covariance(state.covariance_coordinates.row(c).transpose(), 2);
            Mat sigma = lower * lower.transpose();
            result(c, 10) = std::log(sigma(0, 0));
            result(c, 11) = std::log(sigma(1, 1));
            result(c, 12) = sigma(0, 1) / std::sqrt(sigma(0, 0) * sigma(1, 1));
        }
    }
    return result;
}

double stationary(const Model &m, const State &old, const State &next, bool covariance,
                  const std::string& label, int ensemble_size = 1) {
    const Mat paired = features(next, covariance) - features(old, covariance);
    // Independent ensembles, not their interacting members, supply replication.
    Mat change(paired.rows() / ensemble_size, paired.cols());
    for (int i = 0; i < change.rows(); ++i)
        change.row(i) = paired.middleRows(i * ensemble_size, ensemble_size).colwise().mean();
    double worst = 0;
    for (int j = 0; j < change.cols(); ++j) {
        const double mean = change.col(j).mean();
        const double se = std::sqrt((change.col(j).array() - mean).square().sum() /
                                   (change.rows() * double(change.rows() - 1)));
        if (se > 0) worst = std::max(worst, std::abs(mean) / se);
        else require(mean == 0, "deterministic posterior change");
    }
    std::cout << label << ": " << worst << " SE across " << change.cols()
              << " moment comparisons, " << change.rows() << " independent replicates\n";
    require(worst < 5., "likelihood-block transition changed the known posterior");
    const auto rebuilt = m.predictors(next.fixed, next.effects);
    for (int f = 0; f < m.factor_count(); ++f) {
        require((rebuilt[f] - next.predictors[f]).norm() < 1e-11,
                "likelihood-block predictor cache differs");
        require((likelihood(f, rebuilt[f]) - next.loglik.col(f)).norm() < 1e-10,
                "likelihood-block likelihood cache differs");
    }
    return worst;
}

Guide guide(const Model &m) {
    QuadraticGuide chart;
    for (int f = 0; f < m.factor_count(); ++f) {
        const int task = f % 2;
        Vec gradient = Vec::Zero(2);
        gradient[task] = task ? -1.2 : .8;
        Mat precision = Mat::Zero(2, 2);
        precision(task, task) = task ? 3.2 : 2.1;
        chart.anchors.push_back(Vec::Zero(2));
        chart.gradients.push_back(gradient);
        chart.precisions.push_back(precision);
    }
    Guide result;
    result.components.push_back(chart);
    return result;
}
} // namespace

int main() {
    try {
        projected_callbacks();
        const Model m = model();
        constexpr int chains = 4096;
        const State gaussian = gaussian_starts(m, chains), hierarchical = hierarchical_starts(m, chains);
        const Guide proposal = guide(m);
        double worst = 0;
        uint64_t rows = 0;
        for (bool collapsed : {false, true})
            for (int method : {0, 1, 2}) {
                const State &initial = collapsed ? hierarchical : gaussian;
                State state = initial;
                uint64_t paid = 0;
                std::vector<int> calls(4, 0);
                auto evaluate = [&](int factor, const Mat &values) {
                    ++calls[factor];
                    paid += values.rows();
                    const int other = factor ^ 1;
                    if (factor % 2 == 0) {
                        require((state.predictors[other] - initial.predictors[other]).isZero(0),
                                "first task updated the other task before its likelihood call");
                    } else {
                        require((state.predictors[other] - initial.predictors[other]).norm() > 0,
                                "tasks were proposed jointly instead of committed blockwise");
                    }
                    return likelihood(factor, values);
                };
                Scorer scorer(m, {{evaluate, {}}});
                std::vector<RNG> rngs;
                for (int c = 0; c < chains; ++c) rngs.emplace_back(521003 + c);
                const Vec scales = Vec::Constant(2, .7);
                const std::vector<int> methods(2, method);
                if (collapsed)
                    collapsed_update(m, scorer, state, rngs, 0, scales, methods,
                                     proposal, proposal, Stage::production);
                else {
                    LevelExecutor levels(scorer, chains, 1);
                    levels.update(state, rngs, 0, scales, methods,
                                  proposal, proposal, Stage::production);
                }
                const std::string label = std::string(collapsed ? "collapsed " : "conditional ") +
                                          std::vector<std::string>{"qPCN", "slice", "independence"}[method];
                worst = std::max(worst, stationary(m, initial, state, collapsed, label));
                require(paid == scorer.cost.factor_rows, "likelihood-block rows were miscounted");
                if (method != 1) {
                    require(paid == uint64_t(chains) * 4 * (method == 2 ? 8 : 1),
                            "likelihood block evaluated unrelated factors");
                    require(std::all_of(calls.begin(), calls.end(), [](int n) { return n == 1; }),
                            "likelihood block duplicated a factor callback");
                }
                rows += paid;
            }
        for (int method : {0, 1, 2}) {
            State state = hierarchical;
            uint64_t paid = 0;
            Scorer scorer(m, {{[&](int f, const Mat& x) {
                paid += x.rows(); return likelihood(f, x);
            }, {}}});
            std::vector<RNG> rngs;
            for (int c = 0; c < chains; ++c) rngs.emplace_back(561001 + c);
            LevelExecutor levels(scorer, chains, 1);
            const auto stats = levels.update(state, rngs, 0, Vec::Constant(2, .7),
                std::vector<int>(2, method), proposal, proposal, Stage::production, {}, nullptr, 2);
            worst = std::max(worst, stationary(m, hierarchical, state, true, "batched symmetric blocks"));
            require(paid == scorer.cost.factor_rows && paid == stats.rows,
                    "batched block rows were miscounted");
            if (method != 1)
                require(paid == uint64_t(chains) * 6 * (method == 2 ? 8 : 1),
                        "batched block correction evaluated extra likelihoods");
            require(stats.batch_accepted < stats.batch_attempted, "batch rollback was not exercised");
        }
        State population = hierarchical;
        Scorer population_scorer(m, {{likelihood, {}}});
        constexpr int ensemble_size = 64;
        for (int first = 0; first < chains; first += ensemble_size) {
            std::vector<int> indices(ensemble_size);
            std::iota(indices.begin(), indices.end(), first);
            State ensemble = subset_state(hierarchical, indices);
            std::vector<RNG> population_rngs;
            for (int c : indices) population_rngs.emplace_back(416551 + c);
            const auto discovery = population_sweep(m, population_scorer, ensemble, population_rngs);
            require(discovery.brackets.size() == 8,
                    "population discovery did not update every participant-task block separately");
            population.effects.middleRows(first, ensemble_size) = ensemble.effects;
            population.covariance_coordinates.middleRows(first, ensemble_size) = ensemble.covariance_coordinates;
            population.loglik.middleRows(first, ensemble_size) = ensemble.loglik;
            for (int f = 0; f < m.factor_count(); ++f)
                population.predictors[f].middleRows(first, ensemble_size) = ensemble.predictors[f];
        }
        worst = std::max(worst, stationary(m, hierarchical, population, true,
                                           "discovery", ensemble_size));
        rows += population_scorer.cost.factor_rows;
        std::cout << "two-task discovery, conditional/collapsed qPCN, slice and independence passed; worst "
                  << worst << " SE, " << rows << " transition likelihood rows\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
