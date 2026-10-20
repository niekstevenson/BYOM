#include <byom/sampler.hpp>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace byom;
namespace {
void require(bool condition, const std::string &message) {
    if (!condition)
        throw std::runtime_error(message);
}
bool exact(const Mat &a, const Mat &b) {
    return a.rows() == b.rows() && a.cols() == b.cols() && (a.array() == b.array()).all();
}
Vec gaussian_likelihood(int factor, const Mat &rows) {
    Vec y(2);
    y << .7 + .05 * factor, -.4 + .1 * factor;
    Mat residual = rows.rowwise() - y.transpose();
    return (-.5 * (4 * residual.col(0).array().square() + 9 * residual.col(1).array().square()))
        .matrix();
}
Vec gaussian_worker(int factor, const Mat& rows, int) {
    return gaussian_likelihood(factor, rows);
}
Model gaussian_model(bool crossed) {
    Model m;
    m.target_id = crossed ? "native-crossed-Gaussian-test" : "native-Gaussian-test";
    m.response_names = {"first", "second"};
    const int factors = crossed ? 4 : 1;
    for (int f = 0; f < factors; ++f)
        m.factors.push_back({"factor" + std::to_string(f), 0, f, f + 1});
    FixedBlock b;
    b.name = "mean";
    b.coefficient_names = m.response_names;
    b.prior_mean.resize(2);
    b.prior_mean << .2, -.1;
    b.prior_covariance = Mat::Identity(2, 2);
    b.prior_covariance(1, 1) = 2;
    b.design.assign(factors, Mat::Identity(2, 2));
    m.fixed.push_back(b);
    if (crossed) {
        for (int k = 0; k < 2; ++k) {
            RandomTerm t;
            t.name = k ? "item" : "participant";
            t.coefficient_names = m.response_names;
            t.level_names = {"one", "two"};
            t.design.assign(factors, Mat::Identity(2, 2));
            t.membership.resize(4);
            t.membership << (k ? 0 : 0), (k ? 1 : 0), (k ? 0 : 1), (k ? 1 : 1);
            t.df = 4;
            t.scale = Vec::Constant(2, .6);
            m.terms.push_back(t);
        }
        Association a;
        a.name = "centered";
        a.fixed = 0;
        a.term = 0;
        a.maps = {Mat::Identity(2, 2)};
        m.associations.push_back(a);
        for (int j = 0; j < 2; ++j) {
            Shift s;
            s.name = "crossed" + std::to_string(j);
            s.positive = 0;
            s.negative = 1;
            s.positive_direction = Vec::Unit(2, j);
            s.negative_direction = Vec::Unit(2, j);
            m.shifts.push_back(s);
        }
    }
    m.compile();
    return m;
}
void check_cache(const Model &m, const State &state) {
    auto rebuilt = m.predictors(state.fixed, state.effects);
    for (int f = 0; f < m.factor_count(); ++f) {
        require((rebuilt[f] - state.predictors[f]).cwiseAbs().maxCoeff() < 1e-11,
                "predictor cache differs");
        Vec ll = gaussian_likelihood(m.factors[f].data_index, state.predictors[f]);
        require((ll - state.loglik.col(f)).cwiseAbs().maxCoeff() < 1e-10,
                "likelihood cache differs");
    }
}
void mathematical_boundaries() {
    Vec packed(6);
    packed << -.4, .2, -.1, .3, -.2, .4;
    Mat natural(4, 3);
    natural << .1, .2, -.4, .3, -.6, .5, -.2, .2, .6, .4, -.5, -.3;
    std::vector<Mat> curvature;
    for (int g = 0; g < 4; ++g) {
        Mat a = Mat::Identity(3, 3);
        a(0, 1) = .1 * g;
        curvature.push_back((g + .2) * a * a.transpose());
    }
    Vec scale(3);
    scale << .7, 1.2, .9;
    auto vg = collapsed_value_gradient(packed, natural, curvature, scale, 2.);
    // Independent fixtures from the existing Python implementation, before its port.
    require(std::abs(vg.first - (-11.184858707712984)) < 1e-12,
            "surrogate density differs from Python");
    require(std::abs(hw_log_density(packed, 3, 2., scale) - (-4.751878394951039)) < 1e-12,
            "HW density/Jacobian differs from Python");
    require((pack_covariance(unpack_covariance(packed, 3)) - packed).cwiseAbs().maxCoeff() < 1e-14,
            "packed covariance roundtrip failed");
    for (int j = 0; j < packed.size(); ++j) {
        Vec plus = packed, minus = packed;
        plus[j] += 1e-6;
        minus[j] -= 1e-6;
        double numeric = (collapsed_value_gradient(plus, natural, curvature, scale, 2.).first -
                          collapsed_value_gradient(minus, natural, curvature, scale, 2.).first) /
                         2e-6;
        require(std::abs(numeric - vg.second[j]) < 1e-7,
                "surrogate gradient differs from finite difference");
    }
    RNG rng(19);
    Mat factor = unpack_covariance(packed, 3), effects = Mat::Zero(5, 3);
    for (int i = 0; i < 20; ++i) {
        Vec a = hw_auxiliary(rng, factor, 2., scale);
        factor = hw_conditional_factor(rng, effects, a, 2.);
        require(factor.allFinite() && (factor.diagonal().array() > 0).all(),
                "HW Gibbs factor invalid");
    }
}
void transition_and_cost() {
    Model m = gaussian_model(true);
    std::uint64_t paid = 0, callbacks = 0, observations = 0;
    Scorer scorer(m, {{[&](int factor, const Mat &rows) {
                      paid += rows.rows();
                      ++callbacks;
                      observations += (factor + 1) * rows.rows();
                      return gaussian_likelihood(factor, rows);
                  }, {}}});
    std::vector<RNG> rngs;
    for (int c = 0; c < 4; ++c)
        rngs.emplace_back(99 + c);
    State state = initialize(m, scorer, rngs);
    check_cache(m, state);
    auto cached = state.predictors;
    Mat oldll = state.loglik;
    auto before = scorer.cost.factor_rows;
    gibbs_sweeps(m, state, rngs, 1, true, 8);
    require(scorer.cost.factor_rows == before, "structural move spent likelihood rows");
    require(exact(oldll, state.loglik), "structural move altered likelihood cache");
    for (int f = 0; f < m.factor_count(); ++f)
        require(exact(cached[f], state.predictors[f]), "structural move altered predictors");
    check_cache(m, state);
    Mat proposed = state.predictors[0];
    proposed(1, 0) += .2;
    proposed(3, 1) -= .1;
    Vec expected = gaussian_likelihood(0, proposed);
    int observed = 0;
    scorer.observer = [&](int factor, const Mat &left, const Mat &right, const Vec &previous,
                          const Vec &values) {
        ++observed;
        require(factor == 0 && left.rows() == 2 && right.rows() == 2 && previous.size() == 2 &&
                    values.size() == 2,
                "proposal observer received uncharged rows");
        for (int j = 0; j < 2; ++j) {
            int row = 2 * j + 1;
            require(exact(left.row(j), state.predictors[0].row(row)) &&
                        exact(right.row(j), proposed.row(row)) &&
                        previous[j] == state.loglik(row, 0) && values[j] == expected[row],
                    "proposal observer mismatched paid endpoints");
        }
    };
    scorer.changed(0, state.predictors[0], state.predictors[0], state.loglik.col(0), "cache",
                   "probe");
    require(scorer.cost.factor_rows == before, "identical endpoint charged likelihood rows");
    require(observed == 0, "identical endpoint reached proposal observer");
    auto callbacks_before = scorer.cost.physical_callbacks;
    Vec updated =
        scorer.changed(0, state.predictors[0], proposed, state.loglik.col(0), "cache", "probe");
    require(observed == 1 && scorer.cost.factor_rows == before + 2 &&
                scorer.cost.physical_callbacks == callbacks_before + 1,
            "partial proposal did not batch exactly its changed rows");
    require(exact(updated, expected), "partial proposal lost cached or updated likelihoods");
    scorer.observer = {};
    Guide guide = fit_quadratic(scorer, state, 2);
    fixed_update(m, scorer, state, rngs, 0, .5, FixedGuide(m.fixed[0], guide), "probe");
    check_cache(m, state);
    for (int term = 0; term < 2; ++term) {
        auto mh = collapsed_update(m, scorer, state, rngs, term, Vec::Constant(2, .5), {0, 0},
                                   guide, guide, "probe");
        check_cache(m, state);
        auto slice = collapsed_update(m, scorer, state, rngs, term, Vec::Constant(2, .5), {1, 2},
                                      guide, guide, "probe");
        require((slice.accepted.array() == 1).all(), "slice endpoint was not accepted");
        check_cache(m, state);
        scalar_transport(m, scorer, state, rngs, term, guide, transport_geometry(m.terms[term], guide), Vec(), "probe");
        check_cache(m, state);
        hamiltonian_transport(m, scorer, state, rngs, term, guide, transport_geometry(m.terms[term], guide), .05, "probe");
        check_cache(m, state);
        State incumbent = state;
        auto paid_before = scorer.cost.factor_rows;
        auto invalid = hamiltonian_transport(m, scorer, state, rngs, term, guide, transport_geometry(m.terms[term], guide), 1e100, "probe");
        require((invalid.invalid.array() == 1).all(), "invalid trajectory was not rejected");
        require(scorer.cost.factor_rows == paid_before, "invalid trajectory spent likelihood rows");
        require(exact(state.effects, incumbent.effects) &&
                    exact(state.covariance, incumbent.covariance),
                "invalid trajectory changed state");
    }
    require(paid == scorer.cost.factor_rows, "likelihood rows not completely counted");
    require(callbacks == scorer.cost.physical_callbacks,
            "physical callbacks not completely counted");
    require(observations == scorer.cost.observation_rows,
            "observation rows not completely counted");
    require(scorer.cost.mean_batch() > 1 && scorer.cost.grouped_fraction() > 0,
            "same-factor batching lost");
    require(density_components(m, state).allFinite(), "target density invalid");
}
void parallel_panel() {
    Model m = gaussian_model(true);
    for (auto& factor : m.factors) factor.data_index = 0;
    std::atomic<int> active[8]{};
    std::atomic<uint64_t> paid{0};
    bool fail = false;
    Scorer scorer(m, {{gaussian_likelihood, {}, [&](int f, const Mat& rows, int worker) {
        require(active[worker].fetch_add(1) == 0, "native worker scratch overlaps");
        paid += rows.rows();
        Vec values = gaussian_likelihood(f, rows);
        active[worker]--;
        if (fail) throw std::runtime_error("injected native failure");
        return values;
    }}});
    scorer.prepare(8);
    State state;
    state.fixed = Mat::Zero(4, m.fixed_dimension);
    state.predictors.assign(4, Mat::Zero(4, 2));
    state.loglik = scorer.panel(state.predictors, "initial", "probe");
    auto proposed = state.predictors;
    proposed[0](1, 0) = .2;
    proposed[1].setConstant(.1);
    proposed[3](3, 1) = -.4;
    std::vector<int> observed;
    scorer.observer = [&](int f, const Mat&, const Mat& rows, const Vec&, const Vec& values) {
        observed.push_back(f);
        require(exact(values, gaussian_likelihood(0, rows)), "parallel observer values differ");
    };
    auto before = scorer.cost;
    Mat actual = scorer.changed_panel({3, 0, 2, 1}, state,
        {proposed[3], proposed[0], proposed[2], proposed[1]}, {1, 3}, "parallel", "probe");
    require(observed == std::vector<int>({3, 0, 1}), "parallel observer order changed");
    require(paid == 4 && scorer.cost.factor_rows - before.factor_rows == 4 &&
            scorer.cost.physical_callbacks - before.physical_callbacks == 3,
            "parallel rows or callbacks miscounted");
    for (int j = 0; j < 4; ++j) {
        int f = std::vector<int>{3, 0, 2, 1}[j];
        Vec expected = gaussian_likelihood(0, proposed[f]);
        for (int c = 0; c < 4; ++c)
            require(actual(c, j) == ((c == 1 || c == 3) ? expected[c] : state.loglik(c, f)),
                    "parallel proposal lost cached or changed rows");
    }
    fail = true;
    paid = 0;
    before = scorer.cost;
    bool caught = false;
    try {
        scorer.changed_panel({0, 1, 2, 3}, state, proposed, {1, 3}, "failure", "probe");
    } catch (const std::runtime_error& error) {
        caught = std::string(error.what()) == "injected native failure";
    }
    require(caught && paid > 0 && scorer.cost.factor_rows - before.factor_rows == paid,
            "failed native callbacks were not charged");
}
void analytic_posterior() {
    Model m = gaussian_model(false);
    Scorer scorer(m, {{gaussian_likelihood, {}}});
    SamplerOptions o;
    o.population_sweeps = 0;
    o.warmup = 400;
    o.iterations = 900;
    o.chains = 4;
    o.seed = 114;
    o.adapt = 240;
    auto run = sample_mcmc(m, scorer, o);
    require(run.adapt_completed > 0 && !run.local_transport.empty(), "fixed-only transport was not fitted");
    require(run.warmup_learning.stopped && run.warmup_completed < o.warmup,
            "stable Gaussian warmup did not stop before its limit");
    Vec sum = Vec::Zero(2), squares = Vec::Zero(2);
    int n = 0;
    for (const auto &x : run.draws.fixed) {
        sum += x.colwise().sum().transpose();
        squares += x.array().square().colwise().sum().transpose().matrix();
        n += x.rows();
    }
    Vec mean = sum / n, variance = squares / n - mean.array().square().matrix();
    Vec expected(2), expected_variance(2);
    expected << (.2 + 4 * .7) / 5., (-.1 / 2 + 9 * (-.4)) / 9.5;
    expected_variance << 1. / 5, 1. / 9.5;
    require((mean - expected).cwiseAbs().maxCoeff() < .075, "Gaussian posterior mean discrepancy");
    require((variance - expected_variance).cwiseAbs().maxCoeff() < .065,
            "Gaussian posterior variance discrepancy");
    check_cache(m, run.state);
}
void checkpoint_continuation(bool crossed) {
    Model m = gaussian_model(crossed);
    SamplerOptions o;
    o.collapsed_every = 7;
    o.hierarchy_sweeps = 2;
    o.transport_every = 3;
    o.transport_acceptance = .8;
    o.population_sweeps = 2;
    o.warmup = 400;
    o.adapt = 600;
    o.refit_every = 20;
    o.checkpoint_every = 20;
    o.iterations = 70;
    o.chains = 3;
    o.seed = 733;
    o.store_predictors = true;
    Scorer baseline_scorer(m, {{gaussian_likelihood, {}, gaussian_worker}});
    auto baseline = sample_mcmc(m, baseline_scorer, o);
    require(baseline.warmup_learning.stopped && baseline.adapt_learning.stopped,
            "continuation fixture did not exercise both early phase boundaries");
    auto path = std::filesystem::temp_directory_path() / "byom-native-sampler-checkpoint.bin";
    std::filesystem::remove(path);
    o.checkpoint = path.string();
    for (const std::string stage : {"construction", "warmup", "adaptation", "production"}) {
        Scorer scorer(m, {{gaussian_likelihood, {}, gaussian_worker}});
        bool interrupted = false;
        try {
            sample_mcmc(m, scorer, o, [&](const std::string &current, int sweep) {
                const int stop = stage == "construction" ? 1 :
                    stage == "warmup" ? 65 : stage == "adaptation" ? 40 : 20;
                if (current == stage && sweep == stop)
                    throw std::runtime_error("test interruption");
            });
        } catch (const std::runtime_error &e) {
            if (std::string(e.what()) != "test interruption")
                throw;
            interrupted = true;
        }
        require(interrupted, "checkpoint interruption not reached");
        o.resume = true;
        o.cores = stage == "construction" ? 2 : 8;
    }
    Scorer resumed_scorer(m, {{gaussian_likelihood, {}, gaussian_worker}});
    auto resumed = sample_mcmc(m, resumed_scorer, o);
    require(resumed.adapt_completed <= o.adapt && resumed.local.frozen,
            "retained sampling did not finish and freeze adaptation");
    require(resumed.warmup_completed == baseline.warmup_completed &&
                resumed.adapt_completed == baseline.adapt_completed &&
                resumed.warmup_learning.stopped == baseline.warmup_learning.stopped &&
                resumed.adapt_learning.stopped == baseline.adapt_learning.stopped,
            "resume changed a learning phase boundary");
    require(resumed.windows.completed > resumed.local.completed_windows,
            "mechanism selection continued after warmup");
    for (const auto& term : resumed.local.terms)
        require(term.trace.empty() && term.reward_observations.empty() && term.projections.empty(),
                "mechanism training buffers were retained after warmup");
    for (const auto& factor : resumed.guidance.history)
        require(factor.recent.empty() && factor.archive.empty() && factor.pending.anchors.empty(),
                "guide training buffers were retained during sampling");
    require(resumed.independent_guide.components.empty() && resumed.stability.comparison.fixed.size() == 0,
            "construction or warmup state was retained during sampling");
    require(baseline.draws.fixed.size() == resumed.draws.fixed.size(), "resume draw count differs");
    for (size_t i = 0; i < baseline.draws.fixed.size(); ++i) {
        require(exact(baseline.draws.fixed[i], resumed.draws.fixed[i]),
                "resume fixed draws differ");
        require(exact(baseline.draws.effects[i], resumed.draws.effects[i]),
                "resume effect draws differ");
        require(exact(baseline.draws.covariance[i], resumed.draws.covariance[i]),
                "resume covariance draws differ");
        require(exact(baseline.draws.loglik[i], resumed.draws.loglik[i]),
                "resume likelihood caches differ");
    }
    require(baseline.rngs == resumed.rngs && baseline.local.rng == resumed.local.rng &&
                baseline.guidance.rng == resumed.guidance.rng && baseline.windows.rng == resumed.windows.rng,
            "resume RNG state differs");
    require(resumed.cost.factor_rows ==
                baseline.cost.factor_rows + resumed.stage_cost.at("resume").factor_rows,
            "resume charged unexplained rows");
    check_cache(m, resumed.state);
    std::filesystem::remove(path);
}
void failed_transition_checkpoint() {
    Model m = gaussian_model(true);
    SamplerOptions o;
    o.collapsed_every = 7;
    o.hierarchy_sweeps = 2;
    o.transport_every = 3;
    o.transport_acceptance = .8;
    o.population_sweeps = 0;
    o.warmup = 8;
    o.adapt = 8;
    o.refit_every = 2;
    o.iterations = 3;
    o.chains = 3;
    o.cores = 8;
    o.seed = 419;
    o.checkpoint_every = 1;
    Scorer baseline_scorer(m, {{gaussian_likelihood, {}, gaussian_worker}});
    auto baseline = sample_mcmc(m, baseline_scorer, o);
    auto path = std::filesystem::temp_directory_path() / "byom-failed-transition-checkpoint.bin";
    std::filesystem::remove(path);
    o.checkpoint = path.string();
    std::string saved;
    bool fail = false, interrupted = false;
    std::atomic<uint64_t> actual_rows{0};
    auto evaluate = [&](int factor, const Mat &rows) {
        actual_rows += rows.rows();
        if (fail)
            throw std::runtime_error("injected likelihood failure");
        return gaussian_likelihood(factor, rows);
    };
    Scorer scorer(m, {{evaluate, {}, [&](int f, const Mat& rows, int) { return evaluate(f, rows); }}});
    try {
        sample_mcmc(m, scorer, o, [&](const std::string &stage, int sweep) {
            if (stage == "warmup" && sweep == 1) {
                std::ifstream file(path, std::ios::binary);
                std::ostringstream bytes;
                bytes << file.rdbuf();
                saved = bytes.str();
                fail = true;
            }
        });
    } catch (const std::runtime_error &e) {
        if (std::string(e.what()) != "injected likelihood failure")
            throw;
        interrupted = true;
    }
    require(interrupted, "failed callback was not exercised");
    require(scorer.cost.factor_rows == actual_rows, "failed callback rows were not charged");
    std::ifstream file(path, std::ios::binary);
    std::ostringstream bytes;
    bytes << file.rdbuf();
    require(!saved.empty() && saved == bytes.str(),
            "partial transition overwrote valid checkpoint");
    o.resume = true;
    Scorer resumed_scorer(m, {{gaussian_likelihood, {}, gaussian_worker}});
    auto resumed = sample_mcmc(m, resumed_scorer, o);
    for (size_t i = 0; i < baseline.draws.fixed.size(); ++i)
        require(exact(baseline.draws.fixed[i], resumed.draws.fixed[i]) &&
                    exact(baseline.draws.effects[i], resumed.draws.effects[i]) &&
                    exact(baseline.draws.covariance[i], resumed.draws.covariance[i]),
                "failed transition changed checkpoint continuation");
    std::filesystem::remove(path);
}
} // namespace
int main() {
    try {
        mathematical_boundaries();
        transition_and_cost();
        parallel_panel();
        analytic_posterior();
        checkpoint_continuation(false);
        checkpoint_continuation(true);
        failed_transition_checkpoint();
        std::cout << "sampler mathematical boundaries, caches, costs and continuation passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
