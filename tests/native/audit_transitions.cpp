#include "local_hmc.hpp"
#include <byom/guides.hpp>
#include <byom/kernels.hpp>
#include "population_axis.hpp"
#include "directional.hpp"
#include <byom/prior.hpp>
#include <byom/local_transport.hpp>
#include <atomic>
#include <iostream>

using namespace byom;
namespace {
void require(bool value, const char *message) {
    if (!value)
        throw std::runtime_error(message);
}

// If Sigma ~ IW(df, S), Sigma^-1 ~ W(df, S^-1). A nondiagonal,
// unequal-scale S distinguishes covariance-factor orientation mistakes.
void inverse_wishart_orientation() {
    Mat rows(5, 3);
    rows << 1., .3, -.2, 0., 2., .5, .4, -.1, .7, .1, .2, -.4, -.3, .2, .5;
    Mat inverse_scale = (rows.transpose() * rows).inverse(), sum = Mat::Zero(3, 3);
    RNG rng(83081);
    const int n = 12000;
    const double df = 11.;
    for (int i = 0; i < n; ++i) {
        Mat factor = inverse_wishart_factor(rng, df, rows);
        Mat inverse = factor.triangularView<Eigen::Lower>().solve(Mat::Identity(3, 3));
        sum += inverse.transpose() * inverse;
    }
    double maximum = 0;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j <= i; ++j) {
            double se = std::sqrt(
                df *
                (std::pow(inverse_scale(i, j), 2) + inverse_scale(i, i) * inverse_scale(j, j)) / n);
            maximum = std::max(maximum, std::abs(sum(i, j) / n - df * inverse_scale(i, j)) / se);
        }
    require(maximum < 5., "inverse-Wishart precision moments disagree with Wishart law");
}

// Independent dense algebra checks precision/covariance orientation, reference
// reversibility, and that changing the updated block leaves its guide fixed.
void student_geometry() {
    RNG rng(4791);
    for (int d : {1, 3, 13}) {
        Mat L = Mat::Identity(d, d), D(2, d), H(2, 2);
        Vec x(d), mean(d), anchor(2), gradient(2), complement(2);
        H << 3., .4, .4, 1.;
        anchor << -.2, .4;
        gradient << .5, -.3;
        complement << .1, -.6;
        for (int j = 0; j < d; ++j) {
            L(j, j) = .4 + .07 * j;
            if (j > 0)
                L(j, j - 1) = .3;
            x[j] = .1 * std::sin(j);
            mean[j] = .2 * std::cos(j);
            for (int i = 0; i < 2; ++i)
                D(i, j) = std::sin(.2 * i + .3 * j + .5) / (1 + j);
        }
        Mat P = (L * L.transpose()).inverse(), Q = P + D.transpose() * H * D;
        Vec expected =
            Q.inverse() * (P * mean + D.transpose() * (gradient - H * (complement - anchor)));
        Guide guide{{QuadraticGuide{{Vec::Zero(2), anchor}, {Vec::Zero(2), gradient},
                                   {Mat::Zero(2, 2), H}}}};
        const std::vector<Mat> designs{Mat::Zero(2, d), D};
        Mat eta(1, 2);
        eta.row(0) = (D * x + complement).transpose();
        Conditional q = guide.conditional(x, P, mean, designs, {1}, eta);
        require((q.mean - expected).norm() < 1e-12, "Student conditional mean differs");
        require((q.precision_chol * q.precision_chol.transpose() - Q).norm() < 1e-11,
                "Student precision factor orientation differs");
        Candidate candidate = guide.candidate(rng, x, .8, P, mean, designs, {1}, eta);
        auto radius = [&](const Vec &value) {
            Vec residual = value - expected;
            return residual.dot(Q * residual);
        };
        double ratio =
            .5 * (5 + d) * (std::log1p(radius(candidate.value) / 5.) - std::log1p(radius(x) / 5.));
        require(std::abs(ratio - candidate.log_correction) < 1e-12,
                "Student reversible-reference correction differs");
        eta.row(0) = (D * candidate.value + complement).transpose();
        Conditional reverse = guide.conditional(candidate.value, P, mean, designs, {1}, eta);
        require((q.mean - reverse.mean).norm() < 1e-12,
                "guide changes under its own block proposal");
    }
}

Vec likelihood(int, const Mat &rows) { return (-2. * rows.col(0).array().square()).matrix(); }
Model model(int levels = 2) {
    Model m;
    m.target_id = "exact-HW-Gaussian-stationarity";
    m.response_names = {"x"};
    for (int g = 0; g < levels; ++g)
        m.factors.push_back({std::to_string(g), 0, g, 1});
    RandomTerm t;
    t.name = "participant";
    t.coefficient_names = {"x"};
    for (int g = 0; g < levels; ++g) t.level_names.push_back(std::to_string(g));
    t.membership = IVec::LinSpaced(levels, 0, levels - 1);
    t.design.assign(levels, Mat::Ones(1, 1));
    t.covariance.df = 2.3;
    t.covariance.scale = Vec::Constant(1, .7);
    m.terms.push_back(t);
    m.compile();
    return m;
}

// Exact independent posterior starts, with no BYOM covariance sampler involved:
// tau has its half-t prior tilted by (1 + 4 tau^2)^(-G/2), after integrating
// G N(0,tau^2) effects against exp(-2 u^2). This tilt is <= 1.
State stationary_starts(const Model &m, int chains, uint64_t seed = 7751) {
    RNG rng(seed);
    const int G = m.terms[0].levels();
    State state;
    state.fixed.resize(chains, 0);
    state.effects.resize(chains, G);
    state.covariance_coordinates.resize(chains, 1);
    for (int c = 0; c < chains; ++c) {
        double tau;
        do {
            tau = .7 * std::sqrt(2.3 * gamma(rng, .5) / gamma(rng, 1.15));
        } while (uniform(rng) > std::pow(1. + 4. * tau * tau, -.5 * G));
        state.covariance_coordinates(c, 0) = std::log(tau);
        for (int g = 0; g < G; ++g)
            state.effects(c, g) = normal(rng) / std::sqrt(1. / (tau * tau) + 4.);
    }
    state.predictors = m.predictors(state.fixed, state.effects);
    state.loglik.resize(chains, G);
    for (int f = 0; f < G; ++f)
        state.loglik.col(f) = likelihood(f, state.predictors[f]);
    return state;
}
Mat features(const State &state) {
    Mat result(state.chains(), 4 + 2 * state.effects.cols());
    for (int c = 0; c < state.chains(); ++c) {
        double tau = std::exp(state.covariance_coordinates(c, 0));
        Vec z = state.effects.row(c).transpose() * std::sqrt(1. / (tau * tau) + 4.);
        result.row(c).head(4) << double(tau < .1), double(tau < .25), double(tau < .5), z[0] * z[1];
        result.row(c).segment(4, z.size()) = z.transpose();
        result.row(c).tail(z.size()) = z.array().square().matrix().transpose();
    }
    return result;
}
void stationary_transition(const char *name, const Model &m, const State &old, const State &next) {
    Mat change = features(next) - features(old);
    double maximum = 0;
    for (int j = 0; j < change.cols(); ++j) {
        double mean = change.col(j).mean();
        double se = std::sqrt((change.col(j).array() - mean).square().sum() /
                              (change.rows() * double(change.rows() - 1)));
        if (se > 0)
            maximum = std::max(maximum, std::abs(mean) / se);
        else
            require(mean == 0., "deterministic stationarity error");
    }
    if (!(maximum < 5.))
        throw std::runtime_error(std::string(name) + " changed the stationary posterior");
    std::cout << name << ": " << maximum << " SE\n";
    auto predictors = m.predictors(next.fixed, next.effects);
    for (int f = 0; f < m.factor_count(); ++f) {
        require((predictors[f] - next.predictors[f]).cwiseAbs().maxCoeff() < 1e-12,
                "transition predictor cache differs");
        require((likelihood(f, next.predictors[f]) - next.loglik.col(f)).cwiseAbs().maxCoeff() <
                    1e-12,
                "transition likelihood cache differs");
    }
}
// Rejection sampling from the prior gives independent posterior starts. The
// nonidentity design and unequal HW scales exercise both changes of basis.
void directional_stationarity() {
    Model m;
    m.target_id = "directional";
    m.response_names = {"x", "y"};
    m.factors = {{"one", 0, 0, 1}, {"two", 0, 1, 1}, {"three", 0, 2, 1}};
    RandomTerm t;
    t.name = "subject";
    t.coefficient_names = {"a", "b"};
    t.level_names = {"A", "B"};
    t.membership = (IVec(3) << 0, 1, 1).finished();
    t.design.assign(3, Mat::Identity(2, 2));
    t.covariance.df = 3;
    t.covariance.scale = (Vec(2) << .3, .9).finished();
    m.terms = {t};
    FixedBlock b;
    b.name = "mean";
    b.coefficient_names = t.coefficient_names;
    b.prior_mean = Vec::Zero(2);
    b.prior_covariance = (Mat(2, 2) << 1, .3, .3, .7).finished();
    b.design.assign(3, (Mat(2, 2) << 1., .4, -.2, 1.).finished());
    m.fixed = {b};
    m.compile();
    Likelihood l;
    l.evaluate = [](int, const Mat &x) -> Vec { return -.2 * x.rowwise().squaredNorm().array().log1p(); };
    Scorer sc(m, {l});
    sc.prepare(1);
    DirectionalMove r;
    r.association = 0;
    r.pivot = 1;
    r.effects = (Vec(2) << -.7, 1).finished();
    r.mean = m.associations[0].map(0).fullPivLu().solve(r.effects);
    r.width = .6;
    prepare_direction(m, r);
    auto features = [](const State &s) {
        Vec v(9);
        const Mat L = unpack_covariance(s.covariance_coordinates.row(0).transpose(), 2);
        v << s.fixed(0, 0), s.fixed(0, 1), s.effects.row(0).transpose(), std::log(L(0, 0)),
            std::log(L.row(1).norm()), L(1, 0) / L.row(1).norm();
        return v.array().atan().matrix().eval();
    };
    auto rng = make_rngs(31277, 1);
    LocalHMCTuning hmc;
    const LocalHMCChart chart{(Mat(2, 2) << 1.3, .4, .4, 1.).finished(), (Vec(2) << .4, -.1).finished(),
                           {}};
    hmc.charts = {{{chart, chart}}};
    LevelExecutor levels(sc, 1, 1);
    std::vector<KernelStats> stats(1);
    for (const std::string method : {"directional mean", "directional covariance", "local HMC"}) {
        r.mean_frequency = method == "directional mean";
        r.row_frequency = method == "directional covariance";
        Vec sum = Vec::Zero(9), ss = sum;
        int n = 0, moved = 0;
        for (int i = 0; n < 8000; ++i) {
            State s = sample_prior(m, 1, 67110 + i, true);
            s.predictors = m.predictors(s.fixed, s.effects);
            s.loglik.resize(1, 3);
            for (int f = 0; f < 3; ++f)
                s.loglik.col(f) = l.evaluate(f, s.predictors[f]);
            if (std::log(uniform(rng[0])) > s.loglik.sum()) continue;
            const Vec before = features(s);
            if (method == "local HMC")
                local_hmc_sweep(m, s, rng, levels, hmc, 1, Stage::production, stats);
            else
                directional_update(m, sc, s, rng, r, 0, Stage::production);
            const Vec delta = features(s) - before;
            sum += delta;
            ss += delta.cwiseProduct(delta);
            ++n;
            moved += delta.squaredNorm() > 0;
            auto actual = m.predictors(s.fixed, s.effects);
            for (int f = 0; f < 3; ++f) {
                require(actual[f].isApprox(s.predictors[f], 1e-10), "directional predictor cache");
                require(std::abs(l.evaluate(f, actual[f])[0] - s.loglik(0, f)) < 1e-10,
                        "directional likelihood cache");
            }
        }
        double worst = 0;
        for (int j = 0; j < sum.size(); ++j)
            if (ss[j] > 0)
                worst =
                    std::max(worst, std::abs(sum[j]) / std::sqrt((n * ss[j] - sum[j] * sum[j]) / (n - 1)));
        require(moved > 0 && (method == "local HMC" || moved < n) && worst < 5,
                "mixed-design posterior stationarity");
        std::cout << method << " " << worst << " SE\n";
    }
}

void population_axes_audit() {
    Model m = model();
    FixedBlock b;
    b.name = "location";
    b.coefficient_names = {"intercept", "slope"};
    b.prior_mean = Vec::Zero(2);
    b.prior_covariance.resize(2, 2);
    b.prior_covariance << .4, .18, .18, .3;
    b.design.assign(2, Mat(1, 2));
    b.design[0] << 1., 0.;
    b.design[1] << .5, 1.;
    m.fixed = {b};
    m.compile();
    const int C = 4096;
    RNG exact(32439);
    State start;
    start.fixed.resize(C, 2);
    start.effects.resize(C, 2);
    start.covariance_coordinates.resize(C, 1);
    for (int c = 0; c < C;) {
        Vec mu = m.fixed[0].prior_cholesky * normal_vector(exact, 2);
        double sd = .7 * std::sqrt(2.3 * gamma(exact, .5) / gamma(exact, 1.15));
        Vec u = sd * normal_vector(exact, 2);
        double x = mu[0] + u[0], y = .5 * mu[0] + mu[1] + u[1];
        if (std::log(uniform(exact)) > -2 * (x * x + y * y)) continue;
        start.fixed.row(c) = mu.transpose();
        start.effects.row(c) = u.transpose();
        start.covariance_coordinates(c++, 0) = std::log(sd);
    }
    start.predictors = m.predictors(start.fixed, start.effects);
    Scorer scorer(m, {{likelihood, {}}});
    start.loglik = scorer.panel(start.predictors, "initial", Stage::production);
    auto axes = population_axes(m);
    require(axes.size() == 3 && axes[1].factors.size() == 1, "unexpected scalar proposal support");
    for (int j = 0; j < 3; ++j) {
        State next = start;
        AxisTuning tuning;
        tuning.width = Vec::Ones(3);
        tuning.cumulative = Vec::Zero(3);
        tuning.cumulative.tail(3 - j).setOnes();
        std::vector<RNG> rng;
        for (int c = 0; c < C; ++c) rng.emplace_back(8190 + c);
        auto before = scorer.cost.factor_rows;
        update_population_axis(m, scorer, next, rng, axes, tuning, 0);
        require(scorer.cost.factor_rows - before == C * axes[j].factors.size(), "axis row accounting");
        const auto moved = (next.loglik.array() != start.loglik.array()).rowwise().any().count();
        require(moved > 0 && moved < C, "scalar proposal must exercise acceptance and rejection");
        stationary_transition("population axis", m, start, next);
        for (int k = 0; k < 2; ++k) {
            Vec change = next.fixed.col(k) - start.fixed.col(k);
            require(std::abs(change.mean()) <= 5 * change.norm() / C, "axis changed population mean");
            change = next.fixed.col(k).array().square() - start.fixed.col(k).array().square();
            require(std::abs(change.mean()) <= 5 * change.norm() / C,
                    "axis changed population variance");
        }
    }
    RandomTerm t;
    t.coefficient_names = {"a", "b", "c"};
    t.covariance.df = 3.5;
    t.covariance.scale = Vec(3);
    t.covariance.scale << .3, 1., 2.;
    Vec packed(6);
    packed << -1., .7, -.25, 1.3, -.8, .9;
    for (int j = 0; j < 3; ++j) {
        Vec next = packed;
        next[j] += .73;
        const double change =
            hw_log_density(next, 3, t.covariance.df, t.covariance.scale) - hw_log_density(packed, 3, t.covariance.df, t.covariance.scale);
        require(std::abs(change - t.covariance.scale_change(packed, j, .73)) < 1e-10,
                "conditional HW scale ratio");
    }
}

void batched_transitions() {
    const Model m = model(9); // Nondivisible batch sizes also exercise the final singleton.
    const State start = stationary_starts(m, 4096);
    const int C = start.chains(), G = m.factor_count();
    QuadraticGuide chart;
    chart.anchors.assign(G, Vec::Constant(1, .3));
    chart.gradients.assign(G, Vec::Constant(1, -.2));
    chart.precisions.assign(G, Mat::Constant(1, 1, 4.));
    Guide guide{{chart}};
    TransportHistory history;
    for (int i = 0; i < 64; ++i)
        history.push_back(std::make_shared<TransportState>(stationary_starts(m, 4, 99120 + i)));
    for (int batch : {2, 4, 8}) {
        LocalTransport transport(m, guide, history, 8, Vec::Ones(1), batch);
        for (int method : {0, 1, 2, 3}) {
            std::atomic<uint64_t> paid{0};
            auto evaluate = [&](int f, const Mat& x) { paid += x.rows(); return likelihood(f, x); };
            Scorer scorer(m, {{evaluate, {}, [&](int f, const Mat& x, int) { return evaluate(f, x); }}});
            scorer.prepare(8);
            LevelExecutor levels(scorer, C, 8);
            State next = start;
            std::vector<RNG> rngs;
            for (int c = 0; c < C; ++c) rngs.emplace_back(9012 + c);
            const auto stats = levels.update(next, rngs, 0, Vec::Constant(G, .7),
                std::vector<int>(G, std::min(method, 2)), guide, guide, Stage::production, {},
                method == 3 ? &transport : nullptr, batch);
            const std::string name = "batch " + std::to_string(batch) + " method " + std::to_string(method);
            stationary_transition(name.c_str(), m, start, next);
            require(stats.batch_accepted > 0 && stats.batch_accepted < stats.batch_attempted,
                    "batch correction did not exercise both acceptance and rollback");
            require(paid == scorer.cost.factor_rows && paid == stats.rows,
                    "batch likelihood rows not fully counted");
            if (method == 0 || method == 2)
                require(paid == uint64_t(C) * G * (method == 2 ? 8 : 1),
                        "batch correction spent extra likelihood rows");
            if (method == 3) {
                Scorer serial(m, {{likelihood, {}}});
                LevelExecutor serial_levels(serial, C, 1);
                State serial_next = start;
                for (int c = 0; c < C; ++c) rngs[c].seed(9012 + c);
                serial_levels.update(serial_next, rngs, 0, Vec::Constant(G, .7),
                    std::vector<int>(G, 2), guide, guide, Stage::production, {}, &transport, batch);
                require((next.effects.array() == serial_next.effects.array()).all() &&
                        (next.covariance_coordinates.array() == serial_next.covariance_coordinates.array()).all() &&
                        serial.cost.factor_rows == paid,
                        "parallel batch execution changed draws or likelihood cost");
            }
        }
    }
}
} // namespace

int main() {
    inverse_wishart_orientation();
    student_geometry();
    population_axes_audit();
    directional_stationarity();
    batched_transitions();
    Model m = model();
    State start = stationary_starts(m, 4096);
    std::vector<RNG> rngs;
    for (int c = 0; c < start.chains(); ++c)
        rngs.emplace_back(325000 + c);
    QuadraticGuide chart;
    chart.anchors.assign(2, Vec::Constant(1, .3));
    chart.gradients.assign(2, Vec::Constant(1, -.2));
    chart.precisions.assign(2, Mat::Constant(1, 1, 4.));
    Guide guide;
    guide.components = {chart};
    Scorer scorer(m, {{likelihood, {}}});
    State next = start;
    update_covariances(m, next, rngs);
    stationary_transition("covariance Gibbs", m, start, next);
    for (int method : {0, 1, 2}) {
        next = start;
        auto before = scorer.cost.factor_rows;
        collapsed_update(m, scorer, next, rngs, 0, Vec::Constant(2, .7), {method, method}, guide, guide,
                         Stage::production);
        stationary_transition(method == 2 ? "collapsed iSIR" :
                              method == 1 ? "collapsed slice" : "collapsed MH", m, start, next);
        if (method == 2)
            require(scorer.cost.factor_rows - before == 16 * start.chains(),
                    "iSIR likelihood rows differ");
    }
    LevelExecutor levels(scorer, start.chains(), 1);
    for (int method : {0, 1, 2}) {
        next = start;
        auto before = scorer.cost.factor_rows;
        levels.update(next, rngs, 0, Vec::Constant(2, .7), {method, method}, guide, guide, Stage::production);
        stationary_transition(method == 2 ? "conditional iSIR" :
                              method == 1 ? "conditional slice" : "conditional MH", m, start, next);
        if (method == 2)
            require(scorer.cost.factor_rows - before == 16 * start.chains(),
                    "conditional iSIR likelihood rows differ");
        collapsed_update(m, scorer, next, rngs, 0, Vec::Constant(2, .7), {method, method},
                         guide, guide, Stage::production);
        gibbs_sweeps(m, next, rngs, 4, false);
        stationary_transition("conditional with collapsed and hierarchy refresh", m, start, next);
    }
    next = start;
    scalar_transport(m, scorer, next, rngs, 0, guide, transport_geometry(m, 0, guide), Vec::Ones(1), Stage::production);
    stationary_transition("scalar transport", m, start, next);
    next = start;
    hamiltonian_transport(m, scorer, next, rngs, 0, guide, transport_geometry(m, 0, guide), .1, Stage::production);
    stationary_transition("surrogate Hamiltonian transport", m, start, next);
    next = start;
    coordinate_transport(m, scorer, next, rngs, 0, guide, transport_geometry(m, 0, guide), Mat::Identity(1, 1), Vec::Constant(1, .3), Stage::production);
    stationary_transition("coordinate Hamiltonian transport", m, start, next);
    next = start;
    LocalHMCTuning hmc;
    LocalHMCChart fitted_chart{Mat::Constant(1,1,1.3), Vec::Constant(1,.4), {}};
    fitted_chart.duration_cdf = (Vec(4) << .1, .3, .7, .9).finished();
    fitted_chart.force.axes=Mat::Ones(1,1);fitted_chart.force.center=Vec::Zero(1);fitted_chart.force.knots={(Vec(3)<<-1.,0.,1.).finished()};
    fitted_chart.force.patches={{0,0,(Mat(3,3)<<0.,.2,.1,.2,-.4,.1,.1,.1,.3).finished()}};
    hmc.charts = {{std::vector<LocalHMCChart>(2,fitted_chart)}};
    std::vector<KernelStats> stats(1);
    const auto rows = scorer.cost.factor_rows;
    local_hmc_sweep(m,next,rngs,levels,hmc,1,Stage::production,stats,3);
    stationary_transition("local HMC",m,start,next);
    require(scorer.cost.factor_rows-rows == 3*start.chains()*m.factor_count(),
            "local HMC likelihood rows differ");
    std::cout << "inverse-Wishart and fixed-kernel stationarity passed\n";
}
