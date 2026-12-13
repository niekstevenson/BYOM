#include <byom/bridge.hpp>
#include <byom/kernels.hpp>
#include "bridge_transport.hpp"
#include <atomic>
#include <iostream>
#include <thread>

using namespace byom;
namespace {
void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

Vec observation(int index) {
    Vec y(2);
    y << .17 * index - .6, .35 - .09 * index;
    return y;
}
Vec deviation(int index) {
    Vec sd(2);
    sd << .55 + .02 * index, .8 + .01 * index;
    return sd;
}
double log_normal(const Vec& x, const Vec& mean, const Mat& covariance) {
    Mat factor = covariance.llt().matrixL();
    Vec white = factor.triangularView<Eigen::Lower>().solve(x - mean);
    return -.5 * x.size() * std::log(2 * pi) -
           factor.diagonal().array().log().sum() - .5 * white.squaredNorm();
}

struct Fixture {
    Model model;
    Mat samples;
    Mat cached;
    double log_evidence;
    static constexpr int chains = 4, iterations = 1001;

    Fixture() {
        model.target_id = "bridge-exact-Gaussian";
        model.response_names = {"first", "second"};
        model.factors = {{"one", 0, 5, 2}, {"two", 1, 2, 2}, {"three", 0, 9, 2}};
        FixedBlock a;
        a.name = "pair";
        a.coefficient_names = {"intercept", "slope"};
        a.prior_mean.resize(2);
        a.prior_mean << .4, -.3;
        a.prior_covariance.resize(2, 2);
        a.prior_covariance << 1.3, .4, .4, .8;
        a.design.assign(3, Mat(2, 2));
        a.design[0] << 1., .3, -.4, 1.2;
        a.design[1] << .2, -.6, .9, .1;
        a.design[2] << -.8, .7, .3, .5;
        FixedBlock b;
        b.name = "extra";
        b.coefficient_names = {"shift"};
        b.prior_mean = Vec::Constant(1, 1.2);
        b.prior_covariance = Mat::Constant(1, 1, .7);
        b.design.assign(3, Mat(2, 1));
        b.design[0] << .7, -.5;
        b.design[1] << 1.1, .4;
        b.design[2] << 0., -.9;
        model.fixed = {a, b};
        model.linear_offset.resize(3, 2);
        model.linear_offset << .2, -.1, -.4, .6, .3, .15;
        model.compile();

        // Independent dense Gaussian algebra supplies both posterior draws and
        // evidence; no sampler or bridge density routine supplies the oracle.
        Mat design(6, 3), covariance = Mat::Zero(3, 3);
        Vec mean(3), y(6), offset(6), sd(6);
        mean << a.prior_mean, b.prior_mean;
        covariance.topLeftCorner(2, 2) = a.prior_covariance;
        covariance(2, 2) = b.prior_covariance(0, 0);
        for (int f = 0; f < 3; ++f) {
            design.block(2 * f, 0, 2, 2) = a.design[f];
            design.block(2 * f, 2, 2, 1) = b.design[f];
            y.segment(2 * f, 2) = observation(model.factors[f].data_index);
            sd.segment(2 * f, 2) = deviation(model.factors[f].data_index);
            offset.segment(2 * f, 2) = model.linear_offset.row(f).transpose();
        }
        Mat noise = sd.array().square().matrix().asDiagonal();
        log_evidence = log_normal(y, design * mean + offset,
                                 design * covariance * design.transpose() + noise);
        Mat prior_precision = covariance.inverse();
        Mat precision = prior_precision + design.transpose() * noise.inverse() * design;
        Mat posterior_covariance = precision.inverse();
        Vec posterior_mean = posterior_covariance *
            (prior_precision * mean + design.transpose() * noise.inverse() * (y - offset));
        Mat factor = posterior_covariance.llt().matrixL();
        RNG rng(745319);
        samples.resize(chains * iterations, 3);
        cached.resize(samples.rows(), model.factor_count());
        for (int i = 0; i < samples.rows(); ++i) {
            Vec x = posterior_mean + factor * normal_vector(rng, 3);
            samples.row(i) = x.transpose();
            for (int f = 0; f < model.factor_count(); ++f)
                cached(i, f) = -std::log(2 * pi) - sd.segment(2 * f, 2).array().log().sum() -
                    .5 * ((y.segment(2 * f, 2) - offset.segment(2 * f, 2) -
                            design.middleRows(2 * f, 2) * x).array() / sd.segment(2 * f, 2).array()).square().sum();
        }
    }
};

BridgeResult run(const Fixture& fixture, int cores, double shift) {
    const auto caller = std::this_thread::get_id();
    std::atomic<uint64_t> rows{0}, calls{0};
    int prepared = 0;
    auto evaluate = [&](int index, const Mat& x) {
        const Vec y = observation(index), sd = deviation(index);
        rows.fetch_add(x.rows(), std::memory_order_relaxed);
        calls.fetch_add(1, std::memory_order_relaxed);
        Vec result = Vec::Constant(x.rows(), -std::log(2 * pi) - sd.array().log().sum() + shift / 3.);
        for (int j = 0; j < 2; ++j)
            result.array() -= .5 * ((x.col(j).array() - y[j]) / sd[j]).square();
        return result;
    };
    Likelihood native;
    native.evaluate = [&](int, const Mat&) -> Vec {
        throw std::runtime_error("native bridge evaluator fell back to serial callback");
    };
    native.prepare = [&](int count) {
        require(std::this_thread::get_id() == caller, "provider prepared off the calling thread");
        prepared = count;
    };
    native.evaluate_worker = [&](int index, const Mat& x, int worker) {
        require(worker >= 0 && worker < prepared, "native bridge worker was not prepared");
        return evaluate(index, x);
    };
    Likelihood serial;
    serial.evaluate = [&](int index, const Mat& x) {
        require(std::this_thread::get_id() == caller, "caller-only likelihood ran on a worker");
        return evaluate(index, x);
    };
    BridgeOptions options;
    options.cores = cores;
    options.repetitions = 2;
    options.seed = 98321;
    BridgeResult result = warp_bridge(fixture.model, {native, serial}, fixture.samples,
                                     (fixture.cached.array() + shift / fixture.model.factor_count()).matrix(),
                                     Fixture::chains, Fixture::iterations, options);
    const uint64_t evaluations = Fixture::chains * (Fixture::iterations - Fixture::iterations / 2);
    const uint64_t expected = fixture.model.factor_count() * evaluations * (1 + 2 * options.repetitions);
    require(result.dimension == 3 && result.fitting_draws == 2000 && result.evaluation_draws == 2004,
            "odd per-chain bridge split discarded or reused draws");
    require(result.estimates.size() == 2 && result.cost.factor_rows == expected && rows == expected,
            "bridge failed to reuse cached/original and reflected posterior likelihoods");
    require(result.cost.observation_rows == 2 * expected && result.cost.physical_callbacks == calls &&
                result.cost.logical_factor_calls == calls && result.cost.same_factor_grouped_rows == expected &&
                result.cost.mean_batch() > 1.,
            "bridge likelihood accounting differs from actual callbacks");
    for (const auto& estimate : result.estimates) {
        require(estimate.converged && std::isfinite(estimate.mcse) && estimate.mcse < .05 &&
                    std::abs(estimate.logml - fixture.log_evidence - shift) < .025,
                "Warp-III evidence differs from exact Gaussian integral");
        require(estimate.posterior_ess > 100 && estimate.proposal_ess > 100 && estimate.overlap > .5,
                "matched Gaussian bridge has implausible overlap diagnostics");
    }
    return result;
}

void unusable_density(const Fixture& fixture) {
    for (double invalid : {neg_inf, std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
        Likelihood provider;
        provider.evaluate = [invalid](int, const Mat& x) {
            return Vec::Constant(x.rows(), invalid).eval();
        };
        bool rejected = false;
        try {
            auto result = warp_bridge(fixture.model, {provider, provider}, fixture.samples,
                                      fixture.cached, Fixture::chains, Fixture::iterations, {});
            rejected = !result.estimates.front().converged &&
                       !std::isfinite(result.estimates.front().logml);
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        require(rejected, "zero or invalid likelihood density was reported as a converged bridge");
    }
    uint64_t rows = 0;
    const uint64_t phase_rows = Fixture::chains * (Fixture::iterations - Fixture::iterations / 2) *
                                fixture.model.factor_count();
    Likelihood mixed;
    mixed.evaluate = [&](int, const Mat& x) {
        rows += x.rows();
        return Vec::Constant(x.rows(), rows <= 2 * phase_rows ? neg_inf :
                             std::numeric_limits<double>::quiet_NaN()).eval();
    };
    bool rejected = false;
    try {
        warp_bridge(fixture.model, {mixed, mixed}, fixture.samples, fixture.cached,
                    Fixture::chains, Fixture::iterations, {});
    } catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "zero density at one endpoint masked an invalid reflected density");
}

void transports() {
    constexpr int chains = 2, iterations = 129;
    for (bool crossed : {false, true}) {
        Model model;
        model.response_names = {"a", "b"};
        model.factors = {{"aa", 0, 0, 1}, {"ab", 0, 1, 1},
                         {"ba", 0, 2, 1}, {"bb", 0, 3, 1}};
        FixedBlock fixed;
        fixed.name = "mean";
        fixed.coefficient_names = {"a", "b", "unused"};
        fixed.prior_mean = Vec::Zero(3);
        fixed.prior_covariance = Mat::Identity(3, 3);
        fixed.design.assign(4, Mat::Identity(2, 3));
        model.fixed = {fixed};
        RandomTerm participant;
        participant.name = "participant";
        participant.coefficient_names = model.response_names;
        participant.level_names = {"one", "two"};
        participant.membership.resize(4);
        participant.membership << 0, 0, 1, 1;
        participant.design.assign(4, Mat::Identity(2, 2));
        participant.covariance.scale = Vec::Ones(2);
        model.terms = {participant};
        if (crossed) {
            RandomTerm item;
            item.name = "item";
            item.coefficient_names = {"shift"};
            item.level_names = {"one", "two"};
            item.membership.resize(4);
            item.membership << 0, 1, 0, 1;
            item.design.assign(4, Mat::Ones(2, 1));
            item.covariance.scale = Vec::Ones(1);
            model.terms.push_back(item);
        }
        model.compile();
        const int q = model.fixed_dimension + model.effect_dimension;
        RNG rng(48124);
        Mat samples(chains * iterations, q + 3);
        for (int row = 0; row < samples.rows(); ++row)
            samples.row(row) = normal_vector(rng, samples.cols()).transpose();
        bridge_detail::PredictorBasis basis(model);
        Mat encoded = samples;
        basis.transform(encoded, true, 8);
        Mat decoded = encoded;
        basis.transform(decoded, false, 1);
        require((decoded - samples).cwiseAbs().maxCoeff() < 1e-11,
                "predictor basis lost a crossed or unused coefficient direction");
        Mat jacobian(q, q);
        constexpr double step = 1e-5;
        for (int j = 0; j < q; ++j) {
            Mat plus = encoded.topRows(1), minus = plus;
            plus(0, j) += step; minus(0, j) -= step;
            basis.transform(plus, false, 1); basis.transform(minus, false, 1);
            jacobian.col(j) = (plus.row(0).head(q) - minus.row(0).head(q)).transpose() / (2 * step);
        }
        require(std::abs(std::log(std::abs(jacobian.determinant())) - basis.inverse_jacobian()) < 1e-8,
                "predictor basis inverse Jacobian disagrees with finite differences");

        int dimension = q;
        for (const auto& term : model.terms) dimension += term.dimension();
        Mat joint = samples.leftCols(dimension), changed = joint;
        for (int c = 0; c < chains; ++c)
            changed.middleRows(c * iterations + iterations / 2, iterations - iterations / 2).array() += 100;
        bridge_detail::PredictorTransport conditional(model, basis, joint, chains, iterations, 8),
                                          frozen(model, basis, changed, chains, iterations, 1);
        Mat whitened = joint.topRows(5), same_null = whitened; Vec forward, reverse;
        conditional.transform(whitened, true, 8, &forward);
        frozen.transform(same_null, true, 1);
        require((whitened.array() == same_null.array()).all(), "held-out draws leaked into the nullspace metric");
        Mat roundtrip = whitened;
        conditional.transform(roundtrip, false, 1, &reverse);
        require((roundtrip - joint.topRows(5)).cwiseAbs().maxCoeff() < 1e-10 &&
                    (forward - reverse).cwiseAbs().maxCoeff() < 1e-10,
                "conditional nullspace transport or Jacobian failed to invert");
        Mat derivative(dimension, dimension);
        for (int j = 0; j < dimension; ++j) {
            Mat plus = whitened.topRows(1), minus = plus;
            plus(0, j) += step; minus(0, j) -= step;
            conditional.transform(plus, false, 1); conditional.transform(minus, false, 1);
            derivative.col(j) = (plus.row(0) - minus.row(0)).transpose() / (2 * step);
        }
        require(std::abs(std::log(std::abs(derivative.determinant())) - forward[0]) < 1e-7,
                "full nullspace inverse Jacobian disagrees with finite differences");
        Mat hidden = whitened.topRows(1); Vec hidden_jacobian;
        hidden.middleCols(basis.predictor_dimension(), basis.nullity()).array() += 5;
        conditional.transform(hidden, false, 1, &hidden_jacobian);
        require(std::abs(hidden_jacobian[0] - forward[0]) < 1e-12,
                "nullspace metric depends on the hidden coordinate being whitened");

        // A curved conditional in actual predictor coordinates. Altering held-out
        // rows must not alter the fitted map or its automatic polynomial choice.
        encoded.col(0).array() += 2 * encoded.col(1).array().square();
        Mat altered = encoded;
        for (int c = 0; c < chains; ++c)
            altered.middleRows(c * iterations + iterations / 2, iterations - iterations / 2).array() += 100;
        bridge_detail::TriangularShear shear(encoded, basis, chains, iterations, 8),
                                      unchanged(altered, basis, chains, iterations, 1);
        Mat curved = encoded.topRows(5), same = curved;
        shear.transform(curved, true, 8); unchanged.transform(same, true, 1);
        require((curved.array() == same.array()).all(), "held-out rows leaked into the curvature map");
        Mat restored = curved;
        shear.transform(restored, false, 1);
        require((restored - encoded.topRows(5)).cwiseAbs().maxCoeff() < 1e-10,
                "triangular curvature map failed to invert");
        for (int j = 0; j < q; ++j) {
            Mat plus = curved.topRows(1), minus = plus;
            plus(0, j) += step; minus(0, j) -= step;
            shear.transform(plus, false, 1); shear.transform(minus, false, 1);
            jacobian.col(j) = (plus.row(0).head(q) - minus.row(0).head(q)).transpose() / (2 * step);
        }
        require(std::abs(jacobian.determinant() - 1.) < 1e-8,
                "triangular curvature map does not have its declared unit Jacobian");
    }
    RNG rng(5321);
    Mat skew(chains * iterations, 3);
    for (int row = 0; row < skew.rows(); ++row) {
        Vec z = normal_vector(rng, 3);
        skew.row(row) << z[0], std::exp(z[1]), -std::exp(z[2]);
    }
    Mat altered = skew;
    for (int c = 0; c < chains; ++c)
        altered.middleRows(c * iterations + iterations / 2, iterations - iterations / 2).array() += 100;
    bridge_detail::PowerWarp power(skew, chains, iterations, 8), unchanged(altered, chains, iterations, 1);
    Mat white = skew.topRows(5), same = white;
    Vec forward_jacobian, inverse_jacobian;
    power.transform(white, true, 8, &forward_jacobian);
    unchanged.transform(same, true, 1);
    require((white.array() == same.array()).all(), "held-out draws leaked into the power warp");
    Mat restored = white;
    power.transform(restored, false, 1, &inverse_jacobian);
    require((restored - skew.topRows(5)).cwiseAbs().maxCoeff() < 1e-10 &&
            (forward_jacobian - inverse_jacobian).cwiseAbs().maxCoeff() < 1e-10,
            "power warp or its inverse Jacobian failed its roundtrip");
    Vec numerical_jacobian = Vec::Zero(white.rows());
    constexpr double step = 1e-5;
    for (int column = 0; column < white.cols(); ++column) {
        Mat plus = white, minus = white;
        plus.col(column).array() += step;
        minus.col(column).array() -= step;
        power.transform(plus, false, 8);
        power.transform(minus, false, 1);
        numerical_jacobian.array() += ((plus.col(column) - minus.col(column)).array() / (2 * step)).log();
    }
    require((numerical_jacobian - inverse_jacobian).cwiseAbs().maxCoeff() < 1e-7,
            "power warp inverse Jacobian disagrees with finite differences");
}
} // namespace

int main() {
    transports();
    Fixture fixture;
    BridgeResult serial = run(fixture, 1, -fixture.log_evidence);
    BridgeResult parallel = run(fixture, 8, -fixture.log_evidence);
    BridgeResult shifted = run(fixture, 8, 1200. - fixture.log_evidence);
    for (int i = 0; i < 2; ++i) {
        const auto& a = serial.estimates[i];
        const auto& b = parallel.estimates[i];
        require(a.logml == b.logml && a.mcse == b.mcse && a.overlap == b.overlap &&
                    a.posterior_ess == b.posterior_ess && a.proposal_ess == b.proposal_ess,
                "worker scheduling changed the seeded bridge estimate");
        require(std::abs(shifted.estimates[i].logml - a.logml - 1200.) < 1e-8,
                "bridge lost a likelihood constant or overflowed outside probability scale");
    }
    unusable_density(fixture);
    std::cout << "Warp-III analytic Gaussian evidence, odd chain splits, density constants, "
                 "predictor/curvature transports, mixed callback scheduling and likelihood accounting passed\n";
    return 0;
}
