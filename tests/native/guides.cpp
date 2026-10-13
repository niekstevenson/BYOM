#include <byom/guides.hpp>
#include <byom/kernels.hpp>
#include <iostream>

using namespace byom;

void require(bool condition) {
  if (!condition)
    throw std::runtime_error("native numerical fixture mismatch");
}

int main() {
  // Deterministic cross-language fixtures from the existing Python sampler.
  // Different native RNGs cannot produce draw-for-draw MCMC parity.
  std::vector<RewardObservation> observations;
  for (int t = 1; t <= 48; ++t) {
    std::vector<int> methods{(t / 2) % 3, t % 3};
    Vec rewards(2);
    rewards << (methods[0] + 1) * .6 * std::sin(t * .7) - methods[0],
        (methods[1] + .2) * std::cos(t * .4) + methods[1] * .3;
    observations.push_back({double(t), methods, rewards});
  }
  auto uncertainty = dynamic_uncertainty(observations, 2, 3, 49);
  Mat expected_location(2, 3), expected_scale(2, 3);
  expected_location << -.0136318917063961, -.9020901582218342, -1.8171812530400377,
      .00275651491702699, .3231482679448222, .6394980114201017;
  expected_scale << .11391226982791176, .21297098911485102, .3099907778895362, .04208266117921845,
      .21589309798344083, .39308912129221873;
  require((uncertainty.location - expected_location).cwiseAbs().maxCoeff() < 1e-12);
  require((uncertainty.scale - expected_scale).cwiseAbs().maxCoeff() < 2e-7);
  require(std::abs(uncertainty.prior.degrees - .9686797723901297) < 2e-5);
  require(uncertainty.drift == 0);

  Mat rows(12, 2), reference(2, 2);
  for (int t = 0; t < 12; ++t)
    rows.row(t) << std::sin(.7 * t) + .1 * t, std::cos(.4 * t) - .04 * t;
  reference << 2, .3, .3, 1;
  StudentReference student = fit_robust_student(rows, reference);
  Vec expected_mean(2);
  expected_mean << .658756537395256, -.40578079046304266;
  Mat expected_covariance(2, 2);
  expected_covariance << .4754052669561255, .09361263920799678, .09361263920799678,
      .6377135779281315;
  require((student.mean - expected_mean).norm() < 1e-12);
  require((student.scale_chol * student.scale_chol.transpose() - expected_covariance).norm() <
          1e-12);
  require(std::abs(student.logpdf(rows.row(0).transpose()) + 3.5531258596531003) < 1e-12);

  // If target equals the held reference, every GESS bracket accepts its first
  // proposal, and the paid endpoints must be returned without rescoring.
  std::vector<RNG> rngs{RNG(31), RNG(32)};
  Mat current = rows.topRows(2);
  Vec cached(2);
  for (int c = 0; c < 2; ++c)
    cached[c] = student.logpdf(current.row(c).transpose());
  int callbacks = 0, paid_rows = 0;
  auto result = gess_update(current, cached, rngs, {student, student},
                            [&](const Mat &proposed, const std::vector<int> &) {
                              ++callbacks;
                              paid_rows += proposed.rows();
                              Vec values(proposed.rows());
                              for (int c = 0; c < proposed.rows(); ++c)
                                values[c] = student.logpdf(proposed.row(c).transpose());
                              return values;
                            });
  require(callbacks == 1 && paid_rows == 2 && result.steps[0] == 1 && result.steps[1] == 1);

  Model quadratic_model;
  quadratic_model.response_names = {"a", "b"};
  quadratic_model.factors = {{"one", 0, 0, 1}, {"two", 0, 1, 1}};
  Mat curvature(2, 2);
  curvature << 2, .3, .3, 1;
  Vec optimum(2);
  optimum << .4, -.7;
  auto log_likelihood = [&](int, const Mat &values) {
    Vec out(values.rows());
    for (int i = 0; i < values.rows(); ++i) {
      Vec delta = values.row(i).transpose() - optimum;
      out[i] = -.5 * delta.dot(curvature * delta);
    }
    return out;
  };
  Scorer scorer(quadratic_model, {{log_likelihood, {}}});
  State fit_state;
  fit_state.fixed.resize(2, 0);
  fit_state.predictors = {rows.topRows(2), rows.middleRows(2, 2)};
  fit_state.loglik.resize(2, 2);
  for (int f = 0; f < 2; ++f)
    fit_state.loglik.col(f) = log_likelihood(f, fit_state.predictors[f]);
  Guide fitted = fit_quadratic(scorer, fit_state, 2);
  require(scorer.cost.factor_rows == 32 && scorer.cost.logical_factor_calls == 2);
  for (const auto &chart : fitted.components)
    for (int f = 0; f < 2; ++f) {
      require((chart.precisions[f] - curvature).norm() < 1e-10);
      require((chart.gradients[f] + curvature * (chart.anchors[f] - optimum)).norm() < 1e-10);
    }

  // Curvature projection must preserve slopes in negative and flat directions.
  {
    Model model;
    model.response_names = {"a", "b", "c"};
    model.factors = {{"one", 0, 0, 1}};
    Mat raw = Mat::Zero(3, 3), projected = Mat::Zero(3, 3);
    raw(0, 1) = raw(1, 0) = 2;
    projected.topLeftCorner(2, 2).setOnes();
    Vec slope(3);
    slope << 1, 2, 3;
    Scorer scorer(model, {{[&](int, const Mat &values) {
      Vec logs(values.rows());
      for (int i = 0; i < values.rows(); ++i) {
        Vec x = values.row(i).transpose();
        logs[i] = slope.dot(x) - .5 * x.dot(raw * x);
      }
      return logs;
    }, {}}});
    State state;
    state.fixed.resize(1, 0);
    state.predictors = {Mat::Zero(1, 3)};
    state.loglik = Mat::Zero(1, 1);
    const Guide fit = fit_quadratic(scorer, state, 1);
    const auto &chart = fit.first_chart();
    require((chart.gradients[0] - slope).norm() < 1e-12);
    require((chart.precisions[0] - projected).norm() < 1e-10);
    Vec current(3), other(3), prior_mean(3);
    current << .2, -.1, .3;
    other << -.4, .2, .1;
    prior_mean << .1, .3, -.2;
    Mat prior = Vec::LinSpaced(3, 2., 4.).asDiagonal(), eta(1, 3);
    eta.row(0) = (current + other).transpose();
    const auto reference = chart.conditional(current, prior, prior_mean,
                                             {Mat::Identity(3, 3)}, {0}, eta);
    const Mat precision = prior + projected;
    const Vec expected = precision.llt().solve(prior * prior_mean + slope - projected * other);
    require((reference.precision_chol.diagonal().array() > 0).all());
    require((reference.precision_chol * reference.precision_chol.transpose() - precision).norm() < 1e-10);
    require((reference.mean - expected).norm() < 1e-10);
  }
  // Integrating a linear guide over N(0, tau^2) adds tau^2 * slope^2 / 2.
  for (double log_scale : {-2., 0., 2.}) {
    const Vec packed = Vec::Constant(1, log_scale), scale = Vec::Ones(1);
    const Mat zero = Mat::Zero(1, 1), slope = Mat::Constant(1, 1, 3.);
    const auto tilted = collapsed_value_gradient(packed, slope, {zero}, scale, 2.);
    const auto flat = collapsed_value_gradient(packed, zero, {zero}, scale, 2.);
    const double increase = 9. * std::exp(2 * log_scale);
    require(std::abs(tilted.first - flat.first - .5 * increase) < 1e-10);
    require(std::abs(tilted.second[0] - flat.second[0] - increase) < 1e-10);
  }

  // A shadow fit cannot select itself using its training window. Later paid
  // endpoints can promote it, with no new black-box evaluations.
  Guide initial{{QuadraticGuide{{Vec::Zero(2)}, {Vec::Zero(2)}, {Mat::Zero(2, 2)}}}};
  GuideController guidance(initial, 51);
  for (int window = 0; window < 2; ++window) {
    Mat left(40, 2), right(40, 2);
    for (int i = 0; i < 40; ++i) {
      const double t = i + window * 50;
      left.row(i) << std::sin(t * .7), std::cos(t * .4);
      right.row(i) << .1 * t + std::cos(t * .9), std::sin(t * .3) - .04 * t;
    }
    guidance.observe(0, left, right, log_likelihood(0, left), log_likelihood(0, right));
    guidance.update(window + 1, "warmup");
    require(guidance.history[0].accepted == window);
  }
  require((guidance.guide.first_chart().precisions[0] - curvature).norm() < 1e-10);
  require(guidance.history[0].prospective_rows == 40);
  require(scorer.cost.factor_rows == 32);

  Model model;
  model.response_names = {"a", "b"};
  RandomTerm term;
  term.name = "participant";
  term.level_names = {"one"};
  term.coefficient_names = {"a", "b"};
  term.design = {Mat::Identity(2, 2)};
  term.level_factors = {{0}};
  model.terms = {term};
  LocalController original(model, 2, 83), duplicated(model, 4, 83);
  State a, b;
  a.predictors = {Mat(2, 2)};
  b.predictors = {Mat(4, 2)};
  for (int window = 0; window < 3; ++window) {
    const int steps = original.window;
    for (int t = 0; t < steps; ++t) {
      for (int c = 0; c < 2; ++c)
        for (int j = 0; j < 2; ++j)
          a.predictors[0](c, j) =
              std::sin((t + window * 100) * (.13 + .07 * j) + c) + .2 * std::cos(.2 * t - c * j);
      b.predictors[0].row(0) = b.predictors[0].row(1) = a.predictors[0].row(0);
      b.predictors[0].row(2) = b.predictors[0].row(3) = a.predictors[0].row(1);
      original.observe_level(0, 0, original.terms[0].methods[0], 2);
      duplicated.observe_level(0, 0, duplicated.terms[0].methods[0], 4);
      original.observe_sweep(model, a, 2);
      duplicated.observe_sweep(model, b, 4);
    }
    original.update();
    duplicated.update();
    const auto &left = original.terms[0];
    const auto &right = duplicated.terms[0];
    require(std::abs(left.reward_observations.back().rewards[0] -
                     right.reward_observations.back().rewards[0]) < 1e-12);
    require((left.visits - right.visits).norm() == 0);
    require((left.uncertainty - right.uncertainty).norm() < 1e-12);
    require(left.visits.sum() == window + 1);
  }
  std::cout << "Student reference, GESS endpoint, and shared-window controller checks passed\n";
}
