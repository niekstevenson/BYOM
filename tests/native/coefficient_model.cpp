#include <byom/coefficient_model.hpp>
#include <byom/kernels.hpp>
#include <byom/parameters.hpp>
#include <iostream>

using namespace byom;
static void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
int main() {
    DataFrame data;
    data.rows = 4;
    DataColumn group, condition;
    group.categorical = true;
    group.values = {"b", "a", "b", "a"};
    condition.numeric.resize(4);
    condition.numeric << 0, 0, 1, 1;
    data.columns = {{"participant", group}, {"condition", condition}};
    Mat d(4, 2);
    d << 1, 0, 1, 0, 1, 1, 1, 1;
    std::vector<ParameterDesign> designs{{"location", {"intercept", "slope"}, d},
                                         {"zero", {"log_zero"}, Mat::Ones(4, 1)}};
    CoefficientConstants constants{{"log_zero"}, Vec::Constant(1, neg_inf)};
    CoefficientPrior prior;
    prior.mean.resize(2);
    prior.mean << 2, 1;
    prior.mean_names = {"slope", "intercept"};
    prior.covariance.resize(2, 2);
    prior.covariance << .4, .1, .1, .9;
    prior.covariance_names = {"slope", "intercept"};
    auto compiled = compile_coefficient_model(designs, data, "participant", {}, prior, constants);
    auto &sample = compiled.sampling;
    auto &report = compiled.reporting;
    report.parameter_links = {{Link::Exp}, {Link::Exp}};
    check(sample.factor_count() == 2 &&
              sample.response_names == std::vector<std::string>({"intercept", "slope"}),
          "constants leaked into sampler coordinates");
    check(sample.terms[0].level_names == std::vector<std::string>({"b", "a"}) &&
              sample.factors[0].observations == 2 && sample.factors[1].observations == 2,
          "factor ownership or observation counts changed");
    check(sample.fixed[0].prior_mean[0] == 1 && sample.fixed[0].prior_mean[1] == 2 &&
              sample.fixed[0].prior_covariance(0, 0) == .9 &&
              sample.fixed[0].prior_covariance(0, 1) == .1,
          "named joint Gaussian prior was misaligned");
    Vec beta(2), effects(4);
    beta << .2, -.1;
    effects << .3, .4, -.2, .1;
    auto alpha = sample.predictors(beta.transpose(), effects.transpose());
    auto query = DrawQuery(report, DrawSelection::Individual, DrawScale::Natural,
                           summary_plan(report, std::nullopt, DrawSelection::Individual));
    auto individual = query.evaluate(beta, effects)[0];
    auto plan = coefficient_mapping({"intercept", "slope", "log_zero"}, designs,
                                    {{Link::Exp}, {Link::Exp}});
    for (int g = 0; g < 2; ++g) {
        Vec values(3);
        values << alpha[g](0, 0), alpha[g](0, 1), neg_inf;
        auto mapped = plan.evaluate(values);
        for (int r = g; r < 4; r += 2)
            check((mapped.row(r) - individual.row(r)).norm() < 1e-14,
                  "likelihood mapping and reporting used different coordinates");
    }
    Mat sigma(2, 2);
    sigma << .25, .03, .03, .04;
    auto covariance = pack_covariance(cholesky(sigma));
    auto mean = DrawQuery(report, DrawSelection::Mean, DrawScale::Natural,
                          summary_plan(report, std::nullopt, DrawSelection::Mean))
                    .evaluate(beta, covariance)[0];
    auto variance = DrawQuery(report, DrawSelection::Variance, DrawScale::Natural,
                              summary_plan(report, std::nullopt, DrawSelection::Variance))
                        .evaluate(beta, covariance)[0];
    check(mean.rows() == 2 && mean.col(1).isZero(0) && variance.col(1).isZero(0),
          "structural log-zero constants did not retain zero moments");
    check(std::abs(mean(1, 0) - std::exp(.1 + .35 / 2)) < 1e-13,
          "observation design was not integrated over coefficient covariance");

    MeanDesign intercept{"intercept", {"a", "b"}, {"intercept", "intercept_group"}, Mat(2, 2)};
    intercept.values << 1, 1, 1, 0;
    auto grouped =
        compile_coefficient_model(designs, data, "participant", {intercept}, {}, constants,
                                  {{"first", {"intercept"}}, {"second", {"slope"}}});
    Vec group_beta(3);
    group_beta << .2, .5, -.1;
    auto group_alpha = grouped.sampling.predictors(group_beta.transpose(), Mat::Zero(1, 4));
    check(group_alpha[0](0, 0) == .2 && group_alpha[1](0, 0) == .7 &&
              grouped.reporting.fixed_dimension == 3 && grouped.reporting.terms.size() == 2,
          "named group means or covariance blocks were misaligned");
    auto composite = designs;
    composite.push_back({"twice", {"location"}, Mat::Constant(4, 1, 2), true});
    auto composed_plan = coefficient_mapping({"intercept", "slope", "log_zero"}, composite, {});
    Vec values(3);
    values << .2, -.1, neg_inf;
    auto composed = composed_plan.evaluate(values);
    check((composed.col(2) - 2 * d * values.head(2)).norm() < 1e-14,
          "native mapping did not compose linear parameter designs");
    std::cout << "coefficient construction, mapping and population reporting passed\n";
}
