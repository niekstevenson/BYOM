#include <byom/coefficient_model.hpp>
#include <byom/kernels.hpp>
#include <byom/parameters.hpp>
#include <iostream>

using namespace byom;
static void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
// The age interaction is visible only after applying each subject's design.
// The shared trial covariate stays fixed, but its prior correlation matters.
static void check_centering() {
    Model m;
    m.response_names = {"base", "slope", "shared", "interaction"};
    FixedBlock b;
    b.name = "mean";
    b.coefficient_names = {"base", "slope", "shared"};
    b.prior_mean = (Vec(3) << .4, -.1, .2).finished();
    b.prior_covariance = (Mat(3,3) << 1,.3,.5, .3,1,-.2, .5,-.2,1).finished();
    b.design.assign(5, Mat::Identity(4,3));
    FixedBlock a;
    a.name = "age";
    a.coefficient_names = {"interaction"};
    a.prior_mean = Vec::Constant(1,.3);
    a.prior_covariance = Mat::Constant(1,1,.6);
    a.design.assign(5, Mat::Identity(4,4).rightCols(1));
    m.fixed = {b,a};
    RandomTerm t;
    t.name = "subjects";
    t.coefficient_names = {"base","slope"};
    t.membership = IVec::LinSpaced(5,0,4);
    t.covariance.scale = Vec::Ones(2);
    t.design.assign(5, Mat::Identity(4,2));
    std::vector<MappingPlan> plans(5);
    std::vector<const MappingPlan*> bound;
    Mat X(4,4);
    X << 1,-1,1,0, 1,1,1,0, 1,-1,-1,0, 1,1,-1,0;
    for (int i = 0; i < 5; ++i) {
        t.level_names.push_back(std::to_string(i));
        m.factors.push_back({t.level_names.back(),0,i,4});
        X.col(3) = (i-2) * X.col(1);
        plans[i] = coefficient_mapping(m.response_names, {{"mu",m.response_names,X}}, {{Link::Exp}});
        plans[i].compile();
        bound.push_back(&plans[i]);
    }
    m.terms = {t};
    m.compile();
    check(m.centering.size() == 1 && m.centering[0].columns == std::vector<int>({0,1}),
          "unmapped provider assumed a trial design");
    m.compile(bound);
    check(m.associations.empty() && m.centering.size() == 1 &&
          m.centering[0].columns == std::vector<int>({0,1,3}), "incorrect centering or transport eligibility");

    // Recover the affine draw's exact mean and covariance from four independent
    // normal inputs and compare to the Gaussian precision formula.
    State s;
    const Mat sigma = (Mat(2,2) << .8,.3,.3,.5).finished();
    s.covariance_coordinates = pack_covariance(cholesky(sigma)).transpose().replicate(4,1);
    s.fixed = (Mat(1,4) << .2,-.4,1.3,-.25).finished().replicate(4,1);
    s.effects = Vec::LinSpaced(10,-.3,.6).transpose().replicate(4,1);
    s.predictors = m.predictors(s.fixed,s.effects);
    const auto initial = s.predictors;
    Mat Q = Mat::Zero(3,3);
    Vec h(3);
    const Mat P = b.prior_covariance.inverse();
    Q.topLeftCorner(2,2) = P.topLeftCorner(2,2);
    h.head(2) = P.topRows(2) * (b.prior_mean - s.fixed.row(0).head(3).transpose());
    Q(2,2) = 1/.6;
    h[2] = (.3 - s.fixed(0,3))/.6;
    for (int i = 0; i < 5; ++i) {
        Mat H = Mat::Identity(2,3);
        H(1,2) = i-2;
        Q += H.transpose()*sigma.inverse()*H;
        h += H.transpose()*sigma.inverse()*s.effects.row(0).segment(2*i,2).transpose();
    }
    auto rngs = make_rngs(421,4);
    Mat input = Mat::Ones(4,4);
    for (int i = 0; i < 4; ++i) {
        auto rng = rngs[i];
        std::normal_distribution<double> normal;
        for (int j = 1; j < 4; ++j) input(i,j) = normal(rng);
    }
    Mat delta = -s.fixed(Eigen::all,m.centering[0].columns);
    centered_updates(m,s,rngs,2);
    delta += s.fixed(Eigen::all,m.centering[0].columns);
    const Mat draw = input.colPivHouseholderQr().solve(delta);
    check((draw.row(0).transpose() - Q.inverse()*h).norm() < 1e-12 &&
          (draw.bottomRows(3).transpose()*draw.bottomRows(3) - Q.inverse()).norm() < 1e-12,
          "incorrect joint Gaussian conditional");
    gibbs_sweeps(m,s,rngs,4,false,2);
    auto rebuilt = m.predictors(s.fixed,s.effects);
    for (int i = 0; i < 5; ++i) {
        check((s.predictors[i]-rebuilt[i]).norm() < 1e-12 && s.fixed.col(2).isConstant(1.3,0),
              "centering changed a held coefficient or left stale predictors");
        for (int c = 0; c < 4; ++c)
            check((plans[i].evaluate(initial[i].row(c).transpose()) -
                   plans[i].evaluate(rebuilt[i].row(c).transpose())).norm() < 1e-12,
                  "centering changed a mapped parameter");
    }
    std::vector<LinkTransform> pre(4);
    pre[3].link = Link::Exp;
    plans.back() = coefficient_mapping(m.response_names, {{"mu",m.response_names,X}}, {}, pre);
    plans.back().compile();
    m.compile(bound);
    check(m.centering[0].columns == std::vector<int>({0,1}), "nonlinear premap lost its input");
}

int main() {
    check_centering();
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
    auto query = DrawQuery(report, DrawSelection::Combined, DrawScale::Natural,
                           summary_plan(report, std::nullopt, DrawSelection::Combined));
    auto individual = query.evaluate(beta, effects)[0];
    auto plan = coefficient_mapping({"intercept", "slope", "log_zero"}, designs,
                                    {{Link::Exp}, {Link::Exp}});
    plan.compile();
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
    std::cout << "coefficient construction, mapping and population reporting passed\n";
}
