#include <byom/design.hpp>
#include <byom/kernels.hpp>
#include <byom/parameters.hpp>
#include <iostream>

using namespace byom;

static void check(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}
static void close(double actual, double expected) {
    check(std::isfinite(actual) &&
              std::abs(actual - expected) <= 2e-12 * std::max(1., std::abs(expected)),
          "parameter summary differs from analytic reference");
}

static Model fixture(int people = 2, bool distinct_last = false, bool missing_last = false,
                     bool unequal = false) {
    DataFrame data;
    DataColumn person, item, a, b;
    person.categorical = item.categorical = true;
    std::vector<double> av, bv;
    std::vector<Factor> factors;
    for (int p = 0; p < people; ++p)
        for (int x = 0; x < 2; ++x)
            for (int y = 0; y < 2; ++y) {
                if (missing_last && p == people - 1 && x == 1 && y == 1)
                    continue;
                int repeats = unequal && p == 0 && x == 0 && y == 0 ? 3 : 1;
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    person.values.push_back("p" + std::to_string(p));
                    item.values.push_back(
                        "i" + std::to_string(y + (distinct_last && p == people - 1 ? 2 * x : 0)));
                    av.push_back(x);
                    bv.push_back(y);
                    int row = factors.size();
                    factors.push_back({"row" + std::to_string(row), 0, row, 1});
                }
            }
    data.rows = factors.size();
    a.numeric = Eigen::Map<Vec>(av.data(), av.size());
    b.numeric = Eigen::Map<Vec>(bv.data(), bv.size());
    data.columns = {{"participant", person}, {"item", item}, {"A", a}, {"B", b}};
    auto model =
        compile_formula({{"eta", "~ A + B + (1 + A | participant) + (1 | item)"}}, data, factors);
    model.parameter_links = {{Link::Exp, .1, 2}};
    return model;
}
static Vec coefficients(const Model &model) {
    Vec beta(model.fixed_dimension);
    for (const auto &block : model.fixed)
        for (int j = 0; j < block.dimension(); ++j) {
            const auto &name = block.coefficient_names[j];
            beta[block.offset + j] = name == "(Intercept)" ? .3 : name == "A" ? .4 : -.2;
        }
    return beta;
}
static Vec covariance(const Model &model) {
    Vec packed(model.covariance_dimension);
    for (const auto &term : model.terms) {
        if (term.dimension() == 2) {
            Mat sigma(2, 2);
            sigma << .25, .03, .03, .04;
            packed.segment(term.covariance_offset, 3) = pack_covariance(cholesky(sigma));
        } else
            packed[term.covariance_offset] = std::log(.4);
    }
    return packed;
}
static std::vector<Mat> population(const Model &model, DrawSelection selection, DrawScale scale,
                                   const std::optional<std::string> &formula) {
    return DrawQuery(model, selection, scale, summary_plan(model, formula, selection))
        .evaluate(coefficients(model), covariance(model));
}

int main() {
    const Model model = fixture();
    auto mean = population(model, DrawSelection::Mean, DrawScale::Linear, "A")[0];
    auto cross =
        population(model, DrawSelection::Covariance, DrawScale::Linear, "A | participant")[0];
    close(mean(0, 0), .2);
    close(mean(1, 0), .6);
    close(cross(0, 0), .25);
    close(cross(1, 1), .35);
    close(cross(0, 1), .28);
    auto correlation =
        population(model, DrawSelection::Correlation, DrawScale::Linear, "A | participant")[0];
    close(correlation(0, 1), .28 / std::sqrt(.25 * .35));
    auto all_groups = population(model, DrawSelection::Covariance, DrawScale::Linear, "A");
    check(all_groups.size() == 2 && (all_groups[0] - cross).norm() == 0,
          "default covariance differs from its selected participant output");
    check((all_groups[1].array() - .16).abs().maxCoeff() < 1e-13,
          "item variance depended on the number of averaged items");
    const auto whole =
        population(model, DrawSelection::Covariance, DrawScale::Linear, std::nullopt);
    check(whole.size() == 2 && whole[0].rows() == 4,
          "population output retained observed participant rows");
    close(whole[0](0, 1), .25);
    close(whole[0](0, 2), .28);
    close(whole[1](0, 3), .16);

    // Independent four-cell lognormal reference: transform before averaging B.
    Vec mu(4), row_variance(4);
    Mat focal(4, 4), natural(4, 4), item_natural(4, 4);
    for (int r = 0; r < 4; ++r) {
        int a = r / 2;
        mu[r] = .3 + .4 * a - .2 * (r % 2);
        row_variance[r] = .25 + .06 * a + .04 * a * a + .16;
        for (int s = 0; s < 4; ++s)
            focal(r, s) = .25 + .03 * (a + s / 2) + .04 * a * (s / 2);
    }
    for (int r = 0; r < 4; ++r)
        for (int s = 0; s < 4; ++s) {
            double marginal_second =
                4 * std::exp(mu[r] + mu[s] + (row_variance[r] + row_variance[s]) / 2);
            natural(r, s) = marginal_second * std::expm1(focal(r, s));
            item_natural(r, s) = marginal_second * std::expm1(.16);
        }
    auto linked_mean = population(model, DrawSelection::Mean, DrawScale::Natural, "A")[0];
    auto linked_covariance =
        population(model, DrawSelection::Covariance, DrawScale::Natural, "A | participant")[0];
    auto linked_item =
        population(model, DrawSelection::Covariance, DrawScale::Natural, "A | item")[0];
    for (int a = 0; a < 2; ++a) {
        close(linked_mean(a, 0), .1 + std::exp(mu[2 * a] + row_variance[2 * a] / 2) +
                                     std::exp(mu[2 * a + 1] + row_variance[2 * a + 1] / 2));
        for (int b = 0; b < 2; ++b) {
            close(linked_covariance(a, b), natural.block(2 * a, 2 * b, 2, 2).sum() / 4);
            close(linked_item(a, b), item_natural.block(2 * a, 2 * b, 2, 2).sum() / 4);
        }
    }
    check(std::abs(linked_mean(0, 0) - (.1 + 2 * std::exp(mean(0, 0) + row_variance[0] / 2))) > .01,
          "link was applied after condition averaging");

    // Means pool heterogeneous participant designs after integrating every
    // effect; they must not keep only one representative participant profile.
    Model heterogeneous = model;
    for (int r = 4; r < 8; ++r) {
        heterogeneous.terms[0].design[r] *= 2;
        for (auto &block : heterogeneous.fixed)
            for (int j = 0; j < block.dimension(); ++j)
                if (block.coefficient_names[j] == "(Intercept)")
                    block.design[r](0, j) += 1;
    }
    check(summary_plan(heterogeneous, "A", DrawSelection::Mean).profiles.size() == 1,
          "heterogeneous population means remained split by participant");
    auto heterogeneous_linear =
        population(heterogeneous, DrawSelection::Mean, DrawScale::Linear, "A")[0];
    auto heterogeneous_natural =
        population(heterogeneous, DrawSelection::Mean, DrawScale::Natural, "A")[0];
    for (int a = 0; a < 2; ++a) {
        close(heterogeneous_linear(a, 0), .2 + .4 * a + .15);
        double expected = .1;
        for (int person = 0; person < 2; ++person)
            for (int b = 0; b < 2; ++b) {
                double variance = (person == 0 ? 1 : 4) * (.25 + .06 * a + .04 * a * a) + .16;
                expected += .5 * std::exp(.3 + .4 * a - .2 * b + .3 * person + variance / 2);
            }
        close(heterogeneous_natural(a, 0), expected);
    }
    close(population(fixture(2, false, true), DrawSelection::Mean, DrawScale::Linear, "A")[0](1, 0),
          .6);

    auto many = fixture(200);
    check((population(many, DrawSelection::Covariance, DrawScale::Linear, "A | participant")[0] -
           cross)
                  .norm() < 1e-13,
          "population variance shrank with the observed participant count");
    auto different_items = fixture(2, true);
    auto different_cov =
        population(different_items, DrawSelection::Covariance, DrawScale::Linear, "A");
    check(different_cov.size() == 2 && (different_cov[0] - all_groups[0]).norm() < 1e-13 &&
              (different_cov[1] - all_groups[1]).norm() < 1e-13,
          "population covariance depended on observed item identities or their sharing pattern");
    auto different_natural =
        population(different_items, DrawSelection::Covariance, DrawScale::Natural, "A");
    check((different_natural[0] - linked_covariance).norm() < 1e-12 &&
              (different_natural[1] - linked_item).norm() < 1e-12,
          "nonlinear population covariance retained finite-item averaging noise");
    check((population(fixture(2, false, true), DrawSelection::Covariance, DrawScale::Linear,
                      "A | participant")[0] -
           cross)
                  .norm() < 1e-13,
          "missing participant cells changed a shared population effect");
    auto unbalanced = fixture(1, false, false, true);
    close(population(unbalanced, DrawSelection::Mean, DrawScale::Linear, "A")[0](0, 0), .2);
    close(population(unbalanced, DrawSelection::Variance, DrawScale::Linear,
                     "A | participant")[0](0, 0),
          .25);

    const Vec beta = coefficients(model), packed = covariance(model);
    // Correlation must not depend on whether raw variances are representable.
    DataFrame one;
    one.rows = 1;
    DataColumn group;
    group.categorical = true;
    group.values = {"one"};
    one.columns["participant"] = group;
    auto extreme = compile_formula({{"eta", "~ 1 + (1 | participant)"}}, one, {{"one", 0, 0, 1}});
    auto single_row = summary_plan(extreme, std::nullopt, DrawSelection::Correlation);
    for (double scale : {1e-200, 1e200}) {
        extreme.parameter_links = {{Link::Identity, 0, scale}};
        auto value = DrawQuery(extreme, DrawSelection::Correlation, DrawScale::Natural, single_row)
                         .evaluate(Vec::Zero(1), Vec::Zero(1));
        close(value[0](0, 0), 1);
    }
    auto scalar_coefficient =
        DrawQuery(extreme, DrawSelection::Correlation, DrawScale::Coefficient, SummaryPlan{})
            .evaluate(Vec::Zero(1), Vec::Constant(1, 500));
    close(scalar_coefficient[0](0, 0), 1);
    auto scalar_linear =
        DrawQuery(extreme, DrawSelection::Correlation, DrawScale::Linear, single_row)
            .evaluate(Vec::Zero(1), Vec::Constant(1, 500));
    close(scalar_linear[0](0, 0), 1);
    auto linear_mean = DrawQuery(extreme, DrawSelection::Mean, DrawScale::Linear, single_row)
                           .evaluate(Vec::Constant(1, .3), Vec::Constant(1, 500));
    close(linear_mean[0](0, 0), .3);
    Vec extreme_packed = packed;
    extreme_packed.head(3) << 500, -500, std::atanh(.3);
    auto extreme_coefficient =
        DrawQuery(model, DrawSelection::Correlation, DrawScale::Coefficient, SummaryPlan{})
            .evaluate(beta, extreme_packed);
    close(extreme_coefficient[0](0, 0), 1);
    close(extreme_coefficient[0](1, 1), 1);
    close(extreme_coefficient[0](0, 1), .3);

    // Total variance enters nonlinear moments while only the selected group's
    // variance is shared between the conditional expectations.
    DataFrame three_data = model.design_data;
    DataColumn session;
    session.categorical = true;
    session.values.assign(three_data.rows, "one");
    three_data.columns["session"] = session;
    auto three = compile_formula({{"eta", "~ 1 + (1 | participant) + (1 | item) + (1 | session)"}},
                                 three_data, model.factors);
    three.response_names = {"linear", "exp", "probit"};
    three.parameter_links = {{Link::Identity}, {Link::Exp}, {Link::Probit}};
    for (auto &block : three.fixed)
        for (auto &design : block.design)
            design = Mat::Ones(3, 1);
    for (auto &term : three.terms)
        for (auto &design : term.design)
            design = Mat::Ones(3, 1);
    three.compile();
    Vec three_covariance(3);
    three_covariance << std::log(.5), std::log(.6), std::log(.7);
    auto three_values = DrawQuery(three, DrawSelection::Covariance, DrawScale::Natural,
                                  summary_plan(three, std::nullopt, DrawSelection::Covariance))
                            .evaluate(Vec::Zero(1), three_covariance);
    check(three_values.size() == 3, "a third population grouping disappeared");
    const double total = .25 + .36 + .49;
    for (int t = 0; t < 3; ++t) {
        double selected = std::exp(2 * three_covariance[t]);
        const auto &result = three_values[t];
        close(result(0, 0), selected);
        close(result(0, 1), selected * std::exp(total / 2));
        close(result(0, 2), selected / std::sqrt(2 * pi * (1 + total)));
        close(result(1, 1), std::exp(total) * std::expm1(selected));
        close(result(1, 2),
              std::exp(total / 2) * .5 * std::erf(selected / std::sqrt(2 * (1 + total))));
        close(result(2, 2), std::asin(selected / (1 + total)) / (2 * pi));
    }

    DataFrame opposite;
    opposite.rows = 2;
    DataColumn slope, person, item;
    slope.numeric.resize(2);
    slope.numeric << -1, 1;
    person.categorical = item.categorical = true;
    person.values = {"p", "p"};
    item.values = {"i", "i"};
    opposite.columns = {{"A", slope}, {"participant", person}, {"item", item}};
    auto opposite_model = compile_formula({{"eta", "~ 1 + (0 + A | participant) + (1 | item)"}},
                                          opposite, {{"minus", 0, 0, 1}, {"plus", 0, 1, 1}});
    opposite_model.parameter_links = {{Link::Exp}};
    Vec opposite_covariance(2);
    opposite_covariance << std::log(.5), std::log(.6);
    const auto opposite_plan =
        summary_plan(opposite_model, "1 | participant", DrawSelection::Variance);
    close(DrawQuery(opposite_model, DrawSelection::Variance, DrawScale::Linear, opposite_plan)
              .evaluate(Vec::Constant(1, .3), opposite_covariance)[0](0, 0),
          0);
    close(DrawQuery(opposite_model, DrawSelection::Variance, DrawScale::Natural, opposite_plan)
              .evaluate(Vec::Constant(1, .3), opposite_covariance)[0](0, 0),
          .5 * std::exp(.6 + .36) * std::pow(std::expm1(.25), 2));

    std::cout << "population moments and coefficient correlations passed; zero likelihood rows\n";
}
