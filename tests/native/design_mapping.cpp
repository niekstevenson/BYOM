#include <byom/design.hpp>
#include <byom/mapping.hpp>
#include <iostream>

using namespace byom;

static void check(bool condition) {
    if (!condition)
        throw std::runtime_error("native design/mapping check failed");
}

int main() {
    DataFrame data;
    data.rows = 6;
    DataColumn x;
    x.numeric.resize(6);
    x.numeric << 0, 1, 2, 1, 2, 3;
    data.columns["x"] = x;
    DataColumn participant;
    participant.categorical = true;
    participant.values = {"a", "a", "a", "b", "b", "b"};
    data.columns["participant"] = participant;
    DataColumn item;
    item.categorical = true;
    item.values = {"i", "j", "k", "i", "j", "k"};
    item.levels = {"k", "j", "i"};
    item.contrasts.resize(3, 2);
    item.contrasts << 1, 0, 0, 1, -1, -1;
    item.contrast_names = {"one", "two"};
    data.columns["item"] = item;
    data.columns["y"] = x;
    data.columns["unused"] = x;

    auto design = build_design("x * item", data);
    check(design.values.rows() == 6 && design.values.cols() == 6);
    check(design.names[2] == "item[one]");
    check(design.values(0, 2) == -1 && design.values(2, 2) == 1);

    std::vector<Factor> factors;
    for (int f = 0; f < 6; ++f)
        factors.push_back({"f" + std::to_string(f), 0, f, 1});
    auto model =
        compile_formula({{"", "y ~ x + (1 + x | participant) + (1 | item)"}}, data, factors);
    check(model.fixed_dimension == 2 && model.effect_dimension == 7 &&
          model.covariance_dimension == 4);
    check(model.associations.size() == 3 && model.shifts.size() == 1);
    check(model.design_data.rows == 6 && model.design_data.columns.size() == 3);
    check(!model.design_data.columns.count("y") && !model.design_data.columns.count("unused"));
    check((model.design_data.columns.at("x").numeric.array() == x.numeric.array()).all());
    check(model.design_data.columns.at("item").values == item.values);
    check(model.design_data.columns.at("item").levels == item.levels);
    check(model.design_data.columns.at("item").contrasts.size() == 0 &&
          model.design_data.columns.at("item").contrast_names.empty());
    check(model.design_data.columns.at("participant").levels ==
          std::vector<std::string>({"a", "b"}));
    check(model.grouping_variables == std::vector<std::string>({"participant", "item"}));
    check(model.parameter_links.size() == 1 && model.parameter_links[0].link == Link::Identity);
    check(parse_query_variables("1", model.design_data).empty());
    check(parse_query_variables("x", model.design_data) == std::vector<std::string>{"x"});
    check(parse_query_variables("x * item", model.design_data) ==
          std::vector<std::string>({"x", "item"}));
    check(parse_query_variables("item + x", model.design_data) ==
          std::vector<std::string>({"item", "x"}));
    for (const auto &query : {"log(x)", "(1 | participant)", "y", "0", "x - 1"}) {
        bool rejected = false;
        try {
            parse_query_variables(query, model.design_data);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
    }
    for (int invalid = 0; invalid < 3; ++invalid) {
        Model malformed = model;
        if (invalid == 0)
            malformed.design_data.rows = 5;
        else if (invalid == 1)
            malformed.parameter_links.resize(2);
        else
            malformed.parameter_links[0].scale = std::numeric_limits<double>::infinity();
        bool rejected = false;
        try {
            malformed.compile();
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
    }
    Mat beta = Mat::Ones(2, 2), effects = Mat::Ones(2, 7);
    auto predictors = model.predictors(beta, effects);
    for (int f = 0; f < 6; ++f)
        check(predictors[f](0, 0) == 3 + 2 * x.numeric[f]);
    // Every certified centered direction must leave every channel unchanged.
    for (const auto &association : model.associations) {
        Mat moved_beta = beta, moved_effects = effects;
        const auto &block = model.fixed[association.fixed];
        const auto &term = model.terms[association.term];
        Vec delta = Vec::Constant(block.dimension(), 0.37);
        moved_beta.block(0, block.offset, 1, block.dimension()) += delta.transpose();
        for (int g = 0; g < term.levels(); ++g)
            moved_effects.block(0, term.effect_offset + g * term.dimension(), 1,
                                term.dimension()) -= (association.map(g) * delta).transpose();
        auto moved = model.predictors(moved_beta, moved_effects);
        for (int f = 0; f < 6; ++f)
            check((moved[f] - predictors[f]).norm() < 1e-12);
    }

    // Port the source compiler's consequential boundaries: a tiny residual is
    // not an identity; independent response priors can be blocked together;
    // slash nesting does not introduce a crossed shift.
    DataFrame residual_data = data;
    residual_data.columns["x"].numeric << 0, 1, 2, 0, 1, 2;
    DataColumn residual;
    residual.numeric = Vec::Zero(6);
    residual.numeric[2] = 1e-20;
    residual_data.columns["tiny"] = residual;
    auto residual_model = compile_formula(
        {{"", "eta ~ x + tiny + (1 + x | participant) + (1 + x | item)"}}, residual_data, factors);
    int tiny_block = -1;
    for (int b = 0; b < static_cast<int>(residual_model.fixed.size()); ++b)
        if (residual_model.fixed[b].coefficient_names == std::vector<std::string>{"tiny"})
            tiny_block = b;
    check(tiny_block >= 0);
    for (const auto &association : residual_model.associations)
        check(association.fixed != tiny_block);
    auto multi = compile_formula({{"mean", "~ x"}, {"scale", "~ 1"}}, data, factors);
    DataFrame dotted = data;
    dotted.columns["trial.index"] = data.columns.at("x");
    auto trend_parameter = compile_formula({{"rate.alpha", "~ trial.index"}}, dotted, factors);
    check(trend_parameter.response_names[0] == "rate.alpha");
    check(trend_parameter.fixed_dimension == 2);
    check(multi.fixed.size() == 1 && multi.fixed[0].dimension() == 3);
    check(multi.fixed[0].coefficient_names[2] == "scale:(Intercept)");
    check(multi.fixed[0].prior_covariance.isApprox(Mat::Identity(3, 3) * 100));
    auto nested = compile_formula({{"", "eta ~ x + (1 + x || participant/item)"}}, data, factors);
    check(nested.terms.size() == 4 && nested.shifts.empty());
    DataFrame absent = data;
    absent.columns["participant"].missing = {false, true, false, false, false, false};
    absent.columns["x"].numeric[1] = std::numeric_limits<double>::quiet_NaN();
    auto partial = compile_formula({{"", "eta ~ 0 + (0 + x | participant)"}}, absent, factors);
    check(partial.terms[0].membership[1] == -1 && partial.terms[0].design[1].isZero(0));

    DataFrame missing_group = data;
    missing_group.columns.erase("participant");
    bool rejected_missing_group = false;
    try {
        compile_formula({{"", "eta ~ 1 + (1 | participant)"}}, missing_group, factors);
    } catch (const std::invalid_argument &) {
        rejected_missing_group = true;
    }
    check(rejected_missing_group);
    // Distinct grouping tuples must not alias through label delimiters.
    DataFrame grouped;
    grouped.rows = 2;
    DataColumn group_a, group_b;
    group_a.categorical = group_b.categorical = true;
    group_a.values = {"x:b=y", "x"};
    group_b.values = {"z", "y:b=z"};
    grouped.columns["a"] = group_a;
    grouped.columns["b"] = group_b;
    auto compound =
        compile_formula({{"", "eta ~ 0 + (1 | a:b)"}}, grouped, {factors[0], factors[1]});
    check(compound.terms[0].levels() == 2);

    // Structural certification must respect each predictor channel's units.
    Model scaled;
    scaled.response_names = {"large", "small"};
    scaled.factors = {{"factor", 0, 0, 1}};
    FixedBlock fixed;
    fixed.name = "fixed";
    fixed.coefficient_names = {"intercept"};
    fixed.prior_mean = Vec::Zero(1);
    fixed.prior_covariance = Mat::Identity(1, 1);
    Mat fixed_design(2, 1);
    fixed_design << 1, 1e-20;
    fixed.design = {fixed_design};
    scaled.fixed = {fixed};
    RandomTerm random;
    random.name = "first";
    random.coefficient_names = {"intercept"};
    random.level_names = {"level"};
    random.membership = IVec::Zero(1);
    random.covariance.scale = Vec::Ones(1);
    Mat random_design(2, 1);
    random_design << 1, 0;
    random.design = {random_design};
    scaled.terms = {random};
    scaled.compile();
    check(scaled.associations.empty());
    Model across = scaled;
    across.response_names = {"predictor"};
    across.parameter_links.resize(1);
    across.factors = {{"large factor", 0, 0, 1}, {"small factor", 0, 1, 1}};
    across.fixed[0].design = {Mat::Ones(1, 1), Mat::Constant(1, 1, 1e-20)};
    across.terms[0].design = {Mat::Ones(1, 1), Mat::Zero(1, 1)};
    across.terms[0].membership = IVec::Zero(2);
    across.compile();
    check(across.associations.empty());
    scaled.fixed.clear();
    scaled.terms[0].design[0](1, 0) = 1e-20;
    random = scaled.terms[0];
    random.name = "second";
    random.design[0](1, 0) = 2e-20;
    scaled.terms.push_back(random);
    scaled.shifts.push_back({"not invariant", 0, 1, Vec::Ones(1), Vec::Ones(1)});
    bool bad_shift = false;
    try {
        scaled.compile();
    } catch (const std::invalid_argument &) {
        bad_shift = true;
    }
    check(bad_shift);
    DataFrame zeros = data;
    DataColumn zero_group;
    zero_group.numeric = Vec::Zero(6);
    zero_group.numeric[0] = -0.0;
    zeros.columns["zero"] = zero_group;
    auto zero_model = compile_formula({{"", "eta ~ 0 + (1 | zero)"}}, zeros, factors);
    check(zero_model.terms[0].levels() == 1);

    MappingPlan plan;
    plan.rows = 3;
    plan.coefficient_names = {"coef:a", "coef:b", "coef:rate", "coef:w"};
    plan.data_names = {"reward"};
    plan.data.resize(3, 1);
    plan.data << 0, 1, 0;
    plan.output_names = {"v", "coef:a", "reward"};
    plan.operations.push_back(
        link_operation("rate", MappingPhase::Premap, "coef:rate", "rate", Link::Probit));
    MappingOperation learning;
    learning.name = "learning";
    learning.phase = MappingPhase::Premap;
    learning.inputs = {"coef:b", "rate", "reward"};
    learning.outputs = {"coef:b"};
    learning.prepare = [] { return std::make_shared<Mat>(3, 1); };
    learning.reset = [](void* state) { static_cast<Mat*>(state)->setZero(); };
    learning.step = [](const Mat& in, Eigen::Ref<Mat> out, void* state, int) {
        out(0,0) = in(0,0) + (*static_cast<Mat*>(state))(0,0);
    };
    learning.advance = [](const Mat& in, void* state, int) {
        double& q = (*static_cast<Mat*>(state))(0,0);
        q += in(0,1)*(in(0,2)-q);
    };
    learning.apply = [](const Mat &inputs, Eigen::Ref<Mat> outputs, void *scratch) {
        // Candidate evaluation must not retain the preceding trajectory.
        double q = 0;
        for (int row = 0; row < inputs.rows(); ++row) {
            outputs(row, 0) = inputs(row, 0) + q;
            q += inputs(row, 1) * (inputs(row, 2) - q);
        }
        *static_cast<Mat*>(scratch) = outputs;
    };
    plan.operations.push_back(learning);
    Mat mapping(3, 2);
    mapping << 1, 1, 1, 2, 1, 3;
    plan.operations.push_back(design_operation("v design", {"coef:a", "coef:b"}, "eta:v", mapping));
    MappingOperation pretransform;
    pretransform.name = "add weight";
    pretransform.phase = MappingPhase::Pretransform;
    pretransform.inputs = {"eta:v", "coef:w"};
    pretransform.outputs = {"eta:v"};
    pretransform.rowwise = true;
    pretransform.apply = [](const Mat &in, Eigen::Ref<Mat> out, void *) {
        out.col(0) = in.col(0) + in.col(1);
    };
    plan.operations.push_back(pretransform);
    plan.operations.push_back(
        link_operation("v link", MappingPhase::Transform, "eta:v", "v", Link::Exp));
    plan.operations.push_back(link_operation("native offset", MappingPhase::Posttransform, "v", "v",
                                             Link::Identity, 2, 1));
    plan.compile();
    check(plan.output_groups(0) == std::vector<std::vector<int>>{{0}, {1}, {2}});
    check(plan.output_groups(1) == std::vector<std::vector<int>>{{0, 1, 2}});
    check(plan.output_groups(2) == std::vector<std::vector<int>>{{0, 2}, {1}});
    Vec coefficients(4);
    coefficients << 1, 2, 0, 1;
    MappingScratch scratch;
    plan.prepare(scratch);
    Mat first(plan.rows, plan.output_names.size()), second(first.rows(), first.cols());
    const double* workspace = scratch.outputs.front().data();
    plan.evaluate_into(coefficients, scratch, first.data());
    plan.evaluate_into(coefficients, scratch, second.data());
    check(scratch.outputs.front().data() == workspace);
    check((first - second).norm() == 0);
    check(std::abs(first(0, 0) - (std::exp(4) + 2)) < 1e-12);
    check(std::abs(first(2, 0) - (std::exp(9.5) + 2)) < 1e-10);
    check((first.col(1).array() == coefficients[0]).all());
    check((first.col(2) - plan.data.col(0)).norm() == 0);
    // Two likelihood groups read one learner. Only changes to its inputs
    // require replay, including changes upstream of a link.
    int replays = 0;
    auto history = plan;
    history.operations[1].apply = [&](const Mat& x, Eigen::Ref<Mat> y, void* work) {
        ++replays;
        learning.apply(x, y, work);
    };
    history.compile();
    auto share = history.share("learning", {0, 3});
    auto group = [&](std::vector<int> rows) {
        MappingPlan local;
        local.rows = rows.size();
        local.data.resize(local.rows, 0);
        local.coefficient_names = plan.coefficient_names;
        local.operations = {share(rows)};
        local.output_names = {"coef:b"};
        local.compile();
        return local;
    };
    auto odd = group({0, 2}), even = group({1});
    Vec proposal = coefficients;
    Mat current = coefficients.transpose();
    auto shared_value = [&](const MappingPlan& group, const Vec& candidate) {
        MappingScratch work;
        group.prepare(work);
        *work.proposal = {&current};
        Vec output(group.rows);
        group.evaluate_into(candidate, work, output.data());
        return output[group.rows - 1];
    };
    check(shared_value(odd, proposal) == 2.5);
    proposal[0] += 1;
    check(shared_value(even, proposal) == 2 && replays == 1);
    proposal[2] += 1;
    check(shared_value(odd, proposal) > 2.5 && replays == 2);
    check(shared_value(odd, coefficients) == 2.5 && replays == 2); // reject
    current = proposal.transpose();
    check(shared_value(odd, proposal) > 2.5 && replays == 2); // accept
    bool unsafe = false;
    try { history.share("learning", {2}); } catch (const std::invalid_argument&) { unsafe = true; }
    check(unsafe);

    MappingCursor cursor;
    plan.prepare(cursor);
    Mat incremental(first.rows(), first.cols());
    for (int r = 0; r < plan.rows; ++r) {
        plan.evaluate_row(coefficients, cursor, r, incremental.middleRows(r,1));
        plan.advance_row(coefficients, cursor, r);
    }
    check((first-incremental).norm() == 0);
    plan.reset(cursor);
    for (int r = 0; r < plan.rows; ++r) {
        plan.evaluate_row(coefficients, cursor, r, incremental.middleRows(r,1));
        // Feedback arrives after prediction, before updating the state.
        cursor.data(r,0) = 1-plan.data(r,0);
        plan.advance_row(coefficients, cursor, r);
    }
    MappingPlan changed = plan;
    changed.data.col(0) = Vec::Ones(plan.rows)-plan.data.col(0);
    changed.compile();
    check((changed.evaluate(coefficients).col(0)-incremental.col(0)).norm() == 0);
    Mat candidates(2, 4);
    candidates.row(0) = coefficients;
    candidates.row(1) = coefficients;
    auto batch = plan.evaluate_batch(candidates);
    check((batch[0] - batch[1]).norm() == 0);
    MappingPlan invalid = plan;
    invalid.operations[0].inputs = {"v"};
    bool rejected = false;
    try {
        invalid.compile();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected);
    invalid = plan;
    std::swap(invalid.operations.front(), invalid.operations.back());
    invalid.compile();
    check((invalid.evaluate(coefficients) - first).norm() == 0);
    // Repeated condition rows may stay compact through built-in stages, but
    // custom operations must still see the complete ordered trial sequence.
    MappingPlan repeated;
    repeated.rows = 4;
    repeated.coefficient_names = {"a", "b"};
    repeated.data.resize(4, 0);
    repeated.output_names = {"value"};
    Mat condition(4, 2);
    condition << 1, 0, 1, 1, 1, 0, 1, 1;
    repeated.operations = {
        design_operation("condition", {"a", "b"}, "eta", condition),
        link_operation("link", MappingPhase::Transform, "eta", "value", Link::Exp)};
    repeated.compile();
    check(repeated.output_groups(0) == std::vector<std::vector<int>>{{0, 2}, {1, 3}});
    // A provider changes one trial predictor between evaluations. The
    // intercept stays compact and its contribution survives the pullback.
    MappingPlan dynamic;
    dynamic.rows = 4;
    dynamic.coefficient_names = {"a", "b"};
    dynamic.output_names = {"value"};
    dynamic.data.resize(4, 0);
    double shift = 0;
    MappingOperation predictor;
    predictor.name = "predictor";
    predictor.inputs = {"a"};
    predictor.outputs = {"data:x"};
    predictor.rowwise = predictor.varying = true;
    predictor.apply = [&](const Mat& in, Eigen::Ref<Mat> out, void*) {
        out.col(0) = in.col(0) + Vec::LinSpaced(4, -1, 2);
        out.array() += shift;
    };
    predictor.reverse = [](const Mat&, const Mat& adj, Eigen::Ref<Mat> out, void*) { out = adj; };
    dynamic.operations = {predictor,
        link_operation("slope", MappingPhase::Premap, "b", "coefficient:b", Link::Identity),
        design_operation("design:value", {"a", "coefficient:b"}, "eta", condition),
        link_operation("link", MappingPhase::Transform, "eta", "value", Link::Exp)};
    multiply_design_column(dynamic, "b", {"x"});
    dynamic.compile();
    MappingScratch work;
    dynamic.prepare(work);
    Vec theta = Vec::Zero(2), result(4), gradient;
    theta[1] = 0.4;
    dynamic.evaluate_into(theta, work, result.data());
    for (double x : {0., 1., -2.}) {
        shift = x;
        dynamic.refresh(theta, work, result.data());
        check((result - dynamic.evaluate(theta)).norm() == 0);
        dynamic.pullback(work, result.data(), gradient);
        for (int j = 0; j < 2; ++j) {
            Vec delta = 1e-5 * Vec::Unit(2, j);
            double fd = (dynamic.evaluate(theta + delta).squaredNorm() -
                         dynamic.evaluate(theta - delta).squaredNorm()) / 4e-5;
            check(std::abs(fd - gradient[j]) < 1e-7);
        }
    }
    MappingOperation ordered;
    ordered.name = "ordered";
    ordered.phase = MappingPhase::Posttransform;
    ordered.inputs = ordered.outputs = {"value"};
    ordered.apply = [](const Mat &in, Eigen::Ref<Mat> out, void *) {
        check(in.rows() == 4);
        for (int row = 0; row < 4; ++row)
            out(row, 0) = in(row, 0) + row;
    };
    repeated.operations.push_back(ordered);
    repeated.compile();
    check(repeated.output_groups(0) == std::vector<std::vector<int>>{{0}, {1}, {2}, {3}});
    Mat mapped = repeated.evaluate(coefficients.head(2));
    for (int row = 0; row < 4; ++row)
        check(mapped(row, 0) == std::exp(1.0 + 2.0 * (row % 2)) + row);
    std::cout << "native designs, structural identities, staged mapping and workspace reuse passed\n";
    return 0;
}
