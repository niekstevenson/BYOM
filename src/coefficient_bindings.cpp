#include "r_api.h"
#include <byom/coefficient_model.hpp>
#include <byom/mapping_api.hpp>
#include <byom/expression.hpp>
#include <set>

using namespace Rcpp;
using namespace byom_r;
std::vector<byom::DerivedParameter> byom_r::read_expressions(
    SEXP spec, const std::vector<std::string>& parameters) {
    auto index = [&](const std::string& name) {
        auto it = std::find(parameters.begin(), parameters.end(), name);
        if (it == parameters.end()) stop("Unknown parameter in derive(): " + name);
        return int(it - parameters.begin());
    };
    List specs(spec);
    CharacterVector targets = specs.names();
    std::vector<byom::DerivedParameter> result;
    for (int i = 0; i < specs.size(); ++i) {
        List definition(specs[i]);
        byom::DerivedParameter expr{index(as<std::string>(targets[i])), as<bool>(definition["natural"])};
        expr.expression = byom::read_expression(definition["expr"], [&](const std::string& name) {
            int j = index(name);
            auto it = std::find(expr.sources.begin(), expr.sources.end(), j);
            int slot = it - expr.sources.begin();
            if (it == expr.sources.end()) expr.sources.push_back(j);
            return slot;
        });
        for (const auto& node : expr.expression.nodes)
            if (!std::isfinite(node.value)) stop("Use finite numeric constants in derive()");
        result.push_back(std::move(expr));
    }
    return result;
}

namespace {
std::vector<std::string> names(SEXP value) {
    SEXP raw = Rf_getAttrib(value, R_NamesSymbol);
    return Rf_isNull(raw) ? std::vector<std::string>{} : as<std::vector<std::string>>(raw);
}
std::vector<std::string> axis_names(SEXP value, int axis) {
    SEXP raw = Rf_getAttrib(value, R_DimNamesSymbol);
    if (Rf_isNull(raw))
        return {};
    List dn(raw);
    return Rf_isNull(dn[axis]) ? std::vector<std::string>{}
                               : as<std::vector<std::string>>(dn[axis]);
}
std::vector<byom::ParameterDesign> read_designs(const List &values) {
    auto labels = names(values);
    if (labels.size() != size_t(values.size()))
        stop("designs must be a named list");
    std::vector<byom::ParameterDesign> result;
    for (int j = 0; j < values.size(); ++j)
        result.push_back({labels[j], axis_names(values[j], 1), matrix(values[j])});
    return result;
}
byom::MappingPlan *create_mapping(const std::vector<std::string> &coefficients,
                                  const std::vector<byom::ParameterDesign> &designs,
                                  const std::vector<byom::LinkTransform> &links,
                                  const std::vector<byom::LinkTransform> &coefficient_links) {
    return new byom::MappingPlan(
        byom::coefficient_mapping(coefficients, designs, links, coefficient_links));
}
// Arithmetic in derive() is a tree. Propagate the scalar seed to each leaf,
// accumulating repeated uses of the same parameter in the same input slot.
void expression_gradient(const byom::Expression& e, int k, double seed, const byom::Mat& in,
                         int row, Eigen::Ref<byom::Mat> partial) {
    using Node = byom::Expression::Node;
    const auto& n = e.nodes[k];
    if (n.op == Node::Input) { partial(row, n.left) += seed; return; }
    if (n.op == Node::Constant || seed == 0) return;
    auto value = [&](int i) { return e.evaluate([&](int j) { return in(row, j); }, i); };
    double left = 1, right = 0;
    switch (n.op) {
        case Node::Add: right = 1; break;
        case Node::Subtract: right = -1; break;
        case Node::Multiply: left = value(n.right); right = value(n.left); break;
        case Node::Divide: left = 1 / value(n.right); right = -value(n.left)*left*left; break;
        case Node::Power: {
            double x = value(n.left), y = value(n.right);
            left = y == 0 ? 0 : y * std::pow(x, y-1);
            if (e.nodes[n.right].op != Node::Constant) right = std::pow(x, y) * std::log(x);
            break;
        }
        case Node::Exp:
        case Node::Expm1: left = std::exp(value(n.left)); break;
        case Node::Log: left = 1 / value(n.left); break;
        case Node::Log1p: left = 1 / (1 + value(n.left)); break;
        case Node::Sqrt: left = 0.5 / std::sqrt(value(n.left)); break;
        case Node::Abs: { double x = value(n.left); left = (x > 0) - (x < 0); break; }
        case Node::Probit: { double x = value(n.left); left = std::exp(-0.5*x*x) / std::sqrt(2*byom::pi); break; }
        case Node::Logit: { double x = value(n.left); left = byom::logistic(x)*byom::logistic(-x); break; }
        case Node::Tanh: { double y = value(k); left = 1-y*y; break; }
        default: throw std::logic_error("Unsupported derivative in derive()");
    }
    expression_gradient(e, n.left, seed * left, in, row, partial);
    if (right != 0) expression_gradient(e, n.right, seed * right, in, row, partial);
}

// Replace the design operation itself so that even a premap kernel sees
// the derived value on its first read. The link then runs exactly once.
void derive_mapping(byom::MappingPlan* plan, SEXP definitions) {
    const auto& names = plan->output_names;
    for (auto& expr : read_expressions(definitions, names)) {
        const std::string target = "design:" + names[expr.target];
        auto op = std::find_if(plan->operations.begin(), plan->operations.end(),
                               [&](const auto& item) { return item.name == target; });
        op->inputs.clear();
        for (int j : expr.sources)
            op->inputs.push_back(expr.natural ? names[j] : "linear:" + names[j]);
        op->rowwise = true;
        auto expression = std::make_shared<const byom::Expression>(std::move(expr.expression));
        op->apply = [expression](const byom::Mat& in, Eigen::Ref<byom::Mat> out, void*) {
            for (int i = 0; i < in.rows(); ++i)
                out(i, 0) = expression->evaluate([&](int j) { return in(i, j); }, expression->nodes.size() - 1);
        };
        op->reverse = [expression](const byom::Mat& in, const byom::Mat& adj, Eigen::Ref<byom::Mat> out, void*) {
            out.setZero();
            for (int i = 0; i < in.rows(); ++i)
                expression_gradient(*expression, expression->nodes.size() - 1, adj(i, 0), in, i, out);
        };
    }
}
void compile_mapping(byom::MappingPlan *plan) { plan->compile(); }
void prepare_mapping(const byom::MappingPlan *plan, byom::MappingScratch &scratch) {
    plan->prepare(scratch);
}
void evaluate_mapping(const byom::MappingPlan *plan, const byom::Vec &coefficients,
                      byom::MappingScratch &scratch, double *output) {
    plan->evaluate_into(coefficients, scratch, output);
}
void destroy_mapping(byom::MappingPlan *plan) { delete plan; }
std::vector<std::vector<int>> mapping_output_groups(const byom::MappingPlan *plan, int column) {
    return plan->output_groups(column);
}
const byom::MappingAPI *native_mapping_api() {
    static const byom::MappingAPI api{create_mapping, derive_mapping, compile_mapping, prepare_mapping, evaluate_mapping,
        [](const byom::MappingPlan* p, const byom::Vec& v, byom::MappingScratch& s, double* out) {
            p->refresh(v, s, out);
        },
        destroy_mapping, mapping_output_groups,
        [](const byom::MappingPlan* p, byom::MappingCursor& c) { p->prepare(c); },
        [](const byom::MappingPlan* p, byom::MappingCursor& c) { p->reset(c); },
        [](const byom::MappingPlan* p, const byom::Vec& v, byom::MappingCursor& c, int r, Eigen::Ref<byom::Mat> out) {
            p->evaluate_row(v, c, r, out);
        },
        [](const byom::MappingPlan* p, const byom::Vec& v, byom::MappingCursor& c, int r) { p->advance_row(v, c, r); },
        [](const byom::MappingPlan* p, const std::string& name, const std::vector<int>& varying) {
            return p->share(name, varying);
        },
        [](const byom::MappingPlan* p) { return p->differentiable(); },
        [](const byom::MappingPlan* p, byom::MappingScratch& s, const double* seed, byom::Vec& g) {
            p->pullback(s, seed, g);
        }};
    return &api;
}
} // namespace

List byom_r::coefficient_report(const byom::Model& model, const List& spec) {
    NumericVector constants = spec["constants"];
    IntegerVector groups = spec["groups"];
    auto report = byom::coefficient_report(model, read_designs(spec["designs"]),
        data_frame(spec["data"]), Eigen::Map<const byom::IVec>(groups.begin(), groups.size()).array() - 1,
        {names(constants), vector(constants)});
    parameter_options(report, spec["options"]);
    return model_list(report);
}

// [[Rcpp::init]]
void register_mapping_api(DllInfo *) {
    R_RegisterCCallable("BYOM", "mapping_api_10", reinterpret_cast<DL_FUNC>(&native_mapping_api));
}

// [[Rcpp::export]]
Rcpp::List cpp_coefficient_model(Rcpp::List designs, SEXP data, std::string group,
                                 Rcpp::List mean_designs, Rcpp::List prior,
                                 Rcpp::NumericVector constants, Rcpp::List covariance_blocks,
                                 Rcpp::List likelihood_blocks,
                                 Rcpp::IntegerVector observations, Rcpp::List options,
                                 std::string target_id) {
    auto declared = read_designs(designs);
    std::vector<byom::MeanDesign> mean;
    auto mean_names = names(mean_designs);
    if (mean_names.size() != size_t(mean_designs.size()))
        stop("mean_designs must be named by coefficient");
    for (int j = 0; j < mean_designs.size(); ++j)
        mean.push_back({mean_names[j], axis_names(mean_designs[j], 0),
                        axis_names(mean_designs[j], 1), matrix(mean_designs[j])});
    byom::CoefficientPrior p;
    for (const auto &key : names(prior))
        if (key != "mean" && key != "covariance" && key != "df" && key != "scale")
            stop("unsupported coefficient prior: " + key);
    if (prior.containsElementNamed("mean")) {
        p.mean = vector(as<NumericVector>(prior["mean"]));
        p.mean_names = names(prior["mean"]);
    }
    if (prior.containsElementNamed("covariance")) {
        p.covariance = matrix(prior["covariance"]);
        p.covariance_names = axis_names(prior["covariance"], 0);
        if (p.covariance_names != axis_names(prior["covariance"], 1))
            stop("prior covariance row and column names must agree");
    }
    if (prior.containsElementNamed("df"))
        p.df = as<double>(prior["df"]);
    if (prior.containsElementNamed("scale")) {
        p.scale = vector(as<NumericVector>(prior["scale"]));
        p.scale_names = names(prior["scale"]);
    }
    auto partition = [](const List& blocks, const char* argument) {
        std::vector<std::pair<std::string, std::vector<std::string>>> result;
        auto block_names = names(blocks);
        if (block_names.size() != size_t(blocks.size()))
            stop(std::string(argument) + " must be a named list");
        for (int j = 0; j < blocks.size(); ++j)
            result.push_back({block_names[j], as<std::vector<std::string>>(blocks[j])});
        return result;
    };
    byom::CoefficientConstants fixed{names(constants), vector(constants)};
    byom::Observed observed;
    if (!Rf_isNull(options["observed"]))
        observed = {axis_names(options["observed"], 1), matrix(options["observed"])};
    auto model =
        byom::compile_coefficient_model(declared, data_frame(data), group, mean, p, fixed,
                                        partition(covariance_blocks, "covariance_blocks"),
                                        as<std::vector<int>>(observations), target_id,
                                        partition(likelihood_blocks, "likelihood_blocks"), observed);
    parameter_options(model.reporting, options);
    return List::create(
        _["graph"] = model_list(model.sampling), _["reporting_graph"] = model_list(model.reporting),
        _["observation_groups"] = IntegerVector(model.membership.data(),
                                                model.membership.data() + model.membership.size()) +
                                  1);
}
