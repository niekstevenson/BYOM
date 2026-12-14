#include "r_api.hpp"
#include <byom/coefficient_model.hpp>
#include <byom/mapping_api.hpp>
#include <set>

using namespace Rcpp;
using namespace byom_r;
SEXP cpp_draws(Rcpp::List, Rcpp::List, std::string, std::string, SEXP, SEXP, SEXP);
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
std::vector<byom::ParameterDesign> parameter_designs(const List &values) {
    auto labels = names(values);
    if (labels.size() != size_t(values.size()))
        stop("designs must be a named list");
    std::vector<byom::ParameterDesign> result;
    for (int j = 0; j < values.size(); ++j) {
        SEXP declared = Rf_getAttrib(values[j], Rf_install("parameter_design"));
        bool mapped = !Rf_isNull(declared) && as<bool>(declared);
        result.push_back({labels[j], axis_names(values[j], 1), matrix(values[j]), mapped});
    }
    return result;
}
byom::MappingPlan *create_mapping(const std::vector<std::string> &coefficients,
                                  const std::vector<byom::ParameterDesign> &designs,
                                  const std::vector<byom::LinkTransform> &links,
                                  const std::vector<byom::LinkTransform> &coefficient_links) {
    return new byom::MappingPlan(
        byom::coefficient_mapping(coefficients, designs, links, coefficient_links));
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
    static const byom::MappingAPI api{create_mapping, compile_mapping, prepare_mapping, evaluate_mapping,
        destroy_mapping, mapping_output_groups,
        [](const byom::MappingPlan* p, byom::MappingCursor& c) { p->prepare(c); },
        [](const byom::MappingPlan* p, byom::MappingCursor& c) { p->reset(c); },
        [](const byom::MappingPlan* p, const byom::Vec& v, byom::MappingCursor& c, int r, Eigen::Ref<byom::Mat> out) {
            p->evaluate_row(v, c, r, out);
        },
        [](const byom::MappingPlan* p, const byom::Vec& v, byom::MappingCursor& c, int r) { p->advance_row(v, c, r); }};
    return &api;
}
} // namespace

// [[Rcpp::init]]
void register_mapping_api(DllInfo *) {
    R_RegisterCCallable("BYOM", "mapping_api_4", reinterpret_cast<DL_FUNC>(&native_mapping_api));
}

// [[Rcpp::export]]
Rcpp::List cpp_parameter_designs(Rcpp::List designs, Rcpp::CharacterVector outputs) {
    auto prepared = byom::compose_parameter_designs(parameter_designs(designs),
                                                    as<std::vector<std::string>>(outputs));
    List result(prepared.size());
    CharacterVector labels(prepared.size());
    for (int j = 0; j < int(prepared.size()); ++j) {
        const auto &d = prepared[j];
        NumericMatrix values(d.values.rows(), d.values.cols());
        std::copy_n(d.values.data(), d.values.size(), values.begin());
        colnames(values) = wrap(d.coefficients);
        result[j] = values;
        labels[j] = d.parameter;
    }
    result.attr("names") = labels;
    return result;
}

// [[Rcpp::export]]
Rcpp::List cpp_coefficient_model(Rcpp::List designs, SEXP data, std::string group,
                                 Rcpp::List mean_designs, Rcpp::List prior,
                                 Rcpp::NumericVector constants, Rcpp::List covariance_blocks,
                                 Rcpp::List likelihood_blocks,
                                 Rcpp::IntegerVector observations, Rcpp::List options,
                                 std::string target_id) {
    auto declared = parameter_designs(designs);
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

// [[Rcpp::export]]
SEXP cpp_coefficient_draws(Rcpp::List graph, Rcpp::List draws) {
    auto source = model_value(graph);
    if (source.factors.front().columns.empty())
        return cpp_draws(graph, draws, "combined", "linear", R_NilValue, R_NilValue, R_NilValue);
    auto groups = byom::grouping_index(source.design_data, source.grouping_variables);
    const int G = groups.names.size(), K = source.response_count();
    auto model = source;
    model.factors.clear();
    for (auto& block : model.fixed)
        block.design.assign(G, byom::Mat::Zero(K, block.dimension()));
    for (auto& term : model.terms) {
        term.design.assign(G, byom::Mat::Zero(K, term.dimension()));
        term.membership = byom::IVec::LinSpaced(G, 0, G - 1);
    }
    model.design_data.rows = G;
    if (!model.grouping_variables.empty()) {
        auto& identities = model.design_data.columns.at(model.grouping_variables.front());
        identities.values = groups.names;
        identities.missing.clear();
    }
    for (int g = 0; g < G; ++g) model.factors.push_back({groups.names[g], 0, g, 1});
    for (int f = 0; f < source.factor_count(); ++f) {
        const int g = groups.values[f];
        model.fixed[0].design[g] += source.fixed[0].design[f];
        for (int t = 0; t < int(model.terms.size()); ++t)
            model.terms[t].design[g] += source.terms[t].design[f];
    }
    model.compile();
    return cpp_draws(model_list(model), draws, "combined", "linear", R_NilValue, R_NilValue, R_NilValue);
}
