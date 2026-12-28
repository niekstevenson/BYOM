#include <Rcpp.h>
#include <byom/api.hpp>
#include <byom/diagnostics.hpp>
#include <byom/sampler.hpp>
#include <byom/parallel.hpp>
#include <tbb/global_control.h>
#include <tbb/task_arena.h>
#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include "exploration.h"
#include "r_api.h"
#include <set>
#include <unordered_map>

using namespace Rcpp;
namespace byom_r {
using namespace byom;
Mat matrix(SEXP value) {
    NumericMatrix x(value);
    Mat out(x.nrow(), x.ncol());
    std::copy(x.begin(), x.end(), out.data());
    return out;
}
Vec vector(SEXP value) {
    NumericVector x(value);
    Vec out(x.size());
    std::copy(x.begin(), x.end(), out.data());
    return out;
}
NumericMatrix wrap_matrix(const Mat &x) {
    NumericMatrix out(x.rows(), x.cols());
    std::copy(x.data(), x.data() + x.size(), out.begin());
    return out;
}
NumericVector wrap_vector(const Vec &x) { return NumericVector(x.data(), x.data() + x.size()); }
template <class T> T option(const List &x, const char *name, const T &fallback) {
    return x.containsElementNamed(name) ? as<T>(x[name]) : fallback;
}
List matrices(const std::vector<Mat> &values) {
    List out(values.size());
    for (size_t i = 0; i < values.size(); ++i)
        out[i] = wrap_matrix(values[i]);
    return out;
}
std::vector<Mat> read_matrices(SEXP value) {
    List x(value);
    std::vector<Mat> out;
    out.reserve(x.size());
    for (SEXP m : x)
        out.push_back(matrix(m));
    return out;
}
byom::DataFrame data_frame(SEXP value) {
    Rcpp::DataFrame x(value);
    byom::DataFrame out;
    out.rows = x.nrows();
    CharacterVector names = x.names();
    for (int j = 0; j < x.size(); ++j) {
        SEXP item = x[j];
        DataColumn column;
        column.missing.resize(out.rows, false);
        if (Rf_inherits(item, "factor")) {
            column.categorical = true;
            IntegerVector codes(item);
            column.levels = as<std::vector<std::string>>(Rf_getAttrib(item, R_LevelsSymbol));
            column.values.resize(out.rows);
            for (int i = 0; i < out.rows; ++i) {
                column.missing[i] = codes[i] == NA_INTEGER;
                if (!column.missing[i])
                    column.values[i] = column.levels.at(codes[i] - 1);
            }
        } else if (TYPEOF(item) == LGLSXP) {
            column.categorical = true;
            column.levels = {"FALSE", "TRUE"};
            LogicalVector values(item);
            column.values.resize(out.rows);
            for (int i = 0; i < out.rows; ++i) {
                column.missing[i] = values[i] == NA_LOGICAL;
                if (!column.missing[i])
                    column.values[i] = values[i] ? "TRUE" : "FALSE";
            }
        } else if (TYPEOF(item) == STRSXP) {
            column.categorical = true;
            CharacterVector values(item);
            column.values.resize(out.rows);
            for (int i = 0; i < out.rows; ++i) {
                column.missing[i] = CharacterVector::is_na(values[i]);
                if (!column.missing[i])
                    column.values[i] = as<std::string>(values[i]);
            }
        } else {
            if (TYPEOF(item) == CPLXSXP)
                stop("complex design columns are unsupported");
            NumericVector values = as<NumericVector>(item);
            column.numeric = vector(values);
            for (int i = 0; i < out.rows; ++i)
                column.missing[i] = NumericVector::is_na(values[i]) || std::isnan(values[i]);
        }
        SEXP contrasts = Rf_getAttrib(item, Rf_install("contrasts"));
        if (!Rf_isNull(contrasts)) {
            if (!Rf_isMatrix(contrasts))
                stop("Provide a numerical contrast matrix; contrast function names are "
                     "not evaluated by BYOM");
            column.contrasts = matrix(contrasts);
            SEXP labels = Rf_getAttrib(contrasts, R_DimNamesSymbol);
            if (!Rf_isNull(labels) && !Rf_isNull(VECTOR_ELT(labels, 1)))
                column.contrast_names = as<std::vector<std::string>>(VECTOR_ELT(labels, 1));
        }
        out.columns.emplace(as<std::string>(names[j]), std::move(column));
    }
    return out;
}
Rcpp::DataFrame wrap_data_frame(const byom::DataFrame& data) {
    List out(data.columns.size());
    CharacterVector names(data.columns.size());
    int j = 0;
    for (const auto& entry : data.columns) {
        const auto& col = entry.second;
        names[j] = entry.first;
        if (col.categorical) {
            if (col.levels.empty()) {
                CharacterVector values(data.rows, NA_STRING);
                for (int r = 0; r < data.rows; ++r)
                    if (col.missing.empty() || !col.missing[r]) values[r] = col.values[r];
                out[j] = values;
            } else {
                IntegerVector values(data.rows, NA_INTEGER);
                std::unordered_map<std::string, int> codes;
                for (int level = 0; level < int(col.levels.size()); ++level)
                    codes.emplace(col.levels[level], level + 1);
                for (int r = 0; r < data.rows; ++r)
                    if (col.missing.empty() || !col.missing[r])
                        values[r] = codes.at(col.values[r]);
                values.attr("class") = "factor";
                values.attr("levels") = wrap(col.levels);
                out[j] = values;
            }
        } else {
            NumericVector values = wrap_vector(col.numeric);
            for (int r = 0; r < data.rows; ++r)
                if (!col.missing.empty() && col.missing[r]) values[r] = NA_REAL;
            out[j] = values;
        }
        ++j;
    }
    out.attr("names") = names;
    out.attr("class") = "data.frame";
    out.attr("row.names") = data.rows ? IntegerVector::create(NA_INTEGER, -data.rows) : IntegerVector(0);
    return Rcpp::DataFrame(out);
}
template<class V, class F>
void channel_options(const V& values, const std::vector<std::string>& channels, const F& set) {
    if (!values.size()) return;
    SEXP raw_names = Rf_getAttrib(values, R_NamesSymbol);
    if (!Rf_isNull(raw_names)) {
        CharacterVector names(raw_names);
        std::set<int> seen;
        for (int i = 0; i < values.size(); ++i) {
            auto found = std::find(channels.begin(), channels.end(), as<std::string>(names[i]));
            int j = found - channels.begin();
            if (found == channels.end() || !seen.insert(j).second)
                stop("transform declarations must name distinct model parameters");
            set(j, values[i]);
        }
    } else {
        if (values.size() != 1 && values.size() != int(channels.size()))
            stop("transforms need one value, one per parameter, or named values");
        for (int j = 0; j < int(channels.size()); ++j) set(j, values[values.size() == 1 ? 0 : j]);
    }
}
void parameter_options(Model& model, const List& options) {
    model.parameter_links.resize(model.response_count());
    if (options.containsElementNamed("links"))
        channel_options(CharacterVector(options["links"]), model.response_names, [&](int p, SEXP name) {
            const std::string value = as<std::string>(name);
            if (value == "identity") model.parameter_links[p].link = Link::Identity;
            else if (value == "exp") model.parameter_links[p].link = Link::Exp;
            else if (value == "probit") model.parameter_links[p].link = Link::Probit;
            else if (value == "logit") model.parameter_links[p].link = Link::Logit;
            else stop("unknown link: " + value);
        });
    if (options.containsElementNamed("offset"))
        channel_options(NumericVector(options["offset"]), model.response_names,
                        [&](int p, double x) { model.parameter_links[p].offset = x; });
    if (options.containsElementNamed("multiplier"))
        channel_options(NumericVector(options["multiplier"]), model.response_names,
                        [&](int p, double x) { model.parameter_links[p].scale = x; });
    for (const auto& link : model.parameter_links) link.validate();
}
namespace {
using Node = CovarianceModel::Node;
const std::vector<std::string> operations = {
    "constant", "+", "-", "*", "%*%", "t", "diag", "square", "exp", "tanh", "solve",
    "rbind", "cbind", "subset", "replace"
};
CovarianceModel read_covariance_model(const List& spec) {
    CovarianceModel out;
    List parameters = spec["parameters"];
    const auto names = as<std::vector<std::string>>(parameters.names());
    for (int i = 0; i < parameters.size(); ++i) {
        List p = parameters[i];
        IntegerVector dim = p["dim"];
        out.parameters.push_back({names.at(i), dim.at(0), dim.at(1), vector(p["mean"]),
                                  vector(p["scale"]), as<double>(p["df"]), as<int>(p["output"])});
    }
    for (SEXP entry : List(spec["nodes"])) {
        List node(entry);
        const auto op = as<std::string>(node["op"]);
        auto it = std::find(operations.begin(), operations.end(), op);
        if (it == operations.end()) stop("unknown covariance operation '%s'", op);
        out.nodes.push_back({Node::Op(it - operations.begin()), as<int>(node["left"]),
                             as<int>(node["right"]), op == "constant" ? matrix(node["value"]) : Mat{}});
        if (op == "subset" || op == "replace")
            out.nodes.back().index = as<std::vector<int>>(node["index"]);
    }
    return out;
}

List covariance_spec(const CovarianceModel& model) {
    List parameters, nodes(model.nodes.size());
    for (const auto& p : model.parameters)
        parameters[p.name] = List::create(_["dim"] = IntegerVector::create(p.rows, p.cols),
            _["mean"] = wrap_vector(p.mean), _["scale"] = wrap_vector(p.scale), _["df"] = p.df,
            _["output"] = p.output);
    for (int i = 0; i < nodes.size(); ++i) {
        const auto& n = model.nodes[i];
        List entry = List::create(_["op"] = operations[n.op], _["left"] = n.left, _["right"] = n.right);
        if (n.op == Node::Constant) entry["value"] = wrap_matrix(n.value);
        if (!n.index.empty()) entry["index"] = n.index;
        nodes[i] = entry;
    }
    return List::create(_["parameters"] = parameters, _["nodes"] = nodes);
}
} // namespace

// In first-occurrence order each new row has the next consecutive index.
// Store only the exceptions when that takes fewer integers.
static IntegerVector row_index(const IVec& index) {
    const int n = index.size();
    if (!n) return IntegerVector();
    const int repeats = n - 1 - index.maxCoeff();
    if (!repeats || 2LL * repeats >= n)
        return IntegerVector(index.data(), index.data() + n);
    IntegerMatrix sparse(2, repeats);
    int next = 0, j = 0;
    for (int r = 0; r < n; ++r) {
        if (index[r] == next) ++next;
        else {
            sparse(0, j) = r;
            sparse(1, j++) = index[r];
        }
    }
    return sparse;
}

static IVec read_row_index(SEXP x, int n) {
    IntegerVector index(x);
    if (!Rf_isMatrix(x)) return Eigen::Map<const IVec>(index.begin(), index.size());
    IVec out(n);
    int next = 0, j = 0;
    for (int r = 0; r < n; ++r) {
        if (j < index.size() && index[j] == r) {
            out[r] = index[j + 1];
            j += 2;
        } else out[r] = next++;
    }
    return out;
}

// A continuous predictor often already lives in the retained formula data.
// For binary contrasts a byte per row suffices, even alongside unique covariates.
static RObject reporting_column(const Vec& x, const Model& model) {
    if (x.size() > 1) {
        if (!model.reporting.index.size())
            for (const auto& [name, col] : model.design_data.columns)
                if (!col.categorical && col.numeric == x) return CharacterVector::create(name);
        if (((x.array() == 0) || (x.array() == 1)).all())
            return RawVector(x.data(), x.data() + x.size());
    }
    return wrap_vector(x);
}

List centering_columns(const Model& m) {
    List result;
    const auto names = fixed_names(m);
    for (const auto& a : m.centering) {
        CharacterVector columns(a.columns.size());
        for (size_t j = 0; j < a.columns.size(); ++j) columns[j] = names[a.columns[j]];
        result[m.terms[a.term].name] = columns;
    }
    return result;
}

List model_list(const Model &m) {
    List factors(m.factors.size()), fixed(m.fixed.size()), random(m.terms.size());
    for (size_t i = 0; i < m.factors.size(); ++i) {
        const auto &f = m.factors[i];
        IntegerVector columns(f.columns.size());
        for (int j = 0; j < columns.size(); ++j) columns[j] = f.columns[j] + 1;
        factors[i] = List::create(_["name"] = f.name, _["evaluator"] = f.evaluator + 1,
                                  _["data_index"] = f.data_index + 1,
                                  _["observation_count"] = f.observations,
                                  _["columns"] = columns);
    }
    for (size_t i = 0; i < m.fixed.size(); ++i) {
        const auto &b = m.fixed[i];
        fixed[i] = List::create(_["name"] = b.name, _["parameter"] = b.parameter,
                                _["coefficient_names"] = b.coefficient_names,
                                _["design"] = matrices(b.design),
                                _["prior_mean"] = wrap_vector(b.prior_mean),
                                _["prior_covariance"] = wrap_matrix(b.prior_covariance));
    }
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const auto &t = m.terms[i];
        IntegerVector levels(t.membership.size());
        for (int j = 0; j < levels.size(); ++j)
            levels[j] = t.membership[j] < 0 ? NA_INTEGER : t.membership[j] + 1;
        List entry = List::create(_["name"] = t.name, _["parameter"] = t.parameter,
                                 _["coefficient_names"] = t.coefficient_names,
                                 _["grouping_variables"] = t.grouping_variables,
                                 _["level_names"] = t.level_names, _["membership"] = levels,
                                 _["design"] = matrices(t.design));
        if (t.observed.size()) {
            entry["observed"] = wrap_matrix(t.observed);
            entry["observed_fixed"] = t.observed_fixed + 1;
        }
        if (t.covariance.custom()) entry["covariance_model"] = covariance_spec(t.covariance.model);
        else {
            entry["df"] = t.covariance.df;
            entry["scale"] = wrap_vector(t.covariance.scale);
            if (!t.covariance.conjugate()) entry["eta"] = t.covariance.eta;
        }
        random[i] = entry;
    }
    List associations(m.associations.size()), shifts(m.shifts.size());
    for (size_t i = 0; i < m.associations.size(); ++i) {
        const auto &a = m.associations[i];
        associations[i] = List::create(_["name"] = a.name, _["fixed"] = a.fixed + 1,
                                       _["term"] = a.term + 1, _["maps"] = matrices(a.maps));
    }
    for (size_t i = 0; i < m.shifts.size(); ++i) {
        const auto &s = m.shifts[i];
        shifts[i] = List::create(_["name"] = s.name, _["positive"] = s.positive + 1,
                                 _["negative"] = s.negative + 1,
                                 _["positive_direction"] = wrap_vector(s.positive_direction),
                                 _["negative_direction"] = wrap_vector(s.negative_direction));
    }
    List links(m.parameter_links.size());
    for (size_t p = 0; p < m.parameter_links.size(); ++p) {
        const auto& link = m.parameter_links[p];
        links[p] = List::create(_["link"] = int(link.link), _["offset"] = link.offset,
                                _["multiplier"] = link.scale);
    }
    List result = List::create(_["design_data"] = wrap_data_frame(m.design_data),
                        _["linear_offset"] = wrap_matrix(m.linear_offset),
                        _["grouping_variables"] = m.grouping_variables, _["parameter_links"] = links,
                        _["response_names"] = m.response_names, _["factors"] = factors,
                        _["fixed"] = fixed, _["random"] = random, _["associations"] = associations,
                        _["shifts"] = shifts, _["target_id"] = m.target_id);
    if (!m.reporting.empty()) {
        const auto& layout = m.reporting;
        List columns(layout.columns.size()), blocks(layout.blocks.size());
        for (size_t i = 0; i < layout.columns.size(); ++i)
            columns[i] = reporting_column(layout.columns[i], m);
        for (size_t b = 0; b < layout.blocks.size(); ++b) {
            const auto& block = layout.blocks[b];
            IntegerMatrix entries(3, block.size());
            for (size_t j = 0; j < block.size(); ++j) {
                entries(0, j) = block[j].parameter;
                entries(1, j) = block[j].coefficient;
                entries(2, j) = block[j].column;
            }
            blocks[b] = entries;
        }
        result["observation_design"] = List::create(_["columns"] = columns, _["blocks"] = blocks,
                                                    _["index"] = row_index(layout.index));
    }
    return result;
}
Model model_value(const List &x, ModelUse use, const std::vector<Likelihood>& providers) {
    const bool sampling = use == ModelUse::Sampling;
    const bool evaluation = use == ModelUse::Evaluation;
    const bool designs = sampling || evaluation || use == ModelUse::Reporting;
    Model m;
    m.response_names = as<std::vector<std::string>>(x["response_names"]);
    m.target_id = option<std::string>(x, "target_id", "");
    if (designs) for (SEXP item : List(x["factors"])) {
        List f(item);
        auto columns = option<std::vector<int>>(f, "columns", {});
        for (int& column : columns) --column;
        m.factors.push_back({as<std::string>(f["name"]), option<int>(f, "evaluator", 1) - 1,
                             as<int>(f["data_index"]) - 1, option<int>(f, "observation_count", 1),
                             std::move(columns)});
    }
    for (SEXP item : List(x["fixed"])) {
        List x(item);
        FixedBlock b;
        b.name = as<std::string>(x["name"]);
        b.parameter = option<std::string>(x, "parameter", "");
        b.coefficient_names = as<std::vector<std::string>>(x["coefficient_names"]);
        if (designs) b.design = read_matrices(x["design"]);
        if (sampling || use == ModelUse::Prior) {
            b.prior_mean = vector(x["prior_mean"]);
            b.prior_covariance = matrix(x["prior_covariance"]);
        }
        m.fixed.push_back(std::move(b));
    }
    for (SEXP item : List(x["random"])) {
        List x(item);
        RandomTerm t;
        t.name = as<std::string>(x["name"]);
        t.parameter = option<std::string>(x, "parameter", "");
        t.coefficient_names = as<std::vector<std::string>>(x["coefficient_names"]);
        t.grouping_variables = option<std::vector<std::string>>(x, "grouping_variables", {});
        t.level_names = as<std::vector<std::string>>(x["level_names"]);
        if (designs) t.design = read_matrices(x["design"]);
        if ((sampling || evaluation) && x.containsElementNamed("observed")) {
            t.observed = matrix(x["observed"]);
            t.observed_fixed = as<int>(x["observed_fixed"]) - 1;
        }
        if (x.containsElementNamed("covariance_model")) {
            t.covariance.family = Covariance::Custom;
            t.covariance.model = read_covariance_model(x["covariance_model"]);
        } else {
            if (x.containsElementNamed("eta")) {
                t.covariance.family = Covariance::LKJ;
                t.covariance.eta = as<double>(x["eta"]);
            }
            t.covariance.df = option<double>(x, "df", 2);
            t.covariance.scale = x.containsElementNamed("scale") ? vector(x["scale"]) : Vec::Ones(t.dimension());
            if (t.covariance.scale.size() == 1)
                t.covariance.scale = Vec::Constant(t.dimension(), t.covariance.scale[0]);
        }
        if (designs) {
            IntegerVector levels(x["membership"]);
            t.membership.resize(levels.size());
            for (int i = 0; i < levels.size(); ++i)
                t.membership[i] = levels[i] == NA_INTEGER ? -1 : levels[i] - 1;
        }
        m.terms.push_back(std::move(t));
    }
    if (sampling && x.containsElementNamed("associations"))
        for (SEXP item : List(x["associations"])) {
            List a(item);
            m.associations.push_back({as<std::string>(a["name"]), as<int>(a["fixed"]) - 1,
                                      as<int>(a["term"]) - 1, read_matrices(a["maps"])});
        }
    if (sampling && x.containsElementNamed("shifts"))
        for (SEXP item : List(x["shifts"])) {
            List s(item);
            m.shifts.push_back({as<std::string>(s["name"]), as<int>(s["positive"]) - 1,
                                as<int>(s["negative"]) - 1, vector(s["positive_direction"]),
                                vector(s["negative_direction"])});
        }
    if (designs && !evaluation && x.containsElementNamed("design_data") && !Rf_isNull(x["design_data"]))
        m.design_data = data_frame(x["design_data"]);
    if (designs && x.containsElementNamed("linear_offset")) m.linear_offset = matrix(x["linear_offset"]);
    if (use == ModelUse::Reporting && x.containsElementNamed("observation_design")) {
        List layout = x["observation_design"];
        m.reporting.index = read_row_index(layout["index"], m.design_data.rows);
        for (SEXP col : List(layout["columns"])) {
            if (TYPEOF(col) == STRSXP)
                m.reporting.columns.push_back(m.design_data.columns.at(as<std::string>(col)).numeric);
            else if (TYPEOF(col) == RAWSXP) {
                auto& values = m.reporting.columns.emplace_back(Rf_xlength(col));
                std::copy_n(RAW(col), values.size(), values.data());
            } else m.reporting.columns.push_back(vector(col));
        }
        for (SEXP values : List(layout["blocks"])) {
            IntegerMatrix entries(values);
            auto& block = m.reporting.blocks.emplace_back();
            for (int j = 0; j < entries.ncol(); ++j)
                block.push_back({entries(0, j), entries(1, j), entries(2, j)});
        }
    }
    if (use == ModelUse::Reporting && x.containsElementNamed("post_transform"))
        m.post_transform = matrix(x["post_transform"]);
    m.grouping_variables = option<std::vector<std::string>>(x, "grouping_variables", {});
    if (designs && x.containsElementNamed("parameter_links"))
        for (SEXP item : List(x["parameter_links"])) {
            List link(item);
            m.parameter_links.push_back({Link(as<int>(link["link"])),
                as<double>(link["offset"]), as<double>(link["multiplier"])});
        }
    if (designs && x.containsElementNamed("derived"))
        m.derived = read_expressions(x["derived"], m.response_names);
    if (sampling) {
        std::vector<const MappingPlan*> plans;
        if (!providers.empty() && m.derived.empty()) for (int i = 0; i < m.factor_count(); ++i) {
            const auto& f = m.factors[i];
            if (auto plan = observation_plan(providers.at(f.evaluator), f.data_index)) {
                if (plans.empty()) plans.resize(m.factor_count());
                plans[i] = plan;
            }
        }
        m.compile(plans);
    } else {
        m.prepare_draws(use == ModelUse::Prior);
        if (evaluation) m.prepare_factors();
    }
    return m;
}
List cost_list(const Cost &c) {
    return List::create(_["factor_rows"] = double(c.factor_rows),
                        _["observation_rows"] = double(c.observation_rows),
                        _["physical_callbacks"] = double(c.physical_callbacks),
                        _["logical_factor_calls"] = double(c.logical_factor_calls),
                        _["same_factor_grouped_rows"] = double(c.same_factor_grouped_rows),
                        _["callback_seconds"] = c.callback_seconds,
                        _["mean_rows_per_same_factor_call"] = c.mean_batch(),
                        _["grouped_row_fraction"] = c.grouped_fraction());
}
List cost_list(const CostMap &values) {
    List out;
    for (const auto &x : values)
        out[x.first] = cost_list(x.second);
    return out;
}
static std::vector<Likelihood> read_providers(const List& pointers) {
    std::vector<Likelihood> providers;
    for (SEXP x : pointers) {
        if (TYPEOF(x) != EXTPTRSXP || R_ExternalPtrTag(x) != Rf_install(likelihood_pointer_tag))
            stop("native likelihood pointer must carry the BYOM::Likelihood type tag");
        XPtr<Likelihood> p(x);
        if (!p) stop("native likelihood pointer is null; reconstruct the provider");
        providers.push_back(*p);
    }
    return providers;
}
std::vector<Likelihood> likelihood_values(const Model& model, const List& pointers) {
    auto providers = read_providers(pointers);
    for (const auto& f : model.factors)
        if (f.evaluator < 0 || f.evaluator >= int(providers.size()))
            stop("factor requires a likelihood provider");
    return providers;
}
NumericVector draw_array(std::vector<Mat>& trace, const std::vector<std::string>& names) {
    if (trace.empty())
        return NumericVector();
    int c = trace[0].rows(), n = trace.size(), p = trace[0].cols();
    NumericVector out = no_init(R_xlen_t(c) * n * p);
    // Release each iteration once R owns its values.
    for (int t = 0; t < n; ++t) {
        for (int j = 0; j < p; ++j)
            std::copy_n(trace[t].col(j).data(), c,
                        out.begin() + R_xlen_t(c) * (t + R_xlen_t(n) * j));
        trace[t].resize(0, 0);
    }
    out.attr("dim") = IntegerVector::create(c, n, p);
    if (!names.empty())
        out.attr("dimnames") = List::create(R_NilValue, R_NilValue, names);
    return out;
}
std::vector<std::string> fixed_names(const Model &m) {
    std::vector<std::string> out;
    for (const auto &b : m.fixed)
        for (const auto &n : b.coefficient_names)
            out.push_back(b.name + ":" + n);
    return out;
}
std::vector<std::string> effect_names(const Model &m) {
    std::vector<std::string> out;
    for (const auto &t : m.terms)
        for (const auto &g : t.level_names)
            for (const auto &n : t.coefficient_names)
                out.push_back(t.name + ":" + g + ":" + n);
    return out;
}
std::vector<std::string> covariance_names(const Model &m, bool coordinates) {
    std::vector<std::string> out;
    for (const auto &t : m.terms) {
        if (t.covariance.custom()) {
            for (const auto& p : t.covariance.model.parameters)
                for (int index : p.active)
                    out.push_back(t.name + ":coordinate:" + p.name + "[" + std::to_string(index % p.rows + 1) +
                        (p.cols == 1 ? "" : "," + std::to_string(index / p.rows + 1)) + "]");
            continue;
        }
        if (!coordinates) {
            const auto& names = t.coefficient_names;
            for (int i = 0; i < t.dimension(); ++i)
                for (int j = 0; j <= i; ++j)
                    out.push_back(t.name + (i == j ? ":variance:" + names[i] :
                                  ":covariance:" + names[i] + ":" + names[j]));
            continue;
        }
        for (const auto &n : t.coefficient_names)
            out.push_back(t.name + ":log_scale:" + n);
        for (int i = 1; i < t.dimension(); ++i)
            for (int j = 0; j < i; ++j)
                out.push_back(t.name + ":partial:" + t.coefficient_names[i] + ":" +
                              t.coefficient_names[j]);
    }
    return out;
}
List movement_list(const std::map<std::string, Movement> &records) {
    List out;
    for (const auto &x : records)
        out[x.first] = List::create(_["accepted"] = wrap_vector(x.second.accepted),
                                    _["attempted"] = wrap_vector(x.second.attempted),
                                    _["squared_jump_sum"] = wrap_vector(x.second.squared_jump));
    return out;
}
List controller_list(const Model &m, const SamplerRun &run) {
    List terms;
    for (size_t i = 0; i < m.terms.size(); ++i) {
        const auto &t = run.local.terms[i];
        Mat probabilities = t.probabilities;
        if (run.production_started) {
            probabilities.setZero();
            probabilities.col(m.terms[i].local_dimension()).setOnes();
        }
        terms[m.terms[i].name] = List::create(
            _["methods"] = t.methods, _["visits"] = wrap_matrix(t.visits),
            _["scores"] = wrap_matrix(t.scores),
            _["current_scores"] = wrap_matrix(t.current_scores),
            _["uncertainty"] = wrap_matrix(t.uncertainty),
            _["probabilities"] = wrap_matrix(probabilities),
            _["production_updates"] = wrap_matrix(t.production_updates),
            _["production_rows"] = wrap_matrix(t.production_rows), _["drift"] = t.drift);
    }
    List factors;
    for (size_t i = 0; i < run.guidance.history.size(); ++i) {
        const auto &h = run.guidance.history[i];
        factors[m.factors[i].name] = List::create(
            _["seen"] = double(h.seen), _["checked"] = double(h.checked),
            _["unsupported"] = double(h.unsupported), _["attempts"] = double(h.attempts),
            _["accepted"] = double(h.accepted), _["promoted"] = double(h.promoted),
            _["archive_pairs"] = double(h.archived_pairs),
            _["prospective_rows"] = double(h.prospective_rows));
    }
    return List::create(_["windows"] = run.windows.completed, _["window"] = run.windows.length,
                        _["warmup_windows"] = run.local.completed_windows,
                        _["frozen"] = run.local.frozen, _["terms"] = terms,
                        _["guide_updates"] = run.guidance.updates, _["factors"] = factors);
}
} // namespace byom_r
using namespace byom_r;

static auto formula_inputs(const CharacterVector& formulas) {
    std::vector<std::pair<std::string, std::string>> f;
    SEXP raw_names = Rf_getAttrib(formulas, R_NamesSymbol);
    CharacterVector names = Rf_isNull(raw_names) ? CharacterVector(0) : CharacterVector(raw_names);
    for (int i = 0; i < formulas.size(); ++i)
        f.push_back({names.size() ? as<std::string>(names[i]) : "", as<std::string>(formulas[i])});
    return f;
}

// [[Rcpp::export]]
Rcpp::List cpp_compile_formula(Rcpp::CharacterVector formulas, SEXP data,
                               Rcpp::IntegerVector observations, Rcpp::List options,
                               std::string target_id) {
    auto frame = data_frame(data);
    if (observations.size() != frame.rows)
        stop("observation_count must match data rows");
    std::vector<byom::Factor> factors;
    for (int i = 0; i < frame.rows; ++i)
        factors.push_back({std::to_string(i + 1), 0, i, observations[i]});
    byom::FormulaOptions o;
    o.fixed_prior_mean = option<double>(options, "fixed_prior_mean", 0);
    o.fixed_prior_scale = option<double>(options, "fixed_prior_scale", 10);
    o.huang_wand_df = option<double>(options, "huang_wand_df", 2);
    o.huang_wand_scale = option<double>(options, "huang_wand_scale", 1);
    std::vector<std::vector<std::string>> terms;
    if (options.containsElementNamed("projections")) {
        o.outputs = as<std::vector<std::string>>(options["outputs"]);
        List projections = options["projections"];
        CharacterVector names = projections.names();
        for (int i = 0; i < projections.size(); ++i)
            o.projections.emplace(as<std::string>(names[i]), matrix(projections[i]));
    }
    auto model = byom::compile_formula(formula_inputs(formulas), std::move(frame),
                                       std::move(factors), o, &terms);
    List labels = wrap(terms);
    if (o.outputs.empty()) labels.attr("names") = wrap(model.response_names);
    else labels.attr("names") = formulas.names();
    model.target_id = target_id;
    parameter_options(model, options);
    return List::create(_["graph"] = model_list(model), _["fixed_terms"] = labels);
}
// [[Rcpp::export]]
Rcpp::List cpp_compile_graph(Rcpp::List graph, Rcpp::List options = R_NilValue) {
    auto model = model_value(graph);
    if (options.containsElementNamed("crossed")) byom::add_crossed_shifts(model);
    if (options.containsElementNamed("observed")) {
        List observed = options["observed"];
        const double mean = as<double>(options["mean"]), scale = as<double>(options["scale"]);
        for (int i = 0; i < int(model.terms.size()); ++i) {
            if (Rf_isNull(observed[i])) continue;
            NumericMatrix values(observed[i]);
            const int r = values.ncol();
            const auto& term = model.terms[i];
            if (term.covariance.custom() || term.observed.size())
                stop("specify the joint covariance through the covariance argument");
            model.observe(i, as<std::vector<std::string>>(colnames(values)), matrix(values),
                          byom::Vec::Constant(r, mean), byom::Mat::Identity(r, r) * (scale * scale),
                          byom::Vec::Constant(r, term.covariance.scale[0]));
        }
        model.compile();
    }
    parameter_options(model, options);
    if (options.containsElementNamed("report"))
        return List::create(_["graph"] = model_list(model),
                            _["reporting_graph"] = coefficient_report(model, options["report"]));
    return model_list(model);
}
// [[Rcpp::export]]
Rcpp::List cpp_diagnostics(Rcpp::NumericVector values, SEXP covariance_graph = R_NilValue) {
    IntegerVector dimensions = values.attr("dim");
    if (dimensions.size() != 3)
        stop("expected a three-dimensional draw array");
    int c = dimensions[0], n = dimensions[1], p = dimensions[2];
    if (c < 1 || n < 6)
        stop("diagnostics need at least six draws per chain");
    for (double value : values)
        if (!std::isfinite(value)) stop("diagnostic draws must be finite");
    std::vector<byom::Mat> trace(n, byom::Mat(c, p));
    for (int j = 0; j < p; ++j)
        for (int t = 0; t < n; ++t)
            std::copy_n(values.begin() + R_xlen_t(c) * (t + R_xlen_t(n) * j), c,
                        trace[t].col(j).data());
    byom::Vec rhat, ess;
    byom::Vec* rhat_out = c > 1 ? &rhat : nullptr;
    CharacterVector labels;
    if (Rf_isNull(covariance_graph)) {
        byom::sampling_diagnostics(trace, 1, rhat_out, &ess);
        if (values.hasAttribute("dimnames")) {
            List axes = values.attr("dimnames");
            if (!Rf_isNull(axes[2])) labels = axes[2];
        }
    } else {
        const auto model = model_value(List(covariance_graph), ModelUse::Coefficients);
        if (p != model.covariance_dimension) stop("covariance coordinates do not match the model");
        byom::covariance_diagnostics(model, trace, 1, rhat_out, &ess);
        labels = wrap(covariance_names(model, false));
    }
    auto r = rhat_out ? wrap_vector(rhat) : NumericVector(p, NA_REAL);
    auto e = wrap_vector(ess);
    if (labels.size()) {
        r.names() = labels;
        e.names() = labels;
    }
    return List::create(_["rhat"] = r, _["bulk_ess"] = e);
}
namespace {
byom::SamplerOptions sampler_options(const Rcpp::List& options) {
    byom::SamplerOptions o;
    auto integer_option = [&](const char *name, int fallback) {
        double x = option<double>(options, name, fallback);
        if (!std::isfinite(x) || x != std::floor(x) || x > std::numeric_limits<int>::max() ||
            x < std::numeric_limits<int>::min())
            stop(std::string(name) + " must be an integer");
        return int(x);
    };
    auto target = [&](const char* name, std::optional<double>& value) {
        if (!options.containsElementNamed(name)) return;
        if (Rf_isNull(options[name])) value.reset();
        else value = as<double>(options[name]);
    };
    target("rhat", o.rhat);
    target("ess", o.ess);
    o.iterations = integer_option("iterations", o.iterations);
    if (options.containsElementNamed("max_iterations") && !Rf_isNull(options["max_iterations"]))
        o.max_iterations = integer_option("max_iterations", o.iterations);
    o.chains = integer_option("chains", o.chains);
    o.cores = integer_option("cores", o.cores);
    o.warmup = integer_option("warmup", o.warmup);
    o.checkpoint_every = integer_option("checkpoint_every", o.checkpoint_every);
    o.seed = checked_seed(option<double>(options, "seed", o.seed));
    o.adapt = integer_option("adapt", o.adapt);
    o.collapsed_batch = integer_option("collapsed_batch", o.collapsed_batch);
    o.transport_acceptance = option<double>(options, "transport_acceptance", o.transport_acceptance);
    o.coordinate_acceptance = option<double>(options, "coordinate_acceptance", o.coordinate_acceptance);
    o.gradients = option<bool>(options, "gradients", o.gradients);
    o.joint_hmc = option<bool>(options, "joint_hmc", o.joint_hmc);
    o.store_predictors = option<bool>(options, "store_predictors", o.store_predictors);
    o.resume = option<bool>(options, "resume", o.resume);
    o.checkpoint = option<std::string>(options, "checkpoint", o.checkpoint);
    return o;
}
List parameter_draws(const byom::Model& model, byom::Draws& draws) {
    return List::create(_["fixed"] = draw_array(draws.fixed, fixed_names(model)),
                        _["effects"] = draw_array(draws.effects, effect_names(model)),
                        _["covariance_coordinates"] = draw_array(draws.covariance_coordinates, covariance_names(model, true)));
}

List stopping_summary(const byom::Model& model, const byom::SamplerOptions& o,
                      const byom::SamplerRun& run) {
    const bool monitored = (o.rhat || o.ess) && (model.fixed_dimension || model.effect_dimension);
    const auto& check = run.stopping;
    return List::create(
        _["reason"] = !monitored ? "iterations" : check.met ? "targets" : "max_iterations",
        _["iterations"] = int(run.draws.fixed.size()),
        _["max_rhat"] = std::isnan(check.max_rhat) ? NA_REAL : check.max_rhat,
        _["min_bulk_ess"] = std::isnan(check.min_bulk_ess) ? NA_REAL : check.min_bulk_ess);
}

Rcpp::List sampler_result(const byom::Model& model, const byom::SamplerOptions& o,
                          byom::SamplerRun& run) {
    std::vector<std::string> factor_names;
    for (const auto &f : model.factors)
        factor_names.push_back(f.name);
    List draw_values = parameter_draws(model, run.draws);
    draw_values["log_likelihood"] = draw_array(run.draws.loglik, factor_names);
    draw_values.push_back(R_NilValue, "predictors");
    if (o.store_predictors) {
        int c = o.chains, n = run.draws.fixed.size(), F = model.factor_count(), p = model.response_count();
        NumericVector values = no_init(R_xlen_t(c) * n * F * p);
        for (int t = 0; t < n; ++t) {
            for (int f = 0; f < F; ++f)
                for (int j = 0; j < p; ++j)
                    std::copy_n(run.draws.predictors[t][f].col(j).data(), c,
                                values.begin() + R_xlen_t(c) * (t + R_xlen_t(n) * (f + R_xlen_t(F) * j)));
            run.draws.predictors[t].clear();
        }
        values.attr("dim") = IntegerVector::create(c, n, F, p);
        draw_values["predictors"] = values;
    }
    List tuning;
    for (size_t i = 0; i < model.terms.size(); ++i)
        tuning[model.terms[i].name] =
            List::create(_["step_size"] = run.transport[i].step_size,
                         _["coordinate_step_size"] = wrap_vector(run.transport[i].steps),
                         _["coordinate_frequency"] = run.transport[i].frequency,
                         _["collapsed_frequency"] = run.sweep_allocation[i].collapsed,
                         _["conditional_sweeps"] = run.sweep_allocation[i].production[0],
                         _["collapsed_sweeps"] = run.sweep_allocation[i].production[1],
                         _["batch_attempted"] = double(run.sweep_allocation[i].batch_attempted),
                         _["batch_accepted"] = double(run.sweep_allocation[i].batch_accepted),
                         _["counts"] = wrap(run.transport[i].diagnostics.named()));
    NumericVector axis_probability(run.axes.cumulative.size());
    for (int j = 0; j < axis_probability.size(); ++j)
        axis_probability[j] = run.axes.cumulative[j] - (j ? run.axes.cumulative[j-1] : 0.);
    NumericVector axis_width = wrap_vector(run.axes.width);
    CharacterVector axis_names = wrap(run.axes.names);
    axis_width.names() = axis_names;
    axis_probability.names() = axis_names;
    const Vec& frequency = run.fixed_allocation.probability;
    NumericVector fixed_frequency(frequency.data(), frequency.data() + frequency.size());
    CharacterVector fixed_blocks;
    for (const auto& b : model.fixed) fixed_blocks.push_back(b.name);
    fixed_frequency.names() = fixed_blocks;
    List stability(run.stability.history.size());
    for (size_t i = 0; i < run.stability.history.size(); ++i) {
        const auto &s = run.stability.history[i];
        stability[i] = List::create(_["sweep"] = s.sweep, _["regret"] = s.regret,
                                    _["tail"] = s.tail, _["stopped"] = s.stop);
    }
    auto learning = [](const byom::PhaseLearning& phase, int iterations, int limit) {
        return List::create(_["iterations"] = iterations, _["limit"] = limit, _["check_seconds"] = phase.seconds,
                            _["stopped_early"] = phase.stopped && iterations < limit);
    };
    auto table = [](const std::vector<byom::Vec>& rows, CharacterVector names) {
        NumericMatrix out(rows.size(), names.size());
        for (size_t i = 0; i < rows.size(); ++i)
            for (int j = 0; j < out.ncol(); ++j) out(i,j) = rows[i][j];
        colnames(out) = names;
        return out;
    };
    List warmup = learning(run.warmup_learning, run.warmup_completed, o.warmup);
    warmup["history"] = table(run.warmup_learning.history, CharacterVector::create(
        "iteration", "rhat", "bulk_ess", "folded_ess", "tuning_change", "stable_windows"));
    List adaptation = learning(run.adapt_learning, run.adapt_completed, o.adapt);
    adaptation["activated"] = run.training.activated;
    adaptation["reviews"] = table(run.training.reviews, CharacterVector::create(
        "iteration", "rhat", "guide_gain", "population_gain", "hmc_gain", "transport_gain", "improving", "refitted"));
    List directional;
    const auto& dir = run.directional;
    if (dir.association >= 0) {
        const auto& a = model.associations[dir.association];
        NumericVector u = wrap_vector(dir.effects);
        u.names() = wrap(model.terms[a.term].coefficient_names);
        directional = List::create(_["term"] = model.terms[a.term].name, _["direction"] = u,
            _["width"] = dir.width, _["mean_frequency"] = dir.mean_frequency,
            _["covariance_frequency"] = dir.row_frequency, _["coherence"] = dir.coherence,
            _["window_pairs"] = dir.pairs, _["log_efficiency_gain"] = dir.pairs ? dir.log_gain / dir.pairs : NA_REAL);
    }
    List result = List::create(
        _["directional"] = directional,
        _["draws"] = draw_values, _["cost"] = cost_list(run.cost),
        _["stage_cost"] = cost_list(run.stage_cost), _["kernel_cost"] = cost_list(run.kernel_cost),
        _["factor_cost"] = cost_list(run.factor_cost),
        _["evaluator_cost"] = cost_list(run.evaluator_cost),
        _["fixed_acceptance"] = movement_list(run.fixed_movement),
        _["local_hmc_frequency"] = run.local_hmc.frequency,
        _["local_hmc_steps"] = run.local_hmc.frequency ? run.local_hmc.steps : 0,
        _["population_axes"] = List::create(_["step_size"] = axis_width,
                                            _["probability"] = axis_probability),
        _["fixed_frequency"] = fixed_frequency,
        _["term_acceptance"] = movement_list(run.term_movement),
        _["mechanism_diagnostics"] = controller_list(model, run),
        _["transport_diagnostics"] = tuning,
        _["learning"] = List::create(_["warmup"] = warmup, _["adapt"] = adaptation),
        _["construction"] = List::create(
            _["sweeps"] = run.population_sweeps,
            _["reference_fits"] = double(run.population_reference_fits),
            _["bracket_steps"] = double(run.population_brackets), _["stability"] = stability),
        _["wall_seconds"] = run.wall_seconds);
    const double n = run.draws.fixed.size();
    auto fixed_mean = wrap_vector(run.sums.fixed / n);
    auto effect_mean = wrap_vector(run.sums.effects / n);
    fixed_mean.names() = fixed_names(model);
    effect_mean.names() = effect_names(model);
    List covariance;
    for (size_t i = 0; i < model.terms.size(); ++i) {
        const auto& term = model.terms[i];
        NumericMatrix sigma = wrap_matrix(run.sums.covariance[i] / n);
        sigma.attr("dimnames") = List::create(term.coefficient_names, term.coefficient_names);
        covariance[term.name] = sigma;
    }
    result["posterior_mean"] = List::create(_["fixed"] = fixed_mean, _["effects"] = effect_mean,
        _["covariance"] = covariance, _["intermediate_per_chain"] = double(run.sums.intermediate));
    result["stopping"] = stopping_summary(model, o, run);
    result["centering"] = centering_columns(model);
    const auto& ladder = run.tempering;
    NumericVector powers(ladder.hot.size() + 1, 1.);
    for (size_t j = 0; j < ladder.hot.size(); ++j) powers[j+1] = ladder.hot[j].state.beta;
    List modes;
    for (const auto& move : run.modes) {
        const auto& term = model.terms[move.term];
        modes.push_back(List::create(_["term"] = term.name, _["level"] = term.level_names[move.level],
            _["block"] = move.block + 1, _["components"] = move.modes.size(),
            _["attempts"] = double(move.attempts), _["accepted"] = double(move.accepted)));
    }
    result["exploration"] = List::create(_["modes"] = modes, _["powers"] = powers,
        _["swap_attempts"] = wrap_vector(ladder.attempts), _["swaps"] = wrap_vector(ladder.accepted));
    List transports;
    CharacterVector guides;
    for (int i = 0; i < int(run.local_hmc.charts.size()); ++i)
        if (!run.local_hmc.charts[i].scores.empty()) guides.push_back(model.terms[i].name);
    for (const auto& g : run.gradient_transport) {
        const auto& term = model.terms[model.associations[g.association].term];
        double additional = 0;
        for (const auto& d : g.directions) additional += d.additional;
        transports.push_back(List::create(_["term"] = term.name, _["frequency"] = g.frequency,
            _["additional"] = additional, _["attempts"] = double(g.attempts),
            _["accepted"] = double(g.accepted)));
    }
    if (guides.size() || transports.size()) {
        List exploration = result["exploration"];
        exploration["score_guides"] = guides;
        exploration["gradient_transport"] = transports;
        result["exploration"] = exploration;
    }
    if (run.joint.association >= 0) {
        const auto& h = run.joint;
        const auto& t = model.terms[model.associations[h.association].term];
        CharacterVector block;
        for (int i : h.block) block.push_back(t.coefficient_names[i]);
        List exploration = result["exploration"];
        exploration["joint_hmc"] = List::create(_["term"] = t.name, _["block"] = block,
            _["rank"] = h.rank, _["numerical"] = h.numerical,
            _["step"] = h.step, _["rotation"] = h.rotation,
            _["attempts"] = double(h.attempts), _["accepted"] = double(h.accepted));
        result["exploration"] = exploration;
    }
    if (!run.local_transport.empty()) {
        NumericMatrix fit = wrap_matrix(run.local_transport.diagnostics());
        colnames(fit) = CharacterVector::create("term", "level", "block", "nonlinear_components",
            "context_ridge", "context_gain", "guided_weight",
                "powered_guided_weight", "sheared_guided_weight",
                "learned_df", "powered_guided_df", "sheared_guided_df", "affine_guided_weight");
        result["local_transport_fit"] = fit;
    }
    return result;
}

} // namespace

// [[Rcpp::export]]
Rcpp::List cpp_sampler_defaults() {
    const byom::SamplerOptions o;
    return List::create(_["chains"] = o.chains, _["warmup"] = o.warmup, _["seed"] = double(o.seed),
        _["adapt"] = o.adapt, _["store_predictors"] = o.store_predictors,
        _["checkpoint_every"] = o.checkpoint_every, _["resume"] = o.resume, _["cores"] = o.cores,
        _["transport_acceptance"] = o.transport_acceptance, _["coordinate_acceptance"] = o.coordinate_acceptance,
        _["collapsed_batch"] = o.collapsed_batch, _["joint_hmc"] = o.joint_hmc, _["gradients"] = o.gradients,
        _["rhat"] = o.rhat ? wrap(*o.rhat) : R_NilValue,
        _["ess"] = o.ess ? wrap(*o.ess) : R_NilValue, _["max_iterations"] = R_NilValue);
}

// [[Rcpp::export]]
Rcpp::List cpp_sample(Rcpp::List graph, Rcpp::List likelihoods, Rcpp::List options) {
    auto providers = read_providers(likelihoods);
    auto model = model_value(graph, ModelUse::Sampling, providers);
    byom::Scorer scorer(model, std::move(providers));
    auto o = sampler_options(options);
    bool progress = option<bool>(options, "progress", false);
    int report = 0;
    auto run = byom::sample_mcmc(model, scorer, o, [&](byom::Stage stage, int iteration) {
        Rcpp::checkUserInterrupt();
        if (progress && (stage == byom::Stage::production ? iteration >= report : iteration % 100 == 0)) {
            Rcpp::Rcout << stage_name(stage) << ": " << iteration << "\n";
            if (stage == byom::Stage::production) report = iteration + 100;
        }
    });
    return sampler_result(model, o, run);
}

namespace {
// Keep R objects and prepared likelihoods on the calling thread. Only the
// numerical fit runs in the background, in its own part of the thread budget.
struct Refit {
    using Storage = byom::SamplerOptions::LogLikelihood;
    List input;
    std::vector<byom::Likelihood> providers;
    byom::Model model;
    byom::SamplerOptions options;
    bool native;
    byom::Vec truth;
    byom::SamplerRun run;
    std::string error;
    double score = 0;
    int index;

    Refit(List data, int i, const byom::SamplerOptions& settings)
        : input(data), providers(read_providers(input["pointers"])),
          model(model_value(List(input["graph"]), ModelUse::Sampling, providers)), options(settings), index(i) {
        native = std::all_of(providers.begin(), providers.end(),
            [](const auto& p) { return bool(p.evaluate_worker); });
        options.log_likelihood = Storage::None;
        if (input.containsElementNamed("truth")) {
            truth = byom_r::vector(input["truth"]);
            if (truth.size() != model.fixed_dimension + model.effect_dimension)
                stop("Generating coefficients do not match the model");
            options.log_likelihood = Storage::Total;
        }
    }

    // Training history is released before sampling. Reserve space for the
    // larger phase, plus the observation data and mapped parameters.
    int concurrency(double bytes, int count) const {
        if (!native) return 1;
        const double columns = model.fixed_dimension + model.effect_dimension + model.covariance_dimension;
        const double factors = model.factor_count(), inputs = model.response_count();
        const double draws = options.draw_limit() *
            (options.chains * (columns + 1) + 4 * sizeof(byom::Mat) / sizeof(double));
        const int training = std::min(options.adapt, byom::MapTraining::capacity) + byom::MapTraining::window;
        const double history = options.chains * (columns + factors) * training;
        const double guides = factors * 3 * byom::GuideController::capacity * (2 * inputs + 2);
        double observations = 0;
        for (const auto& f : model.factors) observations += f.observations;
        const double size = sizeof(double) * (std::max(draws, history + guides) + observations * (1 + inputs));
        return int(std::clamp(bytes / size, 1., double(std::min(count, options.cores))));
    }

    void fit(bool study, const byom::Progress& progress) {
        byom::Scorer scorer(model, std::move(providers), options.cores, native ? 0 : -1);
        try {
            tbb::task_arena pool(options.cores);
            pool.execute([&] {
                run = byom::sample_in_pool(model, scorer, options, progress);
                if (options.log_likelihood == Storage::Total) {
                    auto inputs = model.predictors(truth.head(model.fixed_dimension).transpose(),
                                                   truth.tail(model.effect_dimension).transpose());
                    score = scorer.panel(inputs, "sbc", byom::Stage::production).sum();
                }
            });
        } catch (const std::runtime_error& e) {
            if (!study) throw;
            error = e.what();
        }
        run.cost = scorer.cost;
    }

    List result() {
        List out = List::create(_["cost"] = cost_list(run.cost), _["wall_seconds"] = run.wall_seconds);
        if (!error.empty()) out["error"] = error;
        else {
            out["draws"] = parameter_draws(model, run.draws);
            out["stopping"] = stopping_summary(model, options, run);
            if (options.log_likelihood == Storage::Total) {
                out["log_likelihood"] = draw_array(run.draws.loglik, {"log_likelihood"});
                out["true_log_likelihood"] = score;
            }
        }
        return out;
    }
};
}

// [[Rcpp::export(rng = false)]]
Rcpp::List cpp_sample_refits(Rcpp::List options, Rcpp::NumericVector seeds, double memory,
                             Rcpp::Function prepare, Rcpp::Function finish) {
    auto o = sampler_options(options);
    if (o.cores < 1 || o.chains < 1) stop("invalid refit counts");
    const int count = seeds.size();
    List results(count);
    const bool study = option<bool>(options, "study", false);
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, o.cores);
    std::mutex mutex;
    std::condition_variable done;
    std::deque<int> ready;
    std::atomic<bool> cancel{false};
    int width = 1, active = 0, next = 0;
    std::vector<std::unique_ptr<Refit>> jobs;
    // Futures join before any provider, R object or completion queue is released.
    std::vector<std::future<void>> workers;
    // Give each slot a disjoint range, distributing extra threads to the first slots.
    auto first = [&](int slot) { return slot * (o.cores / width) + std::min(slot, o.cores % width); };
    auto threads = [&](int slot) { return first(slot + 1) - first(slot); };
    auto complete = [&](int slot) {
        auto& job = *jobs[slot];
        const int i = job.index;
        List input = job.input, result = job.result();
        jobs[slot].reset();
        results[i] = finish(i + 1, input, result, first(slot), threads(slot));
    };
    auto submit = [&](int slot) {
        while (next < count) {
            const int i = next++;
            List input = prepare(i + 1, first(slot), threads(slot));
            if (input.containsElementNamed("error")) {
                results[i] = input;
                continue;
            }
            auto job = std::make_unique<Refit>(input, i, o);
            if (jobs.empty()) {
                width = job->concurrency(memory, count - i);
                jobs.resize(width);
                workers.resize(width);
            }
            job->options.seed = checked_seed(seeds[i]);
            job->options.cores = threads(slot);
            // Study likelihoods are fresh. Fold masks share the original
            // provider, prepared once with distinct worker ranges per slot.
            for (auto& p : job->providers) {
                if (p.prepare && (study || i == 0)) p.prepare(study ? job->options.cores : o.cores);
                p.prepare = {};
            }
            jobs[slot] = std::move(job);
            if (width == 1 || !jobs[slot]->native) {
                jobs[slot]->fit(study, [](byom::Stage, int) { Rcpp::checkUserInterrupt(); });
                complete(slot);
                continue;
            }
            workers[slot] = std::async(std::launch::async, [&, slot] {
                std::exception_ptr error;
                try {
                    jobs[slot]->fit(study, [&](byom::Stage, int) {
                        if (cancel.load(std::memory_order_relaxed)) throw std::runtime_error("interrupted");
                    });
                } catch (...) { error = std::current_exception(); }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    ready.push_back(slot);
                }
                done.notify_one();
                if (error) std::rethrow_exception(error);
            });
            ++active;
            break;
        }
    };
    try {
        submit(0);
        for (int slot = 1; slot < width && next < count; ++slot) submit(slot);
        while (active) {
            std::unique_lock<std::mutex> lock(mutex);
            while (!done.wait_for(lock, std::chrono::milliseconds(100), [&] { return !ready.empty(); }))
                Rcpp::checkUserInterrupt();
            int slot = ready.front();
            ready.pop_front();
            lock.unlock();
            --active;
            workers[slot].get();
            Rcpp::checkUserInterrupt();
            complete(slot);
            submit(slot);
        }
    } catch (...) {
        cancel = true;
        throw;
    }
    return results;
}
