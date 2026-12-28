#include "r_api.h"
#include <byom/mapping_api.hpp>
#include <byom/latent.hpp>

using namespace Rcpp;
using namespace byom;

namespace {
struct Worker {
    MappingScratch scratch;
    Vec coefficients, gradient;
    Mat parameters;
    std::vector<double> ll;
};

struct Factor {
    MappingPlan plan;
    Marginal latent;
    std::vector<int> index;
    std::vector<Worker> workers;

    void prepare(int slots, const Vec& coefficients) {
        while (int(workers.size()) < slots) {
            auto& w = workers.emplace_back();
            plan.prepare(w.scratch);
            w.coefficients = coefficients;
            w.parameters.resize(plan.rows, plan.output_names.size());
            w.ll.resize(index.size());
        }
    }

    void simulate(const Observations& obs, Vec coefficients, const Mat& rows,
                  RNG& rng, const Simulation& out) const {
        MappingCursor cursor;
        plan.prepare(cursor);
        auto* z = latent.signal(cursor);
        if (z) z->rng = &rng;
        if (auto* chain = latent.states(cursor)) chain->rng = &rng;
        Mat params(plan.rows, plan.output_names.size());
        for (int i = 0; i < rows.rows(); ++i) {
            coefficients.head(rows.cols()) = rows.row(i).transpose();
            plan.reset(cursor);
            for (int t = 0; t < int(index.size()); ++t) {
                for (int r = latent.offsets[t]; r < latent.offsets[t+1]; ++r)
                    plan.evaluate_row(coefficients, cursor, r, params.middleRows(r,1));
                if (z) out(i,t,obs.outcomes.size()) = z->y;
            }
            obs.simulate(index, latent.offsets, params, rng, out, i);
        }
    }
};

struct Provider {
    Observations obs;
    Vec coefficients;
    std::vector<Factor> factors;
    std::unique_ptr<Quadrature> grid;
    std::vector<MarginalScratch> scratch;

    void prepare(int n) {
        if (n <= int(scratch.size())) return;
        scratch.resize(n);
        for (auto& f : factors) f.prepare(n, coefficients);
    }

    template<bool Gradient = false>
    Vec score(int id, const Mat& rows, int worker, Mat* gradient = nullptr, Mat* pointwise = nullptr) {
        auto& f = factors[id];
        auto& w = f.workers[worker];
        auto& work = scratch[worker];
        Vec values(rows.rows());
        if (pointwise) pointwise->resize(rows.rows(), f.index.size());
        auto map = [&](bool first) {
            if (first) f.plan.evaluate_into(w.coefficients, w.scratch, w.parameters.data());
            else f.plan.refresh(w.coefficients, w.scratch, w.parameters.data());
        };
        auto evaluate = [&](const int*) {
            if constexpr (Gradient) work.derivative.resize(w.parameters.rows(), w.parameters.cols());
            obs.evaluate(f.index, f.latent.offsets, w.parameters, w.ll.data(), Gradient ? &work.derivative : nullptr);
        };
        auto reverse = [&](const Mat& seed, Vec& g) { f.plan.pullback(w.scratch, seed.data(), g); };
        for (int i = 0; i < rows.rows(); ++i) {
            w.coefficients.head(rows.cols()) = rows.row(i).transpose();
            if (f.latent.hmm || grid) {
                values[i] = f.latent.evaluate<Gradient>(w.scratch, work, grid.get(), neg_inf, w.ll,
                                                       &w.gradient, map, evaluate, reverse);
            } else {
                map(true);
                evaluate(nullptr);
                values[i] = Eigen::Map<Vec>(w.ll.data(),w.ll.size()).sum();
                if constexpr (Gradient) reverse(work.derivative,w.gradient);
            }
            if constexpr (Gradient) gradient->row(i) = w.gradient.head(rows.cols()).transpose();
            if (pointwise) pointwise->row(i) = Eigen::Map<Vec>(w.ll.data(),w.ll.size()).transpose();
        }
        return values;
    }
};
}

// [[Rcpp::export]]
SEXP cpp_observations(List spec, List specs, Rcpp::DataFrame data, SEXP pointer, std::string mode) {
    auto p = std::make_shared<Provider>();
    std::unique_ptr<ObservationMapping> report;
    if (mode == "mapping") report = std::make_unique<ObservationMapping>();
    else {
        if (TYPEOF(pointer) != EXTPTRSXP || R_ExternalPtrTag(pointer) != Rf_install(observation_tag) ||
            !R_ExternalPtrAddr(pointer)) stop("Expected a byom::Observations provider.");
        p->obs = *XPtr<Observations>(pointer);
        if (!p->obs.evaluate || p->obs.parameters.empty()) stop("Supply observation parameters and an evaluator.");
    }
    auto names = as<std::vector<std::string>>(spec["coefficients"]);
    NumericVector constants = spec["constants"];
    p->coefficients = Vec::Zero(names.size()+constants.size());
    if (constants.size()) {
        auto fixed = as<std::vector<std::string>>(constants.names());
        names.insert(names.end(),fixed.begin(),fixed.end());
        p->coefficients.tail(constants.size()) = Eigen::Map<Vec>(constants.begin(),constants.size());
    }
    std::vector<LinkTransform> links;
    List definitions = spec["links"];
    for (SEXP item : definitions) {
        List x(item);
        links.push_back({Link(as<int>(x["link"])),as<double>(x["offset"]),as<double>(x["multiplier"])});
    }
    for (int i = 0; i < specs.size(); ++i) {
        List part = specs[i];
        auto plan = coefficient_mapping(names, byom_r::read_designs(part["designs"]), links);
        if (Rf_length(spec["derived"])) mapping_api().derive(&plan,spec["derived"]);
        if (!Rf_isNull(spec["post"])) {
            NumericMatrix a = spec["post"];
            plan.operations.push_back(post_transform_operation(as<std::vector<std::string>>(colnames(a)),byom_r::matrix(a)));
        }
        part["measurement"] = spec["measurement"];
        part["hmm"] = spec["hmm"];
        part["multipliers"] = spec["multipliers"];
        Marginal latent;
        latent.attach(plan,part,data);
        if (report) {
            auto natural = plan.output_names;
            for (auto& key : plan.output_names) key = "linear:" + key;
            plan.output_names.insert(plan.output_names.end(),natural.begin(),natural.end());
            plan.compile();
            report->plans.push_back(std::move(plan));
            report->rows.push_back(as<std::vector<int>>(part["rows"]));
            for (auto& row : report->rows.back()) --row;
            report->groups.push_back(i);
        } else {
            auto& f = p->factors.emplace_back();
            plan.output_names = p->obs.parameters;
            plan.compile();
            latent.bind(plan);
            f.index = as<std::vector<int>>(part["index"]);
            for (auto& t : f.index) --t;
            latent.observations(as<std::vector<int>>(part["offsets"]),std::vector<int>(f.index.size(),1));
            f.latent = std::move(latent);
            f.plan = std::move(plan);
        }
    }
    if (report) {
        report->coefficients = p->coefficients;
        return XPtr<ObservationMapping>(report.release(),true,Rf_install("byom_observation_mapping"));
    }
    if (mode == "simulate") {
        auto s = std::make_unique<Simulator>();
        s->outcomes = p->obs.outcomes;
        if (!Rf_isNull(spec["measurement"])) s->outcomes.push_back(as<std::string>(List(spec["measurement"])["column"]));
        if (!p->obs.simulate) stop("This observation provider has no simulator.");
        for (const auto& f : p->factors) s->observations.push_back(f.index.size());
        s->simulate = [p](int f, const Mat& rows, RNG& rng, const Simulation& out) {
            p->factors[f].simulate(p->obs,p->coefficients,rows,rng,out);
        };
        return XPtr<Simulator>(s.release(),true,Rf_install(simulator_pointer_tag),pointer);
    }
    if (!Rf_isNull(spec["measurement"])) p->grid.reset(new Quadrature(spec["measurement"]));
    p->prepare(1);
    auto l = std::make_unique<Likelihood>();
    l->prepare = [p](int n) { p->prepare(n); };
    l->evaluate = [p](int f, const Mat& x) { return p->score(f,x,0); };
    l->evaluate_worker = [p](int f, const Mat& x, int w) { return p->score(f,x,w); };
    if (p->obs.differentiable && std::all_of(p->factors.begin(),p->factors.end(),[](auto& f){return f.plan.differentiable();}))
        l->gradient = [p](int f,const Mat& x,int w, Mat& g) { return p->score<true>(f,x,w,&g); };
    l->pointwise = [p](int f, const Mat& x, int w) {
        Mat points;
        p->score(f,x,w,nullptr,&points);
        return points;
    };
    XPtr<Likelihood> result(l.release(),true,Rf_install(likelihood_pointer_tag),pointer);
    if (const auto& chain = p->factors.front().latent.hmm)
        attach_smoother(result, *chain, [p](int f, const Mat& x, Mat& total) {
            if (!std::isfinite(p->score(f,x,0)[0])) stop("Zero likelihood for a posterior draw.");
            auto& factor = p->factors[f];
            factor.latent.accumulate(factor.workers[0].scratch,total);
        });
    result.attr("simulator") = bool(p->obs.simulate);
    result.attr("outcomes") = wrap(p->obs.outcomes);
    return result;
}
