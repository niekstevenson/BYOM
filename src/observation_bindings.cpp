#include "r_api.h"
#include <byom/mapping_api.hpp>
#include <byom/latent.hpp>
#include <byom/parallel.hpp>
#include <tbb/global_control.h>

using namespace Rcpp;
using namespace byom;

namespace {
void simulate(const ObservationModel& model, int id, const Mat& rows,
              RNG& rng, const Simulation& out) {
    const auto& [plan, latent, index] = model.factors[id];
    const auto& obs = model.obs;
    Vec coefficients = model.coefficients;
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

struct Worker {
    MappingScratch scratch;
    Vec coefficients;
    Mat parameters;
    std::vector<double> ll;
};

// Plain providers need only a vector sum. Touch derivative rows only for
// observations whose contribution was clipped or repeated.
template<bool Gradient>
double total_loglik(const Marginal& layout, double floor, std::vector<double>& ll, Mat& derivative) {
    const double* counts = layout.counts.data();
    if (!counts && floor == neg_inf) return Eigen::Map<Vec>(ll.data(),ll.size()).sum();
    double total = 0;
    for (int t = 0; t < int(ll.size()); ++t) {
        const double weight = counts ? counts[t] : 1;
        const bool active = std::isfinite(ll[t]) && ll[t] > floor;
        if (!active) ll[t] = floor;
        total += weight * ll[t];
        if constexpr (Gradient) {
            if (active && weight == 1) continue;
            const auto& offset = layout.offsets;
            auto block = derivative.middleRows(offset[t],offset[t+1]-offset[t]);
            if (active) block *= weight;
            else block.setZero();
        }
    }
    return total;
}

struct Provider : ObservationModel {
    std::vector<std::vector<Worker>> workers;
    std::vector<MarginalScratch> scratch;
    int threads = 1;

    explicit Provider(ObservationModel&& model) : ObservationModel(std::move(model)), workers(factors.size()) {}

    void prepare(int n) {
        threads = std::min<std::size_t>(n, tbb::global_control::active_value(
            tbb::global_control::max_allowed_parallelism));
        if (int(scratch.size()) == n) return;
        if (obs.prepare) obs.prepare(n);
        scratch.resize(n);
        for (int id = 0; id < int(factors.size()); ++id) {
            const auto& f = factors[id];
            if (f.index.empty()) continue;
            auto& pool = workers[id];
            int first = pool.size();
            pool.resize(n);
            for (int slot = first; slot < n; ++slot) {
                auto& w = pool[slot];
                f.plan.prepare(w.scratch);
                w.coefficients = coefficients;
                w.parameters.resize(f.plan.output_count(), f.plan.output_names.size());
                w.ll.resize(f.index.size());
            }
        }
    }

    template<bool Gradient = false>
    Vec score(int id, const Mat& rows, int slot, Mat* gradient = nullptr,
              Mat* pointwise = nullptr, ProposalBatch batch = {}) {
        const auto& f = factors[id];
        if (pointwise) pointwise->resize(rows.rows(), f.index.size());
        if (f.index.empty()) {
            if constexpr (Gradient) gradient->setZero();
            return Vec::Zero(rows.rows());
        }
        Vec values(rows.rows());
        const int count = slot < 0 ? std::min<int>(threads,rows.rows()) : 1;
        auto run = [&](int part) {
            const int worker = slot < 0 ? part : slot;
            auto& w = workers[id][worker];
            auto& work = scratch[worker];
            auto* proposal = w.scratch.proposal.get();
            // Shared histories borrow the scorer's current states only during this call.
            struct Reset {
                ProposalBatch* p;
                ~Reset() { if (p) *p = {}; }
            } reset{proposal};
            if (proposal) *proposal = batch;
            ObservationBatch context{id, worker, f.index, f.latent.offsets, nullptr};
            auto map = [&](bool first) {
                if (first) f.plan.evaluate_into(w.coefficients, w.scratch, w.parameters.data());
                else f.plan.refresh(w.coefficients, w.scratch, w.parameters.data());
            };
            auto evaluate = [&](const int* finished) {
                context.finished = finished;
                if constexpr (Gradient) work.derivative.resize(w.parameters.rows(),w.parameters.cols());
                obs.evaluate(context, w.parameters, w.ll, Gradient ? &work.derivative : nullptr);
            };
            auto reverse = [&](const Mat& seed, Vec& g) { f.plan.pullback(w.scratch, seed.data(), g); };
            auto& g = work.gradient;
            const int end = rows.rows()*(part+1)/count;
            for (int i = rows.rows()*part/count; i < end; ++i) {
                if (proposal) proposal->row = batch.row + i;
                w.coefficients.head(rows.cols()) = rows.row(i).transpose();
                if (f.latent.hmm || grid) {
                    values[i] = f.latent.evaluate<Gradient>(w.scratch, work, grid.get(), obs.floor, w.ll,
                                                           &g, w.parameters.data(), map, evaluate, reverse);
                } else {
                    map(true);
                    evaluate(nullptr);
                    values[i] = total_loglik<Gradient>(f.latent, obs.floor, w.ll, work.derivative);
                    if constexpr (Gradient) reverse(work.derivative,g);
                }
                if constexpr (Gradient) gradient->row(i) = g.head(rows.cols()).transpose();
                if (pointwise) pointwise->row(i) = Eigen::Map<Vec>(w.ll.data(),w.ll.size()).transpose();
            }
        };
        if (count == 1) run(0);
        else parallel_for(count, count, run);
        return values;
    }
};
} // namespace

namespace byom_r {
SEXP observation_likelihood(ObservationModel&& model) {
    auto p = std::make_shared<Provider>(std::move(model));
    p->prepare(1);
    auto l = std::make_unique<Likelihood>();
    l->prepare = [p](int n) { p->prepare(n); };
    l->evaluate = [p](int f, const Mat& x) { return p->score(f,x,-1); };
    l->evaluate_worker = [p](int f, const Mat& x, int w) { return p->score(f,x,w); };
    if (std::any_of(p->workers.begin(), p->workers.end(), [](const auto& pool) {
            return !pool.empty() && pool.front().scratch.proposal;
        }))
        l->propose = [p](int f, const Mat& x, int w, const ProposalBatch& batch) {
            return p->score(f,x,w,nullptr,nullptr,batch);
        };
    if (p->obs.differentiable && std::all_of(p->factors.begin(),p->factors.end(),[](const auto& f) {
            return f.index.empty() || f.plan.differentiable();
        }))
        l->gradient = [p](int f,const Mat& x,int w, Mat& g) { return p->score<true>(f,x,w,&g); };
    l->pointwise = [p](int f, const Mat& x, int w) {
        Mat points;
        p->score(f,x,w,nullptr,&points);
        return points;
    };
    XPtr<Likelihood> result(l.release(),true,Rf_install(likelihood_pointer_tag));
    for (const auto& factor : p->factors) if (factor.latent.hmm) {
        attach_smoother(result, *factor.latent.hmm, [p](int f, const Mat& x, Mat& total) {
            if (!std::isfinite(p->score(f,x,0)[0])) stop("Zero likelihood for a posterior draw.");
            p->factors[f].latent.accumulate(p->workers[f][0].scratch,total);
        });
        break;
    }
    return result;
}
} // namespace byom_r

// [[Rcpp::export]]
SEXP cpp_observations(List spec, List specs, Rcpp::DataFrame data, SEXP pointer, std::string mode) {
    ObservationModel model;
    std::unique_ptr<ObservationMapping> report;
    if (mode == "mapping") report = std::make_unique<ObservationMapping>();
    else {
        if (TYPEOF(pointer) != EXTPTRSXP || R_ExternalPtrTag(pointer) != Rf_install(observation_tag) ||
            !R_ExternalPtrAddr(pointer)) stop("Expected a byom::Observations provider.");
        model.obs = *XPtr<Observations>(pointer);
        if (!model.obs.evaluate || model.obs.parameters.empty()) stop("Supply observation parameters and an evaluator.");
    }
    auto names = as<std::vector<std::string>>(spec["coefficients"]);
    NumericVector constants = spec["constants"];
    model.coefficients = Vec::Zero(names.size()+constants.size());
    if (constants.size()) {
        auto fixed = as<std::vector<std::string>>(constants.names());
        names.insert(names.end(),fixed.begin(),fixed.end());
        model.coefficients.tail(constants.size()) = Eigen::Map<Vec>(constants.begin(),constants.size());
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
            auto& f = model.factors.emplace_back();
            plan.output_names = model.obs.parameters;
            plan.compile();
            latent.bind(plan);
            f.index = as<std::vector<int>>(part["index"]);
            for (auto& t : f.index) --t;
            f.latent = std::move(latent);
            f.observations(as<std::vector<int>>(part["offsets"]), std::vector<int>(f.index.size(),1));
            f.plan = std::move(plan);
        }
    }
    if (report) {
        report->coefficients = model.coefficients;
        return XPtr<ObservationMapping>(report.release(),true,Rf_install("byom_observation_mapping"));
    }
    if (mode == "simulate") {
        auto s = std::make_unique<Simulator>();
        s->outcomes = model.obs.outcomes;
        if (!Rf_isNull(spec["measurement"])) s->outcomes.push_back(as<std::string>(List(spec["measurement"])["column"]));
        if (!model.obs.simulate) stop("This observation provider has no simulator.");
        for (const auto& f : model.factors) s->observations.push_back(f.index.size());
        s->simulate = [p = std::make_shared<ObservationModel>(std::move(model))](int f, const Mat& rows, RNG& rng, const Simulation& out) {
            simulate(*p,f,rows,rng,out);
        };
        return XPtr<Simulator>(s.release(),true,Rf_install(simulator_pointer_tag),pointer);
    }
    if (!Rf_isNull(spec["measurement"])) model.grid.reset(new Quadrature(spec["measurement"]));
    XPtr<Likelihood> result(byom_r::observation_likelihood(std::move(model)));
    R_SetExternalPtrProtected(result,pointer);
    const auto& obs = *XPtr<Observations>(pointer);
    result.attr("simulator") = bool(obs.simulate);
    result.attr("outcomes") = wrap(obs.outcomes);
    return result;
}
