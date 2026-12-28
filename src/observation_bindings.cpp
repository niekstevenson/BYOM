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
    const auto& f = model.factors[id];
    const auto& plan = f.plan;
    const auto& offsets = f.latent.offsets;
    const auto& obs = model.obs;
    auto sequence = obs.sequence ? obs.sequence(id) : nullptr;
    const bool incremental = f.dynamic || !f.units.empty() || f.latent.hmm || f.latent.measurement;
    const bool advance = incremental && std::any_of(plan.operations.begin(), plan.operations.end(),
        [](const auto& op) { return bool(op.advance); });
    MappingScratch scratch;
    MappingCursor cursor;
    if (incremental) plan.prepare(cursor);
    else plan.prepare(scratch);
    auto* signal = f.latent.signal(cursor);
    auto* chain = f.latent.states(cursor);
    if (signal) signal->rng = &rng;
    if (chain) chain->rng = &rng;
    Vec coefficients = model.coefficients;
    const int draws = rows.rows() / out.factors, cols = plan.output_names.size();
    Mat all, block;
    if (!incremental || !sequence) all.resize(plan.rows, cols);
    for (int i = 0; i < draws; ++i) {
        if (f.units.empty()) coefficients.head(rows.cols()) = rows.row(i).transpose();
        if (incremental) {
            plan.reset(cursor);
            if (f.dynamic) cursor.data = plan.data;
        } else plan.evaluate_into(coefficients, scratch, all.data());
        if (sequence) sequence->reset(cursor.data);
        if (incremental || sequence) for (int t = 0; t < int(f.index.size()); ++t) {
            const int first = offsets[t], count = offsets[t+1] - first;
            ObservationStep step{i, t, f.index[t], first, count, f.positions.empty() ? t : f.positions[t],
                                 cursor.data, rng, out};
            if (sequence) sequence->start(step);
            if (incremental) {
                if (!f.units.empty())
                    coefficients.head(rows.cols()) = rows.row(i + draws*f.units[t]).transpose();
                block.resize(count,cols);
                for (int r = 0; r < count; ++r) {
                    plan.evaluate_row(coefficients,cursor,first+r,block.middleRows(r,1));
                    if (advance && !f.dynamic) plan.advance_row(coefficients,cursor,first+r);
                }
                if (signal) step[obs.outcomes.size()] = signal->y;
                if (!sequence) all.middleRows(first,count) = block;
            } else block = all.middleRows(first,count);
            if (!sequence) continue;
            sequence->simulate(step,block);
            if (advance && f.dynamic)
                for (int r = first; r < first+count; ++r) plan.advance_row(coefficients,cursor,r);
            if (auto* x = sequence->trajectory) {
                auto values = x->middleRows(first,count);
                if (advance) for (int r = 0; r < count; ++r)
                    plan.read_row(coefficients,cursor,first+r,values.block(r,0,1,cols));
                else values.leftCols(cols) = block;
                if (signal) values.col(cols).setConstant(signal->z);
                if (chain) values.col(cols + (signal != nullptr)).setConstant(chain->state + 1);
            }
        }
        if (!sequence) obs.simulate(f.index, offsets, all, rng, out, i);
    }
}

struct Worker {
    MappingScratch scratch;
    MarginalScratch marginal;
    Vec coefficients;
    Mat parameters;
    std::vector<double> ll;
    int factor = -1;

    void bind(int id, const ObservationModel::Factor& f) {
        if (id == factor) return;
        f.plan.prepare(scratch);
        parameters.resize(f.plan.output_count(), f.plan.output_names.size());
        ll.resize(f.index.size());
        factor = id;
    }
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
    std::vector<Worker> workers;
    int threads = 1;

    explicit Provider(ObservationModel&& model) : ObservationModel(std::move(model)) {}

    void prepare(int n) {
        threads = std::min<std::size_t>(n, tbb::global_control::active_value(
            tbb::global_control::max_allowed_parallelism));
        if (int(workers.size()) == n) return;
        if (obs.prepare) obs.prepare(n);
        int first = workers.size();
        workers.resize(n);
        for (int i = first; i < n; ++i) workers[i].coefficients = coefficients;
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
            auto& w = workers[worker];
            w.bind(id, f);
            auto& work = w.marginal;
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
struct ObservationScore {
    std::shared_ptr<Provider> provider;
    Vec operator()(int f, const Mat& x) const { return provider->score(f, x, -1); }
};
} // namespace

namespace byom_r {
// Only BYOM's own evaluator guarantees that all inputs pass through this plan.
const MappingPlan* observation_plan(const Likelihood& likelihood, int f) {
    if (auto mask = likelihood.evaluate.target<MaskedScore>()) return mask->plans.at(f);
    auto score = likelihood.evaluate.target<ObservationScore>();
    if (!score) return nullptr;
    const auto& factor = score->provider->factors.at(f);
    return factor.index.empty() ? nullptr : &factor.plan;
}

SEXP observation_simulator(ObservationModel&& model) {
    if (!model.obs.simulate && !model.obs.sequence) stop("This observation provider has no simulator.");
    auto s = std::make_unique<Simulator>();
    s->outcomes = model.obs.outcomes;
    for (const auto& f : model.factors) {
        s->observations.push_back(f.index.size());
        if (f.latent.measurement && s->outcomes.size() == model.obs.outcomes.size())
            s->outcomes.push_back(f.latent.measurement->column);
    }
    s->simulate = [p = std::make_shared<ObservationModel>(std::move(model))]
        (int f, const Mat& rows, RNG& rng, const Simulation& out) { simulate(*p,f,rows,rng,out); };
    return XPtr<Simulator>(s.release(),true,Rf_install(simulator_pointer_tag));
}

// One supplied coefficient set per sequence, without a fitted model.
std::vector<Mat> simulate_observations(const Simulator& s, const std::vector<Mat>& inputs,
                                       uint64_t seed, int cores) {
    if (cores < 1) stop("cores must be positive");
    std::vector<Mat> result(inputs.size());
    parallel_for(cores, inputs.size(), [&](int i) {
        auto& table = result[i];
        table.resize(s.observations[i], s.outcomes.size());
        std::vector<double*> columns;
        for (int j = 0; j < table.cols(); ++j) columns.push_back(table.col(j).data());
        RNG rng((seed << 32) | uint32_t(i));
        s.simulate(i, inputs[i], rng, {s.observations[i], columns, 0, s.observations[i], int(inputs[i].rows())});
    });
    return result;
}

SEXP observation_likelihood(ObservationModel&& model) {
    auto p = std::make_shared<Provider>(std::move(model));
    p->prepare(1);
    auto l = std::make_unique<Likelihood>();
    l->prepare = [p](int n) { p->prepare(n); };
    l->evaluate = ObservationScore{p};
    l->evaluate_worker = [p](int f, const Mat& x, int w) { return p->score(f,x,w); };
    if (std::any_of(p->factors.begin(), p->factors.end(), [](const auto& f) { return f.plan.shared_history(); }))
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
            p->factors[f].latent.accumulate(p->workers[0].scratch,total);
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
        XPtr<Simulator> s(byom_r::observation_simulator(std::move(model)));
        R_SetExternalPtrProtected(s,pointer);
        return s;
    }
    if (!Rf_isNull(spec["measurement"])) model.grid.reset(new Quadrature(spec["measurement"]));
    XPtr<Likelihood> result(byom_r::observation_likelihood(std::move(model)));
    R_SetExternalPtrProtected(result,pointer);
    const auto& obs = *XPtr<Observations>(pointer);
    result.attr("simulator") = bool(obs.simulate || obs.sequence);
    result.attr("outcomes") = wrap(obs.outcomes);
    return result;
}
