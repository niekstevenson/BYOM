#include "r_api.hpp"
#include <byom/api.hpp>
#include <byom/kernels.hpp>
#include <byom/parallel.hpp>
#include <tbb/global_control.h>
#include <memory>
#include <map>
#include <set>

namespace {
using namespace byom;
struct Part {
    int factor;
    std::vector<int> columns;
    Vec weights;
    bool full;
};
struct Unit {
    std::vector<Part> parts;
    std::vector<std::pair<int,int>> levels;
};
std::vector<Unit> read_units(const Rcpp::List& input, const Model& model) {
    std::vector<Unit> units;
    for (SEXP value : input) {
        Rcpp::List specification(value);
        Unit unit;
        for (SEXP entry : Rcpp::List(specification["parts"])) {
            Rcpp::List p(entry);
            Part part{Rcpp::as<int>(p["factor"]) - 1,
                Rcpp::as<std::vector<int>>(p["columns"]), byom_r::vector(p["weights"]),
                Rcpp::as<bool>(p["full"])};
            if (part.factor < 0 || part.factor >= model.factor_count() ||
                part.weights.size() != int(part.columns.size())) Rcpp::stop("Invalid assessment factor layout");
            for (int& column : part.columns) {
                if (column < 1) Rcpp::stop("Observation indices must be positive");
                --column;
            }
            unit.parts.push_back(std::move(part));
        }
        Rcpp::IntegerMatrix levels(specification["levels"]);
        for (int j = 0; j < levels.nrow(); ++j) {
            const int t = levels(j,0)-1, g = levels(j,1)-1;
            if (t < 0 || t >= int(model.terms.size()) || g < 0 || g >= model.terms[t].levels())
                Rcpp::stop("Invalid integrated random level");
            unit.levels.emplace_back(t,g);
        }
        std::sort(unit.parts.begin(),unit.parts.end(),[](const Part& a,const Part& b){return a.factor<b.factor;});
        std::sort(unit.levels.begin(),unit.levels.end());
        units.push_back(std::move(unit));
    }
    return units;
}

struct Scoring {
    const Model& model;
    std::vector<Likelihood> providers;
    std::vector<Cost> costs;
    struct Design { int offset; const Mat* matrix; };
    std::vector<std::vector<Design>> designs;
    Scoring(const Model& m, std::vector<Likelihood> p, int cores)
        : model(m), providers(std::move(p)), costs(cores), designs(m.factor_count()) {
        for (const auto& b : m.fixed) for (int f : b.affected)
            designs[f].push_back({b.offset,&b.design[f]});
        for (const auto& t : m.terms) for (int f : t.affected)
            designs[f].push_back({m.fixed_dimension+t.effect_offset+t.membership[f]*t.dimension(), &t.design[f]});
        for (auto& provider : providers) if (provider.prepare) provider.prepare(cores);
    }
    Mat inputs(int f, const Mat& packed) const {
        Mat value = Mat::Zero(packed.rows(),model.response_count());
        if (model.linear_offset.size()) value.rowwise() += model.linear_offset.row(f);
        for (const auto& d : designs[f])
            value.noalias() += packed.middleCols(d.offset,d.matrix->cols()) * d.matrix->transpose();
        const auto& columns = model.factors[f].columns;
        if (columns.empty()) return value;
        Mat selected(value.rows(),columns.size());
        for (int j=0;j<int(columns.size());++j) selected.col(j)=value.col(columns[j]);
        return selected;
    }
    Mat evaluate_input(int f, const Mat& input, bool full, int worker) {
        const auto& factor = model.factors[f];
        const auto& provider = providers[factor.evaluator];
        auto& cost = costs[worker];
        cost.factor_rows += input.rows();
        cost.observation_rows += uint64_t(input.rows())*factor.observations;
        ++cost.physical_callbacks; ++cost.logical_factor_calls;
        if (input.rows()>1) cost.same_factor_grouped_rows += input.rows();
        const auto start=std::chrono::steady_clock::now();
        Mat values;
        if (full) values = provider.evaluate_worker ? provider.evaluate_worker(factor.data_index,input,worker)
                                                   : provider.evaluate(factor.data_index,input);
        else values = provider.pointwise(factor.data_index,input,worker);
        cost.callback_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        return values;
    }
    Mat evaluate(int f, const Mat& packed, bool full, int worker) {
        return evaluate_input(f,inputs(f,packed),full,worker);
    }
    Cost cost() const { Cost out; for(const auto& c:costs) out+=c; return out; }
};

struct Proposal {
    Vec mean;
    Mat lower;
    double logdet;
    Proposal(Vec center,const Mat& covariance) : mean(std::move(center)),lower(cholesky(covariance)),logdet(logdet_cholesky(lower)) {}
    explicit Proposal(const Mat& draws) {
        mean=draws.colwise().mean();
        Mat centered=draws.rowwise()-mean.transpose();
        Mat covariance=centered.transpose()*centered/std::max(1,int(draws.rows())-1);
        const int d=draws.cols(), n=draws.rows();
        Vec scale=covariance.diagonal().cwiseMax(1e-12).cwiseSqrt();
        Mat correlation=covariance.cwiseQuotient(scale*scale.transpose());
        const double trace=correlation.trace(), square=correlation.squaredNorm();
        const double den=(n+1.-2./d)*(square-trace*trace/d);
        const double shrink=den>0?std::min(1.,((1.-2./d)*square+trace*trace)/den):1.;
        correlation*=1.-shrink;
        correlation.diagonal().array()+=shrink*trace/d+1e-10;
        lower=cholesky(correlation);
        lower.array().colwise()*=scale.array();
        logdet=logdet_cholesky(lower);
    }
    Mat sample(int n,RNG& rng) const {
        const int d=mean.size();
        Mat x(n,d);
        constexpr double nu=5;
        for(int i=0;i<n;++i) {
            Vec z=normal_vector(rng,d)/std::sqrt(gamma(rng,nu/2,2)/nu);
            x.row(i)=(mean+lower*z).transpose();
        }
        return x;
    }
    Vec density(const Mat& x) const {
        const int d=mean.size();
        constexpr double nu=5;
        Mat white=(x.rowwise()-mean.transpose()).transpose();
        lower.triangularView<Eigen::Lower>().solveInPlace(white);
        const double constant=std::lgamma((nu+d)/2)-std::lgamma(nu/2)-.5*(d*std::log(nu*pi)+logdet);
        return (constant-.5*(nu+d)*(white.colwise().squaredNorm().transpose().array()/nu).log1p()).matrix();
    }
};

// Only coefficients entering these factors occur in the integration design.
// Absorb remaining predictors into the integrated coordinates where exact,
// allowing one likelihood bank to serve every population draw.
struct Integral {
    std::vector<int> columns, remaining, starts;
    Mat shift, basis, loading, rest;
    Vec offset;
    bool reusable=false;
    Integral(const Scoring& scorer, const Unit& unit) {
        const auto& model=scorer.model;
        for (auto [t,g]:unit.levels) for(int j=0;j<model.terms[t].latent_dimension();++j)
            columns.push_back(model.fixed_dimension+model.terms[t].effect_offset+g*model.terms[t].dimension()+j);
        std::set<int> other;
        int rows=0;
        for(const auto& p:unit.parts) {
            starts.push_back(rows);
            rows+=model.factors[p.factor].columns.empty()?model.response_count():model.factors[p.factor].columns.size();
            for(const auto& d:scorer.designs[p.factor]) for(int j=0;j<d.matrix->cols();++j)
                if(!std::binary_search(columns.begin(),columns.end(),d.offset+j)) other.insert(d.offset+j);
        }
        starts.push_back(rows);
        remaining.assign(other.begin(),other.end());
        Mat local=Mat::Zero(rows,columns.size());
        rest=Mat::Zero(rows,remaining.size());
        offset=Vec::Zero(rows);
        int row=0;
        for(const auto& p:unit.parts) {
            const int f=p.factor;
            auto outputs=model.factors[f].columns;
            if(outputs.empty()) {outputs.resize(model.response_count());std::iota(outputs.begin(),outputs.end(),0);}
            for(int k:outputs) {
                if(model.linear_offset.size()) offset[row]=model.linear_offset(f,k);
                for(const auto& d:scorer.designs[f]) for(int j=0;j<d.matrix->cols();++j) {
                    auto found=std::lower_bound(columns.begin(),columns.end(),d.offset+j);
                    if(found!=columns.end() && *found==d.offset+j) local(row,found-columns.begin())=(*d.matrix)(k,j);
                    else rest(row,std::lower_bound(remaining.begin(),remaining.end(),d.offset+j)-remaining.begin())=(*d.matrix)(k,j);
                }
                ++row;
            }
        }
        Eigen::JacobiSVD<Mat> decomposition(local,Eigen::ComputeThinV);
        basis=decomposition.matrixV().leftCols(decomposition.rank());
        auto negligible=[](const Mat& residual,const Mat& original) {
            for(int j=0;j<original.cols();++j)
                if(residual.col(j).norm()>256*std::numeric_limits<double>::epsilon()*original.col(j).norm()) return false;
            return true;
        };
        if(!negligible(local*basis*basis.transpose()-local,local))
            basis=Mat::Identity(local.cols(),local.cols());
        loading=local*basis;
        if(!basis.cols()) { shift=Mat::Zero(0,remaining.size()); return; }
        Eigen::ColPivHouseholderQR<Mat> qr(loading);
        shift=qr.solve(rest);
        reusable=negligible(loading*shift-rest,rest);
        if(!reusable) shift.setZero();
    }
    Mat coordinates(const Mat& packed) const {
        Mat x=Mat::Zero(packed.rows(),basis.cols());
        for(int j=0;j<int(remaining.size());++j) x.noalias()+=packed.col(remaining[j])*shift.col(j).transpose();
        for(int j=0;j<int(columns.size());++j) x.noalias()+=packed.col(columns[j])*basis.row(j);
        return x;
    }
    Vec center(const Mat& packed,int row) const {
        Vec out=Vec::Zero(basis.cols());
        for(int j=0;j<int(remaining.size());++j) out.noalias()+=shift.col(j)*packed(row,remaining[j]);
        return out;
    }
    Mat covariance(const Model& model,const Unit& unit,const Mat& packed,int row, Vec* mean=nullptr) const {
        Mat out=Mat::Zero(basis.cols(),basis.cols());
        int begin=0;
        for(auto [t,g]:unit.levels) {
            const auto& term=model.terms[t];
            const int d=term.latent_dimension(), r=term.observed.cols();
            const int start=model.fixed_dimension+model.effect_dimension+term.covariance_offset;
            Mat lower=term.covariance.factor(packed.row(row).segment(start,term.covariance_dimension()).transpose());
            if(r) {
                lower=observed_first(lower,r);
                if(mean) {
                    const int offset=model.fixed_dimension+term.effect_offset+g*term.dimension()+d;
                    Vec z=lower.topLeftCorner(r,r).triangularView<Eigen::Lower>()
                        .solve(packed.row(row).segment(offset,r).transpose());
                    *mean+=basis.middleRows(begin,d).transpose()*(lower.bottomLeftCorner(d,r)*z);
                }
            }
            Mat projected=basis.middleRows(begin,d).transpose()*lower.bottomRightCorner(d,d);
            out.noalias()+=projected*projected.transpose();
            begin+=d;
        }
        return out;
    }
    Mat inputs(int part,const Mat& bank,const Mat& packed,int row) const {
        const int first=starts[part],count=starts[part+1]-first;
        Mat out=bank*loading.middleRows(first,count).transpose();
        Vec intercept=offset.segment(first,count);
        if(!reusable) for(int j=0;j<int(remaining.size());++j)
            intercept.noalias()+=rest.col(j).segment(first,count)*packed(row,remaining[j]);
        out.rowwise()+=intercept.transpose();
        return out;
    }
};

// Units with the same factors and integrated levels share pointwise evaluations.
template<class Evaluate>
Mat score_group(const std::vector<Unit>& units,const std::vector<int>& group,int rows,Evaluate evaluate) {
    Mat out=Mat::Zero(rows,group.size());
    for(int p=0;p<int(units[group.front()].parts.size());++p) {
        const bool full=std::all_of(group.begin(),group.end(),[&](int u){return units[u].parts[p].full;});
        Mat values=evaluate(p,full);
        for(int j=0;j<int(group.size());++j) {
            const auto& part=units[group[j]].parts[p];
            if(full) out.col(j)+=values.col(0);
            else for(int k=0;k<int(part.columns.size());++k) out.col(j).noalias()+=part.weights[k]*values.col(part.columns[k]);
        }
    }
    return out;
}

void integration(const std::vector<Unit>& units,const std::vector<int>& group,const Mat& packed,
                 const Mat& reference,Scoring& scorer,int n,uint64_t seed,
                 int worker,Eigen::Ref<Mat> out,Eigen::Ref<Mat> error,Eigen::Ref<Mat> ess) {
    const auto& unit=units[group.front()];
    Integral map(scorer,unit);
    if(!map.basis.cols()) {
        Mat values=score_group(units,group,packed.rows(),[&](int p,bool full){return scorer.evaluate(unit.parts[p].factor,packed,full,worker);});
        for(int j=0;j<int(group.size());++j) {out.col(group[j])=values.col(j);ess.col(group[j]).setConstant(n);}
        return;
    }
    const int dimension=map.basis.cols();
    Proposal posterior(map.coordinates(reference));
    Mat centers(packed.rows(),dimension), covariance=Mat::Zero(dimension,dimension);
    for(int s=0;s<packed.rows();++s) {
        Vec center=map.center(packed,s);
        covariance+=map.covariance(scorer.model,unit,packed,s,&center);
        centers.row(s)=center.transpose();
    }
    Vec mean=centers.colwise().mean();
    Mat centered=centers.rowwise()-mean.transpose();
    covariance.noalias()+=centered.transpose()*centered;
    Proposal population(mean,covariance/packed.rows());
    RNG rng(seed);
    // Independent draws from an equal mixture protect both concentrated joint
    // likelihoods and weak observation likelihoods. The full mixture is in q.
    const int fitted=std::binomial_distribution<int>(n,.5)(rng);
    Mat bank(n,dimension);
    bank.topRows(fitted)=posterior.sample(fitted,rng);
    bank.bottomRows(n-fitted)=population.sample(n-fitted,rng);
    Vec logq=posterior.density(bank), other=population.density(bank);
    for(int i=0;i<n;++i) logq[i]=std::max(logq[i],other[i])+std::log1p(std::exp(-std::abs(logq[i]-other[i])))-std::log(2.);
    auto evaluate=[&](int s) {
        return score_group(units,group,n,[&](int p,bool full){
            return scorer.evaluate_input(unit.parts[p].factor,map.inputs(p,bank,packed,s),full,worker);
        });
    };
    Mat likelihood;
    if(map.reusable) likelihood=evaluate(0);
    for(int s=0;s<packed.rows();++s) {
        if(!map.reusable) likelihood=evaluate(s);
        Mat lower=cholesky(map.covariance(scorer.model,unit,packed,s));
        Mat white=(bank.rowwise()-centers.row(s)).transpose();
        lower.triangularView<Eigen::Lower>().solveInPlace(white);
        Vec correction=-logq.array()-.5*(white.colwise().squaredNorm().transpose().array()+dimension*std::log(2*pi)+logdet_cholesky(lower));
        for(int j=0;j<int(group.size());++j) {
            Vec logw=likelihood.col(j)+correction;
            const double normalizer=logsumexp(logw);
            out(s,group[j])=normalizer-std::log(double(n));
            if(normalizer==neg_inf) {ess(s,group[j])=0;error(s,group[j])=std::numeric_limits<double>::infinity();continue;}
            const double squared=(2*(logw.array()-normalizer)).exp().sum();
            ess(s,group[j])=1./squared;
            error(s,group[j])=std::sqrt(std::max(0.,(n*squared-1)/(n-1)));
        }
    }
}
}

// [[Rcpp::export]]
Rcpp::List cpp_assessment_scores(Rcpp::List graph, Rcpp::List pointers,
    Rcpp::NumericMatrix draws, Rcpp::NumericMatrix reference, Rcpp::List plans,
    int integration_draws, double seed, int cores) {
    using namespace byom;
    if(cores<1 || integration_draws<2) Rcpp::stop("cores must be positive and integration_draws at least two");
    auto model=byom_r::model_value(graph);
    const int width=model.fixed_dimension+model.effect_dimension+model.covariance_dimension;
    if(draws.ncol()!=width || reference.ncol()!=width || reference.nrow()<2)
        Rcpp::stop("Assessment draw dimensions do not match the model");
    auto units=read_units(plans,model);
    auto providers=byom_r::likelihood_values(model,pointers);
    for(const auto& u:units) for(const auto& p:u.parts) {
        const auto& provider=providers[model.factors[p.factor].evaluator];
        if(!p.full && !provider.pointwise) Rcpp::stop("This likelihood needs a native pointwise callback for observation holdouts");
        if(!provider.evaluate_worker) cores=1;
    }
    tbb::global_control pool(tbb::global_control::max_allowed_parallelism,cores);
    Scoring scorer(model,std::move(providers),cores);
    Mat packed=byom_r::matrix(draws), proposal=byom_r::matrix(reference);
    std::vector<int> required(model.factor_count(),0);
    for(const auto& unit:units) for(const auto& part:unit.parts) if(!part.full)
        for(int column:part.columns) required[part.factor]=std::max(required[part.factor],column+1);
    for(int f=0;f<model.factor_count();++f) if(required[f]) {
        Mat probe=scorer.evaluate(f,packed.topRows(1),false,0);
        if(probe.rows()!=1 || probe.cols()<required[f])
            Rcpp::stop("Pointwise likelihood output does not match observation metadata");
    }
    const bool marginal=std::any_of(units.begin(),units.end(),[](const Unit& u){return !u.levels.empty();});
    Rcpp::NumericMatrix result_r(packed.rows(),units.size());
    Rcpp::NumericMatrix error_r(packed.rows(),marginal ? units.size() : 0), ess_r(packed.rows(),error_r.ncol());
    Eigen::Map<Mat> result(result_r.begin(),result_r.nrow(),result_r.ncol());
    Eigen::Map<Mat> error(error_r.begin(),error_r.nrow(),error_r.ncol()), ess(ess_r.begin(),ess_r.nrow(),ess_r.ncol());
    // Score every conditional factor once per draw chunk, sharing its
    // contributions across all observation units (including compressed copies).
    std::vector<std::vector<std::pair<int,const Part*>>> by_factor(model.factor_count());
    using Key=std::pair<std::vector<std::pair<int,int>>,std::vector<int>>;
    std::map<Key,std::vector<int>> grouped;
    for(int u=0;u<int(units.size());++u) {
        if(!units[u].levels.empty()) {
            std::vector<int> factors;
            for(const auto& p:units[u].parts) factors.push_back(p.factor);
            grouped[{units[u].levels,std::move(factors)}].push_back(u);
            continue;
        }
        for(const auto& p:units[u].parts) by_factor[p.factor].push_back({u,&p});
    }
    std::vector<std::vector<int>> integrated;
    for(auto& entry:grouped) integrated.push_back(std::move(entry.second));
    std::atomic<int> next{0};
    const int chunks=(packed.rows()+63)/64;
    parallel_for(cores,cores,[&](int worker) {
        for(int chunk=worker;chunk<chunks;chunk+=cores) {
            int begin=chunk*64,count=std::min(64,int(packed.rows())-begin);
            Mat rows=packed.middleRows(begin,count);
            for(int f=0;f<model.factor_count();++f) if(!by_factor[f].empty()) {
                const bool full=std::all_of(by_factor[f].begin(),by_factor[f].end(),[](const auto& x){return x.second->full;});
                Mat values=scorer.evaluate(f,rows,full,worker);
                for(const auto& entry:by_factor[f]) {
                    const auto& p=*entry.second;
                    auto destination=result.col(entry.first).segment(begin,count);
                    if(full) destination+=values.col(0);
                    else for(int j=0;j<int(p.columns.size());++j) destination.noalias()+=p.weights[j]*values.col(p.columns[j]);
                }
            }
        }
        for(int j=next.fetch_add(1);j<int(integrated.size());j=next.fetch_add(1)) {
            const auto& group=integrated[j];
            integration(units,group,packed,proposal,scorer,integration_draws,uint64_t(seed)+group.front()*104729ULL,
                        worker,result,error,ess);
        }
    });
    Rcpp::checkUserInterrupt();
    return Rcpp::List::create(Rcpp::_["log_likelihood"]=result_r,Rcpp::_["integration_mcse"]=error_r,
        Rcpp::_["integration_ess"]=ess_r,Rcpp::_["cost"]=byom_r::cost_list(scorer.cost()));
}

// [[Rcpp::export]]
SEXP cpp_assessment_mask(Rcpp::List graph, Rcpp::List pointers, Rcpp::List plan) {
    using namespace byom;
    auto model=byom_r::model_value(graph);
    auto providers=std::make_shared<std::vector<Likelihood>>(byom_r::likelihood_values(model,pointers));
    auto units=read_units(Rcpp::List::create(plan),model);
    auto parts=std::make_shared<std::vector<Part>>(model.factor_count());
    for(auto& p:units.front().parts) {
        if(!p.full && !(*providers)[model.factors[p.factor].evaluator].pointwise)
            Rcpp::stop("Partial holdouts require a native pointwise callback");
        (*parts)[p.factor]=std::move(p);
    }
    auto factors=model.factors;
    auto score=[providers,parts,factors](int f,const Mat& rows,int worker)->Vec {
        const auto& factor=factors[f];
        const auto& provider=(*providers)[factor.evaluator];
        const auto& p=(*parts)[f];
        if(p.full) return worker>=0 && provider.evaluate_worker ? provider.evaluate_worker(factor.data_index,rows,worker)
                                                              : provider.evaluate(factor.data_index,rows);
        Mat values=provider.pointwise(factor.data_index,rows,std::max(0,worker));
        Vec out=Vec::Zero(rows.rows());
        for(int j=0;j<int(p.columns.size());++j) out.noalias()+=p.weights[j]*values.col(p.columns[j]);
        return out;
    };
    auto callback=new Likelihood;
    callback->evaluate=[score](int f,const Mat& rows){return score(f,rows,-1);};
    callback->prepare=[providers](int cores){for(auto& p:*providers) if(p.prepare) p.prepare(cores);};
    if(std::all_of(providers->begin(),providers->end(),[](const auto& p){return bool(p.evaluate_worker);}))
        callback->evaluate_worker=[score](int f,const Mat& rows,int worker){return score(f,rows,worker);};
    return Rcpp::XPtr<Likelihood>(callback,true,Rf_install(likelihood_pointer_tag));
}
