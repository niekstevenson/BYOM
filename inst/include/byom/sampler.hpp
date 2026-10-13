#pragma once
#include "guides.hpp"
#include "kernels.hpp"
#include "archive.hpp"
#include "local_transport.hpp"

namespace byom {
struct SamplerOptions {
    int iterations=1000,chains=4,warmup=500,population_sweeps=-1,checkpoint_every=1000,cores=1;
    int adapt=1000,refit_every=125,collapsed_every=1,hierarchy_sweeps=4,transport_every=2;
    double transport_acceptance=0.65;
    uint64_t seed=20260812;
    bool store_predictors=false,resume=false;
    std::string checkpoint;
};
struct Movement {
    Vec accepted,attempted,squared_jump;
    template<class A> void serialize(A& a){a(accepted,attempted,squared_jump);}
};
struct TransportTuning {
    double step_size=0.05;
    uint64_t updates=0;
    std::map<std::string,double> diagnostics;
    template<class A> void serialize(A& a){a(step_size,updates,diagnostics);}
};
struct EpochTuning {
    Mat fixed,hamiltonian; // summed acceptance and proposal counts
    std::vector<Vec> terms;
    int sweeps=0;
    template<class A> void serialize(A& a){a(fixed,hamiltonian,terms,sweeps);}
};
struct Draws {
    std::vector<Mat> fixed,effects,covariance,loglik;
    std::vector<std::vector<Mat>> predictors;
    template<class A> void serialize(A& a){a(fixed,effects,covariance,loglik,predictors);}
};
struct SamplerRun {
    uint64_t fingerprint=0;
    State state;
    std::vector<RNG> rngs;
    bool population_completed=false,guides_ready=false,production_started=false;
    int population_sweeps=0,warmup_completed=0,adapt_completed=0;
    long long population_reference_fits=0,population_brackets=0;
    std::vector<Vec> population_loglik;
    PopulationStability stability;
    GuideController guidance;
    Guide independent_guide;
    LocalController local;
    std::vector<double> fixed_scales;
    std::vector<Vec> term_scales,scale_probabilities;
    std::vector<TransportTuning> transport;
    EpochTuning epoch;
    std::deque<Mat> scale_history;
    std::deque<TransportState> transport_history;
    LocalTransport local_transport;
    Draws draws;
    std::map<std::string,Movement> fixed_movement,term_movement;
    Cost cost;
    CostMap factor_cost,kernel_cost,stage_cost,evaluator_cost;
    double wall_seconds=0;
    template<class A> void serialize(A& a){a(fingerprint,state,rngs,population_completed,guides_ready,production_started,population_sweeps,warmup_completed,adapt_completed,population_reference_fits,population_brackets,population_loglik,stability,guidance,independent_guide,local,fixed_scales,term_scales,scale_probabilities,transport,epoch,scale_history,transport_history,local_transport,draws,fixed_movement,term_movement,cost,factor_cost,kernel_cost,stage_cost,evaluator_cost,wall_seconds);}
};
using Progress = std::function<void(const std::string&,int)>;
SamplerRun sample_mcmc(const Model&,Scorer&,const SamplerOptions&,const Progress& progress={});
void save_checkpoint(const std::string&,const SamplerRun&);
SamplerRun load_checkpoint(const std::string&);
}
