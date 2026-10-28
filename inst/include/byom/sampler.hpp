#pragma once
#include "guides.hpp"
#include "kernels.hpp"
#include "archive.hpp"
#include "local_transport.hpp"

namespace byom {
struct SamplerOptions {
    int iterations=1000,chains=4,warmup=500,population_sweeps=-1,checkpoint_every=1000,cores=1;
    int adapt=1000,refit_every=125,collapsed_every=1,hierarchy_sweeps=4,transport_every=2;
    double transport_acceptance=0.75;
    uint64_t seed=20260812;
    bool store_predictors=false,resume=false,early_stop=true;
    std::string checkpoint;
};
struct Movement {
    Vec accepted,attempted,squared_jump;
    template<class A> void serialize(A& a){a(accepted,attempted,squared_jump);}
};
struct TransportTuning {
    Mat root;
    Vec steps, accepted;
    int attempts=0, windows=0;
    std::map<std::string,double> diagnostics;
    template<class A> void serialize(A& a){a(root,steps,accepted,attempts,windows,diagnostics);}
};
struct EpochTuning {
    Mat fixed; // summed acceptance and proposal counts
    template<class A> void serialize(A& a){a(fixed);}
};
struct LearningWindows {
    RNG rng;
    int completed=0,sweeps=0,length=64;
    void finish(bool final) {
        ++completed;
        sweeps=0;
        if (!final) {
            const int base=64+completed;
            length=base+std::uniform_int_distribution<int>(0,int(std::sqrt(base)))(rng);
        }
    }
    template<class A> void serialize(A& a){a(rng,completed,sweeps,length);}
};
struct FixedAllocation {
    Vec probability, fixed_jump, other_jump, fixed_rows, fixed_rate, other_rate;
    double other_rows=0;
    int windows=0;
    template<class A> void serialize(A& a){a(probability,fixed_jump,other_jump,fixed_rows,fixed_rate,other_rate,other_rows,windows);}
};
struct Draws {
    std::vector<Mat> fixed,effects,covariance,loglik;
    std::vector<std::vector<Mat>> predictors;
    template<class A> void serialize(A& a){a(fixed,effects,covariance,loglik,predictors);}
};
struct PhaseLearning {
    bool stopped=false;
    int stable_windows=0;
    double seconds=0;
    Vec tuning;
    std::vector<Vec> history;
    template<class A> void serialize(A& a){a(stopped,stable_windows,seconds,tuning,history);}
};
struct SamplerRun {
    uint64_t fingerprint=0;
    State state;
    std::vector<RNG> rngs;
    bool population_completed=false,guides_ready=false,production_started=false;
    int population_sweeps=0,warmup_completed=0,adapt_completed=0;
    long long population_reference_fits=0,population_brackets=0;
    PopulationStability stability;
    GuideController guidance;
    Guide independent_guide;
    LocalController local;
    LearningWindows windows;
    PhaseLearning warmup_learning,adapt_learning;
    std::vector<double> fixed_scales;
    FixedAllocation fixed_allocation;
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
    template<class A> void serialize(A& a){a(fingerprint,state,rngs,population_completed,guides_ready,production_started,population_sweeps,warmup_completed,adapt_completed,population_reference_fits,population_brackets,stability,guidance,independent_guide,local,windows,warmup_learning,adapt_learning,fixed_scales,fixed_allocation,term_scales,scale_probabilities,transport,epoch,scale_history,transport_history,local_transport,draws,fixed_movement,term_movement,cost,factor_cost,kernel_cost,stage_cost,evaluator_cost,wall_seconds);}
};
using Progress = std::function<void(const std::string&,int)>;
SamplerRun sample_mcmc(const Model&,Scorer&,const SamplerOptions&,const Progress& progress={});
void save_checkpoint(const std::string&,const SamplerRun&);
SamplerRun load_checkpoint(const std::string&);
}
