#pragma once
#include <Eigen/Dense>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace byom {
using Mat = Eigen::MatrixXd;
using Vec = Eigen::VectorXd;
using IVec = Eigen::VectorXi;
using RNG = std::mt19937_64;
constexpr double pi = 3.1415926535897932384626433832795;
constexpr double neg_inf = -std::numeric_limits<double>::infinity();
inline std::vector<RNG> make_rngs(uint64_t seed, int members) {
    std::vector<RNG> out;
    out.reserve(members);
    for (int i = 0; i < members; ++i) {
        std::seed_seq seq{uint32_t(seed), uint32_t(seed >> 32), uint32_t(i), uint32_t(20260928)};
        out.emplace_back(seq);
    }
    return out;
}
inline double uniform(RNG& rng) {
    // Midpoints of 2^52 equal bins are exactly representable and strictly inside (0, 1).
    return (static_cast<double>(rng() >> 12) + 0.5) / 4503599627370496.0;
}
inline double normal(RNG& rng) { return std::normal_distribution<double>{}(rng); }
inline double gamma(RNG& rng, double shape, double scale = 1.0) {
    return std::gamma_distribution<double>(shape, scale)(rng);
}
inline Vec normal_vector(RNG& rng, int n) {
    Vec v(n); for (int j=0;j<n;++j) v[j]=normal(rng); return v;
}
inline Mat symmetric(const Mat& a) { return (a+a.transpose())*0.5; }
// Model priors are checked at compilation; sampling matrices are SPD by construction.
inline Mat cholesky(const Mat& a) {
    Mat lower = symmetric(a);
    Eigen::LLT<Eigen::Ref<Mat>> llt(lower);
    lower.triangularView<Eigen::StrictlyUpper>().setZero();
    return lower;
}
inline Mat precision(const Mat& lower) {
    Mat inverse = lower.triangularView<Eigen::Lower>().solve(Mat::Identity(lower.rows(), lower.cols()));
    return inverse.transpose() * inverse;
}
inline double logdet_cholesky(const Mat& l) { return 2*l.diagonal().array().log().sum(); }
inline double logsumexp(const Eigen::Ref<const Vec>& x) {
    const double m=x.maxCoeff(); if (!std::isfinite(m)) return m;
    return m+std::log((x.array()-m).exp().sum());
}
inline double logistic(double x) {
    return x>=0 ? 1/(1+std::exp(-x)) : std::exp(x)/(1+std::exp(x));
}
inline double logit(double x) { return std::log(x)-std::log1p(-x); }

struct State {
    Mat fixed, effects, covariance_coordinates;
    std::vector<Mat> predictors;
    Mat loglik;
    // The cache is always unpowered. Only hot replicas have a nonunit power.
    double beta = 1;
    int chains() const { return static_cast<int>(fixed.rows()); }
    template<class A> void serialize(A& a) {a(fixed,effects,covariance_coordinates,predictors,loglik);}
};

struct Cost {
    uint64_t factor_rows=0, observation_rows=0, physical_callbacks=0,
             logical_factor_calls=0, same_factor_grouped_rows=0;
    double callback_seconds=0;
    Cost& operator+=(const Cost& b) {
        factor_rows+=b.factor_rows; observation_rows+=b.observation_rows;
        physical_callbacks+=b.physical_callbacks; logical_factor_calls+=b.logical_factor_calls;
        same_factor_grouped_rows+=b.same_factor_grouped_rows; callback_seconds+=b.callback_seconds;
        return *this;
    }
    double mean_batch() const { return logical_factor_calls ? double(factor_rows)/logical_factor_calls : 0; }
    double grouped_fraction() const { return factor_rows ? double(same_factor_grouped_rows)/factor_rows : 0; }
    template<class A> void serialize(A& a) { a(factor_rows,observation_rows,physical_callbacks,logical_factor_calls,same_factor_grouped_rows,callback_seconds); }
};
inline Cost operator+(Cost a,const Cost& b) { return a+=b; }
using CostMap = std::map<std::string,Cost>;

// Count a callback even when its provider throws.
struct LikelihoodCall {
    Cost& cost;
    std::chrono::steady_clock::time_point start;
    LikelihoodCall(Cost& cost, uint64_t rows, int observations) : cost(cost) {
        cost.factor_rows += rows;
        cost.observation_rows += rows * observations;
        ++cost.physical_callbacks;
        ++cost.logical_factor_calls;
        if (rows > 1) cost.same_factor_grouped_rows += rows;
        start = std::chrono::steady_clock::now();
    }
    ~LikelihoodCall() {
        cost.callback_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
};

// One row per candidate. Subsets and repeated proposals can refer back to
// the same current row. The scorer owns all views for the duration of the call.
struct ProposalBatch {
    const Mat* current = nullptr;
    const int* indices = nullptr;
    int copies = 1, group = 0, row = 0;
    int candidate() const { return indices ? indices[row] : row; }
};

struct Likelihood {
    std::function<Vec(int,const Mat&)> evaluate;
    // Called once on the sampling thread to prepare the requested worker count.
    std::function<void(int)> prepare;
    // Optional native worker entry point. The prepared worker index owns its
    // scratch space, including when several factors share the same data index.
    std::function<Vec(int,const Mat&,int)> evaluate_worker;
    // Optional assessment entry point: candidate rows × unweighted observation
    // contributions. Called only by post-fit scoring or holdout refits.
    std::function<Mat(int,const Mat&,int)> pointwise;
    std::function<Vec(int,const Mat&,int,const ProposalBatch&)> propose;
    // Return log likelihoods and write their input derivatives, one row per candidate.
    std::function<Vec(int,const Mat&,int,Mat&)> gradient;
    explicit operator bool() const { return bool(evaluate); }
    Vec operator()(int factor, const Mat& rows) const { return evaluate(factor, rows); }
};
using ProposalObserver = std::function<void(int,const Mat&,const Mat&,const Vec&,const Vec&)>;
}
