#pragma once
#include "archive.hpp"
#include "guides.hpp"
#include <array>
#include <memory>

namespace byom {
struct TransportState {
    Mat fixed, effects, covariance;
    TransportState() = default;
    explicit TransportState(const State& state)
        : fixed(state.fixed), effects(state.effects), covariance(state.covariance) {}
    template<class A> void serialize(A& a) { a(fixed, effects, covariance); }
};

class LocalTransport {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    struct Reference {
        Conditional affine;
        std::array<StudentReference, 3> student;
        Vec weights;
    };
    LocalTransport();
    LocalTransport(const Model&, const Guide&, const std::deque<TransportState>&, int cores, int collapsed_every);
    LocalTransport(LocalTransport&&) noexcept;
    LocalTransport& operator=(LocalTransport&&) noexcept;
    ~LocalTransport();
    bool empty() const;
    Reference reference(const Vec& current, const Mat& predictors, const Vec& prior_mean,
                        const Mat& prior_factor, double prior_df, const Mat& prior_precision,
                        int term, int level, int block) const;
    void transform(Vec&, bool encode, int term, int level, int block) const;
    double warp(Vec&, bool encode, int term, int level, int block) const;
    const Mat& diagnostics() const;
    void serialize(Writer&);
    void serialize(Reader&);
};
}
