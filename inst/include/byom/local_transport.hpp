#pragma once
#include "archive.hpp"
#include "guides.hpp"
#include <array>
#include <memory>

namespace byom {
struct TransportState {
    Mat fixed, effects, covariance_coordinates;
    TransportState() = default;
    explicit TransportState(const State& state)
        : fixed(state.fixed), effects(state.effects), covariance_coordinates(state.covariance_coordinates) {}
    template<class A> void serialize(A& a) { a(fixed, effects, covariance_coordinates); }
};

// A snapshot can belong to both the rolling window and the thinned training sample.
using Snapshot = std::shared_ptr<const TransportState>;
using TransportHistory = std::deque<Snapshot>;

class LocalTransport {
    struct Impl;
    std::unique_ptr<Impl> impl;
public:
    struct Reference {
        Conditional affine;
        std::array<StudentReference, 4> student;
        Vec weights;
    };
    LocalTransport();
    LocalTransport(const Model&, const Guide&, const TransportHistory&, int cores,
                   const Vec& collapsed, int collapsed_batch = 1);
    LocalTransport(LocalTransport&&) noexcept;
    LocalTransport& operator=(LocalTransport&&) noexcept;
    ~LocalTransport();
    bool empty() const;
    const StudentReference& fixed_reference(int block) const;
    double fixed_transform(Vec&, bool encode, int block) const;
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
