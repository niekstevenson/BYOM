#pragma once
#include <byom/guides.hpp>
#include <byom/bridge.hpp>
#include <byom/bridge_evaluator.hpp>
#include <byom/archive.hpp>
#include <memory>

namespace byom::bridge_detail {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Warp {
    Vec mean;
    Mat factor;
    double log_jacobian, shrinkage;
};
Warp fit_warp(const Eigen::Ref<const Mat>& samples, int chains, int iterations, int cores);
BridgeEstimate estimate_bridge(const Vec&, const Vec&, int chains);
void path_bridge(BridgeResult&, const Model&, BatchLikelihood&, const Mat& source,
                 const Mat& cached, int chains, int iterations, const BridgeOptions&,
                 const std::function<void()>& interrupt);

QuadraticGuide fit_training_guide(const Model&, const Mat& samples, const Mat& factor_loglik,
                                 int chains, int iterations, int cores);

// Gaussian guide coordinates for all coefficients conditional on covariance.
class ConditionalTransport {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    ConditionalTransport(const Model&, const QuadraticGuide&, int cores);
    ~ConditionalTransport();
    void transform(Mat&, bool encode, int cores, Vec* inverse_jacobian = nullptr);
};

// Actual independent predictor rows, completed by orthogonal coefficient
// directions. Sparse QR applies the inverse without a dense design inverse.
class PredictorBasis {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit PredictorBasis(const Model&);
    ~PredictorBasis();
    int predictor_dimension() const;
    int nullity() const;
    int channels() const;
    const std::vector<int>& selected_rows() const;
    double inverse_jacobian() const;
    void transform(Mat&, bool encode, int cores) const;
};

// Conditional nullspace coordinates for the covariance-collapsed target.
// The precision depends only on retained predictors, auxiliaries and a frozen
// fitting-half anchor, so its inverse Jacobian is block triangular.
class PredictorTransport {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    PredictorTransport(const Model&, const PredictorBasis&, const Mat&, int chains, int iterations, int cores);
    ~PredictorTransport();
    const PredictorBasis& metadata() const;
    void transform(Mat&, bool encode, int cores, Vec* inverse_jacobian = nullptr) const;
};

// Subtract conditional polynomials in a triangular order, with unit Jacobian.
class TriangularShear {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    TriangularShear();
    // Bridge fitting uses the first half of each chain, grouped by factor.
    TriangularShear(const Mat&, const PredictorBasis&, int chains, int iterations, int cores);
    // Local fitting uses all rows of contiguous, equally sized chain blocks.
    TriangularShear(const Mat& training, int chains, int cores);
    TriangularShear(TriangularShear&&) noexcept;
    TriangularShear& operator=(TriangularShear&&) noexcept;
    ~TriangularShear();
    int nonlinear_components() const;
    void transform(Mat&, bool encode, int cores) const;
    void transform(Vec&, bool encode) const;
    Mat jacobian(Vec value) const;
    void serialize(Writer&);
    void serialize(Reader&);
};

// Yeo--Johnson powers in [0, 2], preserving real-line support.
class PowerWarp {
    Vec mean_, scale_, inverse_scale_, log_scale_, power_;
    PowerWarp(const Mat&, int chains, int iterations, int training, int cores);
public:
    PowerWarp() = default;
    // Bridge fitting uses the first half of each chain; local fitting uses all rows.
    PowerWarp(const Mat&, int chains, int iterations, int cores);
    PowerWarp(const Mat& training, int cores);
    void transform(Mat&, bool encode, int cores, Vec* inverse_jacobian = nullptr) const;
    // Both directions return the inverse log-Jacobian at the corresponding input.
    double transform(Vec&, bool encode) const;
    Vec derivative(const Vec& input) const;
    template<class A> void serialize(A& a) { a(mean_, scale_, inverse_scale_, log_scale_, power_); }
};
} // namespace byom::bridge_detail
