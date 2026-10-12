#pragma once
#include <byom/guides.hpp>
#include <memory>

namespace byom::bridge_detail {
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

// Within each factor, subtract conditional polynomials in a triangular order.
// Fitting uses only the first half of each chain. Every shear has unit Jacobian.
class TriangularShear {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    TriangularShear(const Mat&, const PredictorBasis&, int chains, int iterations, int cores);
    ~TriangularShear();
    void transform(Mat&, bool encode, int cores) const;
};

// First-half Yeo--Johnson powers in [0, 2], preserving real-line support.
class PowerWarp {
    Vec mean_, scale_, inverse_scale_, log_scale_, power_;
public:
    PowerWarp(const Mat&, int chains, int iterations, int cores);
    void transform(Mat&, bool encode, int cores, Vec* inverse_jacobian = nullptr) const;
};
} // namespace byom::bridge_detail
