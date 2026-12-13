#pragma once
#include "core.hpp"

namespace byom {

Mat unpack_covariance(const Vec &coordinates, int dimension);
Vec pack_covariance(const Mat &cholesky);

// The sampler stores free coordinates. Predictions and Gaussian updates use
// the implied lower factor. Both current families use log SDs and Fisher-transformed partial correlations.
struct Covariance {
    enum Family { HuangWand, LKJ } family = HuangWand;
    double df = 2.; // Infinite for half-normal scales.
    Vec scale;
    double eta = 1.;

    bool conjugate() const { return family == HuangWand; }
    int size() const { return scale.size() * (scale.size() + 1) / 2; }
    void compile(int dimension);
    Mat factor(const Vec &x) const { return unpack_covariance(x, scale.size()); }
    Vec draw(RNG &rng, Mat *lower = nullptr) const;
    double log_density(const Vec &x) const;
    double scale_change(const Vec &x, int j, double delta) const;
    Vec update(RNG &rng, const Vec &x, const Mat &effects, int scans, double correlation) const;
    template<bool Gradient>
    std::pair<double, Vec> reference(const Vec &x, const Mat &natural,
                                     const std::vector<Mat> &curvature) const;

private:
    void lkj_update(RNG &rng, Vec &x, const Mat &effects) const;
    double lkj_density(const Vec &x, Vec *gradient = nullptr) const;
    void pullback(const Vec &x, const Mat &lower, const Mat &derivative, Vec &gradient) const;
    Vec log_scale;
    double constant = 0.;
    double scale_density(double log_ratio, double *gradient = nullptr) const;
};

} // namespace byom
