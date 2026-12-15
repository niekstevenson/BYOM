#pragma once
#include "core.hpp"

namespace byom {

void unpack_covariance(const Vec &coordinates, int dimension, Mat &factor);
inline Mat unpack_covariance(const Vec &coordinates, int dimension) {
    Mat factor;
    unpack_covariance(coordinates, dimension, factor);
    return factor;
}
Vec pack_covariance(const Mat &cholesky);

// Reorder the square root to condition the first d-r coordinates on the last r.
Mat observed_first(const Mat &factor, int r);

// Matrix expressions are compiled once. Parameters occupy the first slots,
// followed by constants and operations in evaluation order.
struct CovarianceModel {
    struct Parameter {
        std::string name;
        int rows, cols;
        Vec mean, scale;
        double df; // Zero for normal, positive for half-t, infinity for half-normal.
        int output = -1;
        std::vector<int> active;
        template<class A> void serialize(A& a) { a(name, rows, cols, mean, scale, df); }
    };
    struct Node {
        enum Op { Constant, Add, Subtract, Multiply, Product, Transpose, Diagonal,
                  Square, Exp, Tanh, Inverse, Stack, Bind, Subset, Replace } op;
        int left, right;
        Mat value;
        std::vector<int> index; // R subscripts, with zero for an omitted row or column.
        int start = 0, stride = 1, count = 0, rows = 0;
        int offset(int i) const { return start + i * stride; }
        template<class A> void serialize(A& a) {
            a(op, left, right, value);
            if (op == Subset || op == Replace) a(index);
        }
    };
    std::vector<Parameter> parameters;
    std::vector<Node> nodes;
    int width = 0;
    double constant = 0;
    void compile(int dimension);
    Vec draw(RNG& rng) const;
    double density(const Vec& x, Vec* gradient = nullptr) const;
    Vec update(RNG& rng, Vec x, const Mat& effects, int scans) const;
    void evaluate(const Vec& x, std::vector<Mat>& values, int last, double unused) const;
    Mat factor(const Vec& x, std::vector<Mat>& values) const;
    void reverse(const std::vector<Mat>& values, Mat seed, Vec& gradient) const;
    template<class A> void serialize(A& a) { a(parameters, nodes); }
};

// Both built-in families use log SDs and Fisher-transformed partial correlations.
// Custom terms use the free coordinates of the declared parameters.
struct Covariance {
    enum Family { HuangWand, LKJ, Custom } family = HuangWand;
    double df = 2.; // Infinite for half-normal scales.
    Vec scale;
    double eta = 1.;

    CovarianceModel model;
    bool custom() const { return family == Custom; }
    bool conjugate() const { return family == HuangWand; }
    int slice_dimension() const { return custom() ? model.width : scale.size(); }
    int size() const { return custom() ? model.width : scale.size() * (scale.size() + 1) / 2; }
    void compile(int dimension);
    Mat factor(const Vec &x) const {
        if (!custom()) return unpack_covariance(x, scale.size());
        std::vector<Mat> values;
        return model.factor(x, values);
    }
    Vec draw(RNG &rng, Mat *lower = nullptr) const;
    double log_density(const Vec& x, const Mat& lower) const;
    double scale_change(const Vec &x, int j, double delta) const;
    Vec update(RNG &rng, const Vec &x, const Mat &effects, int scans, double correlation) const;
    template<bool Gradient>
    std::pair<double, Vec> reference(const Vec &x, const Mat &natural,
                                     const std::vector<Mat> &curvature, int observed = 0, Mat* lower = nullptr) const;

    // Keep the factor and intermediate values for the likelihood gradient.
    double prior_score(const Vec& x, Mat& lower, std::vector<Mat>& values, Vec& gradient) const;
    void add_gradient(const Vec& x, const Mat& lower, const std::vector<Mat>& values,
                      const Mat& derivative, Vec& gradient) const;

private:
    void lkj_update(RNG &rng, Vec &x, const Mat &effects) const;
    double lkj_density(const Vec &x, Vec *gradient = nullptr) const;
    void pullback(const Vec &x, const Mat &lower, const Mat &derivative, Vec &gradient) const;
    Vec log_scale;
    double constant = 0.;
};

} // namespace byom
