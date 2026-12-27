#include "bridge_transport.h"
#include <byom/parallel.hpp>
#include <byom/kernels.hpp>
#include <Eigen/SparseCholesky>
#include <Eigen/QR>
#include <Eigen/SparseQR>
#include <boost/math/tools/minima.hpp>
#include <algorithm>
#include <map>
#include <numeric>

namespace byom::bridge_detail {
namespace {
Vec guide_offset(const Model& model, int factor) {
    Vec offset = model.linear_offset.row(factor).transpose();
    // Infinite offsets denote fixed limit channels with zero design rows.
    // Their surrogate coordinate is arbitrary; likelihood mapping keeps the limit.
    for (double& value : offset) if (!std::isfinite(value)) value = 0;
    return offset;
}

struct FreeLayout {
    int dimension;
    std::vector<int> offsets;
    std::vector<int> stride;
    explicit FreeLayout(const Model& model, bool packed = false) : dimension(model.fixed_dimension) {
        for (const auto& t : model.terms) {
            offsets.push_back(dimension);
            stride.push_back(packed ? t.dimension() : t.latent_dimension());
            dimension += t.levels() * stride.back();
        }
    }

    template<class F>
    void designs(const Model& model, int factor, F append) const {
        for (const auto& b : model.fixed) append(b.design[factor], b.offset);
        for (int k = 0; k < int(model.terms.size()); ++k) {
            const auto& t = model.terms[k];
            const int g = t.membership[factor], p = t.latent_dimension();
            if (g >= 0) append(t.design[factor].leftCols(p), offsets[k] + g * stride[k]);
        }
    }
};
}

QuadraticGuide fit_training_guide(const Model& model, const Mat& samples,
                                  const Mat& factor_loglik, int chains,
                                  int iterations, int cores) {
    const int half = iterations / 2, n = chains * half,
              factors = model.factor_count(), p = model.response_count();
    const FreeLayout layout(model, true);
    QuadraticGuide result;
    result.anchors.resize(factors);
    result.gradients.resize(factors);
    result.precisions.resize(factors);
    parallel_for(cores, factors, [&](int f) {
        Mat predictors = Mat::Zero(n, p);
        if (model.linear_offset.size()) predictors.rowwise() += guide_offset(model, f).transpose();
        for (int c = 0; c < chains; ++c) {
            auto target = predictors.middleRows(c * half, half);
            layout.designs(model, f, [&](const auto& design, int offset) {
                target.noalias() += samples.block(c * iterations, offset, half, design.cols()) * design.transpose();
            });
        }
        Vec center = predictors.colwise().mean(),
            variance = (predictors.rowwise() - center.transpose()).array().square().colwise().mean();
        for (int j = 0; j < p; ++j) if (variance[j] <= 0) variance[j] = 1;
        int representative = 0;
        double nearest = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n; ++i) {
            const double distance = ((predictors.row(i).transpose() - center).array().square() /
                                     variance.array()).sum();
            if (distance < nearest) { nearest = distance; representative = i; }
        }
        Vec logs(n);
        for (int c = 0; c < chains; ++c)
            logs.segment(c * half, half) = factor_loglik.col(f).segment(c * iterations, half);
        auto fitted = fit_anchored_guide(predictors, logs, center, representative);
        result.anchors[f] = std::move(fitted.anchors[0]);
        result.gradients[f] = std::move(fitted.gradients[0]);
        result.precisions[f] = std::move(fitted.precisions[0]);
    });
    return result;
}

struct ConditionalTransport::Impl : FreeLayout {
    using Sparse = Eigen::SparseMatrix<double>;
    using Solver = Eigen::SimplicialLLT<Sparse, Eigen::Upper, Eigen::NaturalOrdering<int>>;
    using Permutation = Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int>;
    struct CovarianceScratch {
        Vec coordinates;
        Mat inverse_factor, precision, shift;
        explicit CovarianceScratch(const RandomTerm& term)
            : coordinates(term.covariance_dimension()), inverse_factor(term.dimension(), term.dimension()),
              precision(term.dimension(), term.dimension()),
              shift(term.latent_dimension(), term.observed.rows()) {}
    };
    struct Worker {
        Sparse matrix;
        Solver solver;
        Vec mean, coefficient, residual, rhs;
        std::vector<CovarianceScratch> covariance;
        double inverse_jacobian = 0;
        Worker(const Sparse& pattern, const Model& model, const Vec& natural)
            : matrix(pattern), mean(pattern.rows()), coefficient(pattern.rows()), residual(pattern.rows()), rhs(natural) {
            solver.analyzePattern(matrix);
            for (const auto& term : model.terms) covariance.emplace_back(term);
        }
        bool factorize() {
            solver.factorize(matrix);
            if (solver.info() != Eigen::Success) return false;
            mean = solver.solve(rhs);
            inverse_jacobian = 0;
            const auto& lower = solver.matrixL().nestedExpression();
            // The diagonal starts each compressed lower-triangular column.
            for (int j = 0; j < lower.cols(); ++j)
                inverse_jacobian -= std::log(lower.valuePtr()[lower.outerIndexPtr()[j]]);
            return mean.allFinite() && std::isfinite(inverse_jacobian);
        }
    };
    const Model& model;
    Sparse base;
    Permutation permutation;
    Vec natural;
    struct Term {
        int mean;
        Vec sum;
        std::vector<int> slots;
    };
    std::vector<Term> terms;
    std::vector<std::unique_ptr<Worker>> workers;

    Impl(const Model& model_, const QuadraticGuide& chart, int cores)
        : FreeLayout(model_), model(model_) {
        for (const auto& t : model.terms) {
            const int mean = t.observed.size() ? model.fixed[t.observed_fixed].offset : -1;
            terms.push_back({mean, t.observed.colwise().sum().transpose(), {}});
        }
        base.resize(dimension, dimension);
        natural.setZero(dimension);
        std::vector<Eigen::Triplet<double>> entries;
        for (const auto& block : model.fixed) {
            Mat prior = precision(block.prior_cholesky);
            natural.segment(block.offset, block.dimension()).noalias() += prior * block.prior_mean;
            for (int j = 0; j < block.dimension(); ++j)
                for (int i = j; i < block.dimension(); ++i)
                    entries.emplace_back(block.offset + i, block.offset + j, prior(i, j));
        }
        // Each level shares the measured coordinates' population mean.
        // Its precision block occurs once, with the sum over all levels.
        auto prior_entries = [&](auto emit) {
            for (int k = 0; k < int(terms.size()); ++k) {
                const auto& t = model.terms[k];
                const int p = t.latent_dimension();
                for (int g = 0; g < t.levels(); ++g) {
                    auto column = [&](int i) {
                        return i < p ? offsets[k] + g * p + i : terms[k].mean + i - p;
                    };
                    for (int j = 0; j < (g ? p : t.dimension()); ++j)
                        for (int i = j; i < t.dimension(); ++i)
                            emit(k, column(i), column(j));
                }
            }
        };
        prior_entries([&](int, int a, int b) {
            entries.emplace_back(std::max(a, b), std::min(a, b), 0.);
        });
        for (int f = 0; f < model.factor_count(); ++f) {
            std::vector<int> columns;
            std::vector<Vec> values;
            designs(model, f, [&](const auto& design, int offset) {
                for (int j = 0; j < design.cols(); ++j)
                    if (!design.col(j).isZero(0.)) {
                        columns.push_back(offset + j);
                        values.push_back(design.col(j));
                    }
            });
            Mat design(model.response_count(), columns.size());
            for (int j = 0; j < int(columns.size()); ++j) design.col(j) = values[j];
            Vec reference = chart.anchors[f];
            if (model.linear_offset.size()) reference -= guide_offset(model, f);
            Vec linear = design.transpose() * (chart.gradients[f] + chart.precisions[f] * reference);
            Mat curvature = design.transpose() * chart.precisions[f] * design;
            for (int j = 0; j < int(columns.size()); ++j) {
                natural[columns[j]] += linear[j];
                for (int i = 0; i < int(columns.size()); ++i)
                    if (columns[i] >= columns[j])
                        entries.emplace_back(columns[i], columns[j], curvature(i, j));
            }
        }
        base.setFromTriplets(entries.begin(), entries.end());
        base.makeCompressed();
        {
            Sparse full = base.selfadjointView<Eigen::Lower>(), ordered(dimension, dimension);
            Permutation inverse;
            Eigen::AMDOrdering<int> ordering;
            ordering(full, inverse);
            permutation = inverse.inverse();
            // Upper storage lets Eigen factor the preordered values directly.
            ordered.selfadjointView<Eigen::Upper>() =
                base.selfadjointView<Eigen::Lower>().twistedBy(permutation);
            base.swap(ordered);
        }
        natural = (permutation * natural).eval();
        prior_entries([&](int k, int i, int j) {
            const int a = permutation.indices()[i], b = permutation.indices()[j], col = std::max(a, b);
            const auto* rows = base.innerIndexPtr();
            const auto* it = std::find(rows + base.outerIndexPtr()[col],
                                       rows + base.outerIndexPtr()[col + 1], std::min(a, b));
            terms[k].slots.push_back(it - rows);
        });
        for (int worker = 0; worker < cores; ++worker) {
            workers.emplace_back(new Worker(base, model, natural));
            if (model.terms.empty() && !workers.back()->factorize())
                throw std::runtime_error("bridge conditional precision could not be factored");
        }
    }

    bool update(Worker& worker, const Mat& rows, int row) {
        for (int k = 0; k < int(model.terms.size()); ++k) {
            const auto& term = model.terms[k];
            auto& scratch = worker.covariance[k];
            scratch.coordinates = rows.row(row).segment(dimension + term.covariance_offset,
                                                        term.covariance_dimension()).transpose();
            Mat factor = term.covariance.factor(scratch.coordinates);
            scratch.inverse_factor.setIdentity();
            factor.triangularView<Eigen::Lower>().solveInPlace(scratch.inverse_factor);
            scratch.precision.noalias() = scratch.inverse_factor.transpose() * scratch.inverse_factor;
            if (!scratch.precision.allFinite()) return false;
            const auto& layout = terms[k];
            const int p = term.latent_dimension(), r = term.observed.cols();
            if (r) {
                // Expand [u_g, y_g - m]' Q [u_g, y_g - m] in the free variables (u_g, m).
                auto& Q = scratch.precision;
                Q.bottomLeftCorner(r, p) *= -1;
                scratch.shift.noalias() = Q.bottomLeftCorner(r, p).transpose() * term.observed.transpose();
                for (int i = 0; i < scratch.shift.size(); ++i) {
                    const int j = permutation.indices()[offsets[k] + i];
                    worker.rhs[j] = natural[j] + scratch.shift.data()[i];
                }
                for (int i = 0; i < r; ++i) {
                    const int j = permutation.indices()[layout.mean + i];
                    worker.rhs[j] = natural[j] + Q.row(p + i).tail(r).dot(layout.sum);
                }
                Q.bottomRightCorner(r, r) *= term.levels();
            }
            int entry = 0;
            for (int level = 0; level < term.levels(); ++level)
                for (int j = 0; j < (level ? p : term.dimension()); ++j)
                    for (int i = j; i < term.dimension(); ++i) {
                        const int slot = layout.slots[entry++];
                        worker.matrix.valuePtr()[slot] = base.valuePtr()[slot] + scratch.precision(i, j);
                    }
        }
        return worker.factorize();
    }
};

ConditionalTransport::ConditionalTransport(const Model& model, const QuadraticGuide& chart, int cores)
    : impl_(new Impl(model, chart, cores)) {}
ConditionalTransport::~ConditionalTransport() = default;

void ConditionalTransport::transform(Mat& rows, bool encode, int cores, Vec* inverse_jacobian) {
    auto& x = *impl_;
    if (inverse_jacobian) inverse_jacobian->resize(rows.rows());
    const int workers = std::min(cores, int(rows.rows()));
    parallel_for(cores, workers, [&](int index) {
        auto& worker = *x.workers[index];
        const int begin = rows.rows() * index / workers, end = rows.rows() * (index + 1) / workers;
        for (int row = begin; row < end; ++row) {
            if (!x.model.terms.empty() && !x.update(worker, rows, row)) {
                rows.row(row).head(x.dimension).setConstant(std::numeric_limits<double>::quiet_NaN());
                if (inverse_jacobian) (*inverse_jacobian)[row] = neg_inf;
                continue;
            }
            worker.coefficient = rows.row(row).head(x.dimension).transpose();
            if (encode) {
                worker.residual.noalias() = x.permutation * worker.coefficient;
                worker.residual -= worker.mean;
                worker.coefficient.noalias() = worker.solver.matrixU() * worker.residual;
            } else {
                worker.residual = worker.solver.matrixU().solve(worker.coefficient);
                worker.residual += worker.mean;
                worker.coefficient.noalias() = x.permutation.transpose() * worker.residual;
            }
            rows.row(row).head(x.dimension) = worker.coefficient.transpose();
            if (inverse_jacobian) (*inverse_jacobian)[row] = worker.inverse_jacobian;
        }
    });
}

struct PredictorBasis::Impl : FreeLayout {
    using Sparse = Eigen::SparseMatrix<double>;
    using QR = Eigen::SparseQR<Sparse, Eigen::COLAMDOrdering<int>>;
    int channels, rank = 0;
    std::vector<int> active, unused, selected_rows;
    Vec scales;
    Sparse predictors, upper;
    std::unique_ptr<QR> qr;
    double inverse_jacobian = 0;

    explicit Impl(const Model& model)
        : FreeLayout(model), channels(model.response_count()) {
        const int columns = model.factor_count() * channels;
        std::vector<Eigen::Triplet<double>> entries;
        Vec norm = Vec::Zero(columns);
        std::vector<int> row_index(dimension, -1), column_index(columns, -1), labels;
        for (int f = 0; f < model.factor_count(); ++f)
            designs(model, f, [&](const auto& design, int offset) {
                for (int j = 0; j < design.cols(); ++j)
                    for (int i = 0; i < design.rows(); ++i) if (design(i, j) != 0) {
                        const int column = f * channels + i;
                        entries.emplace_back(offset + j, column, design(i, j));
                        norm[column] = std::hypot(norm[column], design(i, j));
                        row_index[offset + j] = 0;
                    }
            });
        for (int i = 0; i < dimension; ++i) {
            if (row_index[i] >= 0) {
                row_index[i] = active.size();
                active.push_back(i);
            } else unused.push_back(i);
        }
        for (int j = 0; j < columns; ++j) if (norm[j] > 0) {
            column_index[j] = labels.size();
            labels.push_back(j);
        }
        if (active.empty()) return;
        for (auto& entry : entries)
            entry = Eigen::Triplet<double>(row_index[entry.row()], column_index[entry.col()],
                                          entry.value() / norm[entry.col()]);
        Sparse selected;
        {
            Sparse all(active.size(), labels.size());
            all.setFromTriplets(entries.begin(), entries.end());
            all.makeCompressed();
            std::vector<Eigen::Triplet<double>>().swap(entries);
            const int q = active.size();
            Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> basis(q, q);
            Vec projected(q), residual(q), correction(q);
            scales.resize(q);
            const double tolerance = 32 * std::numeric_limits<double>::epsilon() * q;
            // Stream sparse candidate rows. Only accepted directions occupy the
            // dense basis; a wide QR would retain a much larger, filled-in R.
            for (int column = 0; column < all.cols() && rank < q; ++column) {
                auto projection = projected.head(rank);
                projection.setZero();
                for (Sparse::InnerIterator value(all, column); value; ++value)
                    projection.noalias() += value.value() * basis.row(value.row()).head(rank).transpose();
                if (1 - projection.squaredNorm() <= tolerance) continue;
                residual.setZero();
                for (Sparse::InnerIterator value(all, column); value; ++value)
                    residual[value.row()] = value.value();
                if (rank) {
                    residual.noalias() -= basis.leftCols(rank) * projection;
                    correction.head(rank).noalias() = basis.leftCols(rank).transpose() * residual;
                    residual.noalias() -= basis.leftCols(rank) * correction.head(rank);
                }
                const double length = residual.norm();
                if (length * length <= tolerance) continue;
                basis.col(rank) = residual / length;
                const int original = labels[column];
                selected_rows.push_back(original);
                scales[rank] = norm[original];
                for (Sparse::InnerIterator value(all, column); value; ++value)
                    entries.emplace_back(value.row(), rank, value.value());
                ++rank;
            }
            scales.conservativeResize(rank);
            selected.resize(active.size(), rank);
            selected.setFromTriplets(entries.begin(), entries.end());
            selected.makeCompressed();
        }
        predictors = selected.transpose();
        predictors.makeCompressed();
        qr.reset(new QR);
        qr->compute(selected);
        upper = qr->matrixR().topLeftCorner(rank, rank);
        inverse_jacobian = -scales.array().log().sum();
        for (int j = 0; j < rank; ++j)
            for (Sparse::InnerIterator value(upper, j); value; ++value)
                if (value.row() == j) inverse_jacobian -= std::log(std::abs(value.value()));
    }

    void transform(Mat& samples, bool encode, int cores) const {
        if (!qr) return;
        const int a = active.size(), u = unused.size(), workers = std::min(cores, int(samples.rows()));
        parallel_for(cores, workers, [&](int worker) {
            const int begin = samples.rows() * worker / workers, end = samples.rows() * (worker + 1) / workers;
            for (int first = begin; first < end; first += 32) {
                const int count = std::min(32, end - first);
                Mat coefficients(a, count), unobserved(u, count), orthogonal, values;
                if (encode) {
                    for (int j = 0; j < a; ++j)
                        coefficients.row(j) = samples.block(first, active[j], count, 1).transpose();
                    for (int j = 0; j < u; ++j)
                        unobserved.row(j) = samples.block(first, unused[j], count, 1).transpose();
                    orthogonal = qr->matrixQ().adjoint() * coefficients;
                    values = predictors * coefficients;
                    values.array().colwise() *= scales.array();
                    samples.block(first, 0, count, rank) = values.transpose();
                    samples.block(first, rank, count, a - rank) = orthogonal.bottomRows(a - rank).transpose();
                    samples.block(first, a, count, u) = unobserved.transpose();
                } else {
                    values = samples.block(first, 0, count, rank).transpose();
                    values.array().colwise() /= scales.array();
                    orthogonal.resize(a, count);
                    orthogonal.topRows(rank) = qr->colsPermutation().transpose() * values;
                    auto leading = orthogonal.topRows(rank);
                    upper.transpose().triangularView<Eigen::Lower>().solveInPlace(leading);
                    orthogonal.bottomRows(a - rank) = samples.block(first, rank, count, a - rank).transpose();
                    unobserved = samples.block(first, a, count, u).transpose();
                    coefficients = qr->matrixQ() * orthogonal;
                    for (int j = 0; j < a; ++j)
                        samples.block(first, active[j], count, 1) = coefficients.row(j).transpose();
                    for (int j = 0; j < u; ++j)
                        samples.block(first, unused[j], count, 1) = unobserved.row(j).transpose();
                }
            }
        });
    }
};

PredictorBasis::PredictorBasis(const Model& model) : impl_(new Impl(model)) {}
PredictorBasis::~PredictorBasis() = default;
int PredictorBasis::predictor_dimension() const { return impl_->rank; }
int PredictorBasis::nullity() const { return impl_->dimension - impl_->rank; }
int PredictorBasis::channels() const { return impl_->channels; }
const std::vector<int>& PredictorBasis::selected_rows() const { return impl_->selected_rows; }
double PredictorBasis::inverse_jacobian() const { return impl_->inverse_jacobian; }
void PredictorBasis::transform(Mat& samples, bool encode, int cores) const { impl_->transform(samples, encode, cores); }

struct PredictorTransport::Impl : FreeLayout {
    struct TermScratch {
        Mat effects, anchored, gram, inverse, precision, weighted_null;
        Vec scale;
        Eigen::LLT<Mat> factor;
        TermScratch(const RandomTerm& term, int nullity)
            : effects(term.levels(), term.dimension()), anchored(term.levels(), term.dimension()),
              gram(term.dimension(), term.dimension()),
              inverse(term.dimension(), term.dimension()), precision(term.dimension(), term.dimension()),
              weighted_null(term.dimension(), nullity), scale(term.dimension()) {}
    };
    struct Worker {
        Mat precision;
        Vec rhs, mean, hidden;
        Eigen::LLT<Mat> factor;
        std::vector<TermScratch> terms;
        Worker(const Model& model, int nullity)
            : precision(nullity, nullity), rhs(nullity), mean(nullity), hidden(nullity) {
            for (const auto& term : model.terms) terms.emplace_back(term, nullity);
        }
    };
    const Model& model;
    const PredictorBasis& basis;
    int rank, nullity;
    Mat null, effect_null, fixed_precision;
    Vec anchor, fixed_natural;
    std::vector<Mat> fixed_left;
    std::vector<int> auxiliary_offsets;
    std::vector<std::unique_ptr<Worker>> workers;

    void lift_directions() {
        // Lift the free null directions to the full random effects. For a measured
        // value y, a change in y - m is the negative change in the mean m.
        if (dimension == model.fixed_dimension + model.effect_dimension) return;
        effect_null.resize(model.effect_dimension, nullity);
        for (int k = 0; k < int(model.terms.size()); ++k) {
            const auto& t = model.terms[k];
            const int p = t.latent_dimension(), r = t.observed.cols();
            for (int g = 0; g < t.levels(); ++g) {
                auto block = effect_null.middleRows(t.effect_offset + g * t.dimension(), t.dimension());
                block.topRows(p) = null.middleRows(offsets[k] + g * p, p);
                if (r) block.bottomRows(r) = -null.middleRows(model.fixed[t.observed_fixed].offset, r);
            }
        }
    }

    auto effect_directions() const {
        return (effect_null.size() ? effect_null : null).bottomRows(model.effect_dimension);
    }

    Impl(const Model& model_, const PredictorBasis& basis_, const Mat& samples,
         int chains, int iterations, int cores)
        : FreeLayout(model_), model(model_), basis(basis_),
          rank(basis.predictor_dimension()), nullity(basis.nullity()) {
        int offset = dimension;
        for (const auto& term : model.terms) {
            auxiliary_offsets.push_back(offset);
            offset += term.dimension();
        }
        if (!nullity) return;
        Mat probes = Mat::Zero(nullity, dimension);
        probes.middleCols(rank, nullity).setIdentity();
        basis.transform(probes, false, cores);
        null = probes.transpose();
        lift_directions();
        const int half = iterations / 2;
        Mat mean = Mat::Zero(1, dimension);
        for (int c = 0; c < chains; ++c)
            mean += samples.block(c * iterations, 0, half, dimension).colwise().sum();
        mean /= chains * half;
        basis.transform(mean, true, 1);
        anchor = effect_directions() * mean.row(0).segment(rank, nullity).transpose();
        fixed_precision = Mat::Zero(nullity, nullity);
        fixed_natural = Vec::Zero(nullity);
        for (const auto& block : model.fixed) {
            Mat left = null.middleRows(block.offset, block.dimension()).transpose() *
                       precision(block.prior_cholesky);
            fixed_precision.noalias() += left * null.middleRows(block.offset, block.dimension());
            fixed_natural.noalias() += left * block.prior_mean;
            fixed_left.push_back(std::move(left));
        }
        for (int worker = 0; worker < cores; ++worker)
            workers.emplace_back(new Worker(model, nullity));
    }

    bool conditional(Worker& worker, const Mat& reference, int row) const {
        worker.precision = fixed_precision;
        worker.rhs = fixed_natural;
        for (int k = 0; k < int(model.fixed.size()); ++k) {
            const auto& block = model.fixed[k];
            worker.rhs.noalias() -= fixed_left[k] *
                reference.row(row).segment(block.offset, block.dimension()).transpose();
        }
        for (int k = 0; k < int(model.terms.size()); ++k) {
            const auto& term = model.terms[k];
            auto& scratch = worker.terms[k];
            const int d = term.dimension(), levels = term.levels();
            scratch.scale = (.5 * reference.row(row).segment(auxiliary_offsets[k], d)
                                      .transpose().array()).exp() / std::sqrt(2 * term.covariance.df);
            const int p = term.latent_dimension(), r = term.observed.cols();
            for (int g = 0; g < levels; ++g)
                scratch.effects.row(g).head(p) = reference.row(row).segment(offsets[k] + g * p, p);
            if (r) scratch.effects.rightCols(r) = term.observed.rowwise() -
                reference.row(row).segment(model.fixed[term.observed_fixed].offset, r);
            for (int g = 0; g < levels; ++g)
                scratch.anchored.row(g) = (scratch.effects.row(g) +
                    anchor.segment(term.effect_offset + g * d, d).transpose()).array() * scratch.scale.transpose().array();
            scratch.gram.noalias() = scratch.anchored.transpose() * scratch.anchored;
            scratch.gram.diagonal().array() += 1.;
            scratch.factor.compute(scratch.gram);
            if (scratch.factor.info() != Eigen::Success) return false;
            // D H^-1 D is (Psi + B0'B0)^-1. This avoids forming exp(-log a).
            scratch.inverse = scratch.scale.asDiagonal();
            scratch.factor.matrixL().solveInPlace(scratch.inverse);
            scratch.precision.noalias() = scratch.inverse.transpose() * scratch.inverse;
            scratch.precision *= term.covariance.df + d - 1 + levels;
            for (int g = 0; g < levels; ++g) {
                auto local_null = effect_directions().middleRows(term.effect_offset + g * d, d);
                scratch.weighted_null.noalias() = scratch.precision * local_null;
                worker.precision.noalias() += local_null.transpose() * scratch.weighted_null;
                worker.rhs.noalias() -= scratch.weighted_null.transpose() * scratch.effects.row(g).transpose();
            }
        }
        if (!worker.precision.allFinite()) return false;
        worker.factor.compute(worker.precision);
        if (worker.factor.info() != Eigen::Success) return false;
        worker.mean = worker.factor.solve(worker.rhs);
        return worker.mean.allFinite();
    }

    void transform(Mat& rows, bool encode, int cores, Vec* inverse_jacobian) const {
        if (inverse_jacobian)
            *inverse_jacobian = Vec::Constant(rows.rows(), basis.inverse_jacobian());
        Mat reference;
        if (nullity && encode) reference = rows;
        if (encode) basis.transform(rows, true, cores);
        if (nullity) {
            if (!encode) {
                reference = rows;
                reference.middleCols(rank, nullity).setZero();
                basis.transform(reference, false, cores);
            }
            constexpr int block = 64;
            const int tasks = (rows.rows() + block - 1) / block, count = std::min(cores, tasks);
            parallel_for(cores, count, [&](int index) {
                auto& worker = *workers[index];
                for (int task = index; task < tasks; task += count) {
                    const int begin = task * block, end = std::min(begin + block, int(rows.rows()));
                    if (encode)
                        reference.block(begin, 0, end - begin, dimension).noalias() -=
                            rows.block(begin, rank, end - begin, nullity) * null.transpose();
                    for (int row = begin; row < end; ++row) {
                        if (!conditional(worker, reference, row)) {
                            rows.row(row).segment(rank, nullity).setConstant(std::numeric_limits<double>::quiet_NaN());
                            if (inverse_jacobian) (*inverse_jacobian)[row] = neg_inf;
                            continue;
                        }
                        worker.hidden = rows.row(row).segment(rank, nullity).transpose();
                        if (encode) {
                            worker.rhs = worker.hidden - worker.mean;
                            worker.hidden.noalias() = worker.factor.matrixU() * worker.rhs;
                        } else {
                            worker.factor.matrixU().solveInPlace(worker.hidden);
                            worker.hidden += worker.mean;
                        }
                        rows.row(row).segment(rank, nullity) = worker.hidden.transpose();
                        if (inverse_jacobian)
                            (*inverse_jacobian)[row] -= worker.factor.matrixLLT().diagonal().array().log().sum();
                    }
                    if (!encode) {
                        reference.block(begin, 0, end - begin, dimension).noalias() +=
                            rows.block(begin, rank, end - begin, nullity) * null.transpose();
                        rows.block(begin, 0, end - begin, dimension) =
                            reference.block(begin, 0, end - begin, dimension);
                    }
                }
            });
        } else if (!encode) basis.transform(rows, false, cores);
    }
};

PredictorTransport::PredictorTransport(const Model& model, const PredictorBasis& basis, const Mat& samples,
                                     int chains, int iterations, int cores)
    : impl_(new Impl(model, basis, samples, chains, iterations, cores)) {}
PredictorTransport::~PredictorTransport() = default;
const PredictorBasis& PredictorTransport::metadata() const { return impl_->basis; }
void PredictorTransport::transform(Mat& rows, bool encode, int cores, Vec* inverse_jacobian) const {
    impl_->transform(rows, encode, cores, inverse_jacobian);
}

struct TriangularShear::Impl {
    struct Component {
        int target;
        bool quadratic;
        std::vector<int> parents;
        Vec center, scale, coefficient;
        double target_mean, target_scale;
        template<class A> void serialize(A& a) {
            a(target, quadratic, parents, center, scale, coefficient, target_mean, target_scale);
        }
    };
    std::vector<Component> components;
    int width = 0;
    Impl() = default;
    template<class A> void serialize(A& a) { a(components, width); }

    static std::vector<std::vector<int>> groups(const PredictorBasis& transport) {
        std::map<int, std::vector<int>> selected;
        for (int j = 0; j < transport.predictor_dimension(); ++j)
            selected[transport.selected_rows()[j] / transport.channels()].push_back(j);
        std::vector<std::vector<int>> result;
        for (auto& group : selected) if (group.second.size() > 1)
            result.push_back(std::move(group.second));
        return result;
    }

    static std::vector<std::vector<int>> single_group(int dimension) {
        if (dimension < 2) return {};
        std::vector<int> columns(dimension);
        std::iota(columns.begin(), columns.end(), 0);
        return {std::move(columns)};
    }

    static Mat design(const Mat& x) {
        const int p = x.cols();
        Mat result(x.rows(), 1 + p + p * (p + 1) / 2);
        result.col(0).setOnes();
        result.middleCols(1, p) = x;
        int column = 1 + p;
        for (int j = 1; j <= p; ++j)
            for (int k = j; k <= p; ++k)
                result.col(column++) = result.col(j).array() * result.col(k).array();
        return result;
    }

    static Mat subset(const Mat& features, const std::vector<int>& remaining,
                      int target, int dimension) {
        const int p = remaining.size() - 1;
        Mat result(features.rows(), 1 + p + p * (p + 1) / 2);
        result.col(0) = features.col(0);
        int column = 1;
        for (int j : remaining) if (j != target) result.col(column++) = features.col(1 + j);
        for (int j : remaining) if (j != target)
            for (int k : remaining) if (k >= j && k != target)
                result.col(column++) = features.col(1 + dimension +
                    j * dimension - j * (j - 1) / 2 + k - j);
        return result;
    }

    static Vec least_squares(const Mat& design, const Vec& response) {
        Eigen::ColPivHouseholderQR<Mat> qr(design);
        // Use numerical rank, excluding roundoff-sized polynomial directions.
        // Compression preserves min(rows, cols), hence Eigen's rank threshold.
        const int rank = qr.rank();
        Vec projected = qr.householderQ().setLength(rank).adjoint() * response;
        Vec coefficient = Vec::Zero(design.cols());
        coefficient.head(rank) = qr.matrixQR().topLeftCorner(rank, rank)
            .triangularView<Eigen::Upper>().solve(projected.head(rank));
        return qr.colsPermutation() * coefficient;
    }

    Impl(const Mat& samples, const std::vector<std::vector<int>>& groups,
         int chains, int iterations, int training, int cores) {
        std::vector<std::vector<Component>> fitted(groups.size());
        const int n = chains * training, cut = training / 2;
        std::vector<int> fold[2];
        for (int c = 0; c < chains; ++c)
            for (int t = 0; t < training; ++t) fold[t < cut ? 0 : 1].push_back(c * training + t);
        parallel_for(cores, groups.size(), [&](int group) {
            const auto& indices = groups[group];
            const int original_p = indices.size();
            Mat raw(n, original_p);
            for (int c = 0; c < chains; ++c)
                for (int j = 0; j < original_p; ++j)
                    raw.block(c * training, j, training, 1) =
                        samples.col(indices[j]).segment(c * iterations, training);
            Vec center = raw.colwise().mean();
            raw.rowwise() -= center.transpose();
            Vec scale = raw.array().square().colwise().mean().sqrt();
            for (double& value : scale) if (value == 0) value = 1;
            raw.array().rowwise() /= scale.transpose().array();
            Mat reduced[2];
            Vec fold_mean[2];
            for (int f = 0; f < 2; ++f) {
                Mat training(fold[f].size(), original_p);
                for (int i = 0; i < training.rows(); ++i) training.row(i) = raw.row(fold[f][i]);
                fold_mean[f] = training.colwise().mean();
                Eigen::HouseholderQR<Mat> qr(design(training));
                reduced[f] = qr.matrixQR().topRows(qr.matrixQR().diagonalSize())
                    .triangularView<Eigen::Upper>();
            }
            // Every candidate predictor and response is a column of this
            // common feature matrix. QR preserves all their residual norms,
            // so subsequent regressions depend on feature count, not draws.
            Mat combined(reduced[0].rows() + reduced[1].rows(), reduced[0].cols());
            combined.topRows(reduced[0].rows()) = reduced[0];
            combined.bottomRows(reduced[1].rows()) = reduced[1];
            std::vector<int> remaining(original_p);
            std::iota(remaining.begin(), remaining.end(), 0);
            while (remaining.size() > 1) {
                const int p = remaining.size();
                int target = 0;
                double best = -std::numeric_limits<double>::infinity();
                Vec best_errors;
                for (int j = 0; j < p; ++j) {
                    const int source = remaining[j];
                    Vec errors = Vec::Zero(3);
                    Mat local[2] = {subset(reduced[0], remaining, source, original_p),
                                    subset(reduced[1], remaining, source, original_p)};
                    for (int f = 0; f < 2; ++f) {
                        const Mat& train = local[f];
                        const Mat& test = local[1 - f];
                        Vec response = reduced[f].col(1 + source), truth = reduced[1 - f].col(1 + source);
                        errors[0] += (truth - fold_mean[f][source] * test.col(0)).squaredNorm();
                        Vec linear = least_squares(train.leftCols(p), response);
                        Vec quadratic = least_squares(train, response);
                        errors[1] += (truth - test.leftCols(p) * linear).squaredNorm();
                        errors[2] += (truth - test * quadratic).squaredNorm();
                    }
                    errors /= n;
                    const double gain = errors[1] == 0 && errors[2] == 0
                        ? 0 : std::log(errors[1] / errors[2]);
                    if (j == 0 || gain > best) { best = gain; target = j; best_errors = errors; }
                }
                Eigen::Index degree;
                best_errors.minCoeff(&degree);
                if (degree) {
                    const int source = remaining[target];
                    Component out;
                    out.target = indices[source];
                    out.quadratic = degree == 2;
                    out.target_mean = center[source];
                    out.target_scale = scale[source];
                    out.center.resize(p - 1);
                    out.scale.resize(p - 1);
                    for (int j = 0, k = 0; j < p; ++j) if (j != target) {
                        const int parent = remaining[j];
                        out.parents.push_back(indices[parent]);
                        out.center[k] = center[parent];
                        out.scale[k++] = scale[parent];
                    }
                    Mat full = subset(combined, remaining, source, original_p);
                    const int width = out.quadratic ? full.cols() : p;
                    out.coefficient = least_squares(full.leftCols(width), combined.col(1 + source));
                    fitted[group].push_back(std::move(out));
                }
                remaining.erase(remaining.begin() + target);
            }
        });
        for (auto& group : fitted)
            for (auto& component : group) {
                width = std::max(width, int(component.parents.size()));
                components.push_back(std::move(component));
            }
    }

    // Limit extrapolation in training SDs only after evaluating the linear terms.
    static constexpr double quadratic_limit = 12.;
    static void limit_quadratic_inputs(Vec& x, int p) {
        for (int j = 0; j < p; ++j)
            x[j] = std::clamp(x[j], -quadratic_limit, quadratic_limit);
    }

    template<class Row>
    void transform_row(Row& row, bool encode, Vec& x) const {
        for (int index = 0; index < int(components.size()); ++index) {
            const auto& component = components[encode ? index : components.size() - 1 - index];
            const int p = component.parents.size();
            for (int j = 0; j < p; ++j)
                x[j] = (row[component.parents[j]] - component.center[j]) / component.scale[j];
            double fitted = component.coefficient[0];
            for (int j = 0; j < p; ++j) fitted += component.coefficient[1 + j] * x[j];
            if (component.quadratic) {
                limit_quadratic_inputs(x, p);
                int k = 1 + p;
                for (int j = 0; j < p; ++j)
                    for (int l = j; l < p; ++l) fitted += component.coefficient[k++] * x[j] * x[l];
            }
            row[component.target] += (encode ? -1 : 1) *
                (component.target_mean + component.target_scale * fitted);
        }
    }

    void transform(Mat& rows, bool encode, int cores) const {
        const int workers = std::min(cores, int(rows.rows()));
        parallel_for(cores, workers, [&](int worker) {
            Vec x(width);
            const int begin = rows.rows() * worker / workers, end = rows.rows() * (worker + 1) / workers;
            for (int i = begin; i < end; ++i) {
                auto row = rows.row(i);
                transform_row(row, encode, x);
            }
        });
    }

    void transform(Vec& row, bool encode) const {
        Vec x(width);
        transform_row(row, encode, x);
    }

    Mat jacobian(Vec row) const {
        Mat result = Mat::Identity(row.size(), row.size());
        Vec x(width), derivative(width);
        for (const auto& component : components) {
            const int p = component.parents.size();
            double fitted = component.coefficient[0];
            for (int j = 0; j < p; ++j) {
                x[j] = (row[component.parents[j]] - component.center[j]) / component.scale[j];
                derivative[j] = component.coefficient[1 + j];
                fitted += derivative[j] * x[j];
            }
            if (component.quadratic) {
                limit_quadratic_inputs(x, p);
                int k = 1 + p;
                for (int j = 0; j < p; ++j)
                    for (int l = j; l < p; ++l) {
                        const double coefficient = component.coefficient[k++];
                        fitted += coefficient * x[j] * x[l];
                        derivative[j] += coefficient * x[l];
                        derivative[l] += coefficient * x[j];
                    }
                // At and beyond the limit only the linear slope remains.
                for (int j = 0; j < p; ++j)
                    if (std::abs(x[j]) == quadratic_limit) derivative[j] = component.coefficient[1 + j];
            }
            for (int j = 0; j < p; ++j)
                result.row(component.target) -= component.target_scale * derivative[j] /
                    component.scale[j] * result.row(component.parents[j]);
            row[component.target] -= component.target_mean + component.target_scale * fitted;
        }
        return result;
    }


};

TriangularShear::TriangularShear() : impl_(new Impl) {}
TriangularShear::TriangularShear(const Mat& samples, const PredictorBasis& transport,
                               int chains, int iterations, int cores)
    : impl_(new Impl(samples, Impl::groups(transport), chains, iterations, iterations / 2, cores)) {}
TriangularShear::TriangularShear(const Mat& training, int chains, int cores)
    : impl_(new Impl(training, Impl::single_group(training.cols()),
                     chains, training.rows() / chains, training.rows() / chains, cores)) {}
TriangularShear::TriangularShear(TriangularShear&&) noexcept = default;
TriangularShear& TriangularShear::operator=(TriangularShear&&) noexcept = default;
TriangularShear::~TriangularShear() = default;
int TriangularShear::nonlinear_components() const {
    return std::count_if(impl_->components.begin(), impl_->components.end(),
                         [](const auto& component) { return component.quadratic; });
}
void TriangularShear::transform(Mat& samples, bool encode, int cores) const { impl_->transform(samples, encode, cores); }
void TriangularShear::transform(Vec& value, bool encode) const { impl_->transform(value, encode); }
Mat TriangularShear::jacobian(Vec value) const { return impl_->jacobian(std::move(value)); }
void TriangularShear::serialize(Writer& archive) { impl_->serialize(archive); }
void TriangularShear::serialize(Reader& archive) { impl_->serialize(archive); }

PowerWarp::PowerWarp(const Mat& samples, int chains, int iterations, int cores)
    : PowerWarp(samples, chains, iterations, iterations / 2, cores) {}
PowerWarp::PowerWarp(const Mat& training, int cores)
    : PowerWarp(training, 1, training.rows(), training.rows(), cores) {}
PowerWarp::PowerWarp(const Mat& samples, int chains, int iterations, int training, int cores) {
    const int n = chains * training, d = samples.cols();
    mean_.resize(d);
    scale_.resize(d);
    inverse_scale_.resize(d);
    log_scale_.resize(d);
    power_.resize(d);
    parallel_for(cores, d, [&](int j) {
        Vec x(n), log_magnitude(n);
        for (int c = 0; c < chains; ++c)
            x.segment(c * training, training) = samples.col(j).segment(c * iterations, training);
        mean_[j] = x.mean();
        x.array() -= mean_[j];
        scale_[j] = std::sqrt(x.squaredNorm() / n);
        // A short adaptation window can be constant. Center this coordinate
        // and let the regularized proposal supply its scale. Bridge fits still
        // require variation in their training half.
        if (training == iterations && scale_[j] == 0) {
            scale_[j] = inverse_scale_[j] = power_[j] = 1;
            log_scale_[j] = 0;
            return;
        }
        if (!(scale_[j] > 0) || !std::isfinite(scale_[j]))
            throw std::invalid_argument("power fitting draws need finite, nonzero variance in every coefficient");
        inverse_scale_[j] = 1 / scale_[j];
        log_scale_[j] = std::log(scale_[j]);
        x *= inverse_scale_[j];
        double signed_log = 0;
        for (int i = 0; i < n; ++i) {
            log_magnitude[i] = std::log1p(std::abs(x[i]));
            signed_log += x[i] >= 0 ? log_magnitude[i] : -log_magnitude[i];
        }
        auto objective = [&](double power) {
            double sum = 0, square = 0;
            const double positive_inverse = power == 0 ? 0 : 1 / power,
                         negative_inverse = power == 2 ? 0 : 1 / (2 - power);
            for (int i = 0; i < n; ++i) {
                const double p = x[i] >= 0 ? power : 2 - power;
                double y = p == 0 ? log_magnitude[i] : std::expm1(p * log_magnitude[i]) *
                    (x[i] >= 0 ? positive_inverse : negative_inverse);
                if (x[i] < 0) y = -y;
                sum += y;
                square += y * y;
            }
            return .5 * n * std::log(square / n - (sum / n) * (sum / n)) -
                   (power - 1) * signed_log;
        };
        auto optimum = boost::math::tools::brent_find_minima(objective, 0., 2., 26);
        power_[j] = optimum.first;
        for (double candidate : {0., 1., 2.}) {
            const double value = objective(candidate);
            if (value < optimum.second) {
                optimum.second = value;
                power_[j] = candidate;
            }
        }
    });
}

void PowerWarp::transform(Mat& rows, bool encode, int cores, Vec* inverse_jacobian) const {
    if (inverse_jacobian) inverse_jacobian->resize(rows.rows());
    const int workers = std::min(cores, int(rows.rows()));
    parallel_for(cores, workers, [&](int worker) {
        const int begin = rows.rows() * worker / workers, end = rows.rows() * (worker + 1) / workers;
        if (inverse_jacobian) inverse_jacobian->segment(begin, end - begin).setZero();
        for (int j = 0; j < rows.cols(); ++j) {
            const double mean = mean_[j], scale = scale_[j], inverse_scale = inverse_scale_[j],
                         log_scale = log_scale_[j], power = power_[j];
            double* column = rows.col(j).data();
            for (int row = begin; row < end; ++row) {
                const double x = encode ? (column[row] - mean) * inverse_scale : column[row],
                             sign = x >= 0 ? 1. : -1.,
                             p = x >= 0 ? power : 2 - power,
                             magnitude = std::abs(x),
                             log_magnitude = encode ? std::log1p(magnitude)
                                 : (p == 0 ? magnitude : std::log1p(p * magnitude) / p);
                column[row] = encode
                    ? sign * (p == 0 ? log_magnitude : std::expm1(p * log_magnitude) / p)
                    : mean + scale * sign * std::expm1(log_magnitude);
                if (inverse_jacobian)
                    (*inverse_jacobian)[row] += log_scale - (power - 1) * sign * log_magnitude;
            }
        }
    });
}
double PowerWarp::transform(Vec& value, bool encode) const {
    double inverse_jacobian = 0;
    for (int j = 0; j < value.size(); ++j) {
        const double x = encode ? (value[j] - mean_[j]) * inverse_scale_[j] : value[j],
                     sign = x >= 0 ? 1. : -1., p = x >= 0 ? power_[j] : 2 - power_[j],
                     magnitude = std::abs(x),
                     log_magnitude = encode ? std::log1p(magnitude)
                         : (p == 0 ? magnitude : std::log1p(p * magnitude) / p);
        value[j] = encode
            ? sign * (p == 0 ? log_magnitude : std::expm1(p * log_magnitude) / p)
            : mean_[j] + scale_[j] * sign * std::expm1(log_magnitude);
        inverse_jacobian += log_scale_[j] - (power_[j] - 1) * sign * log_magnitude;
    }
    return inverse_jacobian;
}
Vec PowerWarp::derivative(const Vec& value) const {
    Vec result(value.size());
    for (int j = 0; j < value.size(); ++j) {
        const double x = (value[j] - mean_[j]) * inverse_scale_[j];
        result[j] = inverse_scale_[j] * std::exp((power_[j] - 1) *
            (x >= 0 ? 1. : -1.) * std::log1p(std::abs(x)));
    }
    return result;
}
} // namespace byom::bridge_detail
