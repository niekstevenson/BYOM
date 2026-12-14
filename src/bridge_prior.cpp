#include "bridge_prior.hpp"
#include <byom/kernels.hpp>
#include <byom/parallel.hpp>

namespace byom::bridge_detail {
namespace {
double multigamma(double a, int d) {
    double value = .25 * d * (d - 1) * std::log(pi);
    for (int j = 0; j < d; ++j) value += std::lgamma(a - .5 * j);
    return value;
}
}
CollapsedPrior::CollapsedPrior(const Model& model)
    : model_(model), constants_(model.terms.size()),
      fixed_constant_(-.5 * model.fixed_dimension * std::log(2 * pi)),
      dimension_(model.fixed_dimension + model.effect_dimension) {
    for (const auto& block : model.fixed) {
        fixed_whiteners_.push_back(block.prior_cholesky.triangularView<Eigen::Lower>().solve(
            Mat::Identity(block.dimension(), block.dimension())));
        fixed_constant_ -= block.prior_cholesky.diagonal().array().log().sum();
    }
    for (int k = 0; k < int(model.terms.size()); ++k) {
        const auto& term = model.terms[k];
        const int d = term.dimension(), n = term.levels();
        const double v = term.covariance.df + d - 1;
        offsets_.push_back(dimension_); dimension_ += d;
        inverse_scale_squares_.push_back(term.covariance.scale.array().square().inverse().matrix());
        constants_[k] = -.5 * n * d * std::log(2 * pi * term.covariance.df) +
            multigamma(.5 * (v + n), d) - multigamma(.5 * v, d) -
            term.covariance.scale.array().log().sum() - d * std::lgamma(.5);
    }
}
Mat CollapsedPrior::augment(const Mat& packed, uint64_t seed) const {
    const int q = model_.fixed_dimension + model_.effect_dimension;
    Mat result(packed.rows(), dimension_);
    result.leftCols(q) = packed.leftCols(q);
    std::seed_seq sequence{uint32_t(seed), uint32_t(seed >> 32), uint32_t(20261006), uint32_t(1)};
    RNG rng(sequence);
    for (int i = 0; i < packed.rows(); ++i)
        for (int k = 0; k < int(model_.terms.size()); ++k) {
            const auto& term = model_.terms[k];
            Mat factor = term.covariance.factor(packed.row(i).segment(q + term.covariance_offset,
                term.covariance_dimension()).transpose());
            result.row(i).segment(offsets_[k], term.dimension()) =
                hw_auxiliary(rng, factor, term.covariance.df, term.covariance.scale).array().log().matrix().transpose();
        }
    return result;
}
Vec CollapsedPrior::evaluate(const Mat& samples, int cores) const {
    struct Scratch {
        Mat weighted, gram;
        Vec logs, scale;
        Eigen::LLT<Mat> factor;
        explicit Scratch(const RandomTerm& term)
            : weighted(term.levels(), term.dimension()), gram(term.dimension(), term.dimension()),
              logs(term.dimension()), scale(term.dimension()), factor(term.dimension()) {}
    };
    Vec result(samples.rows());
    const int workers = std::min(cores, int(samples.rows()));
    parallel_for(workers, workers, [&](int worker) {
        std::vector<Vec> fixed, white;
        std::vector<Scratch> terms;
        for (const auto& block : model_.fixed) {
            fixed.emplace_back(block.dimension()); white.emplace_back(block.dimension());
        }
        for (const auto& term : model_.terms) terms.emplace_back(term);
        for (int row = worker; row < samples.rows(); row += workers) {
            double value = fixed_constant_;
            for (int k = 0; k < int(model_.fixed.size()); ++k) {
                const auto& block = model_.fixed[k];
                fixed[k] = samples.row(row).segment(block.offset, block.dimension()).transpose() - block.prior_mean;
                white[k].noalias() = fixed_whiteners_[k].triangularView<Eigen::Lower>() * fixed[k];
                value -= .5 * white[k].squaredNorm();
            }
            for (int k = 0; k < int(model_.terms.size()); ++k) {
                const auto& term = model_.terms[k]; auto& s = terms[k];
                const int d = term.dimension(), n = term.levels();
                s.logs = samples.row(row).segment(offsets_[k], d).transpose();
                s.scale = ((.5 * s.logs.array()).exp() / std::sqrt(2 * term.covariance.df)).matrix();
                for (int g = 0; g < n; ++g)
                    s.weighted.row(g) = samples.row(row).segment(model_.fixed_dimension + term.effect_offset + g * d, d);
                s.weighted.array().rowwise() *= s.scale.transpose().array();
                s.gram.noalias() = s.weighted.transpose() * s.weighted;
                s.gram.diagonal().array() += 1.; s.factor.compute(s.gram);
                if (s.factor.info() != Eigen::Success) { value = neg_inf; break; }
                value += constants_[k] + .5 * (n - 1) * s.logs.sum() -
                    (term.covariance.df + d - 1 + n) * s.factor.matrixLLT().diagonal().array().log().sum() -
                    ((-s.logs.array()).exp() * inverse_scale_squares_[k].array()).sum();
            }
            result[row] = std::isfinite(value) ? value : neg_inf;
        }
    });
    return result;
}
PreparedPrior::PreparedPrior(const Model &model)
    : model_(model), log_inverse_scales_(model.terms.size()), covariance_constants_(model.terms.size()), log_degrees_(model.terms.size()),
      gaussian_constant_(-.5 * (model.fixed_dimension + model.effect_dimension) *
                         std::log(2 * pi)) {
    for (const auto &block : model.fixed) {
        fixed_whiteners_.push_back(block.prior_cholesky.triangularView<Eigen::Lower>()
                                      .solve(Mat::Identity(block.dimension(), block.dimension())));
        gaussian_constant_ -= block.prior_cholesky.diagonal().array().log().sum();
    }
    for (int k = 0; k < int(model.terms.size()); ++k) {
        const auto &term = model.terms[k];
        const int d = term.dimension();
        if (!term.covariance.conjugate()) continue;
        const double df = term.covariance.df + d - 1, shape = .5 * (term.covariance.df + d);
        log_degrees_[k] = std::log(term.covariance.df);
        double multi_gamma = .25 * d * (d - 1) * std::log(pi);
        for (int j = 0; j < d; ++j)
            multi_gamma += std::lgamma(.5 * (df - j));
        covariance_constants_[k] = .5 * d * df * log_degrees_[k] - multi_gamma +
            d * (std::log(2.) + std::lgamma(shape) - std::lgamma(.5)) -
            term.covariance.scale.array().log().sum();
        log_inverse_scales_[k] = -2 * term.covariance.scale.array().log().matrix();
    }
}

Vec PreparedPrior::evaluate(const Mat &packed, int cores) const {
    struct TermScratch {
        Mat correlation, inverse, effects, white;
        explicit TermScratch(const RandomTerm &term)
            : correlation(term.dimension(), term.dimension()),
              inverse(term.dimension(), term.dimension()),
              effects(term.dimension(), term.levels()), white(term.dimension(), term.levels()) {}
    };
    const int workers = std::min(cores, int(packed.rows())),
              effect_offset = model_.fixed_dimension,
              covariance_offset = effect_offset + model_.effect_dimension;
    Vec result(packed.rows());
    parallel_for(workers, workers, [&](int worker) {
        std::vector<Vec> fixed, fixed_white;
        std::vector<TermScratch> terms;
        for (const auto &block : model_.fixed) {
            fixed.emplace_back(block.dimension());
            fixed_white.emplace_back(block.dimension());
        }
        for (const auto &term : model_.terms)
            terms.emplace_back(term);
        for (int row = worker; row < packed.rows(); row += workers) {
            double value = gaussian_constant_;
            for (int k = 0; k < int(model_.fixed.size()); ++k) {
                const auto &block = model_.fixed[k];
                fixed[k] = packed.row(row).segment(block.offset, block.dimension()).transpose() -
                           block.prior_mean;
                fixed_white[k].noalias() =
                    fixed_whiteners_[k].triangularView<Eigen::Lower>() * fixed[k];
                value -= .5 * fixed_white[k].squaredNorm();
            }
            for (int k = 0; k < int(model_.terms.size()); ++k) {
                const auto &term = model_.terms[k];
                auto &scratch = terms[k];
                const int d = term.dimension(), start = covariance_offset + term.covariance_offset;
                if (!term.covariance.conjugate()) {
                    const Vec x = packed.row(row).segment(start, term.covariance_dimension()).transpose();
                    const Mat lower = term.covariance.factor(x);
                    for (int g = 0; g < term.levels(); ++g)
                        scratch.white.col(g) = packed.row(row).segment(
                            effect_offset + term.effect_offset + g * d, d).transpose();
                    lower.triangularView<Eigen::Lower>().solveInPlace(scratch.white);
                    value += term.covariance.log_density(x, lower) - term.levels() * lower.diagonal().array().log().sum()
                             - .5 * scratch.white.squaredNorm();
                    continue;
                }
                double log_scales = 0, log_correlation_det = 0, jacobian = 0;
                int coordinate = start + d;
                scratch.correlation.setZero();
                for (int i = 0; i < d; ++i) {
                    double log_remaining = 0;
                    const double log_scale = packed(row, start + i);
                    log_scales += log_scale;
                    for (int j = 0; j < i; ++j) {
                        const double eta = packed(row, coordinate++), absolute = std::abs(eta),
                                     log_sech = std::log(2.) - absolute -
                                                 std::log1p(std::exp(-2 * absolute));
                        scratch.correlation(i, j) = std::exp(log_remaining) * std::tanh(eta);
                        log_remaining += log_sech;
                        jacobian += (d - j) * log_sech;
                    }
                    scratch.correlation(i, i) = std::exp(log_remaining);
                    log_correlation_det += log_remaining;
                    const double inverse_scale = std::exp(-log_scale);
                    for (int g = 0; g < term.levels(); ++g)
                        scratch.effects(i, g) = inverse_scale *
                            packed(row, effect_offset + term.effect_offset + g * d + i);
                }
                scratch.inverse.setIdentity();
                scratch.correlation.triangularView<Eigen::Lower>().solveInPlace(scratch.inverse);
                scratch.white.noalias() = scratch.inverse.triangularView<Eigen::Lower>() * scratch.effects;
                const double log_cholesky_det = log_scales + log_correlation_det;
                value += covariance_constants_[k] -
                         (term.covariance.df + 2 * d + term.levels()) * log_cholesky_det +
                         (d + 1) * log_scales + jacobian - .5 * scratch.white.squaredNorm();
                for (int j = 0; j < d; ++j) {
                    const double a = log_degrees_[k] +
                        2 * std::log(scratch.inverse.col(j).stableNorm()) - 2 * packed(row, start + j),
                        b = log_inverse_scales_[k][j],
                        log_rate = std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
                    value -= .5 * (term.covariance.df + d) * log_rate;
                }
                if (!std::isfinite(value))
                    break;
            }
            result[row] = std::isfinite(value) ? value : neg_inf;
        }
    });
    return result;
}

} // namespace byom::bridge_detail
