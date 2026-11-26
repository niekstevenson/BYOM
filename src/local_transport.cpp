#include <byom/local_transport.hpp>
#include <byom/kernels.hpp>
#include <byom/parallel.hpp>
#include "bridge_transport.hpp"
#include "scatter.hpp"
#include <Eigen/SVD>
#include <array>

namespace byom {
namespace {
struct TrainingPrior {
    Mat factor, precision, regression, marginal_precision;
    Vec covariance;
    double degrees = 0;
    TrainingPrior() = default;
    TrainingPrior(const Mat& joint_factor, const Mat& joint_precision,
                  const LocalBlock& block, double joint_degrees = 0) {
        const int d = block.dimension(), n = block.other.size();
        degrees = joint_degrees ? joint_degrees + n : 0;
        if (!n) {
            factor = joint_factor;
            precision = joint_precision;
        } else {
            precision.resize(d, d);
            Mat cross(d, n);
            for (int j = 0; j < d; ++j) {
                for (int k = 0; k < d; ++k)
                    precision(j, k) = joint_precision(block.columns[j], block.columns[k]);
                for (int k = 0; k < n; ++k)
                    cross(j, k) = joint_precision(block.columns[j], block.other[k]);
            }
            const Mat conditional_covariance = byom::precision(cholesky(precision));
            regression = -conditional_covariance * cross;
            factor = cholesky(conditional_covariance);
            if (degrees) {
                marginal_precision.resize(n, n);
                for (int j = 0; j < n; ++j)
                    for (int k = 0; k < n; ++k)
                        marginal_precision(j, k) = joint_precision(block.other[j], block.other[k]);
                marginal_precision.noalias() += cross.transpose() * regression;
            }
        }
        if (degrees) precision *= degrees;
        covariance = pack_covariance(factor / std::sqrt(degrees ? degrees : 1.));
    }
};

Vec predictor(const Model& model, const TransportState& state, int chain,
              const std::vector<int>& factors) {
    const int P = model.response_count();
    Vec result = Vec::Zero(factors.size() * P);
    for (int j = 0; j < int(factors.size()); ++j) {
        const int f = factors[j];
        auto row = result.segment(j * P, P);
        if (model.linear_offset.size()) row = model.linear_offset.row(f).transpose();
        for (const auto& fixed : model.fixed)
            row.noalias() += fixed.design[f] * state.fixed.row(chain)
                .segment(fixed.offset, fixed.dimension()).transpose();
        for (const auto& term : model.terms) if (term.membership[f] >= 0)
            row.noalias() += term.design[f] * state.effects.row(chain)
                .segment(term.effect_offset + term.membership[f] * term.dimension(), term.dimension()).transpose();
    }
    return result;
}
}

struct LocalTransport::Impl {
    struct Regression {
        Vec center, scale;
        Eigen::JacobiSVD<Mat> decomposition;
        Mat projected;
        std::vector<int> constant;
        int count;
        Regression(Mat predictors, const Mat& response) : count(predictors.rows()) {
            const Vec magnitude = predictors.cwiseAbs().colwise().maxCoeff(),
                      range = predictors.colwise().maxCoeff() - predictors.colwise().minCoeff();
            center = predictors.colwise().mean();
            predictors.rowwise() -= center.transpose();
            scale = predictors.array().square().colwise().mean().sqrt();
            for (int j = 0; j < scale.size(); ++j)
                if (range[j] <= 64 * std::numeric_limits<double>::epsilon() * std::max(1., magnitude[j])) {
                    predictors.col(j).setZero();
                    scale[j] = 1;
                    constant.push_back(j);
                }
            predictors.array().rowwise() /= scale.transpose().array();
            decomposition.compute(predictors, Eigen::ComputeThinU | Eigen::ComputeThinV);
            projected = decomposition.matrixU().transpose() *
                (response.rowwise() - response.colwise().mean());
        }
        Mat coefficient(double ridge) const {
            const Vec& singular = decomposition.singularValues();
            Vec weights = Vec::Zero(singular.size());
            for (int j = 0; j < decomposition.rank(); ++j)
                weights[j] = singular[j] / (singular[j] * singular[j] + count * ridge);
            Mat result = (decomposition.matrixV() * weights.asDiagonal() * projected).transpose();
            result.array().rowwise() /= scale.transpose().array();
            for (int j : constant) result.col(j).setZero();
            return result;
        }
    };
    struct Map {
        bridge_detail::TriangularShear shear;
        bridge_detail::PowerWarp warp;
        StudentReference student;
        std::array<StudentReference, 3> guided_student;
        Mat design, projection, precision_chol, regression, likelihood_precision, likelihood_weighted;
        Vec center, context_center, likelihood_linear;
        std::vector<int> fixed_limits;
        double ridge = 0, conditional_gain = 0;
        Vec weights = Vec::Constant(4, .25);
        static constexpr double degrees = 5, guided_degrees = 30;
        Map() = default;
        Map(const Mat& rows, int chains) : shear(rows, chains, 1) {}
        template<class A> void serialize(A& a) {
            a(shear, warp, student, guided_student[0], guided_student[1], guided_student[2], design, projection, precision_chol, regression,
              likelihood_precision, likelihood_weighted, center, context_center, likelihood_linear, fixed_limits,
              ridge, conditional_gain, weights);
        }
        void condition(Mat rows, const Mat& context, int chains) {
            const int N = rows.rows() / chains, split = N / 2;
            const double candidates[] = {std::numeric_limits<double>::infinity(), 1., .1, .01, 0.};
            Vec scores = Vec::Zero(5);
            const Mat reference = Mat::Identity(rows.cols(), rows.cols());
            for (int direction = 0; direction < 2; ++direction) {
                const int start = direction ? split : 0, count = direction ? N - split : split,
                          test_start = direction ? 0 : split, test_count = N - count;
                Mat train(chains * count, rows.cols()), test(chains * test_count, rows.cols()),
                    x(chains * count, context.cols()), held(chains * test_count, context.cols());
                for (int c = 0; c < chains; ++c) {
                    train.middleRows(c * count, count) = rows.middleRows(c * N + start, count);
                    test.middleRows(c * test_count, test_count) = rows.middleRows(c * N + test_start, test_count);
                    x.middleRows(c * count, count) = context.middleRows(c * N + start, count);
                    held.middleRows(c * test_count, test_count) = context.middleRows(c * N + test_start, test_count);
                }
                Regression fitted(x, train);
                for (int k = 0; k < 5; ++k) {
                    const Mat coefficient = fitted.coefficient(candidates[k]);
                    const Mat residual = train - (x.rowwise() - fitted.center.transpose()) * coefficient.transpose();
                    const StudentReference proposal = fit_robust_student(residual, reference, degrees);
                    const Mat predicted = (held.rowwise() - fitted.center.transpose()) * coefficient.transpose();
                    for (int i = 0; i < test.rows(); ++i)
                        scores[k] += proposal.logpdf((test.row(i) - predicted.row(i)).transpose());
                }
            }
            Eigen::Index selected;
            scores.maxCoeff(&selected);
            ridge = candidates[selected];
            conditional_gain = (scores[selected] - scores[0]) / rows.rows();
            Regression fitted(context, rows);
            context_center = fitted.center;
            regression = fitted.coefficient(ridge);
            rows.noalias() -= (context.rowwise() - context_center.transpose()) * regression.transpose();
            student = fit_robust_student(rows, reference, degrees);
            if (selected == 0) regression.resize(0, 0);
        }
        std::array<Mat, 3> conditional_scales(const Vec& mean, const Mat& precision_factor) const {
            const Mat derivative = shear.jacobian(mean) * precision_chol.transpose();
            const Mat root = precision_factor.triangularView<Eigen::Lower>()
                .solve(derivative.transpose()).transpose();
            const Mat affine_root = precision_factor.triangularView<Eigen::Lower>()
                .solve(precision_chol).transpose();
            Vec point = mean;
            shear.transform(point, true);
            // A positive diagonal derivative scales the Cholesky rows directly.
            Mat scale = cholesky(root * root.transpose());
            return {warp.derivative(point).asDiagonal() * scale, std::move(scale),
                cholesky(affine_root * affine_root.transpose())};
        }
        void fit_weight(const Mat& rows, const Mat& context, const std::array<Mat, 3>& residual,
                        const Mat& log_scale, const Vec& inverse_jacobian, int chains) {
            const int N = rows.rows() / chains, split = N / 2;
            Mat scores(rows.rows(), 4);
            const Mat reference = Mat::Identity(rows.cols(), rows.cols());
            for (int direction = 0; direction < 2; ++direction) {
                const int start = direction ? split : 0, count = direction ? N - split : split,
                          test_start = direction ? 0 : split, test_count = N - count;
                Mat train(chains * count, rows.cols()), x(chains * count, context.cols());
                std::array<Mat, 3> guided = {Mat(chains * count, rows.cols()), Mat(chains * count, rows.cols()),
                    Mat(chains * count, rows.cols())};
                for (int c = 0; c < chains; ++c) {
                    train.middleRows(c * count, count) = rows.middleRows(c * N + start, count);
                    x.middleRows(c * count, count) = context.middleRows(c * N + start, count);
                    for (int j = 0; j < 3; ++j)
                        guided[j].middleRows(c * count, count) = residual[j].middleRows(c * N + start, count);
                }
                Regression fitted(x, train);
                const Mat coefficient = fitted.coefficient(ridge);
                const Mat errors = train - (x.rowwise() - fitted.center.transpose()) * coefficient.transpose();
                const auto learned = fit_robust_student(errors, reference, degrees);
                const std::array<StudentReference, 3> analytic = {
                    fit_robust_student(guided[0], reference, guided_degrees),
                    fit_robust_student(guided[1], reference, guided_degrees),
                    fit_robust_student(guided[2], reference, guided_degrees)};
                for (int c = 0; c < chains; ++c)
                    for (int j = 0; j < test_count; ++j) {
                        const int i = c * N + test_start + j;
                        const Vec mean = coefficient * (context.row(i).transpose() - fitted.center);
                        scores(i, 0) = learned.logpdf(rows.row(i).transpose() - mean) - inverse_jacobian[i];
                        for (int k = 0; k < 3; ++k)
                            scores(i, k + 1) = analytic[k].logpdf(residual[k].row(i).transpose()) -
                                log_scale(i, k) - (k == 0 ? inverse_jacobian[i] : 0);
                    }
            }
            for (int iteration = 0; iteration < 200; ++iteration) {
                Eigen::Vector4d assigned = Eigen::Vector4d::Zero();
                for (int i = 0; i < scores.rows(); ++i) {
                    const double largest = scores.row(i).maxCoeff();
                    const Eigen::Array4d probability =
                        (scores.row(i).transpose().array() - largest).exp() * weights.array();
                    assigned += (probability / probability.sum()).matrix();
                }
                const Eigen::Vector4d updated = (assigned.array() + 1) / (scores.rows() + 4);
                const double change = (updated - weights).cwiseAbs().maxCoeff();
                weights = updated;
                if (change < 1e-8) break;
            }
        }
        void condition_covariance(Mat rows, const Mat& learned, const Vec& inverse_jacobian, const Mat& context,
                                  const std::vector<Mat>& precision_factors, Mat means, int chains) {
            Mat sheared = rows;
            shear.transform(sheared, true, 1);
            std::array<Mat, 3> residual = {learned, std::move(sheared), std::move(rows)};
            Mat log_scale(means.rows(), 3);
            for (int i = 0; i < means.rows(); ++i) {
                std::array<Vec, 3> mean = {means.row(i).transpose(), means.row(i).transpose(),
                    means.row(i).transpose()};
                const auto scale = conditional_scales(mean[2], precision_factors[i]);
                shear.transform(mean[1], true);
                mean[0] = mean[1];
                warp.transform(mean[0], true);
                for (int j = 0; j < 3; ++j) {
                    log_scale(i, j) = scale[j].diagonal().array().log().sum();
                    residual[j].row(i) = scale[j].triangularView<Eigen::Lower>()
                        .solve(Vec(residual[j].row(i).transpose() - mean[j])).transpose();
                }
            }
            fit_weight(learned, context, residual, log_scale, inverse_jacobian, chains);
            for (int j = 0; j < 3; ++j)
                guided_student[j] = fit_robust_student(residual[j],
                    Mat::Identity(means.cols(), means.cols()), guided_degrees);
        }
    };
    struct FixedMap {
        bridge_detail::TriangularShear shear;
        bridge_detail::PowerWarp warp;
        StudentReference student;
        template<class A> void serialize(A& a) { a(shear, warp, student); }
    };
    std::vector<FixedMap> fixed;
    std::vector<std::vector<std::vector<Map>>> maps;
    Mat diagnostics;
    template<class A> void serialize(A& a) { a(maps, fixed, diagnostics); }
};

LocalTransport::LocalTransport() : impl(new Impl) {}
LocalTransport::LocalTransport(const Model& model, const Guide& guide,
                               const std::deque<TransportState>& history, int cores, const Vec& collapsed,
                               int collapsed_batch)
    : impl(new Impl) {
    const int C = history.front().fixed.rows(), N = history.size(), P = model.response_count();
    if (model.terms.empty()) {
        impl->diagnostics.resize(0, 13);
        impl->fixed.resize(model.fixed.size());
        parallel_for(cores, model.fixed.size(), [&](int b) {
            const auto& block = model.fixed[b];
            Mat rows(C * N, block.dimension());
            for (int c = 0; c < C; ++c)
                for (int i = 0; i < N; ++i)
                    rows.row(c * N + i) = history[i].fixed.row(c).segment(block.offset, block.dimension());
            auto& map = impl->fixed[b];
            map.shear = bridge_detail::TriangularShear(rows, C, 1);
            map.shear.transform(rows, true, 1);
            map.warp = bridge_detail::PowerWarp(rows, 1);
            map.warp.transform(rows, true, 1);
            map.student = fit_robust_student(rows, Mat::Identity(rows.cols(), rows.cols()));
        });
        return;
    }
    std::vector<std::array<int, 3>> tasks;
    std::vector<std::vector<std::vector<TrainingPrior>>> priors(model.terms.size());
    std::vector<std::vector<std::vector<Mat>>> complements(model.terms.size());
    const int tile_size = collapsed_batch * std::max(1, 16 / collapsed_batch);
    RNG fitting_rng(0);
    for (int t = 0; t < int(model.terms.size()); ++t) {
        const auto& term = model.terms[t];
        impl->maps.emplace_back(term.levels());
        priors[t].resize(term.local_blocks.size());
        for (auto& block : priors[t]) block.resize(C * N);
        complements[t].resize(C * N);
        for (int g = 0; g < term.levels(); ++g) {
            impl->maps[t][g].resize(term.local_blocks.size());
            for (int b = 0; b < int(term.local_blocks.size()); ++b) tasks.push_back({t, g, b});
        }
        for (int c = 0; c < C; ++c)
            for (int i = 0; i < N; ++i) {
                const Mat factor = unpack_covariance(history[i].covariance.row(c)
                    .segment(term.covariance_offset, term.covariance_dimension()).transpose(), term.dimension());
                if (std::floor((i + 1) * collapsed[t]) > std::floor(i * collapsed[t])) {
                    // Re-augment each saved posterior state before discarding its covariance.
                    const Vec auxiliary = hw_auxiliary(fitting_rng, factor, term.df, term.scale);
                    Mat values(term.levels(), term.dimension());
                    for (int g = 0; g < term.levels(); ++g)
                        values.row(g) = history[i].effects.row(c).segment(
                            term.effect_offset + g * term.dimension(), term.dimension());
                    detail::ScatterScan scan(values, auxiliary, term.df);
                    auto& outside = complements[t][c * N + i];
                    for (int begin = 0; begin < term.levels(); begin += tile_size) {
                        const int end = std::min(begin + tile_size, term.levels());
                        Mat rows(2 * term.dimension(), term.dimension());
                        rows.topRows(term.dimension()) = scan.prefix.transpose();
                        rows.bottomRows(term.dimension()) = scan.suffix[end].transpose();
                        outside.push_back(detail::gram_factor(rows));
                        for (int g = begin; g < end; ++g) scan.advance(values.row(g).transpose());
                    }
                } else {
                    const Mat joint_precision = precision(factor);
                    for (int b = 0; b < int(term.local_blocks.size()); ++b)
                        priors[t][b][c * N + i] = TrainingPrior(factor, joint_precision, term.local_blocks[b]);
                }
            }
    }
    impl->diagnostics.resize(tasks.size(), 13);
    parallel_for(cores, tasks.size(), [&](int task) {
        const auto [term, level, block_index] = tasks[task];
        const auto& t = model.terms[term];
        const auto& block = t.local_blocks[block_index];
        const auto& design = block.design.empty() ? t.design : block.design;
        const auto& factors = block.level_factors[level];
        const int d = block.dimension();
        Mat stacked(factors.size() * P, d);
        for (int f = 0; f < int(factors.size()); ++f)
            stacked.middleRows(f * P, P) = design[factors[f]];
        Mat projection = Mat::Zero(d, stacked.rows());
        if (stacked.rows()) {
            Eigen::JacobiSVD<Mat> svd(stacked, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rank = svd.rank();
            projection = svd.matrixV().leftCols(rank) *
                svd.singularValues().head(rank).cwiseInverse().asDiagonal() *
                svd.matrixU().leftCols(rank).transpose();
        }
        Mat likelihood_precision = Mat::Zero(d, d), likelihood_weighted(d, factors.size() * P);
        Vec likelihood_linear = Vec::Zero(d);
        std::vector<int> fixed_limits;
        const auto& chart = guide.first_chart();
        for (int j = 0; j < int(factors.size()); ++j) {
            const int f = factors[j];
            Vec anchor = chart.anchors[f];
            if (model.linear_offset.size())
                for (int p = 0; p < P; ++p)
                    if (!std::isfinite(model.linear_offset(f, p))) {
                        fixed_limits.push_back(j * P + p);
                        anchor[p] = 0;
                    }
            likelihood_precision.noalias() += design[f].transpose() * chart.precisions[f] * design[f];
            likelihood_weighted.middleCols(j * P, P) = design[f].transpose() * chart.precisions[f];
            likelihood_linear.noalias() += design[f].transpose() * chart.gradients[f] +
                likelihood_weighted.middleCols(j * P, P) * anchor;
        }
        Mat rows(C * N, d), contexts(C * N, d + d * (d + 1) / 2), means(C * N, d);
        std::vector<Mat> precision_factors(C * N);
        for (int c = 0; c < C; ++c)
            for (int i = 0; i < N; ++i) {
                const auto& state = history[i];
                const auto& outside = complements[term][c * N + i];
                TrainingPrior collapsed;
                const TrainingPrior* prior = &priors[term][block_index][c * N + i];
                if (!outside.empty()) {
                    const int begin = level / tile_size * tile_size,
                              end = std::min(begin + tile_size, t.levels());
                    Mat factor = outside[level / tile_size];
                    const int batch_begin = level / collapsed_batch * collapsed_batch,
                              batch_end = std::min(batch_begin + collapsed_batch, t.levels());
                    for (int g = begin; g < end; ++g)
                        if (g < batch_begin || g >= batch_end)
                            detail::add_outer_product(factor, state.effects.row(c).segment(
                                t.effect_offset + g * t.dimension(), t.dimension()).transpose());
                    collapsed = TrainingPrior(factor, precision(factor), block,
                                               t.df + t.levels() - (batch_end - batch_begin));
                    prior = &collapsed;
                }
                const auto values = state.effects.row(c).segment(t.effect_offset + level * t.dimension(), t.dimension());
                Vec x(d), prior_mean = Vec::Zero(d);
                Mat prior_precision = prior->precision;
                Vec prior_covariance = prior->covariance;
                for (int j = 0; j < d; ++j) x[j] = values[block.columns[j]];
                if (!block.other.empty()) {
                    Vec other(block.other.size());
                    for (int j = 0; j < other.size(); ++j) other[j] = values[block.other[j]];
                    prior_mean = prior->regression * other;
                    if (prior->degrees) {
                        const double scale = 1 + std::max(0., other.dot(prior->marginal_precision * other));
                        prior_precision /= scale;
                        prior_covariance = pack_covariance(prior->factor * std::sqrt(scale / prior->degrees));
                    }
                }
                Vec eta = predictor(model, state, c, factors);
                for (int index : fixed_limits) eta[index] = 0;
                const Vec other = eta - stacked * x;
                contexts.row(c * N + i).head(d) = (prior_mean + projection * other).transpose();
                contexts.row(c * N + i).tail(d * (d + 1) / 2) = prior_covariance.transpose();
                rows.row(c * N + i) = (x + projection * other).transpose();
                auto& factor = precision_factors[c * N + i];
                factor = cholesky(prior_precision + likelihood_precision);
                const Vec linear = prior_precision * prior_mean + likelihood_linear - likelihood_weighted * other;
                const Vec mean = factor.transpose().triangularView<Eigen::Upper>()
                    .solve(factor.triangularView<Eigen::Lower>().solve(linear));
                means.row(c * N + i) = (mean + projection * other).transpose();
            }
        const Vec center = rows.colwise().mean();
        Mat residual = rows.rowwise() - center.transpose();
        Vec variance = (residual.array().square().colwise().sum() / (rows.rows() - 1)).transpose();
        Mat affine = variance.cwiseMax(1e-12).array().rsqrt().matrix().asDiagonal();
        rows = residual * affine;
        means = (means.rowwise() - center.transpose()) * affine;
        Impl::Map map(rows, C);
        Mat learned = rows;
        map.shear.transform(learned, true, 1);
        map.warp = bridge_detail::PowerWarp(learned, 1);
        Vec inverse_jacobian;
        map.warp.transform(learned, true, 1, &inverse_jacobian);
        map.condition(learned, contexts, C);
        map.design = std::move(stacked);
        map.projection = std::move(projection);
        map.center = center;
        map.precision_chol = std::move(affine);
        map.likelihood_precision = std::move(likelihood_precision);
        map.likelihood_weighted = std::move(likelihood_weighted);
        map.likelihood_linear = std::move(likelihood_linear);
        map.fixed_limits = std::move(fixed_limits);
        map.condition_covariance(std::move(rows), learned, inverse_jacobian, contexts,
                                 precision_factors, std::move(means), C);
        impl->diagnostics.row(task) << term + 1, level + 1, block_index + 1,
            map.shear.nonlinear_components(), map.ridge, map.conditional_gain,
            map.weights.tail(3).sum(), map.weights[1], map.weights[2],
            map.student.degrees, map.guided_student[0].degrees, map.guided_student[1].degrees, map.weights[3];
        impl->maps[term][level][block_index] = std::move(map);
    });
}
LocalTransport::LocalTransport(LocalTransport&&) noexcept = default;
LocalTransport& LocalTransport::operator=(LocalTransport&&) noexcept = default;
LocalTransport::~LocalTransport() = default;
bool LocalTransport::empty() const { return impl->maps.empty() && impl->fixed.empty(); }
const StudentReference& LocalTransport::fixed_reference(int block) const { return impl->fixed[block].student; }
double LocalTransport::fixed_transform(Vec& value, bool encode, int block) const {
    const auto& map = impl->fixed[block];
    if (encode) map.shear.transform(value, true);
    const double jacobian = map.warp.transform(value, encode);
    if (!encode) map.shear.transform(value, false);
    return jacobian;
}
const Mat& LocalTransport::diagnostics() const { return impl->diagnostics; }
void LocalTransport::serialize(Writer& archive) { impl->serialize(archive); }
void LocalTransport::serialize(Reader& archive) { impl->serialize(archive); }

LocalTransport::Reference LocalTransport::reference(const Vec& current, const Mat& predictors,
        const Vec& prior_mean, const Mat& prior_factor, double prior_df, const Mat& prior_precision,
        int term, int level, int block) const {
    const auto& map = impl->maps[term][level][block];
    const int d = current.size();
    Vec other(predictors.size());
    for (int f = 0; f < predictors.rows(); ++f)
        other.segment(f * predictors.cols(), predictors.cols()) = predictors.row(f).transpose();
    other.noalias() -= map.design * current;
    // Fixed limit channels carry no coefficient geometry.
    for (int index : map.fixed_limits) other[index] = 0;
    const Vec projected = map.projection * other;
    Reference result;
    result.affine = {map.center - projected, map.precision_chol};
    result.student[0] = map.student;
    result.weights = map.weights;
    if (map.regression.size()) {
        Vec context(d + d * (d + 1) / 2);
        context.head(d) = prior_mean + projected;
        // Collapsed blocks use their held Student precision, never the discarded covariance.
        context.tail(d * (d + 1) / 2) =
            pack_covariance(prior_factor / std::sqrt(prior_df ? prior_df : 1.));
        result.student[0].mean.noalias() += map.regression * (context - map.context_center);
    }
    const Mat precision_factor = cholesky(prior_precision + map.likelihood_precision);
    const Vec linear = prior_precision * prior_mean + map.likelihood_linear - map.likelihood_weighted * other;
    const Vec local = precision_factor.transpose().triangularView<Eigen::Upper>()
        .solve(precision_factor.triangularView<Eigen::Lower>().solve(linear));
    Vec mean = map.precision_chol.transpose() * (local + projected - map.center);
    const auto scale = map.conditional_scales(mean, precision_factor);
    result.student[3] = {mean + scale[2] * map.guided_student[2].mean,
        scale[2] * map.guided_student[2].scale_chol, map.guided_student[2].degrees};
    map.shear.transform(mean, true);
    result.student[2] = {mean + scale[1] * map.guided_student[1].mean,
        scale[1] * map.guided_student[1].scale_chol, map.guided_student[1].degrees};
    map.warp.transform(mean, true);
    result.student[1] = {mean + scale[0] * map.guided_student[0].mean,
        scale[0] * map.guided_student[0].scale_chol, map.guided_student[0].degrees};
    return result;
}
void LocalTransport::transform(Vec& value, bool encode, int term, int level, int block) const {
    impl->maps[term][level][block].shear.transform(value, encode);
}
double LocalTransport::warp(Vec& value, bool encode, int term, int level, int block) const {
    return impl->maps[term][level][block].warp.transform(value, encode);
}
} // namespace byom
