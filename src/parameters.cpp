#include <byom/parameters.hpp>
#include <byom/kernels.hpp>
#include <map>

namespace byom {
namespace {
SignedLogValue signed_value(double value) {
    return value == 0 ? SignedLogValue{} : SignedLogValue{std::log(std::abs(value)), value > 0 ? 1 : -1};
}
SignedLogValue signed_dot(const Vec& first, const Vec& second) {
    const double a = first.cwiseAbs().maxCoeff(), b = second.cwiseAbs().maxCoeff();
    if (a == 0 || b == 0) return {};
    auto value = signed_value((first / a).dot(second / b));
    if (value.sign != 0) value.log_abs += std::log(a) + std::log(b);
    return value;
}
SignedLogValue sum_values(std::vector<SignedLogValue>& values) {
    if (values.size() == 1) return values.front();
    values.erase(std::remove_if(values.begin(), values.end(), [](const auto& x) { return x.sign == 0; }), values.end());
    std::sort(values.begin(), values.end(), [](const auto& a, const auto& b) { return a.log_abs > b.log_abs; });
    SignedLogValue sum;
    for (const auto& value : values) {
        if (sum.sign == 0) { sum = value; continue; }
        const double high = std::max(sum.log_abs, value.log_abs), low = std::min(sum.log_abs, value.log_abs);
        if (sum.sign == value.sign)
            sum.log_abs = std::isinf(high) ? high : high + std::log1p(std::exp(low - high));
        else if (sum.log_abs == value.log_abs) {
            if (std::isinf(sum.log_abs)) return {std::numeric_limits<double>::quiet_NaN(), 1};
            sum = {};
        } else {
            if (value.log_abs > sum.log_abs) sum.sign = value.sign;
            sum.log_abs = high + std::log(-std::expm1(low - high));
        }
    }
    return sum;
}
double correlation(const SignedLogValue& covariance, const SignedLogValue& first,
                   const SignedLogValue& second) {
    if (first.sign <= 0 || second.sign <= 0 || !std::isfinite(first.log_abs) || !std::isfinite(second.log_abs))
        return std::numeric_limits<double>::quiet_NaN();
    if (covariance.sign == 0) return 0;
    return covariance.sign * std::exp(covariance.log_abs - 0.5 * first.log_abs - 0.5 * second.log_abs);
}
// Match coefficients within a parameter. Split terms for the same grouping
// factor share the fixed contribution, even when their levels are reordered.
std::vector<DrawQuery::Coefficients> combined_layout(const Model& model) {
    std::vector<DrawQuery::Coefficients> result;
    for (const auto& profile : grouping_profiles(model)) {
        auto& layout = result.emplace_back();
        layout.name = profile.name;
        std::map<std::string, int> columns, levels;
        auto column = [&](const std::string& parameter, const std::string& name) {
            auto label = parameter.empty() ? name : parameter + ":" + name;
            auto [it, fresh] = columns.emplace(label, columns.size());
            if (fresh) layout.columns.push_back(label);
            return it->second;
        };
        for (const auto& block : model.fixed)
            for (const auto& name : block.coefficient_names) column(block.parameter, name);
        if (int(columns.size()) != model.fixed_dimension)
            throw std::invalid_argument("combined coefficients need unique fixed coefficient names");
        for (int t : profile.terms) {
            const auto& term = model.terms[t];
            for (const auto& name : term.level_names)
                if (levels.emplace(name, levels.size()).second) layout.levels.push_back(name);
        }
        for (int t : profile.terms) {
            const auto& term = model.terms[t];
            for (int j = 0; j < term.dimension(); ++j) {
                const int start = int(levels.size()) * column(term.parameter, term.coefficient_names[j]);
                for (int i = 0; i < term.levels(); ++i)
                    layout.effects.emplace_back(term.effect_offset + i * term.dimension() + j,
                                                start + levels.at(term.level_names[i]));
            }
        }
    }
    return result;
}

} // namespace

bool DrawQuery::needs_fixed() const {
    return selection_ == DrawSelection::Combined || selection_ == DrawSelection::Fixed ||
           selection_ == DrawSelection::Mean || !affine_;
}

bool DrawQuery::needs_covariance() const {
    return !uses_effects(selection_) && selection_ != DrawSelection::Fixed &&
           !(selection_ == DrawSelection::Mean && affine_);
}

void DrawQuery::coefficient_values(const Vec& fixed, const Vec& other) {
    if (selection_ == DrawSelection::Mean || selection_ == DrawSelection::Fixed ||
        (selection_ == DrawSelection::Combined && model_.terms.empty())) {
        result_[0] = fixed.transpose();
    } else if (selection_ == DrawSelection::Combined) {
        for (size_t b = 0; b < coefficients_.size(); ++b) {
            const auto& layout = coefficients_[b];
            auto& values = result_[b];
            values.setZero(layout.levels.size(), layout.columns.size());
            values.leftCols(fixed.size()).rowwise() = fixed.transpose();
            for (auto [source, target] : layout.effects) values.data()[target] += other[source];
        }
    } else {
        for (size_t b = 0; b < model_.terms.size(); ++b) {
            const auto& term = model_.terms[b];
            const int d = term.dimension();
            auto& values = result_[b];
            if (selection_ == DrawSelection::Random) {
                values = Eigen::Map<const Mat>(other.data() + term.effect_offset, d, term.levels()).transpose();
                continue;
            }
            auto& L = factors_[b];
            if (selection_ == DrawSelection::Correlation)
                for (int j = 0; j < d; ++j) L.row(j) /= L.row(j).stableNorm();
            if (selection_ == DrawSelection::Variance) values = L.rowwise().squaredNorm().transpose();
            else values.noalias() = L * L.transpose();
        }
    }
}

void ReportPlan::append(const Model& model, int source, int b, const SummaryCell& cell,
                        int p, const Mat& transform, std::vector<int>& slots) {
    auto& out = profiles[b];
    for (int k = 0; k < int(cell.rows.size()); ++k) {
        const int index = cell.rows[k];
        auto& r = slots[index];
        if (r < 0) {
            r = rows.size();
            rows.push_back({&model, index, source});
        }
        if (!transform.size()) out.inputs.push_back({r, p, cell.weights[k]});
        else for (int j = 0; j < transform.cols(); ++j)
            if (transform(p, j) != 0) out.inputs.push_back({r, j, cell.weights[k] * transform(p, j)});
    }
    out.offsets.push_back(out.inputs.size());
}

namespace {
ReportPlan report_plan(const Model& model, DrawScale scale, const SummaryPlan& summary) {
    if (summary.marginal && scale == DrawScale::Coefficient)
        throw std::invalid_argument("a marginalization formula cannot be used on the coefficient scale");
    ReportPlan plan;
    plan.columns = model.response_count();
    std::vector<int> slots(model.row_count(), -1);
    const Mat empty;
    for (const auto& profile : summary.profiles) {
        const int b = plan.profiles.size();
        plan.profiles.push_back({profile.name, profile.terms});
        for (int p = 0; p < plan.columns; ++p)
            for (const auto& cell : profile.cells)
                plan.append(model, 0, b, cell, p,
                            scale == DrawScale::Natural ? model.post_transform : empty, slots);
    }
    return plan;
}
}

DrawQuery::DrawQuery(const Model& model, DrawSelection selection, DrawScale scale, SummaryPlan plan)
    : DrawQuery(model, selection, scale, report_plan(model, scale, plan)) {}

DrawQuery::DrawQuery(const Model& model, DrawSelection selection, DrawScale scale, ReportPlan plan)
    : model_(model), selection_(selection), scale_(scale), plan_(std::move(plan)), affine_(true) {
    if (scale == DrawScale::Natural) {
        const Model* previous = nullptr;
        for (const auto& row : plan_.rows) {
            if (row.design == previous) continue;
            previous = row.design;
            for (const auto& link : row.design->parameter_links)
                if (link.link != Link::Identity) affine_ = false;
        }
    }
    if (needs_covariance()) {
        factors_.resize(model.terms.size());
        covariance_scratch_.resize(model.terms.size());
    }
    if (scale == DrawScale::Coefficient) {
        if (selection == DrawSelection::Combined) coefficients_ = combined_layout(model);
        if (selection == DrawSelection::Combined) result_.resize(std::max<size_t>(1, coefficients_.size()));
        else result_.resize(needs_fixed() ? 1 : model.terms.size());
        return;
    }
    if (selection == DrawSelection::Random && scale == DrawScale::Natural)
        throw std::invalid_argument("random effects require the coefficient or linear scale");
    cache_.resize(plan_.rows.size());
    for (size_t r = 0; r < cache_.size(); ++r) {
        if (plan_.rows[r].mapped) continue;
        auto& row = cache_[r];
        const int P = plan_.rows[r].design->response_count();
        if (needs_covariance()) row.projected.resize(model.terms.size());
        else row.variance.setZero(P);
        if (uses_effects(selection) || selection == DrawSelection::Fixed || selection == DrawSelection::Mean)
            row.moments.resize(P);
    }
    result_.resize(plan_.profiles.size());
    if (!needs_covariance() || selection == DrawSelection::Mean) return;
    profiles_.resize(plan_.profiles.size());
    for (size_t b = 0; b < profiles_.size(); ++b) {
        const auto& profile = plan_.profiles[b];
        const int K = profile.size();
        profiles_[b].variances.resize(K);
        if (affine_) {
            profiles_[b].scales.resize(K);
            profiles_[b].loadings.resize(K);
            for (auto& entry : profiles_[b].loadings)
                for (int t : profile.terms) entry.emplace_back(model.terms[t].dimension());
        }
    }
}

const std::vector<Mat>& DrawQuery::evaluate(const Vec& fixed, const Vec& other) & {
    const auto& model = model_;
    const auto selection = selection_;
    const bool contribution = uses_effects(selection) || selection == DrawSelection::Fixed;
    const bool means = selection == DrawSelection::Mean;
    const bool need_covariance = needs_covariance(), need_fixed = needs_fixed();
    for (size_t t = 0; t < factors_.size(); ++t) {
        const auto& term = model.terms[t];
        packed_ = other.segment(term.covariance_offset, term.covariance_dimension());
        if (term.covariance.custom())
            factors_[t] = term.covariance.model.factor(packed_, covariance_scratch_[t]);
        else
            unpack_covariance(packed_, term.dimension(), factors_[t]);
    }
    if (scale_ == DrawScale::Coefficient) {
        coefficient_values(fixed, other);
        return result_;
    }
    const bool affine = affine_;
    auto& rows = cache_;
    auto link = [&](int slot, int p) -> const LinkTransform& {
        return scale_ == DrawScale::Natural ? plan_.rows[slot].design->parameter_links[p] : identity_;
    };
    for (size_t slot = 0; slot < rows.size(); ++slot) {
        const auto& src = plan_.rows[slot];
        if (src.mapped) continue;
        const auto& model = *src.design;
        const auto& design = model.reporting;
        const int P = model.response_count(), index = src.index;
        auto& row = rows[slot];
        row.mean.setZero(P);
        if (need_covariance && !affine) row.variance.setZero(P);
        const int i = design.row(index);
        if (need_fixed) {
            if (design.empty()) {
                for (const auto& block : model.fixed)
                    row.mean.noalias() += block.design[index] * fixed.segment(block.offset, block.dimension());
            } else {
                for (const auto& x : design.blocks[1])
                    row.mean[x.parameter] += design.value(x, i) * fixed[x.coefficient];
            }
        }
        for (size_t t = 0; t < model.terms.size(); ++t) {
            const auto& term = model.terms[t];
            int level = term.membership[index];
            if (uses_effects(selection)) {
                if (level < 0) continue;
                const auto effects = other.segment(term.effect_offset + level * term.dimension(), term.dimension());
                if (design.empty()) row.mean.noalias() += term.design[index] * effects;
                else {
                    for (const auto& x : design.blocks[2 + t])
                        row.mean[x.parameter] += design.value(x, i) * effects[x.coefficient];
                }
            } else if (need_covariance) {
                auto& projected = row.projected[t];
                if (design.empty()) projected.noalias() = term.design[index] * factors_[t];
                else {
                    projected.setZero(P, term.dimension());
                    for (const auto& x : design.blocks[2 + t])
                        projected.row(x.parameter) += design.value(x, i) * factors_[t].row(x.coefficient);
                }
                if (!affine && level >= 0) row.variance += row.projected[t].rowwise().squaredNorm();
            }
        }
        // Finite coefficients can overflow when projected or squared. Check
        // each needed marginal once; pair covariances inherit PSD from ZL.
        if (!row.mean.allFinite()) throw std::overflow_error("mapped Gaussian mean overflowed");
        if (selection != DrawSelection::Random && !design.empty())
            for (const auto& x : design.blocks[0]) {
                const double offset = design.value(x, i);
                row.mean[x.parameter] += offset;
                if (!std::isfinite(row.mean[x.parameter]) && std::isfinite(offset))
                    throw std::overflow_error("mapped Gaussian mean overflowed");
            }
        if (selection != DrawSelection::Random && model.linear_offset.size()) {
            row.mean += model.linear_offset.row(index).transpose();
            for (int p = 0; p < P; ++p)
                if (!std::isfinite(row.mean[p]) && std::isfinite(model.linear_offset(index, p)))
                    throw std::overflow_error("mapped Gaussian mean overflowed");
        }
        if (!model.derived.empty()) model.derive(row.mean);
        for (int p = 0; p < P; ++p)
            if (!affine && (!means || link(slot, p).link != Link::Identity) && !std::isfinite(row.variance[p]))
                throw std::overflow_error("mapped Gaussian variance overflowed");
        if (contribution || means)
            for (int p = 0; p < P; ++p) {
                if (!std::isfinite(row.mean[p]) || (contribution && link(slot, p).link == Link::Logit))
                    row.moments[p] = signed_value(link(slot, p).apply(row.mean[p]));
                else row.moments[p] = gaussian_mean(row.mean[p],
                    link(slot, p).link == Link::Identity ? 0 : row.variance[p], link(slot, p));
            }
    }
    auto& terms = terms_;
    auto present = [&](int row, int t) {
        const auto& src = plan_.rows[row];
        return src.design->terms[t].membership[src.index] >= 0;
    };
    for (size_t b = 0; b < plan_.profiles.size(); ++b) {
        const auto& profile = plan_.profiles[b];
        const auto& offset = profile.offsets;
        const auto& inputs = profile.inputs;
        const int K = profile.size();
        auto& values = result_[b];
        if (contribution || means) {
            values.resize(K / plan_.columns, plan_.columns);
            for (int k = 0; k < K; ++k) {
                const int begin = offset[k], end = offset[k+1];
                if (end == begin + 1 && inputs[begin].weight == 1) {
                    const auto& input = inputs[begin];
                    const auto& src = plan_.rows[input.row];
                    values.data()[k] = src.mapped ? (*src.mapped)(src.index, input.parameter)
                        : rows[input.row].moments[input.parameter].value();
                    continue;
                }
                terms.clear();
                for (int i = begin; i < end; ++i) {
                    const auto [r, p, w] = inputs[i];
                    const auto& src = plan_.rows[r];
                    auto value = src.mapped ? signed_value((*src.mapped)(src.index, p)) : rows[r].moments[p];
                    if (!value.sign || w == 0) continue;
                    if (w != 1) value.log_abs += std::log(std::abs(w));
                    if (w < 0) value.sign = -value.sign;
                    terms.push_back(value);
                }
                values.data()[k] = sum_values(terms).value();
            }
            continue;
        }
        // A linear combination of Gaussian parameters has one loading per
        // random term. Keep the largest multiplier outside the dot product.
        auto& loadings = profiles_[b].loadings;
        auto& scales = profiles_[b].scales;
        if (affine) {
            for (int k = 0; k < K; ++k) {
                for (auto& loading : loadings[k]) loading.setZero();
                double scale = 0;
                for (int i = offset[k]; i < offset[k+1]; ++i)
                    scale = std::max(scale, std::abs(link(inputs[i].row, inputs[i].parameter).scale));
                scales[k] = scale;
                if (scale == 0) continue;
                for (int i = offset[k]; i < offset[k+1]; ++i) {
                    const auto [r, p, w] = inputs[i];
                    const double weight = w * (link(r, p).scale / scale);
                    for (int j = 0; j < int(profile.terms.size()); ++j) {
                        int t = profile.terms[j];
                        if (present(r, t)) loadings[k][j] += weight * rows[r].projected[t].row(p).transpose();
                    }
                }
            }
        }
        auto covariance = [&](int first, int second) {
            terms.clear();
            if (affine) {
                if (!scales[first] || !scales[second]) return SignedLogValue{};
                for (int t = 0; t < int(profile.terms.size()); ++t)
                    terms.push_back(signed_dot(loadings[first][t], loadings[second][t]));
                auto value = sum_values(terms);
                if (value.sign) value.log_abs += std::log(scales[first]) + std::log(scales[second]);
                return value;
            }
            for (int a = offset[first]; a < offset[first+1]; ++a)
                for (int i = offset[second]; i < (first == second ? a + 1 : offset[second+1]); ++i) {
                    const auto [r, p, u] = inputs[a];
                    const auto [s, j, v] = inputs[i];
                    const auto& x = rows[r]; const auto& y = rows[s];
                    // Only the focal grouping shares effects between the two inputs.
                    double cross = 0;
                    for (int t : profile.terms)
                        if (present(r, t) && present(s, t))
                            cross += x.projected[t].row(p).dot(y.projected[t].row(j));
                    if (cross == 0) continue;
                    auto value = gaussian_covariance(x.mean[p], x.variance[p], link(r, p),
                                                     y.mean[j], y.variance[j], link(s, j), cross);
                    if (!value.sign) continue;
                    if (u != 1) value.log_abs += std::log(std::abs(u));
                    if (v != 1) value.log_abs += std::log(std::abs(v));
                    if ((u < 0) != (v < 0)) value.sign = -value.sign;
                    if (first == second && a != i) value.log_abs += std::log(2.);
                    terms.push_back(value);
                }
            return sum_values(terms);
        };
        auto& variances = profiles_[b].variances;
        for (int k = 0; k < K; ++k) variances[k] = covariance(k, k);
        if (selection == DrawSelection::Variance) {
            values.resize(K / plan_.columns, plan_.columns);
            for (int k = 0; k < K; ++k) values.data()[k] = variances[k].value();
        } else {
            values.resize(K, K);
            for (int j = 0; j < K; ++j)
                for (int i = 0; i <= j; ++i) {
                    auto value = i == j ? variances[i] : covariance(i, j);
                    values(i, j) = values(j, i) = selection == DrawSelection::Correlation
                        ? correlation(value, variances[i], variances[j]) : value.value();
                }
        }
    }
    return result_;
}
} // namespace byom
