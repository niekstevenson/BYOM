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

DrawQuery::DrawQuery(const Model& model, DrawSelection selection, DrawScale scale, SummaryPlan plan)
    : model_(model), selection_(selection), scale_(scale), plan_(std::move(plan)),
      links_(scale == DrawScale::Natural ? model.parameter_links : std::vector<LinkTransform>(model.response_count())),
      affine_(std::all_of(links_.begin(), links_.end(), [](const auto& link) { return link.link == Link::Identity; })) {
    if (needs_covariance()) {
        factors_.resize(model.terms.size());
        covariance_scratch_.resize(model.terms.size());
    }
    if (scale == DrawScale::Coefficient) {
        if (plan_.marginal) throw std::invalid_argument("a marginalization formula cannot be used on the coefficient scale");
        if (selection == DrawSelection::Combined) coefficients_ = combined_layout(model);
        if (selection == DrawSelection::Combined) result_.resize(std::max<size_t>(1, coefficients_.size()));
        else result_.resize(needs_fixed() ? 1 : model.terms.size());
        return;
    }
    if (selection == DrawSelection::Random && scale == DrawScale::Natural)
        throw std::invalid_argument("random effects require the coefficient or linear scale");
    if (selection != DrawSelection::Combined && selection != DrawSelection::Fixed &&
        std::any_of(links_.begin(), links_.end(),
            [](const auto& link) { return link.link == Link::Logit; }))
        throw std::invalid_argument("population moments support identity, exp and probit links");
    // Profiles share a compact cache. Cell indices address this cache; rows_
    // retains the original design/membership row for each slot.
    std::vector<int> slots(model.factor_count(), -1);
    for (auto& profile : plan_.profiles)
        for (auto& cell : profile.cells)
            for (int& row : cell.rows) {
                int& slot = slots[row];
                if (slot < 0) {
                    slot = rows_.size();
                    rows_.push_back(row);
                }
                row = slot;
            }
    const int P = model.response_count();
    cache_.resize(rows_.size());
    for (auto& row : cache_) {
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
        const int K = profile.cells.size() * P;
        profiles_[b].variances.resize(K);
        if (affine_) {
            profiles_[b].loadings.resize(K);
            for (auto& entry : profiles_[b].loadings)
                for (int t : profile.terms) entry.emplace_back(model.terms[t].dimension());
        }
    }
}

const std::vector<Mat>& DrawQuery::evaluate(const Vec& fixed, const Vec& other) & {
    const auto& model = model_;
    const auto& links = links_;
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
    const int P = model.response_count();
    const bool affine = affine_;
    auto& rows = cache_;
    for (size_t slot = 0; slot < rows.size(); ++slot) {
        int index = rows_[slot];
        auto& row = rows[slot];
        row.mean.setZero(P);
        if (need_covariance && !affine) row.variance.setZero(P);
        if (need_fixed)
            for (const auto& block : model.fixed)
                row.mean.noalias() += block.design[index] * fixed.segment(block.offset, block.dimension());
        for (size_t t = 0; t < model.terms.size(); ++t) {
            const auto& term = model.terms[t];
            int level = term.membership[index];
            if (uses_effects(selection)) {
                if (level >= 0) row.mean.noalias() += term.design[index] * other.segment(
                    term.effect_offset + level * term.dimension(), term.dimension());
            } else if (need_covariance) {
                row.projected[t].noalias() = term.design[index] * factors_[t];
                if (!affine && level >= 0) row.variance += row.projected[t].rowwise().squaredNorm();
            }
        }
        // Finite coefficients can overflow when projected or squared. Check
        // each needed marginal once; pair covariances inherit PSD from ZL.
        if (!row.mean.allFinite()) throw std::overflow_error("mapped Gaussian mean overflowed");
        if (selection != DrawSelection::Random && model.linear_offset.size()) {
            row.mean += model.linear_offset.row(index).transpose();
            for (int p = 0; p < P; ++p)
                if (!std::isfinite(row.mean[p]) && std::isfinite(model.linear_offset(index, p)))
                    throw std::overflow_error("mapped Gaussian mean overflowed");
        }
        for (int p = 0; p < P; ++p)
            if (!affine && (!means || links[p].link != Link::Identity) && !std::isfinite(row.variance[p]))
                throw std::overflow_error("mapped Gaussian variance overflowed");
        if (contribution || means)
            for (int p = 0; p < P; ++p) {
                if (!std::isfinite(row.mean[p]) || links[p].link == Link::Logit)
                    row.moments[p] = signed_value(links[p].apply(row.mean[p]));
                else row.moments[p] = gaussian_mean(row.mean[p],
                    links[p].link == Link::Identity ? 0 : row.variance[p], links[p]);
            }
    }
    auto& terms = terms_;
    for (size_t b = 0; b < plan_.profiles.size(); ++b) {
        const auto& profile = plan_.profiles[b];
        auto& values = result_[b];
        const int Q = profile.cells.size(), K = Q * P;
        if (contribution || means) {
            values.resize(Q, P);
            for (int q = 0; q < Q; ++q)
                for (int p = 0; p < P; ++p) {
                    const auto& cell = profile.cells[q];
                    if (cell.rows.size() == 1 && cell.weights[0] == 1) {
                        values(q, p) = rows[cell.rows[0]].moments[p].value();
                        continue;
                    }
                    terms.clear();
                    for (int i = 0; i < int(cell.rows.size()); ++i) {
                        const auto& moment = rows[cell.rows[i]].moments[p];
                        if (cell.weights[i] == 0 || moment.sign == 0) continue;
                        terms.push_back({moment.log_abs + std::log(cell.weights[i]), moment.sign});
                    }
                    values(q, p) = sum_values(terms).value();
                }
            continue;
        }
        // Vary one new focal unit, integrating every other grouping. Affine
        // queries can first combine that unit's weighted Gaussian loadings.
        auto& loadings = profiles_[b].loadings;
        if (affine) {
            for (auto& entry : loadings)
                for (auto& v : entry) v.setZero();
            for (int p = 0; p < P; ++p)
                for (int q = 0; q < Q; ++q) {
                    const auto& cell = profile.cells[q];
                    auto& target = loadings[q + Q * p];
                    for (int i = 0; i < int(cell.rows.size()); ++i) {
                        int r = cell.rows[i];
                        for (int j = 0; j < int(profile.terms.size()); ++j) {
                            int t = profile.terms[j];
                            if (model.terms[t].membership[rows_[r]] >= 0)
                                target[j] += cell.weights[i] * rows[r].projected[t].row(p).transpose();
                        }
                    }
                }
        }
        auto covariance = [&](int first, int second) {
            if (affine) {
                const double first_scale = links[first / Q].scale, second_scale = links[second / Q].scale;
                if (first_scale == 0 || second_scale == 0) return SignedLogValue{};
                terms.clear();
                for (int t = 0; t < int(profile.terms.size()); ++t)
                    terms.push_back(signed_dot(loadings[first][t], loadings[second][t]));
                auto value = sum_values(terms);
                if (value.sign != 0) {
                    value.log_abs += std::log(std::abs(first_scale)) + std::log(std::abs(second_scale));
                    if ((first_scale < 0) != (second_scale < 0)) value.sign = -value.sign;
                }
                return value;
            }
            const int p = first / Q, j = second / Q;
            const auto& left = profile.cells[first % Q];
            const auto& right = profile.cells[second % Q];
            terms.clear();
            for (int a = 0; a < int(left.rows.size()); ++a)
                for (int b = 0; b < int(right.rows.size()); ++b) {
                    int r = left.rows[a], s = right.rows[b];
                    const auto& x = rows[r]; const auto& y = rows[s];
                    double cross = 0;
                    for (int t : profile.terms) {
                        const auto& membership = model.terms[t].membership;
                        if (membership[rows_[r]] >= 0 && membership[rows_[s]] >= 0)
                            cross += x.projected[t].row(p).dot(y.projected[t].row(j));
                    }
                    if (cross == 0) continue;
                    // Independent copies of the nonfocal effects leave total
                    // marginal variances intact, but only focal cross-covariance.
                    // Their linked covariance equals Cov_g(E_other[h | g]).
                    auto value = gaussian_covariance(x.mean[p], x.variance[p], links[p],
                                                     y.mean[j], y.variance[j], links[j], cross);
                    if (value.sign == 0) continue;
                    value.log_abs += std::log(left.weights[a]) + std::log(right.weights[b]);
                    terms.push_back(value);
                }
            return sum_values(terms);
        };
        auto& variances = profiles_[b].variances;
        for (int k = 0; k < K; ++k) variances[k] = covariance(k, k);
        if (selection == DrawSelection::Variance) {
            values.resize(Q, P);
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
