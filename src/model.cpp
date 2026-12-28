#include <Eigen/QR>
#include <algorithm>
#include <byom/model.hpp>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace byom {
namespace {
constexpr double tolerance = 256.0 * std::numeric_limits<double>::epsilon();

void names(const std::vector<std::string> &values, const std::string &label) {
    std::set<std::string> seen;
    for (const auto &value : values)
        if (value.empty() || !seen.insert(value).second)
            throw std::invalid_argument(label + " must contain unique nonempty names");
}

void design_shape(const std::vector<Mat> &design, int factors, int responses, int dimension,
                  const std::string &label) {
    if (static_cast<int>(design.size()) != factors || dimension < 1)
        throw std::invalid_argument(label + " has an invalid design shape");
    for (const auto &value : design)
        if (value.rows() != responses || value.cols() != dimension || !value.allFinite())
            throw std::invalid_argument(label + " has an invalid design shape or values");
}

void compile_local_blocks(RandomTerm& term) {
    const int d = term.dimension(), F = term.design.size();
    std::vector<int> parent(d);
    std::iota(parent.begin(), parent.end(), 0);
    auto root = [&](int j) {
        while (parent[j] != j) {
            parent[j] = parent[parent[j]];
            j = parent[j];
        }
        return j;
    };
    std::vector<bool> active(d, false);
    for (int f : term.affected) {
        int first = -1;
        for (int j = 0; j < d; ++j)
            if (!term.design[f].col(j).isZero(0)) {
                active[j] = true;
                if (first < 0) first = j;
                else parent[root(j)] = root(first);
            }
    }
    int inactive = -1;
    for (int j = 0; j < term.latent_dimension(); ++j)
        if (!active[j]) {
            if (inactive < 0) inactive = j;
            else parent[j] = inactive;
        }
    term.local_blocks.clear();
    std::vector<int> block_index(d, -1);
    for (int j = 0; j < term.latent_dimension(); ++j) {
        const int component = root(j);
        if (block_index[component] < 0) {
            block_index[component] = term.local_blocks.size();
            term.local_blocks.emplace_back();
        }
        term.local_blocks[block_index[component]].columns.push_back(j);
    }
    term.local_size = 0;
    for (auto& block : term.local_blocks) {
        term.local_size = std::max(term.local_size, block.dimension());
        if (block.dimension() == d) {
            block.level_factors = term.level_factors;
            continue;
        }
        for (int j = 0, selected = 0; j < d; ++j)
            if (selected < block.dimension() && block.columns[selected] == j) ++selected;
            else block.other.push_back(j);
        block.level_factors.resize(term.levels());
        block.design.resize(F);
        for (int f : term.affected) {
            if (std::none_of(block.columns.begin(), block.columns.end(),
                             [&](int j) { return !term.design[f].col(j).isZero(0); }))
                continue;
            auto& design = block.design[f];
            design.resize(term.design[f].rows(), block.dimension());
            for (int j = 0; j < block.dimension(); ++j)
                design.col(j) = term.design[f].col(block.columns[j]);
            block.level_factors[term.membership[f]].push_back(f);
        }
    }
}

// Check each entry in its own units, including exact structural zeros.
template<class X, class Y>
bool same_columns(const X& left, const Y& right) {
    for (Eigen::Index i = 0; i < left.size(); ++i) {
        const double expected = left(i);
        if (!std::isfinite(expected) ||
            !(std::abs(expected - right(i)) <= tolerance * std::abs(expected)))
            return false;
    }
    return true;
}

bool certify(const std::vector<Mat> &fixed, const RandomTerm &term, const std::vector<Mat> &maps) {
    if (maps.size() != 1 && maps.size() != static_cast<std::size_t>(term.levels()))
        return false;
    for (const auto &map : maps)
        if (map.rows() != term.dimension() || map.cols() != fixed.front().cols() ||
            !map.allFinite())
            return false;
    Mat represented;
    for (int f = 0; f < int(fixed.size()); ++f) {
        const int level = term.membership[f];
        if (level < 0) {
            if (!fixed[f].isZero(0)) return false;
            continue;
        }
        represented.noalias() = term.design[f] * maps[maps.size() == 1 ? 0 : level];
        if (!same_columns(fixed[f], represented)) return false;
    }
    return true;
}

// A single proportional column is common for participant regressions, and
// remains identifiable as an offset even in a rank-deficient design.
Mat solve_map(const Mat& Z, const Mat& X, std::vector<bool>& eligible) {
    Mat H = Mat::Zero(Z.cols(), X.cols());
    if (!X.rows()) return H;
    std::vector<int> remaining;
    for (int j = 0; j < X.cols(); ++j) {
        if (!eligible[j]) continue;
        Eigen::Index r;
        if (!X.col(j).cwiseAbs().maxCoeff(&r)) continue;
        for (int k = 0; k < Z.cols(); ++k) {
            if (Z(r,k) == 0) continue;
            const double scale = X(r,j) / Z(r,k);
            if (same_columns(X.col(j), Z.col(k) * scale)) {
                H(k,j) = scale;
                break;
            }
        }
        if (!H.col(j).isZero(0)) continue;
        if (Z.row(r).isZero(0)) eligible[j] = false;
        else remaining.push_back(j);
    }
    if (remaining.empty()) return H;
    Vec scales = Z.cwiseAbs().colwise().maxCoeff();
    for (double& x : scales) if (!x) x = 1;
    Mat A = Z.array().rowwise() / scales.transpose().array();
    const auto qr = A.completeOrthogonalDecomposition();
    for (int j : remaining) {
        const double scale = X.col(j).cwiseAbs().maxCoeff();
        const Vec target = X.col(j) / scale;
        Vec h = qr.solve(target);
        // Refine before checking exact zeros, e.g. a difference of two contrasts.
        h += qr.solve(Vec(target - A * h));
        H.col(j) = h.cwiseQuotient(scales) * scale;
        if (same_columns(X.col(j), Vec(Z * H.col(j)))) continue;
        h = (h.array().abs() <= tolerance).select(0, h);
        H.col(j) = h.cwiseQuotient(scales) * scale;
        if (!same_columns(X.col(j), Vec(Z * H.col(j)))) eligible[j] = false;
    }
    return H;
}

struct Offset {
    std::vector<int> columns;
    std::vector<Mat> maps;
    bool mapped = false;
};

// Only unresolved columns need the (possibly much larger) observation design.
void resolve_observations(const std::vector<Mat>& fixed, const RandomTerm& term,
                          const std::vector<Factor>& factors, const std::vector<const MappingPlan*>& plans,
                          const std::vector<int>& group, const std::vector<int>& remaining,
                          Mat& H, std::vector<bool>& eligible) {
    const int n = fixed.front().rows();
    std::vector<Mat> designs(group.size());
    int rows = 0;
    for (size_t i = 0; i < group.size(); ++i) {
        const int f = group[i];
        const auto& cols = factors[f].columns;
        if (plans[f]) designs[i] = plans[f]->input_design(cols.empty() ? n : cols.size());
        rows += plans[f] ? designs[i].rows() : n;
    }
    Mat Z(rows, term.dimension()), X(rows, remaining.size());
    int row = 0;
    for (size_t i = 0; i < group.size(); ++i) {
        const int f = group[i];
        const auto& D = designs[i];
        const auto& cols = factors[f].columns;
        const int count = plans[f] ? D.rows() : n;
        auto z = Z.middleRows(row, count);
        auto x = X.middleRows(row, count);
        if (!plans[f]) {
            z = term.design[f];
            x = fixed[f](Eigen::all, remaining);
        } else if (cols.empty()) {
            z.noalias() = D * term.design[f];
            x.noalias() = D * fixed[f](Eigen::all, remaining);
        } else {
            z.noalias() = D * term.design[f](cols, Eigen::all);
            x.noalias() = D * fixed[f](cols, remaining);
        }
        row += count;
    }
    std::vector<bool> valid(remaining.size(),true);
    Mat mapped = solve_map(Z, X, valid);
    for (int j = 0; j < int(remaining.size()); ++j) if (valid[j]) {
        eligible[remaining[j]] = true;
        H.col(remaining[j]) = mapped.col(j);
    }
}

// A column must pass on every factor of every level. Prefer offsets that
// already preserve raw inputs, even when the observation design has lower rank.
Offset absorption(const std::vector<Mat>& fixed, const RandomTerm& term,
                  const std::vector<Factor>& factors = {},
                  const std::vector<const MappingPlan*>& plans = {}) {
    const int d = term.dimension(), p = fixed.front().cols(), n = fixed.front().rows();
    std::vector<bool> active(p), eligible(p, true);
    std::vector<std::vector<int>> groups(term.levels());
    for (int f = 0; f < int(fixed.size()); ++f) {
        const int g = term.membership[f];
        if (g >= 0) groups[g].push_back(f);
        for (int j = 0; j < p; ++j) if (!fixed[f].col(j).isZero(0)) {
            active[j] = true;
            if (g < 0) eligible[j] = false;
        }
    }
    Offset a;
    for (int j = 0; j < p; ++j) eligible[j] = eligible[j] && active[j];
    a.maps.reserve(groups.size());
    std::vector<bool> before;
    Mat Z, X;
    for (const auto& group : groups) {
        if (std::none_of(eligible.begin(), eligible.end(), [](bool x) { return x; })) return {};
        if (!plans.empty()) before = eligible;
        if (group.size() == 1) {
            const int f = group.front();
            a.maps.push_back(solve_map(term.design[f], fixed[f], eligible));
        } else {
            Z.resize(n * group.size(), d);
            X.resize(Z.rows(), p);
            int row = 0;
            for (int f : group) {
                Z.middleRows(row, n) = term.design[f];
                X.middleRows(row, n) = fixed[f];
                row += n;
            }
            a.maps.push_back(solve_map(Z, X, eligible));
        }
        if (plans.empty() || eligible == before) continue;
        std::vector<int> remaining;
        for (int j = 0; j < p; ++j) if (before[j] && !eligible[j]) remaining.push_back(j);
        resolve_observations(fixed, term, factors, plans, group, remaining, a.maps.back(), eligible);
        a.mapped = true;
    }
    for (int j = 0; j < p; ++j) if (eligible[j]) a.columns.push_back(j);
    if (a.columns.empty()) return {};
    if (int(a.columns.size()) != p)
        for (auto& H : a.maps) H = H(Eigen::all, a.columns).eval();
    if (std::all_of(a.maps.begin()+1, a.maps.end(), [&](const Mat& x) { return x == a.maps[0]; })) {
        a.maps.resize(1);
    } else if (!a.mapped && int(a.columns.size()) == p) {
        // Rank-deficient levels can choose different offsets even when a
        // common solution exists. Preserve it for whole-block transport.
        Z.resize(n * fixed.size(), d);
        X.resize(Z.rows(), p);
        for (int f = 0; f < int(fixed.size()); ++f) {
            Z.middleRows(n*f,n) = term.design[f];
            X.middleRows(n*f,n) = fixed[f];
        }
        Mat common = solve_map(Z, X, eligible);
        if (std::all_of(eligible.begin(), eligible.end(), [](bool x) { return x; }))
            a.maps = {std::move(common)};
    }
    return a;
}

// Assemble one joint conditional even when the formula compiler split the
// eligible coefficients across several independent prior blocks.
void append(Centering& a, const RandomTerm& t, int block, const FixedBlock& b,
            const std::vector<Mat>& maps, const std::vector<int>& subset = {}) {
    const int start = a.columns.size(), p = maps.front().cols();
    a.blocks.push_back(block);
    for (int j = 0; j < p; ++j)
        a.columns.push_back(b.offset + (subset.empty() ? j : subset[j]));
    if (a.maps.size() < maps.size()) {
        Mat common = a.maps.empty() ? Mat(t.dimension(),0) : a.maps[0];
        a.maps.resize(maps.size(), common);
    }
    for (int i = 0; i < int(a.maps.size()); ++i) {
        auto& H = a.maps[i];
        H.conservativeResize(Eigen::NoChange, start + p);
        H.rightCols(p) = maps[maps.size() == 1 ? 0 : i];
    }
}
} // namespace

std::vector<Mat> absorption_maps(const std::vector<Mat>& fixed, const RandomTerm& term) {
    auto a = absorption(fixed, term);
    if (int(a.columns.size()) != fixed.front().cols()) return {};
    return std::move(a.maps);
}

void Centering::prepare(const std::vector<FixedBlock>& fixed, const RandomTerm& t) {
    const int p = columns.size(), d = t.dimension(), G = t.levels();
    if (changes.empty() && maps.size() == 1 && blocks.size() == 1 && p == fixed[blocks.front()].dimension()) return;
    int rows = 0;
    for (int b : blocks) rows += fixed[b].dimension();
    prior_white.setZero(rows,p);
    int j = 0, row = 0;
    for (int index : blocks) {
        const auto& b = fixed[index];
        const int first = j;
        while (j < p && columns[j] < b.offset + b.dimension()) {
            prior_white(row + columns[j] - b.offset,j) = 1;
            ++j;
        }
        auto selection = prior_white.block(row,first,b.dimension(),j-first);
        b.prior_cholesky.triangularView<Eigen::Lower>().solveInPlace(selection);
        row += b.dimension();
    }

    // Rotate the level axis once. Only the span of the level-specific
    // loadings enters the conditional, often just an intercept and a few covariates.
    if (maps.size() == 1) {
        projection = Mat::Constant(G, 1, 1 / std::sqrt(double(G)));
        projected_maps.push_back(maps.front() * std::sqrt(double(G)));
        return;
    }
    Mat weights(G, d*p);
    for (int g = 0; g < G; ++g)
        weights.row(g) = Eigen::Map<const Vec>(maps[g].data(), d*p);
    int n = 0;
    for (int j = 0; j < weights.cols() && n < G; ++j) {
        if (weights.col(j).isZero(0)) continue;
        int k = 0;
        while (k < n && weights.col(k) != weights.col(j)) ++k;
        if (k == n) weights.col(n++) = weights.col(j);
    }
    if (n == G) return;
    projection = weights.leftCols(n).householderQr().householderQ() * Mat::Identity(G,n);
    projected_maps.assign(n, Mat::Zero(d, p));
    for (int i = 0; i < n; ++i)
        for (int g = 0; g < G; ++g)
            projected_maps[i] += projection(g,i) * maps[g];
}

void Model::observe(int index, std::vector<std::string> labels, Mat measurements,
                    Vec mean, Mat prior, Vec scales) {
    auto& term = terms[index];
    const int k = term.dimension(), r = labels.size();
    term.observed_fixed = fixed.size();
    term.observed = std::move(measurements);
    term.coefficient_names.insert(term.coefficient_names.end(), labels.begin(), labels.end());
    term.covariance.scale.conservativeResize(k + r);
    term.covariance.scale.tail(r) = scales;
    for (auto& x : term.design) {
        x.conservativeResize(Eigen::NoChange, x.cols() + r);
        x.rightCols(r).setZero();
    }
    for (auto& a : associations) {
        if (a.term != index) continue;
        for (auto& map : a.maps) {
            map.conservativeResize(k + r, Eigen::NoChange);
            map.bottomRows(r).setZero();
        }
    }
    for (auto& shift : shifts) {
        if (shift.positive == index) shift.positive_direction.conservativeResizeLike(Vec::Zero(k + r));
        if (shift.negative == index) shift.negative_direction.conservativeResizeLike(Vec::Zero(k + r));
    }
    auto& block = fixed.emplace_back();
    block.name = "observed:" + term.name;
    block.parameter = term.parameter;
    block.coefficient_names = std::move(labels);
    block.design.assign(factor_count(), Mat::Zero(response_count(), r));
    block.prior_mean = std::move(mean);
    block.prior_covariance = std::move(prior);
}

void Model::prepare_draws(bool prior) {
    const int F = factor_count(), P = response_count();
    fixed_dimension = effect_dimension = covariance_dimension = 0;
    for (auto& block : fixed) {
        if (F) design_shape(block.design, F, P, block.dimension(), block.name);
        block.offset = fixed_dimension;
        fixed_dimension += block.dimension();
        if (!prior) continue;
        const int d = block.dimension();
        if (block.prior_mean.size() != d || !block.prior_mean.allFinite() ||
            block.prior_covariance.rows() != d || block.prior_covariance.cols() != d ||
            !block.prior_covariance.allFinite() ||
            !block.prior_covariance.isApprox(block.prior_covariance.transpose(), 1e-12))
            throw std::invalid_argument("invalid Gaussian prior for " + block.name);
        Eigen::LLT<Mat> decomposition(block.prior_covariance);
        if (decomposition.info() != Eigen::Success)
            throw std::invalid_argument("Gaussian prior must be positive definite");
        block.prior_cholesky = decomposition.matrixL();
    }
    for (auto& term : terms) {
        if (term.grouping_variables.empty() && grouping_variables.size() == 1)
            term.grouping_variables = grouping_variables;
        if (F) {
            design_shape(term.design, F, P, term.dimension(), term.name);
            if (term.levels() < 1 || term.membership.size() != F ||
                term.membership.minCoeff() < -1 || term.membership.maxCoeff() >= term.levels())
                throw std::invalid_argument("invalid random-effect term " + term.name);
        }
        term.covariance.compile(term.dimension());
        term.effect_offset = effect_dimension;
        term.covariance_offset = covariance_dimension;
        effect_dimension += term.levels() * term.dimension();
        covariance_dimension += term.covariance_dimension();
    }
    if (parameter_links.empty()) parameter_links.resize(P);
    if (int(parameter_links.size()) != P)
        throw std::invalid_argument("parameter links must match predictor channels");
    if (linear_offset.size() && (linear_offset.rows() != F || linear_offset.cols() != P))
        throw std::invalid_argument("linear offsets must match factors and channels");
    if ((design_data.rows != 0 || !design_data.columns.empty()) && design_data.rows != row_count())
        throw std::invalid_argument("design data must have one row per factor");
}

// The first column is the known offset. Priors and contrasts use this same layout.
void Model::fixed_design(int row, Mat& out) const {
    out.setZero(response_count(), fixed_dimension + 1);
    if (reporting.empty()) {
        if (linear_offset.size()) out.col(0) = linear_offset.row(row).transpose();
        for (const auto& block : fixed)
            out.middleCols(1 + block.offset, block.dimension()) = block.design[row];
        return;
    }
    const int i = reporting.row(row);
    for (int b = 0; b < 2; ++b)
        for (const auto& x : reporting.blocks[b])
            out(x.parameter, b + x.coefficient) = reporting.value(x, i);
}

void Model::prepare_factors() {
    const int F = factor_count(), P = response_count();
    for (const auto &factor : factors) {
        if (factor.evaluator < 0 || factor.data_index < 0 || factor.observations < 0)
            throw std::invalid_argument("invalid likelihood factor");
        std::set<int> columns;
        for (int column : factor.columns)
            if (column < 0 || column >= P || !columns.insert(column).second)
                throw std::invalid_argument("factor columns must select distinct predictor channels");
    }
    for (auto& block : fixed) {
        block.affected.clear();
        for (int f = 0; f < F; ++f)
            if (!block.design[f].isZero(0.0))
                block.affected.push_back(f);
    }
    for (auto& term : terms) {
        term.affected.clear();
        for (int f = 0; f < F; ++f) {
            if (term.design[f].isZero(0)) continue;
            if (term.membership[f] < 0) throw std::invalid_argument("invalid incidence in " + term.name);
            term.affected.push_back(f);
        }
    }
}

void Model::compile(const std::vector<const MappingPlan*>& plans) {
    centering.clear();
    if (!plans.empty() && plans.size() != factors.size())
        throw std::invalid_argument("mapping plans must match likelihood factors");
    const int F = factor_count(), P = response_count();
    if (F < 1 || P < 1)
        throw std::invalid_argument("a model needs factors and predictor channels");
    names(response_names, "predictor channels");
    for (const auto &link : parameter_links)
        link.validate();
    for (const auto &entry : design_data.columns) {
        const auto &value = entry.second;
        const int rows = value.categorical ? value.values.size() : value.numeric.size();
        if (entry.first.empty() || rows != F ||
            (!value.missing.empty() && static_cast<int>(value.missing.size()) != F))
            throw std::invalid_argument("invalid design data column: " + entry.first);
    }
    names(grouping_variables, "grouping variables");
    for (const auto &name : grouping_variables)
        if (!design_data.columns.count(name))
            throw std::invalid_argument("grouping variable is absent from design data: " + name);
    std::vector<std::string> factor_names, block_names;
    for (const auto& factor : factors) factor_names.push_back(factor.name);
    names(factor_names, "factor names");
    prepare_draws(true);
    prepare_factors();
    for (const auto& block : fixed) {
        block_names.push_back(block.name);
        names(block.coefficient_names, "fixed coefficients");
    }
    std::vector<int> measured_term(fixed.size(), -1);
    for (int t = 0; t < int(terms.size()); ++t) {
        auto &term = terms[t];
        block_names.push_back(term.name);
        names(term.coefficient_names, "random coefficients");
        names(term.level_names, "random levels");
        names(term.grouping_variables, "random grouping variables");
        for (const auto &name : term.grouping_variables)
            if (std::find(grouping_variables.begin(), grouping_variables.end(), name) == grouping_variables.end())
                throw std::invalid_argument("random grouping variable is absent from model grouping: " + name);
        const int G = term.levels();
        if (term.observed.size()) {
            const int b = term.observed_fixed, r = term.observed.cols();
            if (term.observed.rows() != G || !term.observed.allFinite() || term.latent_dimension() < 1 ||
                b < 0 || b >= int(fixed.size()) || measured_term[b] >= 0 ||
                fixed[b].dimension() != r || !fixed[b].affected.empty())
                throw std::invalid_argument("invalid observed block in " + term.name);
            measured_term[b] = t;
        }
        term.level_factors.assign(G, {});
        for (int f : term.affected) {
            if (term.observed.size() && !term.design[f].rightCols(term.observed.cols()).isZero(0))
                throw std::invalid_argument("observed coordinates must have zero predictor weights");
            term.level_factors[term.membership[f]].push_back(f);
        }
        compile_local_blocks(term);
    }
    names(block_names, "fixed and random blocks");
    if (linear_offset.size()) {
        if (linear_offset.array().isNaN().any())
            throw std::invalid_argument("linear offsets must match factors and channels and contain no NaN");
        for (int f = 0; f < F; ++f)
            for (int p = 0; p < P; ++p)
                if (!std::isfinite(linear_offset(f, p))) {
                    for (const auto& block : fixed)
                        if (!block.design[f].row(p).isZero(0))
                            throw std::invalid_argument("infinite offsets require a constant-only parameter row");
                    for (const auto& term : terms)
                        if (!term.design[f].row(p).isZero(0))
                            throw std::invalid_argument("infinite offsets require a constant-only parameter row");
                }
    }
    std::map<std::pair<int,int>,size_t> pairs;
    std::vector<std::string> association_names;
    for (size_t i = 0; i < associations.size(); ++i) {
        const auto& association = associations[i];
        if (association.fixed < 0 || association.fixed >= static_cast<int>(fixed.size()) ||
            association.term < 0 || association.term >= static_cast<int>(terms.size()) ||
            !pairs.emplace(std::make_pair(association.fixed, association.term), i).second ||
            !certify(fixed[association.fixed].design, terms[association.term], association.maps))
            throw std::invalid_argument("centered association fails predictor identity");
        const auto &term = terms[association.term];
        const int owner = measured_term[association.fixed];
        if (owner >= 0 && owner != association.term)
            throw std::invalid_argument("observed mean associated with the wrong random term");
        for (const auto &map : association.maps) {
            const auto rows = map.bottomRows(term.observed.cols());
            if (owner >= 0 ? !rows.isIdentity(0) : !rows.isZero(0))
                throw std::invalid_argument("centered association changes observed values");
        }
        association_names.push_back(association.name);
    }
    // Keep measurement = mean + deviation fixed, including for hand-built graphs.
    for (int b = 0; b < int(fixed.size()); ++b) {
        const int t = measured_term[b];
        if (t < 0 || !pairs.emplace(std::make_pair(b,t), associations.size()).second) continue;
        const int r = fixed[b].dimension();
        Mat map = Mat::Zero(terms[t].dimension(), r);
        map.bottomRows(r).setIdentity();
        associations.push_back({fixed[b].name, b, t, {map}});
        association_names.push_back(fixed[b].name);
    }
    for (int t = 0; t < int(terms.size()); ++t) {
        const auto& term = terms[t];
        Centering a{};
        a.term = t;
        for (int b = 0; b < int(fixed.size()); ++b) {
            const auto& block = fixed[b];
            const auto existing = pairs.find({b,t});
            if (existing != pairs.end()) {
                append(a, term, b, block, associations[existing->second].maps);
                continue;
            }
            auto offset = derived.empty() ? absorption(block.design, term, factors, plans)
                                          : absorption(block.design, term);
            if (offset.columns.empty()) continue;
            const int start = a.columns.size();
            append(a, term, b, block, offset.maps, offset.columns);
            if (!offset.mapped && int(offset.columns.size()) == block.dimension()) {
                const std::string name = block.name + "|" + term.name;
                associations.push_back({name, b, t, std::move(offset.maps)});
                association_names.push_back(name);
            }
            if (!offset.mapped) continue;
            // Keep the raw cache aligned without reevaluating any observation.
            for (int f = 0; f < F; ++f) {
                const int g = term.membership[f];
                if (g < 0) continue;
                const Mat delta = block.design[f](Eigen::all, offset.columns) -
                    term.design[f] * offset.maps[offset.maps.size() == 1 ? 0 : g];
                for (int j = 0; j < delta.cols(); ++j)
                    for (int r = 0; r < P; ++r)
                        if (delta(r,j) != 0) a.changes.push_back({f, r, start + j, delta(r,j)});
            }
        }
        if (a.columns.empty()) continue;
        a.prepare(fixed, term);
        centering.push_back(std::move(a));
    }
    names(association_names, "centered associations");
    std::vector<std::string> shift_names;
    for (const auto &shift : shifts) {
        if (shift.positive < 0 || shift.negative < 0 || shift.positive == shift.negative ||
            shift.positive >= static_cast<int>(terms.size()) ||
            shift.negative >= static_cast<int>(terms.size()))
            throw std::invalid_argument("invalid invariant-shift terms");
        const auto &a = terms[shift.positive];
        const auto &b = terms[shift.negative];
        if (shift.positive_direction.size() != a.dimension() ||
            shift.negative_direction.size() != b.dimension() ||
            !shift.positive_direction.allFinite() || !shift.negative_direction.allFinite() ||
            !shift.positive_direction.tail(a.observed.cols()).isZero(0) ||
            !shift.negative_direction.tail(b.observed.cols()).isZero(0) ||
            shift.positive_direction.isZero(0.0) || shift.negative_direction.isZero(0.0))
            throw std::invalid_argument("invalid invariant-shift directions");
        Mat left(P, 1), right(P, 1);
        for (int f = 0; f < F; ++f) {
            left.noalias() = a.design[f] * shift.positive_direction;
            right.noalias() = b.design[f] * shift.negative_direction;
            if (!same_columns(left, right))
                throw std::invalid_argument("invariant shift fails predictor identity");
        }
        shift_names.push_back(shift.name);
    }
    names(shift_names, "invariant shifts");
}

FactorDesigns::FactorDesigns(const Model& m) : model(m), designs(m.factor_count()) {
    for (const auto& b : m.fixed)
        for (int f : b.affected) designs[f].push_back({b.offset, &b.design[f]});
    for (const auto& t : m.terms)
        for (int f : t.affected)
            designs[f].push_back({m.fixed_dimension + t.effect_offset + t.membership[f] * t.dimension(),
                                  &t.design[f]});
}

const Mat& FactorDesigns::inputs(int f, const Eigen::Ref<const Mat>& draws, Scratch& scratch) const {
    Mat& rows = scratch.predictors;
    rows.setZero(draws.rows(), model.response_count());
    if (model.linear_offset.size()) rows.rowwise() += model.linear_offset.row(f);
    for (const auto& d : designs[f])
        rows.noalias() += draws.middleCols(d.offset, d.matrix->cols()) * d.matrix->transpose();
    return model.inputs(f, rows, scratch.selected);
}

std::vector<Mat> Model::predictors(const Mat &fixed_values, const Mat &effects) const {
    std::vector<Mat> result(factor_count(), Mat::Zero(fixed_values.rows(), response_count()));
    if (linear_offset.size())
        for (int f = 0; f < factor_count(); ++f)
            result[f].rowwise() += linear_offset.row(f);
    for (const auto &block : fixed)
        for (int f : block.affected)
            result[f].noalias() += fixed_values.middleCols(block.offset, block.dimension()) *
                                   block.design[f].transpose();
    for (const auto &term : terms)
        for (int f : term.affected)
            result[f].noalias() +=
                effects.middleCols(term.effect_offset + term.membership[f] * term.dimension(),
                                   term.dimension()) *
                term.design[f].transpose();
    return result;
}
} // namespace byom
