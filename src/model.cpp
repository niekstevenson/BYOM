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

bool same_columns(const std::vector<Mat> &left, const std::vector<Mat> &right) {
    if (left.size() != right.size() || left.empty())
        return false;
    const int rows = left.front().rows(), cols = left.front().cols();
    for (std::size_t f = 0; f < left.size(); ++f)
        if (left[f].rows() != rows || right[f].rows() != rows || left[f].cols() != cols ||
            right[f].cols() != cols || !left[f].allFinite() || !right[f].allFinite())
            return false;
    // Each factor is an independently scaled black-box likelihood. Certify
    // every entry in its own units; no other factor or channel supplies a floor.
    for (std::size_t f = 0; f < left.size(); ++f)
        for (int row = 0; row < rows; ++row)
            for (int column = 0; column < cols; ++column) {
                const double expected = left[f](row, column);
                const double error = std::abs(expected - right[f](row, column));
                if (expected == 0.0 ? error != 0.0 : error > tolerance * std::abs(expected))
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
    std::vector<Mat> represented;
    for (int f = 0; f < static_cast<int>(fixed.size()); ++f) {
        int level = term.membership[f];
        if (level < 0)
            represented.push_back(Mat::Zero(fixed[f].rows(), fixed[f].cols()));
        else
            represented.push_back(term.design[f] * maps[maps.size() == 1 ? 0 : level]);
    }
    return same_columns(fixed, represented);
}

Mat solve_map(const std::vector<Mat> &fixed, const RandomTerm &term, int level) {
    int rows = 0;
    for (int f = 0; f < static_cast<int>(fixed.size()); ++f)
        if (term.membership[f] >= 0 && (level < 0 || term.membership[f] == level))
            rows += fixed[f].rows();
    const int d = term.dimension(), q = fixed.front().cols();
    if (rows == 0)
        return Mat::Zero(d, q);
    Mat matrix(rows, d), target(rows, q);
    int start = 0;
    for (int f = 0; f < static_cast<int>(fixed.size()); ++f) {
        if (term.membership[f] < 0 || (level >= 0 && term.membership[f] != level))
            continue;
        int n = fixed[f].rows();
        matrix.middleRows(start, n) = term.design[f];
        target.middleRows(start, n) = fixed[f];
        start += n;
    }
    Vec scales(d), targets(q);
    for (int j = 0; j < d; ++j) {
        scales[j] = matrix.col(j).cwiseAbs().maxCoeff();
        if (scales[j] == 0.0)
            scales[j] = 1.0;
        matrix.col(j) /= scales[j];
    }
    for (int j = 0; j < q; ++j) {
        targets[j] = target.col(j).cwiseAbs().maxCoeff();
        if (targets[j] == 0.0)
            targets[j] = 1.0;
        target.col(j) /= targets[j];
    }
    Mat result = matrix.completeOrthogonalDecomposition().solve(target);
    for (int j = 0; j < q; ++j)
        result.col(j) *= targets[j];
    for (int j = 0; j < d; ++j)
        result.row(j) /= scales[j];
    if (term.observed.size()) result.bottomRows(term.observed.cols()).setZero();
    return result;
}
} // namespace

std::vector<Mat> absorption_maps(const std::vector<Mat> &fixed, const RandomTerm &term) {
    bool nonzero = false;
    for (int f = 0; f < static_cast<int>(fixed.size()); ++f) {
        if (!fixed[f].isZero(0.0)) {
            nonzero = true;
            if (term.membership[f] < 0)
                return {};
        }
    }
    if (!nonzero)
        return {};
    std::vector<Mat> maps{solve_map(fixed, term, -1)};
    if (certify(fixed, term, maps))
        return maps;
    maps.clear();
    for (int g = 0; g < term.levels(); ++g)
        maps.push_back(solve_map(fixed, term, g));
    return certify(fixed, term, maps) ? maps : std::vector<Mat>{};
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
    if ((design_data.rows != 0 || !design_data.columns.empty()) && design_data.rows != F)
        throw std::invalid_argument("design data must have one row per factor");
}

void Model::compile() {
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
    for (const auto &factor : factors) {
        factor_names.push_back(factor.name);
        if (factor.evaluator < 0 || factor.data_index < 0 || factor.observations < 1)
            throw std::invalid_argument("invalid likelihood factor");
        std::set<int> columns;
        for (int column : factor.columns)
            if (column < 0 || column >= P || !columns.insert(column).second)
                throw std::invalid_argument("factor columns must select distinct predictor channels");
    }
    names(factor_names, "factor names");
    prepare_draws(true);
    for (auto &block : fixed) {
        block_names.push_back(block.name);
        names(block.coefficient_names, "fixed coefficients");
        block.affected.clear();
        for (int f = 0; f < F; ++f)
            if (!block.design[f].isZero(0.0))
                block.affected.push_back(f);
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
        term.affected.clear();
        term.level_factors.assign(G, {});
        for (int f = 0; f < F; ++f) {
            const int g = term.membership[f];
            if (!term.design[f].rightCols(term.observed.cols()).isZero(0))
                throw std::invalid_argument("observed coordinates must have zero predictor weights");
            if (g < 0 && !term.design[f].isZero(0.0))
                throw std::invalid_argument("invalid incidence in " + term.name);
            if (g >= 0 && !term.design[f].isZero(0.0)) {
                term.affected.push_back(f);
                term.level_factors[g].push_back(f);
            }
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
    std::set<std::pair<int, int>> pairs;
    std::vector<std::string> association_names;
    for (const auto &association : associations) {
        if (association.fixed < 0 || association.fixed >= static_cast<int>(fixed.size()) ||
            association.term < 0 || association.term >= static_cast<int>(terms.size()) ||
            !pairs.emplace(association.fixed, association.term).second ||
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
        if (t < 0 || !pairs.emplace(b, t).second) continue;
        const int r = fixed[b].dimension();
        Mat map = Mat::Zero(terms[t].dimension(), r);
        map.bottomRows(r).setIdentity();
        associations.push_back({fixed[b].name, b, t, {map}});
        association_names.push_back(fixed[b].name);
    }
    for (int b = 0; b < static_cast<int>(fixed.size()); ++b)
        for (int t = 0; t < static_cast<int>(terms.size()); ++t) {
            if (pairs.count({b, t}))
                continue;
            auto maps = absorption_maps(fixed[b].design, terms[t]);
            if (!maps.empty()) {
                const std::string name = fixed[b].name + "|" + terms[t].name;
                associations.push_back({name, b, t, std::move(maps)});
                association_names.push_back(name);
            }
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
        std::vector<Mat> left, right;
        for (int f = 0; f < F; ++f) {
            left.push_back(a.membership[f] < 0 ? Vec::Zero(P).eval()
                                               : (a.design[f] * shift.positive_direction).eval());
            right.push_back(b.membership[f] < 0 ? Vec::Zero(P).eval()
                                                : (b.design[f] * shift.negative_direction).eval());
        }
        if (!same_columns(left, right))
            throw std::invalid_argument("invariant shift fails predictor identity");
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
    return model.factors[f].inputs(rows, scratch.selected);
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
