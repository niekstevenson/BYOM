#include <byom/coefficient_model.hpp>
#include <set>
#include <unordered_map>

namespace byom {
namespace {
std::vector<int> positions(const std::vector<std::string> &names,
                           const std::vector<std::string> &reference, const char *what) {
    std::vector<int> result;
    std::set<std::string> seen;
    for (const auto &name : names) {
        auto found = std::find(reference.begin(), reference.end(), name);
        if (name.empty() || found == reference.end() || !seen.insert(name).second)
            throw std::invalid_argument(std::string(what) +
                                        " must name distinct known coordinates");
        result.push_back(found - reference.begin());
    }
    return result;
}
Vec aligned(const Vec &values, const std::vector<std::string> &names,
            const std::vector<std::string> &reference, double fallback, const char *what) {
    if (!values.size())
        return Vec::Constant(reference.size(), fallback);
    if (names.empty()) {
        if (values.size() == 1)
            return Vec::Constant(reference.size(), values[0]);
        if (values.size() == int(reference.size()))
            return values;
    } else if (names.size() == reference.size() && values.size() == int(names.size())) {
        auto order = positions(names, reference, what);
        Vec result(reference.size());
        for (int j = 0; j < values.size(); ++j)
            result[order[j]] = values[j];
        return result;
    }
    throw std::invalid_argument(std::string(what) + " must have one value or one per coordinate");
}
std::vector<std::string> coefficient_names(const std::vector<ParameterDesign> &designs, int rows) {
    std::vector<std::string> names;
    std::set<std::string> parameters;
    for (const auto &d : designs) {
        if (d.parameter.empty() || !parameters.insert(d.parameter).second ||
            d.values.rows() != rows || d.values.cols() != int(d.coefficients.size()) ||
            !d.values.allFinite())
            throw std::invalid_argument(
                "parameter designs need unique names and finite observation matrices");
        std::set<std::string> columns;
        for (const auto &name : d.coefficients) {
            if (name.empty() || !columns.insert(name).second)
                throw std::invalid_argument("design columns need distinct coefficient names");
            if (std::find(names.begin(), names.end(), name) == names.end())
                names.push_back(name);
        }
    }
    if (names.empty())
        throw std::invalid_argument("at least one parameter design is required");
    return names;
}

static std::vector<std::string> sampled_coefficients(const std::vector<ParameterDesign>& designs,
                                                      int rows, const CoefficientConstants& constants) {
    const auto all_names = coefficient_names(designs, rows);
    if (constants.values.size() != int(constants.names.size()) ||
        constants.values.array().isNaN().any())
        throw std::invalid_argument("constants need named, non-NaN values");
    positions(constants.names, all_names, "constants");
    std::vector<std::string> names;
    for (const auto &name : all_names)
        if (std::find(constants.names.begin(), constants.names.end(), name) ==
            constants.names.end())
            names.push_back(name);
    if (names.empty())
        throw std::invalid_argument("a coefficient hierarchy needs sampled coefficients");
    return names;
}

// Share identical numerical columns, including between fixed and random effects.
// Drop structural zeros and keep an intercept as a single value.
void add_column(ReportingDesign& design, int block, int p, int j, const Eigen::Ref<const Vec>& values) {
    const bool scalar = (values.array() == values[0]).all();
    if (scalar && values[0] == 0) return;
    const auto column = values.head(scalar ? 1 : values.size());
    int i = 0;
    for (const auto& stored : design.columns) {
        if (stored.size() == column.size() && stored == column) break;
        ++i;
    }
    if (i == int(design.columns.size())) design.columns.push_back(column);
    design.blocks[block].push_back({p, j, i});
}

// An exact row dictionary is also the grouping key for population summaries.
// Hash row numbers by their values so continuous predictors need no copied keys.
void compact_rows(ReportingDesign& design, int n) {
    std::vector<const double*> varying;
    for (const auto& x : design.columns)
        if (x.size() > 1) varying.push_back(x.data());
    if (varying.empty()) {
        design.index = IVec::Zero(1);
        return;
    }
    auto hash = [&](int r) {
        size_t h = 0;
        for (auto x : varying) h ^= std::hash<double>{}(x[r]) + 0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    };
    auto equal = [&](int r, int s) {
        for (auto x : varying) if (x[r] != x[s]) return false;
        return true;
    };
    std::unordered_map<int, int, decltype(hash), decltype(equal)> rows(0, hash, equal);
    IVec index(n);
    for (int r = 0; r < n; ++r)
        index[r] = rows.try_emplace(r, int(rows.size())).first->second;
    if (int(rows.size()) == n) return;
    rows.clear();
    design.index = std::move(index);
    // First occurrences are in ascending order, so compaction can run in place.
    for (auto& x : design.columns) if (x.size() > 1) {
        int next = 0;
        for (int r = 0; r < n; ++r)
            if (design.index[r] == next) x[next++] = x[r];
        x.conservativeResize(next);
    }
}
} // namespace

// Each sampled coefficient can contribute to the fixed design and several
// random terms. Store its observation weights once, independently of how
// the likelihood partitions the observations.
static Model coefficient_report(const Model& model, const std::vector<ParameterDesign>& designs,
                         const DataFrame& data, const IVec& groups,
                         const CoefficientConstants& constants, const std::vector<int>& mean_start) {
    Model report;
    report.grouping_variables = model.grouping_variables;
    report.design_data = data;
    for (const auto& block : model.fixed) {
        auto& b = report.fixed.emplace_back();
        b.name = block.name;
        b.coefficient_names = block.coefficient_names;
        b.prior_mean = block.prior_mean;
        b.prior_covariance = block.prior_covariance;
    }
    for (const auto& term : model.terms) {
        auto& t = report.terms.emplace_back();
        t.name = term.name;
        t.coefficient_names = term.coefficient_names;
        t.grouping_variables = term.grouping_variables;
        t.level_names = term.level_names;
        t.covariance = term.covariance;
        t.observed = term.observed;
        t.observed_fixed = term.observed_fixed;
        t.membership.resize(data.rows);
        for (int r = 0; r < data.rows; ++r) t.membership[r] = term.membership[groups[r]];
    }
    const auto& names = model.response_names;
    auto add = [&](int block, const auto& b, const std::string& name, int p, const auto& value) {
        const auto& cols = b.coefficient_names;
        auto it = std::find(cols.begin(), cols.end(), name);
        if (it != cols.end()) add_column(report.reporting, block, p, it - cols.begin(), value);
    };
    auto& layout = report.reporting;
    layout.blocks.resize(2 + model.terms.size());
    Vec offset, column;
    for (int p = 0; p < int(designs.size()); ++p) {
        const auto& d = designs[p];
        report.response_names.push_back(d.parameter);
        offset.setZero(data.rows);
        for (int j = 0; j < int(d.coefficients.size()); ++j) {
            const auto& name = d.coefficients[j];
            const auto value = d.values.col(j);
            auto constant = std::find(constants.names.begin(), constants.names.end(), name);
            if (constant != constants.names.end()) {
                const double c = constants.values[constant - constants.names.begin()];
                for (int r = 0; r < data.rows; ++r)
                    if (value[r] != 0) offset[r] += c * value[r];
                continue;
            }
            if (mean_start.empty()) {
                if (!report.fixed.empty()) add(1, report.fixed.front(), name, p, value);
            } else {
                const int k = std::find(names.begin(), names.end(), name) - names.begin();
                for (int h = mean_start[k]; h < mean_start[k + 1]; ++h) {
                    column.resize(data.rows);
                    for (int r = 0; r < data.rows; ++r)
                        column[r] = value[r] * model.fixed[0].design[groups[r]](k, h);
                    if (!column.allFinite()) throw std::invalid_argument("nonfinite population design");
                    add_column(layout, 1, p, h, column);
                }
            }
            for (int t = 0; t < int(report.terms.size()); ++t)
                add(2 + t, report.terms[t], name, p, value);
        }
        if (!offset.allFinite()) for (int r = 0; r < data.rows; ++r) {
            if (std::isfinite(offset[r])) continue;
            if (std::isnan(offset[r])) throw std::invalid_argument("undefined constant offset");
            for (size_t b = 1; b < layout.blocks.size(); ++b)
                for (const auto& x : layout.blocks[b])
                    if (x.parameter == p && layout.value(x, r) != 0)
                        throw std::invalid_argument("infinite offsets require a constant-only parameter row");
        }
        add_column(layout, 0, p, 0, offset);
    }
    compact_rows(layout, data.rows);
    report.prepare_draws();
    return report;
}

Model coefficient_report(const Model& model, const std::vector<ParameterDesign>& designs,
                         const DataFrame& data, const IVec& groups, const CoefficientConstants& constants) {
    if (sampled_coefficients(designs, data.rows, constants) != model.response_names ||
        groups.size() != data.rows || !data.rows || groups.minCoeff() < 0 ||
        groups.maxCoeff() >= model.factor_count())
        throw std::invalid_argument("observation design does not match the coefficient model");
    return coefficient_report(model, designs, data, groups, constants, {});
}

CoefficientModels compile_coefficient_model(
    const std::vector<ParameterDesign> &designs, const DataFrame &data, const std::string &group,
    const std::vector<MeanDesign> &mean_designs, const CoefficientPrior &prior,
    const CoefficientConstants &constants,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &covariance_blocks,
    const std::vector<int> &observation_count, const std::string &target_id,
    const std::vector<std::pair<std::string, std::vector<std::string>>> &likelihood_blocks,
    const Observed &observed) {
    if (data.rows < 1)
        throw std::invalid_argument("coefficient models require observation data");
    if (group.empty() && (!mean_designs.empty() || !covariance_blocks.empty()))
        throw std::invalid_argument("a single-individual model has no population regression or covariance blocks");
    const auto names = sampled_coefficients(designs, data.rows, constants);
    const std::vector<std::string> grouping = group.empty() ? std::vector<std::string>{}
                                                          : std::vector<std::string>{group};
    auto groups = grouping_index(data, grouping);
    if (group.empty()) groups.names[0] = "individual";
    if ((groups.values.array() < 0).any())
        throw std::invalid_argument("every observation must have a grouping identifier");
    const int K = names.size(), G = groups.names.size();
    auto joint = names;
    if (!observed.names.empty()) {
        if (group.empty() || observed.values.rows() != G ||
            observed.values.cols() != int(observed.names.size()) || !observed.values.allFinite())
            throw std::invalid_argument("observed needs finite measurements for each group");
        joint.insert(joint.end(), observed.names.begin(), observed.names.end());
        positions(joint, joint, "joint coefficients");
    }
    if (!observation_count.empty() && observation_count.size() != 1 &&
        int(observation_count.size()) != G &&
        int(observation_count.size()) != G * int(likelihood_blocks.size()))
        throw std::invalid_argument(
            "observation_count needs one value, one per group, or one per group and likelihood block");
    if (std::any_of(observation_count.begin(), observation_count.end(), [](int n) { return n < 0; }))
        throw std::invalid_argument("observation_count must be nonnegative");
    CoefficientModels out;
    out.membership = groups.values;
    auto &model = out.sampling;
    model.target_id = target_id;
    model.response_names = names;
    model.grouping_variables = grouping;
    model.design_data.rows = G;
    DataColumn group_column;
    group_column.categorical = true;
    group_column.values = groups.names;
    group_column.levels = groups.names;
    if (!group.empty()) model.design_data.columns[group] = std::move(group_column);
    std::vector<int> counts(G);
    if (observation_count.empty())
        for (int r = 0; r < data.rows; ++r) ++counts[groups.values[r]];
    for (int g = 0; g < G; ++g) {
        int count = observation_count.empty() ? counts[g] : observation_count[observation_count.size() == 1 ? 0 : g];
        model.factors.push_back({groups.names[g], 0, g, count});
    }
    FixedBlock fixed;
    fixed.name = "mean";
    std::vector<int> mean_start;
    if (mean_designs.empty()) {
        fixed.coefficient_names = names;
        fixed.design.assign(G, Mat::Identity(K, K));
    } else {
        mean_start.resize(K + 1);
        std::vector<std::string> supplied;
        for (const auto &d : mean_designs)
            supplied.push_back(d.coefficient);
        positions(supplied, names, "mean_designs");
        int dimension = K - mean_designs.size();
        for (const auto &d : mean_designs)
            dimension += d.columns.size();
        fixed.design.assign(G, Mat::Zero(K, dimension));
        mean_start[K] = dimension;
        int offset = 0;
        for (int j = 0; j < K; ++j) {
            mean_start[j] = offset;
            auto found = std::find(supplied.begin(), supplied.end(), names[j]);
            if (found == supplied.end()) {
                fixed.coefficient_names.push_back(names[j]);
                for (auto &row : fixed.design)
                    row(j, offset) = 1;
                ++offset;
                continue;
            }
            const auto &d = mean_designs[found - supplied.begin()];
            if (d.values.rows() != G || d.values.cols() != int(d.columns.size()) ||
                d.columns.empty() || int(d.groups.size()) != G || !d.values.allFinite())
                throw std::invalid_argument(
                    "mean designs need finite matrices and all group row names");
            auto row_order = positions(d.groups, groups.names, "mean-design rows");
            std::set<std::string> columns;
            for (const auto &column : d.columns) {
                if (column.empty() || !columns.insert(column).second)
                    throw std::invalid_argument("mean-design columns must have distinct names");
                fixed.coefficient_names.push_back(column);
            }
            for (int g = 0; g < G; ++g)
                fixed.design[row_order[g]].block(j, offset, 1, d.columns.size()) = d.values.row(g);
            offset += d.columns.size();
        }
    }
    const int latent_means = fixed.dimension();
    fixed.coefficient_names.insert(fixed.coefficient_names.end(), observed.names.begin(), observed.names.end());
    if (!observed.names.empty())
        positions(fixed.coefficient_names, fixed.coefficient_names, "population means");
    fixed.prior_mean =
        aligned(prior.mean, prior.mean_names, fixed.coefficient_names, 0, "prior mean");
    const int B = fixed.dimension();
    fixed.prior_covariance = prior.covariance.size() ? prior.covariance : 100 * Mat::Identity(B, B);
    if (fixed.prior_covariance.rows() != B || fixed.prior_covariance.cols() != B ||
        (!prior.covariance_names.empty() && int(prior.covariance_names.size()) != B))
        throw std::invalid_argument("prior covariance must cover all population means");
    if (!prior.covariance_names.empty()) {
        auto order = positions(prior.covariance_names, fixed.coefficient_names, "prior covariance");
        for (int j = 0; j < B; ++j)
            for (int k = 0; k < B; ++k)
                fixed.prior_covariance(order[j], order[k]) = prior.covariance(j, k);
    }
    model.fixed.emplace_back();
    auto partition = covariance_blocks;
    if (partition.empty() && !group.empty())
        partition.push_back({group, joint});
    Vec scales = aligned(prior.scale, prior.scale_names, joint, 1, "prior scale");
    std::vector<bool> assigned(joint.size(), false);
    std::set<std::string> block_names;
    for (const auto &block : partition) {
        if (block.first.empty() || !block_names.insert(block.first).second || block.second.empty())
            throw std::invalid_argument(
                "covariance blocks need distinct names and nonempty coefficient sets");
        auto columns = positions(block.second, joint, "covariance blocks");
        RandomTerm term;
        term.name = block.first;
        const int k = std::find_if(columns.begin(), columns.end(), [K](int j) { return j >= K; }) - columns.begin();
        const int r = columns.size() - k;
        if (!k || std::any_of(columns.begin() + k, columns.end(), [K](int j) { return j < K; }))
            throw std::invalid_argument("put observed variables after latent coefficients in each covariance block");
        term.coefficient_names.assign(block.second.begin(), block.second.begin() + k);
        term.level_names = groups.names;
        term.grouping_variables = {group};
        term.covariance.df = prior.df;
        term.covariance.scale.resize(k);
        term.membership = IVec::LinSpaced(G, 0, G - 1);
        Mat incidence = Mat::Zero(K, k);
        for (int j : columns) {
            if (assigned[j])
                throw std::invalid_argument("covariance blocks must partition coefficients");
            assigned[j] = true;
        }
        for (int j = 0; j < k; ++j) {
            incidence(columns[j], j) = 1;
            term.covariance.scale[j] = scales[columns[j]];
        }
        term.design.assign(G, incidence);
        model.terms.push_back(std::move(term));
        if (r) {
            Mat values(G, r), covariance(r, r);
            Vec mean(r), scale(r);
            for (int j = 0; j < r; ++j) {
                const int col = columns[k + j], m = latent_means + col - K;
                values.col(j) = observed.values.col(col - K);
                scale[j] = scales[col];
                mean[j] = fixed.prior_mean[m];
                for (int h = 0; h < r; ++h) {
                    auto& entry = fixed.prior_covariance(m, latent_means + columns[k + h] - K);
                    covariance(j, h) = entry;
                    entry = 0;
                }
            }
            model.observe(model.terms.size() - 1, {block.second.begin() + k, block.second.end()},
                          std::move(values), std::move(mean), std::move(covariance), scale);
        }
    }
    if (!group.empty() && std::find(assigned.begin(), assigned.end(), false) != assigned.end())
        throw std::invalid_argument("covariance blocks must partition all coefficients");
    if (latent_means < B) {
        if (!fixed.prior_covariance.bottomRows(B - latent_means).isZero(0) ||
            !fixed.prior_covariance.rightCols(B - latent_means).isZero(0))
            throw std::invalid_argument("observed mean priors must be independent of other blocks");
        fixed.coefficient_names.resize(latent_means);
        fixed.prior_mean.conservativeResize(latent_means);
        fixed.prior_covariance.conservativeResize(latent_means, latent_means);
    }
    model.fixed.front() = std::move(fixed);
    out.reporting = coefficient_report(model, designs, data, groups.values, constants, mean_start);
    if (!likelihood_blocks.empty()) {
        const int L = likelihood_blocks.size();
        std::vector<std::vector<int>> columns;
        std::vector<bool> owned(K, false);
        std::set<std::string> labels;
        for (const auto& block : likelihood_blocks) {
            if (block.first.empty() || !labels.insert(block.first).second || block.second.empty())
                throw std::invalid_argument(
                    "likelihood blocks need distinct names and nonempty coefficient sets");
            columns.push_back(positions(block.second, names, "likelihood blocks"));
            for (int j : columns.back()) {
                if (owned[j])
                    throw std::invalid_argument("likelihood blocks must partition coefficients");
                owned[j] = true;
            }
        }
        if (std::find(owned.begin(), owned.end(), false) != owned.end())
            throw std::invalid_argument("likelihood blocks must partition all coefficients");
        // Split each design before compiling the move tables. The observation
        // design above still uses the complete coefficient vector.
        auto split = [&](auto& block) {
            auto original = std::move(block.design);
            block.design.clear();
            block.design.reserve(G * L);
            for (const auto& values : original)
                for (const auto& selected : columns) {
                    auto& rows = block.design.emplace_back(Mat::Zero(K, block.dimension()));
                    for (int j : selected) rows.row(j) = values.row(j);
                }
        };
        for (auto& block : model.fixed) split(block);
        for (auto& term : model.terms) {
            split(term);
            term.membership.resize(G * L);
            for (int g = 0; g < G; ++g) term.membership.segment(g * L, L).setConstant(g);
        }
        auto original = std::move(model.factors);
        model.factors.clear();
        model.factors.reserve(G * L);
        model.design_data.rows = G * L;
        if (!group.empty()) model.design_data.columns[group].values.clear();
        for (int g = 0; g < G; ++g)
            for (int b = 0; b < L; ++b) {
                const int observations = int(observation_count.size()) == G * L
                    ? observation_count[b * G + g] : original[g].observations;
                model.factors.push_back({groups.names[g] + ":" + likelihood_blocks[b].first,
                                         b, g, observations, columns[b]});
                if (!group.empty()) model.design_data.columns[group].values.push_back(groups.names[g]);
            }
    }
    model.compile();
    return out;
}

MappingPlan coefficient_mapping(const std::vector<std::string> &coefficients,
                                const std::vector<ParameterDesign> &designs,
                                const std::vector<LinkTransform> &links,
                                const std::vector<LinkTransform> &coefficient_links) {
    if (designs.empty())
        throw std::invalid_argument("a mapping needs parameter designs");
    coefficient_names(designs, designs.front().values.rows());
    if (!links.empty() && links.size() != designs.size())
        throw std::invalid_argument("a mapping needs one link per parameter");
    MappingPlan plan;
    plan.rows = designs.front().values.rows();
    plan.data.resize(plan.rows, 0);
    // Distinct internal namespaces allow an intercept coefficient and output
    // parameter to have the same user-facing name.
    for (const auto &name : coefficients)
        plan.coefficient_names.push_back("coefficient:" + name);
    if (!coefficient_links.empty()) {
        if (coefficient_links.size() != coefficients.size())
            throw std::invalid_argument("coefficient links must match mapping inputs");
        for (int j = 0; j < int(coefficients.size()); ++j) {
            const auto &link = coefficient_links[j];
            if (link.link == Link::Identity && link.offset == 0 && link.scale == 1)
                continue;
            const auto &channel = plan.coefficient_names[j];
            plan.operations.push_back(link_operation("coefficient-link:" + coefficients[j],
                                                     MappingPhase::Premap, channel, channel,
                                                     link.link, link.offset, link.scale));
        }
    }
    for (int p = 0; p < int(designs.size()); ++p) {
        const auto &d = designs[p];
        positions(d.coefficients, coefficients, "mapping coefficients");
        std::vector<std::string> inputs;
        for (const auto &name : d.coefficients)
            inputs.push_back("coefficient:" + name);
        const std::string linear = "linear:" + d.parameter;
        plan.operations.push_back(
            design_operation("design:" + d.parameter, inputs, linear, d.values));
        auto link = links.empty() ? LinkTransform{} : links[p];
        plan.operations.push_back(link_operation("link:" + d.parameter, MappingPhase::Transform,
                                                 linear, d.parameter, link.link, link.offset,
                                                 link.scale));
        plan.output_names.push_back(d.parameter);
    }
    return plan;
}
} // namespace byom
