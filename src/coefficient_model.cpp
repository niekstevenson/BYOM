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
            d.coefficients.empty() || !d.values.allFinite())
            throw std::invalid_argument(
                "parameter designs need unique names and finite observation matrices");
        if (d.parameter_design)
            throw std::invalid_argument("compose parameter designs before coefficient compilation");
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
} // namespace

std::vector<ParameterDesign> compose_parameter_designs(const std::vector<ParameterDesign> &designs,
                                                       const std::vector<std::string> &outputs) {
    std::vector<std::string> names;
    for (const auto &d : designs)
        names.push_back(d.parameter);
    positions(names, names, "parameter designs");
    auto requested = positions(outputs, names, "parameter outputs");
    if (requested.empty())
        throw std::invalid_argument("parameter mapping needs outputs");
    const int rows = designs.front().values.rows();
    std::vector<ParameterDesign> resolved(designs.size());
    std::vector<int> state(designs.size(), 0);
    std::function<const ParameterDesign &(int)> resolve =
        [&](int index) -> const ParameterDesign & {
        if (state[index] == 1)
            throw std::invalid_argument("cyclic parameter-design dependency");
        if (state[index] == 2)
            return resolved[index];
        state[index] = 1;
        const auto &source = designs[index];
        if (source.values.rows() != rows ||
            source.values.cols() != int(source.coefficients.size()) || !source.values.allFinite())
            throw std::invalid_argument("invalid parameter-design matrix");
        auto &target = resolved[index];
        if (!source.parameter_design)
            target = source;
        else {
            target.parameter = source.parameter;
            std::vector<Vec> columns;
            for (int j = 0; j < int(source.coefficients.size()); ++j) {
                const auto &name = source.coefficients[j];
                auto parameter = std::find(names.begin(), names.end(), name);
                ParameterDesign direct{name, {name}, Mat::Ones(rows, 1)};
                const auto &input =
                    parameter == names.end() ? direct : resolve(parameter - names.begin());
                for (int k = 0; k < int(input.coefficients.size()); ++k) {
                    const auto &coefficient = input.coefficients[k];
                    auto found = std::find(target.coefficients.begin(), target.coefficients.end(),
                                           coefficient);
                    int column = found - target.coefficients.begin();
                    if (found == target.coefficients.end()) {
                        target.coefficients.push_back(coefficient);
                        columns.push_back(Vec::Zero(rows));
                    }
                    columns[column].array() +=
                        source.values.col(j).array() * input.values.col(k).array();
                }
            }
            target.values.resize(rows, columns.size());
            for (int j = 0; j < int(columns.size()); ++j)
                target.values.col(j) = columns[j];
        }
        state[index] = 2;
        return target;
    };
    std::vector<ParameterDesign> result;
    for (int index : requested)
        result.push_back(resolve(index));
    coefficient_names(result, rows);
    return result;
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
    const auto all_names = coefficient_names(designs, data.rows);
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
    const std::vector<std::string> grouping = group.empty() ? std::vector<std::string>{}
                                                          : std::vector<std::string>{group};
    auto groups = grouping_index(data, grouping);
    if (group.empty()) groups.names[0] = "individual";
    if ((groups.values.array() < 0).any())
        throw std::invalid_argument("every observation must have a grouping identifier");
    const int K = names.size(), G = groups.names.size(), P = designs.size();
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
    if (std::any_of(observation_count.begin(), observation_count.end(), [](int n) { return n < 1; }))
        throw std::invalid_argument("observation_count must be positive");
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
    for (int g = 0; g < G; ++g) {
        int count = observation_count.empty()
                        ? (groups.values.array() == g).count()
                        : observation_count[observation_count.size() == 1 ? 0 : g];
        if (count < 1)
            throw std::invalid_argument("observation_count must be positive");
        model.factors.push_back({groups.names[g], 0, g, count});
    }
    FixedBlock fixed;
    fixed.name = "mean";
    std::vector<Mat> mean_rows;
    if (mean_designs.empty()) {
        fixed.coefficient_names = names;
        mean_rows.assign(G, Mat::Identity(K, K));
    } else {
        std::vector<std::string> supplied;
        for (const auto &d : mean_designs)
            supplied.push_back(d.coefficient);
        positions(supplied, names, "mean_designs");
        int dimension = K - mean_designs.size();
        for (const auto &d : mean_designs)
            dimension += d.columns.size();
        mean_rows.assign(G, Mat::Zero(K, dimension));
        int offset = 0;
        for (int j = 0; j < K; ++j) {
            auto found = std::find(supplied.begin(), supplied.end(), names[j]);
            if (found == supplied.end()) {
                fixed.coefficient_names.push_back(names[j]);
                for (auto &row : mean_rows)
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
                mean_rows[row_order[g]].block(j, offset, 1, d.columns.size()) = d.values.row(g);
            offset += d.columns.size();
        }
    }
    fixed.design = mean_rows;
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
    model.compile();
    auto &report = out.reporting;
    report = model;
    report.response_names.clear();
    for (const auto &d : designs)
        report.response_names.push_back(d.parameter);
    report.parameter_links.clear();
    report.factors.clear();
    report.design_data = data;
    for (auto &item : report.design_data.columns) {
        item.second.contrasts.resize(0, 0);
        item.second.contrast_names.clear();
    }
    report.fixed[0].design.clear();
    for (size_t i = 1; i < report.fixed.size(); ++i)
        report.fixed[i].design.assign(data.rows, Mat::Zero(P, report.fixed[i].dimension()));
    for (auto &term : report.terms) {
        term.design.clear();
        term.membership = groups.values;
    }
    report.linear_offset = Mat::Zero(data.rows, P);
    for (int r = 0; r < data.rows; ++r) {
        Mat observation = Mat::Zero(P, K);
        for (int p = 0; p < P; ++p)
            for (int j = 0; j < int(designs[p].coefficients.size()); ++j) {
                const double value = designs[p].values(r, j);
                if (value == 0)
                    continue;
                const auto &name = designs[p].coefficients[j];
                auto constant = std::find(constants.names.begin(), constants.names.end(), name);
                if (constant != constants.names.end())
                    report.linear_offset(r, p) +=
                        value * constants.values[constant - constants.names.begin()];
                else
                    observation(p, std::find(names.begin(), names.end(), name) - names.begin()) =
                        value;
            }
        report.factors.push_back({std::to_string(r + 1), 0, r, 1});
        report.fixed[0].design.push_back(observation * mean_rows[groups.values[r]]);
        for (int t = 0; t < int(report.terms.size()); ++t)
            report.terms[t].design.push_back(observation * model.terms[t].design[groups.values[r]]);
    }
    report.compile();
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
        const auto original = model;
        model.factors.clear();
        model.fixed[0].design.clear();
        for (size_t i = 1; i < model.fixed.size(); ++i)
            model.fixed[i].design.resize(G * L, Mat::Zero(K, model.fixed[i].dimension()));
        for (auto& term : model.terms) {
            term.design.clear();
            term.membership.resize(G * L);
        }
        model.design_data.rows = G * L;
        if (!group.empty()) model.design_data.columns[group].values.clear();
        for (int g = 0; g < G; ++g)
            for (int b = 0; b < L; ++b) {
                const auto& selected = columns[b];
                const int observations = int(observation_count.size()) == G * L
                    ? observation_count[b * G + g] : original.factors[g].observations;
                model.factors.push_back({groups.names[g] + ":" + likelihood_blocks[b].first,
                                         b, g, observations, selected});
                if (!group.empty()) model.design_data.columns[group].values.push_back(groups.names[g]);
                Mat fixed = Mat::Zero(K, original.fixed[0].dimension());
                for (int j : selected) fixed.row(j) = original.fixed[0].design[g].row(j);
                model.fixed[0].design.push_back(std::move(fixed));
                for (int t = 0; t < int(model.terms.size()); ++t) {
                    auto& term = model.terms[t];
                    term.membership[g * L + b] = g;
                    Mat design = Mat::Zero(K, term.dimension());
                    for (int j : selected) design.row(j) = original.terms[t].design[g].row(j);
                    term.design.push_back(std::move(design));
                }
            }
        model.compile();
    }
    return out;
}

MappingPlan coefficient_mapping(const std::vector<std::string> &coefficients,
                                const std::vector<ParameterDesign> &designs,
                                const std::vector<LinkTransform> &links,
                                const std::vector<LinkTransform> &coefficient_links) {
    if (designs.empty())
        throw std::invalid_argument("a mapping needs parameter designs");
    if (std::any_of(designs.begin(), designs.end(),
                    [](const auto &d) { return d.parameter_design; })) {
        std::vector<std::string> outputs;
        for (const auto &d : designs)
            outputs.push_back(d.parameter);
        return coefficient_mapping(coefficients, compose_parameter_designs(designs, outputs), links,
                                   coefficient_links);
    }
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
    // Mapping phases must be monotone; all designs precede all transforms.
    std::stable_sort(plan.operations.begin(), plan.operations.end(),
                     [](const auto &a, const auto &b) { return a.phase < b.phase; });
    plan.compile();
    return plan;
}
} // namespace byom
