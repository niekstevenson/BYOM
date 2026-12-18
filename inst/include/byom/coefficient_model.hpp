#pragma once
#include "design.hpp"

namespace byom {

struct ParameterDesign {
    std::string parameter;
    std::vector<std::string> coefficients;
    Mat values; // Observation rows × named coefficients.
};

struct MeanDesign {
    std::string coefficient;
    std::vector<std::string> groups, columns;
    Mat values; // Named groups × population coefficients.
};
struct CoefficientPrior {
    Vec mean, scale;
    Mat covariance;
    std::vector<std::string> mean_names, covariance_names, scale_names;
    double df = 2;
};
struct CoefficientConstants {
    std::vector<std::string> names;
    Vec values;
};
struct Observed {
    std::vector<std::string> names;
    Mat values;
};
struct CoefficientModels {
    Model sampling, reporting;
    // Maps original observation rows to grouping levels.
    IVec membership;
};

Model coefficient_report(const Model&, const std::vector<ParameterDesign>&,
                         const DataFrame&, const IVec& groups, const CoefficientConstants&);

CoefficientModels compile_coefficient_model(
    const std::vector<ParameterDesign> &designs, const DataFrame &data, const std::string &group,
    const std::vector<MeanDesign> &mean_designs = {}, const CoefficientPrior &prior = {},
    const CoefficientConstants &constants = {},
    const std::vector<std::pair<std::string, std::vector<std::string>>> &covariance_blocks = {},
    const std::vector<int> &observation_count = {}, const std::string &target_id = "",
    const std::vector<std::pair<std::string, std::vector<std::string>>> &likelihood_blocks = {},
    const Observed &observed = {});

// Assemble named operations. Compile once after adding any custom operations.
MappingPlan coefficient_mapping(const std::vector<std::string> &coefficients,
                                const std::vector<ParameterDesign> &designs,
                                const std::vector<LinkTransform> &links,
                                const std::vector<LinkTransform> &coefficient_links = {});

} // namespace byom
