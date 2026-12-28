#pragma once
#include "coefficient_model.hpp"
#include <R_ext/Rdynload.h>
#include <Rinternals.h>

namespace byom {
struct ObservationModel;
struct Simulator;

// Provider packages compile against these declarations and call BYOM's loaded
// implementation. Native callers can pass the compiled plans to likelihood().
struct MappingAPI {
    MappingPlan (*create)(const std::vector<std::string> &coefficients,
                           const std::vector<ParameterDesign> &designs,
                           const std::vector<LinkTransform> &links,
                           const std::vector<LinkTransform> &coefficient_links);
    void (*derive)(MappingPlan *, SEXP);
    void (*compile)(MappingPlan *);
    void (*prepare)(const MappingPlan *, MappingScratch &);
    void (*evaluate_into)(const MappingPlan *, const Vec &, MappingScratch &, double *output);
    void (*refresh)(const MappingPlan *, const Vec &, MappingScratch &, double *output);
    std::vector<std::vector<int>> (*output_groups)(const MappingPlan *, int column);
    MappingPlan::SharedRows (*share)(const MappingPlan *, const std::string &, const std::vector<int> &);
    SEXP (*likelihood)(ObservationModel&&);
    SEXP (*simulator)(ObservationModel&&);
    std::vector<Mat> (*simulate)(const Simulator&, const std::vector<Mat>&, uint64_t seed, int cores);
    bool (*differentiable)(const MappingPlan *);
    void (*pullback)(const MappingPlan *, MappingScratch &, const double *, Vec &);
};
inline const MappingAPI &mapping_api() {
    using Accessor = const MappingAPI *(*)();
    static auto accessor = reinterpret_cast<Accessor>(R_GetCCallable("BYOM", "mapping_api_14"));
    return *accessor();
}

} // namespace byom
