#pragma once
#include "coefficient_model.hpp"
#include <R_ext/Rdynload.h>
#include <Rinternals.h>

namespace byom {
struct ObservationModel;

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
    void (*prepare_cursor)(const MappingPlan *, MappingCursor &);
    void (*reset_cursor)(const MappingPlan *, MappingCursor &);
    void (*evaluate_row)(const MappingPlan *, const Vec &, MappingCursor &, int, Eigen::Ref<Mat>);
    void (*advance_row)(const MappingPlan *, const Vec &, MappingCursor &, int);
    MappingPlan::SharedRows (*share)(const MappingPlan *, const std::string &, const std::vector<int> &);
    SEXP (*likelihood)(ObservationModel&&);
    bool (*differentiable)(const MappingPlan *);
    void (*pullback)(const MappingPlan *, MappingScratch &, const double *, Vec &);
};
inline const MappingAPI &mapping_api() {
    using Accessor = const MappingAPI *(*)();
    static auto accessor = reinterpret_cast<Accessor>(R_GetCCallable("BYOM", "mapping_api_13"));
    return *accessor();
}

} // namespace byom
