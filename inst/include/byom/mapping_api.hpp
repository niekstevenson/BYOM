#pragma once
#include "coefficient_model.hpp"
#include <R_ext/Rdynload.h>

namespace byom {

// Provider packages compile against these declarations and call BYOM's loaded
// implementation. Plans must be destroyed through the same API that created them.
struct MappingAPI {
    MappingPlan *(*create)(const std::vector<std::string> &coefficients,
                           const std::vector<ParameterDesign> &designs,
                           const std::vector<LinkTransform> &links,
                           const std::vector<LinkTransform> &coefficient_links);
    void (*prepare)(const MappingPlan *, MappingScratch &);
    void (*evaluate_into)(const MappingPlan *, const Vec &, MappingScratch &, double *output);
    void (*destroy)(MappingPlan *);
    std::vector<std::vector<int>> (*output_groups)(const MappingPlan *, int column);
};
inline const MappingAPI &mapping_api() {
    using Accessor = const MappingAPI *(*)();
    static auto accessor = reinterpret_cast<Accessor>(R_GetCCallable("BYOM", "mapping_api_2"));
    return *accessor();
}

} // namespace byom
