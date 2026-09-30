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
    Mat (*evaluate)(const MappingPlan *, const Vec &, MappingScratch &);
    void (*destroy)(MappingPlan *);
};
inline const MappingAPI &mapping_api() {
    using Accessor = const MappingAPI *(*)();
    static auto accessor = reinterpret_cast<Accessor>(R_GetCCallable("BYOM", "mapping_api"));
    return *accessor();
}

} // namespace byom
