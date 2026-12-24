#pragma once

#include <byom/sampler.hpp>

namespace byom {
// Geometry is rebuilt from the design on resume. Only widths and probabilities are saved.
struct PopulationAxis {
    int block, column;
    bool scale;
    std::vector<int> factors;
    Vec precision_column;
};

std::vector<PopulationAxis> population_axes(const Model &);
void calibrate_population_axes(const Model &, Scorer &, SamplerRun &,
                               const std::vector<PopulationAxis> &, const Mat &location);
void update_population_axis(const Model &, Scorer &, State &, std::vector<RNG> &,
                            const std::vector<PopulationAxis> &, const AxisTuning &, int sweep,
                            Stage stage = Stage::production);
} // namespace byom
