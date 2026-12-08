#pragma once
#include <byom/sampler.hpp>

namespace byom {
inline constexpr int direction_window = 64;
// Reverse the order of control and treatment on successive pairs.
inline bool direction_trial_on(int elapsed) {
    const int phase = (elapsed / direction_window) % 4;
    return phase == 1 || phase == 2;
}
void prepare_direction(const Model &, DirectionalMove &);
void learn_direction(const Model &, Scorer &, SamplerRun &);
void directional_update(const Model &, Scorer &, State &, std::vector<RNG> &, const DirectionalMove &,
                        int index, const std::string &stage);
void score_direction(const Model &, SamplerRun &, double rows, int cores);
} // namespace byom
