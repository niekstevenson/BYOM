#pragma once
#include "model.hpp"

namespace byom {

// Independent draws from a compiled model's declared prior. No likelihood is
// evaluated: predictors and loglik are empty, so this is not a sampler checkpoint.
// Omitting level effects leaves population draws unchanged for the same seed.
State sample_prior(const Model &model, int draws, std::uint64_t seed, bool effects = true);

} // namespace byom
